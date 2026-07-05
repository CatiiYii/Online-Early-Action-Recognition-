import numpy as np
import torch
import torch.nn as nn

from utils import import_class
from model.ms_tcn import MultiScale_TemporalConv as MS_TCN
from model.ssnet2_att_dropout_fast import SSNetAttDropoutFast

# Static K=3 spatial partition for the 25-joint NTU/PKU skeleton.
from graph.ntu_rgb_d import num_node as NTU_NUM_NODE, self_link as NTU_SELF_LINK, \
    inward as NTU_INWARD, outward as NTU_OUTWARD
from graph.tools import get_spatial_graph


class unit_tcn(nn.Module):
    """Plain temporal conv used only for the block-level residual."""

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class unit_gcn(nn.Module):
    """Spatial graph conv with a learnable, *static* K-subset adjacency.

    ``PA`` is a trainable parameter initialised from the binary
    partition graph. It is fixed once training finishes, so the forward
    pass is a single GEMM + einsum -- no per-sample topology, no
    attention. This is the key difference from CTR-GCN/BlockGCN.
    """

    def __init__(self, in_channels, out_channels, A, adaptive=True):
        super().__init__()
        self.num_subset = A.shape[0]
        self.out_channels = out_channels
        self.adaptive = adaptive

        A = A.astype(np.float32)
        if adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A))
        else:
            self.register_buffer('A', torch.from_numpy(A))

        self.conv = nn.Conv2d(in_channels, out_channels * self.num_subset, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.down = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        N, C, T, V = x.size()
        A = self.PA if self.adaptive else self.A
        A = A.to(x.dtype)

        y = self.conv(x)                                   # (N, out*K, T, V)
        y = y.view(N, self.num_subset, self.out_channels, T, V)
        y = torch.einsum('nkctv,kvw->nctw', y, A)          # sum over K subsets
        y = self.bn(y)
        y = y + self.down(x)
        return self.relu(y)


class TCN_GCN_unit(nn.Module):
    """One ST-GCN++ block: spatial gcn -> multi-branch temporal conv,
    plus a block-level residual."""

    def __init__(self, in_channels, out_channels, A, stride=1,
                 residual=True, adaptive=True, tcn_dilations=(1, 2)):
        super().__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)
        # MS_TCN already provides multi-scale temporal modelling; disable its
        # own residual so the block residual below is the only skip path.
        self.tcn1 = MS_TCN(
            out_channels, out_channels,
            kernel_size=3, stride=stride,
            dilations=list(tcn_dilations),
            residual=False,
        )
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))


class Model(nn.Module):
    """ST-GCN++ feature extractor feeding the SSNet att+dropout head.

    forward(x, st_prev) -> (logits, st_pred), matching main_ssnet.py.
    Input x: (N, C=3, T, V=25, M=2).
    """

    def __init__(self,
                 num_class,
                 num_point,
                 num_person,
                 graph=None,
                 in_channels=3,
                 base_channels=64,
                 adaptive=True,
                 dropout=0.3,
                 ssnet_hidden=96,
                 ssnet_layers=7,
                 **kwargs):
        super().__init__()

        # Static K=3 spatial partition (self / inward / outward).
        # The `graph` arg is accepted for config compatibility; the NTU/PKU
        # 25-joint skeleton topology is fixed for this project.
        A = get_spatial_graph(NTU_NUM_NODE, NTU_SELF_LINK, NTU_INWARD, NTU_OUTWARD)
        assert A.shape[1] == num_point, \
            f"graph has {A.shape[1]} joints but num_point={num_point}"

        self.num_class = num_class
        self.num_point = num_point
        self.num_person = num_person

        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        c1 = base_channels          # 64
        c2 = base_channels * 2      # 128
        c3 = base_channels * 4      # 256

        self.l1 = TCN_GCN_unit(in_channels, c1, A, residual=False, adaptive=adaptive)
        self.l2 = TCN_GCN_unit(c1, c1, A, adaptive=adaptive)
        self.l3 = TCN_GCN_unit(c1, c1, A, adaptive=adaptive)
        self.l4 = TCN_GCN_unit(c1, c1, A, adaptive=adaptive)
        self.l5 = TCN_GCN_unit(c1, c2, A, stride=2, adaptive=adaptive)
        self.l6 = TCN_GCN_unit(c2, c2, A, adaptive=adaptive)
        self.l7 = TCN_GCN_unit(c2, c2, A, adaptive=adaptive)
        self.l8 = TCN_GCN_unit(c2, c3, A, stride=2, adaptive=adaptive)
        self.l9 = TCN_GCN_unit(c3, c3, A, adaptive=adaptive)
        self.l10 = TCN_GCN_unit(c3, c3, A, adaptive=adaptive)

        # SSNet head: dilated temporal blocks + attention pooling + dropout.
        # in_ch must match the backbone's final channel count (c3).
        self.ssnet = SSNetAttDropoutFast(
            c3,
            ssnet_hidden,
            num_layers=ssnet_layers,
            num_classes=num_class,
            pad_mode='zero',
            dropout=dropout,
        )

        self._init_bn()

    def _init_bn(self):
        nn.init.constant_(self.data_bn.weight, 1)
        nn.init.constant_(self.data_bn.bias, 0)

    def forward(self, x, st_prev=None):
        N, C, T, V, M = x.size()

        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)
        x = self.l10(x)                                    # (N*M, c3, T', V)

        c_new = x.size(1)
        t_new = x.size(2)
        x = x.view(N, M, c_new, t_new, V)
        x = x.mean(4).mean(1)                              # (N, c3, T') pool V then M
        x = x.transpose(1, 2).contiguous()                 # (N, T', c3) -> SSNet layout

        logits, st_pred = self.ssnet(x, st_prev)
        return logits, st_pred
