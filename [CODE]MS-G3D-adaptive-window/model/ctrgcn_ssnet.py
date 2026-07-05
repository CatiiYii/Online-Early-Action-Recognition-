import numpy as np
import torch
import torch.nn as nn

from model.ms_tcn import MultiScale_TemporalConv as MS_TCN
from model.ssnet2_att_dropout_fast import SSNetAttDropoutFast

# Static K=3 spatial partition for the 25-joint NTU/PKU skeleton.
from graph.ntu_rgb_d import num_node as NTU_NUM_NODE, self_link as NTU_SELF_LINK, \
    inward as NTU_INWARD, outward as NTU_OUTWARD
from graph.tools import get_spatial_graph


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, (2.0 / (n * k1 * k2 * branches)) ** 0.5)
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode="fan_out")
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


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
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        return self.bn(self.conv(x))


class CTRGC(nn.Module):
    """One channel-wise-topology-refinement branch.

    Starts from a static partition adjacency ``A`` and adds a learned,
    per-channel refinement derived from a cheap pairwise joint relation:
    two 1x1 convs are time-pooled to a (V,) descriptor, an outer
    difference gives a (V, V) relation per reduced channel, ``conv4``
    expands it back to ``out_channels``. The refinement is scaled by a
    learnable ``alpha`` and added to ``A`` before the graph aggregation,
    so at init (alpha=0) the branch is a plain static-graph conv.
    """

    def __init__(self, in_channels, out_channels, rel_reduction=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels in (3, 9):
            self.rel_channels = 8
        else:
            self.rel_channels = max(in_channels // rel_reduction, 1)

        self.conv1 = nn.Conv2d(in_channels, self.rel_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels, self.rel_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv4 = nn.Conv2d(self.rel_channels, out_channels, kernel_size=1)
        self.tanh = nn.Tanh()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, A=None, alpha=1.0):
        # x: (N, C, T, V).  Time-pool the relation descriptors.
        x1 = self.conv1(x).mean(-2)                        # (N, rel, V)
        x2 = self.conv2(x).mean(-2)                        # (N, rel, V)
        x3 = self.conv3(x)                                 # (N, out, T, V)
        # per-channel topology: outer difference over joints
        rel = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))   # (N, rel, V, V)
        rel = self.conv4(rel) * alpha                          # (N, out, V, V)
        rel = rel + (A.unsqueeze(0).unsqueeze(0) if A is not None else 0.0)
        out = torch.einsum('ncuv,nctv->nctu', rel, x3)         # (N, out, T, V)
        return out


class unit_gcn(nn.Module):
    """Spatial graph conv = sum of K CTRGC branches over the K=3
    partition adjacency, with a learnable static base (``PA``)."""

    def __init__(self, in_channels, out_channels, A, coff_embedding=4,
                 adaptive=True, residual=True):
        super().__init__()
        self.num_subset = A.shape[0]
        self.adaptive = adaptive

        self.convs = nn.ModuleList(
            [CTRGC(in_channels, out_channels) for _ in range(self.num_subset)]
        )

        if residual:
            if in_channels != out_channels:
                self.down = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.down = lambda x: x
        else:
            self.down = lambda x: 0

        A = A.astype(np.float32)
        if self.adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A))
        else:
            self.register_buffer('A', torch.from_numpy(A))

        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

    def forward(self, x):
        A = self.PA if self.adaptive else self.A
        A = A.to(x.dtype)
        y = None
        for i in range(self.num_subset):
            z = self.convs[i](x, A[i], self.alpha)
            y = z if y is None else y + z
        y = self.bn(y)
        y = y + self.down(x)
        return self.relu(y)


class TCN_GCN_unit(nn.Module):
    """One CTR-GCN block: spatial CTR-gcn -> multi-branch temporal conv,
    plus a block-level residual."""

    def __init__(self, in_channels, out_channels, A, stride=1,
                 residual=True, adaptive=True, kernel_size=5, dilations=(1, 2)):
        super().__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)
        # MS_TCN already provides multi-scale temporal modelling; disable its
        # own residual so the block residual below is the only skip path.
        self.tcn1 = MS_TCN(
            out_channels, out_channels,
            kernel_size=kernel_size, stride=stride,
            dilations=list(dilations),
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
    """CTR-GCN feature extractor feeding the SSNet att+dropout head.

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

        bn_init(self.data_bn, 1)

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
