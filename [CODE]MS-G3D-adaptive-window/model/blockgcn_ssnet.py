import math
import sys

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from model.ssnet2 import SSNet

try:
    from torch_topological.nn.data import make_tensor
    from torch_topological.nn import VietorisRipsComplex
    from torch_topological.nn.layers import StructureElementLayer
except ImportError:
    make_tensor = None
    VietorisRipsComplex = None
    StructureElementLayer = None


def import_class(name):
    components = name.split(".")
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode="fan_out")
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        if hasattr(m, "weight"):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
        if hasattr(m, "bias") and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find("BatchNorm") != -1:
        if hasattr(m, "weight") and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            m.bias.data.fill_(0)


class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1),
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class UnitTCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super().__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
        )
        self.bn = nn.BatchNorm2d(out_channels)

        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        return self.bn(self.conv(x))


class MultiScaleTemporalConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        dilations=(1, 2),
        residual=False,
        residual_kernel_size=1,
    ):
        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0

        self.num_branches = len(dilations) + 2
        branch_channels = out_channels // self.num_branches

        if isinstance(kernel_size, list):
            assert len(kernel_size) == len(dilations)
        else:
            kernel_size = [kernel_size] * len(dilations)

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, branch_channels, kernel_size=1),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                    TemporalConv(
                        branch_channels,
                        branch_channels,
                        kernel_size=ks,
                        stride=stride,
                        dilation=dilation,
                    ),
                )
                for ks, dilation in zip(kernel_size, dilations)
            ]
        )

        self.branches.append(
            nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, kernel_size=1),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
                nn.BatchNorm2d(branch_channels),
            )
        )

        self.branches.append(
            nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    branch_channels,
                    kernel_size=1,
                    stride=(stride, 1),
                ),
                nn.BatchNorm2d(branch_channels),
            )
        )

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(
                in_channels,
                out_channels,
                kernel_size=residual_kernel_size,
                stride=stride,
            )

        self.apply(weights_init)

    def forward(self, x):
        res = self.residual(x)
        outs = [branch(x) for branch in self.branches]
        return torch.cat(outs, dim=1) + res


class UnitGCN(nn.Module):
    def __init__(self, in_channels, out_channels, A, adaptive=True, alpha=False):
        super().__init__()
        self.out_c = out_channels
        self.in_c = in_channels
        self.num_heads = 8 if in_channels > 8 else 1

        A = np.asarray(A)
        self.fc1 = nn.Parameter(
            torch.stack(
                [
                    torch.stack(
                        [torch.eye(A.shape[-1]) for _ in range(self.num_heads)],
                        dim=0,
                    )
                    for _ in range(3)
                ],
                dim=0,
            ),
            requires_grad=True,
        )

        self.fc2 = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    groups=self.num_heads,
                )
                for _ in range(3)
            ]
        )

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.down = lambda x: x

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        h1 = A.sum(0)
        h1[h1 != 0] = 1

        h = [None for _ in range(A.shape[-1])]
        h[0] = np.eye(A.shape[-1])
        h[1] = h1
        self.hops = 0 * h[0]

        for i in range(2, A.shape[-1]):
            h[i] = h[i - 1] @ h1.T
            h[i][h[i] != 0] = 1

        for i in range(A.shape[-1] - 1, 0, -1):
            if np.any(h[i] - h[i - 1]):
                h[i] = h[i] - h[i - 1]
                self.hops += i * h[i]

        self.hops = torch.tensor(self.hops).long()
        self.rpe = nn.Parameter(torch.zeros((3, self.num_heads, self.hops.max() + 1)))

        if alpha:
            self.alpha = nn.Parameter(torch.ones(1, self.num_heads, 1, 1, 1))
        else:
            self.alpha = 1

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

        bn_init(self.bn, 1e-6)

    @staticmethod
    def l2_norm(weight):
        return torch.norm(weight, 2, dim=-2, keepdim=True) + 1e-4

    def forward(self, x):
        n, c, t, v = x.size()
        y = None

        hops = self.hops.to(x.device)
        pos_emb = self.rpe[:, :, hops]

        for i in range(3):
            w1 = self.fc1[i].to(x.device)
            w1 = w1 / self.l2_norm(w1)
            w1 = w1 + pos_emb[i] / self.l2_norm(pos_emb[i])

            x_in = x.view(n, self.num_heads, c // self.num_heads, t, v)
            z = torch.einsum("nhctv,hvw->nhctw", x_in, w1)
            z = z.contiguous().view(n, -1, t, v)
            z = self.fc2[i](z)

            y = z + y if y is not None else z

        y = self.bn(y)
        y = y + self.down(x)
        return self.relu(y)


class TcnGcnUnit(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        A,
        stride=1,
        residual=True,
        adaptive=True,
        kernel_size=5,
        dilations=(1, 2),
        alpha=False,
    ):
        super().__init__()
        self.gcn1 = UnitGCN(in_channels, out_channels, A, adaptive=adaptive, alpha=alpha)
        self.tcn1 = MultiScaleTemporalConv(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilations=dilations,
            residual=False,
        )
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = UnitTCN(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))


class TopoTrans(nn.Module):
    def __init__(self, out_dim, num_person=2):
        super().__init__()
        self.num_person = num_person
        self.mlp = nn.Linear(64, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = x.repeat_interleave(self.num_person, dim=0)
        x = self.mlp(x)
        x = self.bn(x)
        x = self.relu(x)
        return x.unsqueeze(2).unsqueeze(3)


class Topo(nn.Module):
    def __init__(self, dims=0):
        super().__init__()
        if VietorisRipsComplex is None:
            raise ImportError(
                "BlockGCN Topo requires torch_topological. "
                "Install it with: pip install torch-topological"
            )

        self.vr = VietorisRipsComplex(dim=dims)
        self.pl = StructureElementLayer(n_elements=64)

    @staticmethod
    def l2_norm(weight):
        return torch.norm(weight, 2, dim=1)

    def forward(self, x):
        x = x.mean(1)
        x = x.unsqueeze(-1) - x.unsqueeze(-2)
        x = x.mean(-3)
        x = self.l2_norm(x)

        denom = torch.max(x) - torch.min(x)
        x = (x - torch.min(x)) / (denom + 1e-6)

        x = self.vr(x)
        x = make_tensor(x)
        return self.pl(x)

class Model(nn.Module):
    def __init__(
        self,
        num_class,
        num_point,
        num_person,
        graph,
        graph_args=None,
        in_channels=3,
        drop_out=0,
        adaptive=True,
        alpha=False,
        window_size=192,
        ssnet_hidden=96,
        ssnet_layers=7,
        use_topo=True,
        **kwargs,
    ):
        super().__init__()

        if graph_args is None:
            graph_args = {}

        Graph = import_class(graph)
        self.graph = Graph(**graph_args)

        if hasattr(self.graph, "A"):
            A = self.graph.A
        elif hasattr(self.graph, "A_binary"):
            A_binary = np.asarray(self.graph.A_binary)
            A = np.stack([A_binary, A_binary, A_binary], axis=0)
        else:
            raise ValueError("Graph must expose either `A` or `A_binary`.")

        self.num_class = num_class
        self.num_point = num_point
        self.num_person = num_person
        self.use_topo = use_topo

        self.to_joint_embedding = nn.Linear(in_channels, 128)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_point, 128))
        self.data_bn = nn.BatchNorm1d(num_person * 128 * num_point)

        self.l1 = TcnGcnUnit(128, 128, A, adaptive=adaptive, alpha=alpha)
        self.l2 = TcnGcnUnit(128, 128, A, adaptive=adaptive, alpha=alpha)
        self.l3 = TcnGcnUnit(128, 128, A, adaptive=adaptive, alpha=alpha)
        self.l4 = TcnGcnUnit(128, 128, A, adaptive=adaptive, alpha=alpha)
        self.l5 = TcnGcnUnit(128, 256, A, stride=2, adaptive=adaptive, alpha=alpha)
        self.l6 = TcnGcnUnit(256, 256, A, adaptive=adaptive, alpha=alpha)
        self.l7 = TcnGcnUnit(256, 256, A, adaptive=adaptive, alpha=alpha)
        self.l8 = TcnGcnUnit(256, 256, A, stride=2, adaptive=adaptive, alpha=alpha)
        self.l9 = TcnGcnUnit(256, 256, A, adaptive=adaptive, alpha=alpha)
        self.l10 = TcnGcnUnit(256, 256, A, adaptive=adaptive, alpha=alpha)

        self.t0 = TopoTrans(128, num_person)
        self.t1 = TopoTrans(128, num_person)
        self.t2 = TopoTrans(128, num_person)
        self.t3 = TopoTrans(128, num_person)
        self.t4 = TopoTrans(128, num_person)
        self.t5 = TopoTrans(256, num_person)
        self.t6 = TopoTrans(256, num_person)
        self.t7 = TopoTrans(256, num_person)
        self.t8 = TopoTrans(256, num_person)
        self.t9 = TopoTrans(256, num_person)

        self.topo = Topo() if self.use_topo else None

        self.drop_out = nn.Dropout(drop_out) if drop_out else nn.Identity()
        self.ssnet = SSNet(
            in_ch=256,
            hidden_ch=ssnet_hidden,
            num_layers=ssnet_layers,
            num_classes=num_class,
            pad_mode="zero",
        )

        bn_init(self.data_bn, 1)

    def forward(self, x, st_prev):
        n, c, t, v, m = x.size()

        if self.use_topo:
            joint = x
            topo_feature = rearrange(joint, "n c t v m -> n m c t v", m=m, v=v).contiguous()
            topo_feature = self.topo(topo_feature)
        else:
            topo_feature = x.new_zeros((n, 64))

        x = rearrange(x, "n c t v m -> (n m t) v c", m=m, v=v).contiguous()
        x = self.to_joint_embedding(x)
        x = x + self.pos_embedding[:, : self.num_point]

        x = rearrange(x, "(n m t) v c -> n (m v c) t", n=n, m=m, t=t, v=v).contiguous()

        x = self.data_bn(x)
        x = x.view(n, m, v, 128, t)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(n * m, 128, t, v)

        x = self.l1(x + self.t0(topo_feature))
        x = self.l2(x + self.t1(topo_feature))
        x = self.l3(x + self.t2(topo_feature))
        x = self.l4(x + self.t3(topo_feature))
        x = self.l5(x + self.t4(topo_feature))
        x = self.l6(x + self.t5(topo_feature))
        x = self.l7(x + self.t6(topo_feature))
        x = self.l8(x + self.t7(topo_feature))
        x = self.l9(x + self.t8(topo_feature))
        x = self.l10(x + self.t9(topo_feature))

        _, c_out, t_out, v_out = x.size()

        x = x.view(n, m, c_out, t_out, v_out)
        x = x.mean(1)
        x = x.mean(3)
        x = self.drop_out(x)

        x = x.permute(0, 2, 1).contiguous()

        logits, s_pred = self.ssnet(x, st_prev)
        return logits, s_pred