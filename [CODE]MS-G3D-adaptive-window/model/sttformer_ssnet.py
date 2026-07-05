import math

import numpy as np
import torch
import torch.nn as nn

from model.ssnet2_att_dropout_fast import SSNetAttDropoutFast
# Reuse CTR-GCN's proven spatial graph conv (channel-wise topology
# refinement) and init helpers rather than re-deriving them.
from model.ctrgcn_ssnet import unit_gcn, conv_init, bn_init

from graph.ntu_rgb_d import num_node as NTU_NUM_NODE, self_link as NTU_SELF_LINK, \
    inward as NTU_INWARD, outward as NTU_OUTWARD
from graph.tools import get_spatial_graph


def sinusoidal_pe(T: int, C: int, device, dtype):
    """Standard (T, C) sinusoidal positional encoding, built on the fly so
    the block works for any temporal length (T changes after downsampling
    and across window sizes)."""
    pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, C, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / C)
    )
    pe = torch.zeros(T, C, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].size(1)])
    return pe.to(dtype)


class TemporalTransformer(nn.Module):
    """Per-joint multi-head self-attention over the time axis (ST-TR style).

    Input/Output: (B, C, T, V). Each of the V joints is treated as an
    independent length-T token sequence, so attention is O(V * T^2) -- cheap
    for V=25 and the T<=192 windows used here. Frame resolution is preserved.
    """

    def __init__(self, channels, num_heads=8, ff_mult=2, dropout=0.1):
        super().__init__()
        # heads must divide channels (c1=64, c2=128, c3=256 are all /8).
        if channels % num_heads != 0:
            num_heads = max(1, channels // 16)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=num_heads,
            dim_feedforward=channels * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, x):
        N, C, T, V = x.shape
        # (N, C, T, V) -> (N*V, T, C): one sequence per joint.
        x = x.permute(0, 3, 2, 1).contiguous().view(N * V, T, C)
        x = x + sinusoidal_pe(T, C, x.device, x.dtype).unsqueeze(0)
        x = self.encoder(x)
        x = x.view(N, V, T, C).permute(0, 3, 2, 1).contiguous()
        return x


class HybridBlock(nn.Module):
    """Spatial CTR-GCN -> temporal Transformer, with an optional strided
    temporal downsample and a block-level residual."""

    def __init__(self, in_channels, out_channels, A, stride=1,
                 num_heads=8, dropout=0.1, adaptive=True, residual=True):
        super().__init__()
        self.gcn = unit_gcn(in_channels, out_channels, A, adaptive=adaptive)
        self.tformer = TemporalTransformer(
            out_channels, num_heads=num_heads, dropout=dropout
        )

        if stride > 1:
            # depthwise temporal downsample (channels unchanged here)
            self.down_t = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1),
                          stride=(stride, 1), padding=(1, 0),
                          groups=out_channels, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.down_t = nn.Identity()

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x):
        res = self.residual(x)
        x = self.gcn(x)
        x = self.tformer(x)
        x = self.down_t(x)
        return self.relu(x + res)


class Model(nn.Module):
    """Hybrid GCN+Transformer feature extractor feeding the SSNet head.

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
                 num_heads=8,
                 attn_dropout=0.1,
                 adaptive=True,
                 dropout=0.3,
                 ssnet_hidden=96,
                 ssnet_layers=7,
                 **kwargs):
        super().__init__()

        # Static K=3 spatial partition (self / inward / outward). `graph` is
        # accepted for config compatibility; the 25-joint NTU/PKU topology
        # is fixed for this project.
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

        # 6 hybrid blocks, two temporal stride-2 downsamples => T -> T/4,
        # matching MS-G3D / CTR-GCN so the SSNet head input length is unchanged.
        self.l1 = HybridBlock(in_channels, c1, A, residual=False,
                              num_heads=num_heads, dropout=attn_dropout, adaptive=adaptive)
        self.l2 = HybridBlock(c1, c1, A,
                              num_heads=num_heads, dropout=attn_dropout, adaptive=adaptive)
        self.l3 = HybridBlock(c1, c2, A, stride=2,
                              num_heads=num_heads, dropout=attn_dropout, adaptive=adaptive)
        self.l4 = HybridBlock(c2, c2, A,
                              num_heads=num_heads, dropout=attn_dropout, adaptive=adaptive)
        self.l5 = HybridBlock(c2, c3, A, stride=2,
                              num_heads=num_heads, dropout=attn_dropout, adaptive=adaptive)
        self.l6 = HybridBlock(c3, c3, A,
                              num_heads=num_heads, dropout=attn_dropout, adaptive=adaptive)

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
        x = self.l6(x)                                     # (N*M, c3, T', V)

        c_new = x.size(1)
        t_new = x.size(2)
        x = x.view(N, M, c_new, t_new, V)
        x = x.mean(4).mean(1)                              # (N, c3, T') pool V then M
        x = x.transpose(1, 2).contiguous()                 # (N, T', c3) -> SSNet layout

        logits, st_pred = self.ssnet(x, st_prev)
        return logits, st_pred
