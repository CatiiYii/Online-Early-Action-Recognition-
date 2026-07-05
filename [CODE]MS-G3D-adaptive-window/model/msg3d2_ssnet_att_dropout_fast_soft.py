"""
Soft adaptive-window integration for the BEST pipeline
(``msg3d2_ssnet_att_dropout_fast.Model``).

Non-destructive: the original backbone + SSNetAttDropoutFast head are
reused UNCHANGED. The only addition is a small, causal, learnable
``WindowController`` placed BEFORE the backbone. It reads the raw skeleton,
predicts how much recent context is relevant, and multiplies a differentiable
soft trailing gate g(t) = sigmoid((t - start)/tau) into the input frames.

Why a separate pre-backbone module (and not the head's st_pred):
    In this architecture the SSNet head sits AFTER the backbone, so its
    distance prediction is not available when we need to gate the input.
    A tiny dedicated controller gives an input-side, learnable adaptive
    window -- exactly the "sliding-window-as-a-module-before-backbone"
    idea -- without touching what makes this pipeline the best model.

Gradient path that makes it learnable:
    classification loss -> gate g(t) -> start -> controller distance -> controller,
    so the task itself trains the window boundary (no detach anywhere).

Returns a 4-tuple: (logits, st_pred, gate_dist_norm, effective_length).
Set ``window_mode="off"`` to bypass the gate entirely (== original best model)
for a clean A/B baseline from this same file.
"""

import sys
sys.path.insert(0, '')

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import import_class
from model.ms_gcn import MultiScale_GraphConv as MS_GCN
from model.ms_tcn import MultiScale_TemporalConv as MS_TCN
from model.ms_gtcn import SpatialTemporal_MS_GCN, UnfoldTemporalWindows
from model.mlp import MLP
from model.ssnet2_att_dropout_fast import SSNetAttDropoutFast, DilatedTemporalBlock


class MS_G3D(nn.Module):
    def __init__(self, in_channels, out_channels, A_binary,
                 num_scales, window_size, window_stride,
                 window_dilation, embed_factor=1, activation='relu'):
        super().__init__()
        self.window_size = window_size
        self.out_channels = out_channels

        self.embed_channels_in = self.embed_channels_out = out_channels // embed_factor

        if embed_factor == 1:
            self.in1x1 = nn.Identity()
            self.embed_channels_in = self.embed_channels_out = in_channels
            if in_channels == 3:
                self.embed_channels_out = out_channels
        else:
            self.in1x1 = MLP(in_channels, [self.embed_channels_in])

        self.gcn3d = nn.Sequential(
            UnfoldTemporalWindows(window_size, window_stride, window_dilation),
            SpatialTemporal_MS_GCN(
                in_channels=self.embed_channels_in,
                out_channels=self.embed_channels_out,
                A_binary=A_binary,
                num_scales=num_scales,
                window_size=window_size,
                use_Ares=True
            )
        )

        self.out_conv = nn.Conv3d(self.embed_channels_out, out_channels,
                                  kernel_size=(1, self.window_size, 1))
        self.out_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        N, _, T, V = x.shape
        x = self.in1x1(x)
        x = self.gcn3d(x)

        x = x.view(N, self.embed_channels_out, -1, self.window_size, V)
        x = self.out_conv(x).squeeze(dim=3)
        x = self.out_bn(x)

        return x


class MultiWindow_MS_G3D(nn.Module):
    def __init__(self, in_channels, out_channels, A_binary,
                 num_scales, window_sizes=[3, 5],
                 window_stride=1, window_dilations=[1, 1]):

        super().__init__()
        self.gcn3d = nn.ModuleList([
            MS_G3D(in_channels, out_channels, A_binary,
                   num_scales, window_size, window_stride, window_dilation)
            for window_size, window_dilation in zip(window_sizes, window_dilations)
        ])

    def forward(self, x):
        out_sum = 0
        for gcn3d in self.gcn3d:
            out_sum += gcn3d(x)
        return out_sum


class WindowController(nn.Module):
    """
    Lightweight causal predictor of the relevant context length.

    Input:
        seq: [N, T, in_ch]   (raw skeleton flattened per frame)
    Output:
        distance_norm: [N, 1] in (0, 1)  -- fraction of the window to keep,
        counted backward from the current (last) frame.

    Causal: each block uses causal dilated conv (crop to T), and the
    prediction reads the LAST time step, which by causality summarizes only
    past->present -- consistent with online early recognition.
    """

    def __init__(self, in_ch, hidden=64, dilations=(1, 2, 4)):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [DilatedTemporalBlock(hidden, d) for d in dilations]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, seq):
        _, T, _ = seq.shape
        x = seq.transpose(1, 2).contiguous()      # [N, in_ch, T]
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, T)
        last = x[:, :, -1]                         # [N, hidden] (causal)
        return torch.sigmoid(self.head(last))      # [N, 1]


class Model(nn.Module):
    def __init__(self,
                 num_class,
                 num_point,
                 num_person,
                 num_gcn_scales,
                 num_g3d_scales,
                 graph,
                 in_channels=3,
                 dropout=0.3,
                 window_mode="soft",     # "soft" | "off"
                 gate_tau=4.0,
                 ctrl_hidden=64):
        super(Model, self).__init__()

        if window_mode not in {"soft", "off"}:
            raise ValueError("window_mode must be 'soft' or 'off'.")

        Graph = import_class(graph)
        A_binary = Graph().A_binary

        self.num_point = num_point
        self.num_person = num_person
        self.in_channels = in_channels
        self.window_mode = window_mode
        self.gate_tau = float(gate_tau)

        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        # Pre-backbone learnable soft window.
        self.window_controller = WindowController(
            in_ch=num_person * num_point * in_channels,
            hidden=ctrl_hidden,
        )

        c1 = 96
        c2 = c1 * 2
        c3 = c2 * 2

        self.gcn3d1 = MultiWindow_MS_G3D(3, c1, A_binary, num_g3d_scales, window_stride=1)
        self.sgcn1 = nn.Sequential(
            MS_GCN(num_gcn_scales, 3, c1, A_binary, disentangled_agg=True),
            MS_TCN(c1, c1),
            MS_TCN(c1, c1))
        self.sgcn1[-1].act = nn.Identity()
        self.tcn1 = MS_TCN(c1, c1)

        self.gcn3d2 = MultiWindow_MS_G3D(c1, c2, A_binary, num_g3d_scales, window_stride=2)
        self.sgcn2 = nn.Sequential(
            MS_GCN(num_gcn_scales, c1, c1, A_binary, disentangled_agg=True),
            MS_TCN(c1, c2, stride=2),
            MS_TCN(c2, c2))
        self.sgcn2[-1].act = nn.Identity()
        self.tcn2 = MS_TCN(c2, c2)

        self.gcn3d3 = MultiWindow_MS_G3D(c2, c3, A_binary, num_g3d_scales, window_stride=2)
        self.sgcn3 = nn.Sequential(
            MS_GCN(num_gcn_scales, c2, c2, A_binary, disentangled_agg=True),
            MS_TCN(c2, c3, stride=2),
            MS_TCN(c3, c3))
        self.sgcn3[-1].act = nn.Identity()
        self.tcn3 = MS_TCN(c3, c3)

        self.ssnet = SSNetAttDropoutFast(
            384,
            96,
            num_layers=7,
            num_classes=num_class,
            pad_mode='zero',
            dropout=dropout,
        )

    def build_soft_gate(self, distance_frames, T, device, dtype):
        # distance_frames: [N] number of trailing frames to keep.
        distance_frames = distance_frames.reshape(-1, 1).to(dtype)
        t = torch.arange(T, device=device, dtype=dtype).view(1, T)
        start = T - distance_frames
        return torch.sigmoid((t - start) / self.gate_tau)      # [N, T]

    def forward(self, x, st_prev=None, selection_distance=None, teacher_ratio=0.0):
        N, C, T, V, M = x.size()

        # ---- Pre-backbone soft adaptive window ----
        # raw per-frame features: [N, T, M*V*C]
        seq = x.permute(0, 2, 4, 3, 1).contiguous().view(N, T, M * V * C)
        gate_dist_norm = self.window_controller(seq)           # [N, 1] in (0,1)

        if self.window_mode == "soft":
            pred_frames = gate_dist_norm.squeeze(1) * float(T)
            if selection_distance is not None:
                gt_frames = selection_distance.reshape(-1).to(
                    device=x.device, dtype=pred_frames.dtype
                ).clamp(min=1.0, max=float(T))
                r = float(teacher_ratio)
                gate_frames = r * gt_frames + (1.0 - r) * pred_frames
            else:
                gate_frames = pred_frames
            gate_frames = gate_frames.clamp(min=1.0, max=float(T))

            gate = self.build_soft_gate(gate_frames, T, x.device, x.dtype)   # [N, T]
            effective_length = gate.mean(dim=1)                              # [N]
            x = x * gate.view(N, 1, T, 1, 1)
        else:
            # window_mode == "off": no gating (original best model).
            effective_length = torch.ones(N, device=x.device, dtype=x.dtype)

        # ---- Original best pipeline (UNCHANGED) ----
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N * M, V, C, T).permute(0, 2, 3, 1).contiguous()

        x = F.relu(self.sgcn1(x) + self.gcn3d1(x), inplace=True)
        x = self.tcn1(x)

        x = F.relu(self.sgcn2(x) + self.gcn3d2(x), inplace=True)
        x = self.tcn2(x)

        x = F.relu(self.sgcn3(x) + self.gcn3d3(x), inplace=True)
        x = self.tcn3(x)

        out_channels = x.size(2)
        out = x.view(N, M, out_channels, x.size(1), x.size(3))
        out = out.mean(1)
        out = out.mean(3)
        out = out.view(N, out_channels, -1)

        logits, st_pred = self.ssnet(out, st_prev)

        return logits, st_pred, gate_dist_norm, effective_length
