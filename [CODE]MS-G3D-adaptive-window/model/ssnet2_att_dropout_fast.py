import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


def dilation_rates(num_layers: int = 14) -> List[int]:
    return [2 ** (i % 7) for i in range(num_layers)]


class DilatedTemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(
            channels,
            channels * 2,
            kernel_size=2,
            dilation=dilation,
            padding=dilation,
            bias=False,
        )
        self.norm = nn.BatchNorm1d(channels * 2)

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        residual = x
        h = self.conv(x)
        h = h[:, :, :target_len]
        h = self.norm(h)
        u, v = h.chunk(2, dim=1)
        h = u * torch.sigmoid(v)
        return h + residual


class SSNetAttDropoutFast(nn.Module):
    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        num_layers: int = 7,
        num_classes: int = 52,
        pad_mode: str = "zero",
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.pad_mode = pad_mode
        self.dilation_rates = dilation_rates(num_layers)

        self.input_proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_ch),
            nn.ReLU(inplace=True),
        )
        self.tcns = nn.ModuleList(
            [
                DilatedTemporalBlock(hidden_ch, dilation)
                for dilation in self.dilation_rates
            ]
        )

        attn_ch = max(hidden_ch // 2, 1)
        self.attention_pool = nn.Sequential(
            nn.Conv1d(hidden_ch, attn_ch, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attn_ch, 1, kernel_size=1),
        )
        self.dropout = nn.Dropout(p=dropout)

        self.cls_fc1 = nn.Linear(hidden_ch, 50)
        self.cls_fc2 = nn.Linear(50, num_classes)
        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

    def classification_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.cls_fc1(h))
        return self.cls_fc2(h)

    def regression_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.reg_fc1(h))
        h = F.relu(self.reg_fc2(h))
        return F.relu(self.reg_fc3(h))

    def temporal_attention_pool(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.attention_pool(x)
        attn = torch.softmax(attn, dim=-1)
        return (x * attn).sum(dim=-1)

    def forward(self, x: torch.Tensor, st_prev: torch.Tensor = None):
        # x: [B, T, C]. Attention pooling uses the whole temporal window;
        # dropout regularizes the pooled feature before both heads.
        _, T, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        x = self.input_proj(x)

        for layer in self.tcns:
            x = layer(x, T)

        feat = self.temporal_attention_pool(x)
        feat = self.dropout(feat)
        logits = self.classification_head(feat)
        st_pred = self.regression_head(feat)

        return logits, st_pred
