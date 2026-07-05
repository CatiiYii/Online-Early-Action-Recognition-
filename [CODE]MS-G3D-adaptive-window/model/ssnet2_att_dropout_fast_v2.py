import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse the proven temporal trunk pieces from v1 verbatim.
from model.ssnet2_att_dropout_fast import dilation_rates, DilatedTemporalBlock


class SSNetAttDropoutFastV2(nn.Module):
    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        num_layers: int = 7,
        num_classes: int = 52,
        pad_mode: str = "zero",
        dropout: float = 0.3,
        # --- v2 knobs (each improvement can be toggled off for ablation) ---
        use_st_prev: bool = True,
        use_last_frame: bool = True,
        st_embed_dim: int = 16,
        st_noise_std: float = 0.1,
        st_dropout: float = 0.2,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.pad_mode = pad_mode
        self.use_st_prev = use_st_prev
        self.use_last_frame = use_last_frame
        self.st_noise_std = st_noise_std
        self.dilation_rates = dilation_rates(num_layers)

        self.input_proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_ch),
            nn.ReLU(inplace=True),
        )
        self.tcns = nn.ModuleList(
            [DilatedTemporalBlock(hidden_ch, d) for d in self.dilation_rates]
        )

        attn_ch = max(hidden_ch // 2, 1)
        self.attention_pool = nn.Sequential(
            nn.Conv1d(hidden_ch, attn_ch, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attn_ch, 1, kernel_size=1),
        )
        self.dropout = nn.Dropout(p=dropout)

        # ---- #3 last-frame fusion + #1 st_prev conditioning ----
        fused_dim = hidden_ch
        if use_last_frame:
            fused_dim += hidden_ch
        if use_st_prev:
            self.st_embed = nn.Sequential(
                nn.Linear(1, st_embed_dim),
                nn.ReLU(inplace=True),
            )
            self.st_dropout = nn.Dropout(p=st_dropout)
            fused_dim += st_embed_dim
        # project the fused descriptor back to hidden_ch so the two heads keep
        # the exact same input width as v1.
        self.fuse = nn.Sequential(
            nn.Linear(fused_dim, hidden_ch),
            nn.ReLU(inplace=True),
        )

        self.cls_fc1 = nn.Linear(hidden_ch, 50)
        self.cls_fc2 = nn.Linear(50, num_classes)
        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

    def classification_head(self, feat: torch.Tensor):
        h = F.relu(self.cls_fc1(feat))
        return self.cls_fc2(h)

    def regression_head(self, feat: torch.Tensor):
        h = F.relu(self.reg_fc1(feat))
        h = F.relu(self.reg_fc2(h))
        return torch.sigmoid(self.reg_fc3(h))           # #2 bounded to [0, 1]

    def temporal_attention_pool(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.attention_pool(x)
        attn = torch.softmax(attn, dim=-1)
        return (x * attn).sum(dim=-1)

    def _embed_st_prev(self, st_prev, B, ref: torch.Tensor) -> torch.Tensor:
        if st_prev is None:
            st = ref.new_zeros(B, 1)
        else:
            st = st_prev.to(ref.dtype).view(B, 1)
            # #1 exposure-bias guard: only perturb the (GT) teacher signal at
            # train time so the head cannot shortcut to the exact distance.
            if self.training and self.st_noise_std > 0:
                st = st + torch.randn_like(st) * self.st_noise_std
        emb = self.st_embed(st)
        return self.st_dropout(emb)

    def forward(self, x: torch.Tensor, st_prev: torch.Tensor = None):
        # x: [B, T, C]
        B, T, _ = x.shape
        x = x.transpose(1, 2).contiguous()              # [B, C, T]
        x = self.input_proj(x)
        for layer in self.tcns:
            x = layer(x, T)                             # [B, hidden, T]

        parts = [self.temporal_attention_pool(x)]       # [B, hidden]
        if self.use_last_frame:
            parts.append(x[:, :, -1])                   # #3 last time-step feature
        if self.use_st_prev:
            parts.append(self._embed_st_prev(st_prev, B, x))   # #1

        feat = self.fuse(torch.cat(parts, dim=1))
        feat = self.dropout(feat)
        logits = self.classification_head(feat)
        st_pred = self.regression_head(feat)
        return logits, st_pred
