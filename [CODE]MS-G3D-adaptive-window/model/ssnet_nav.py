import torch
import torch.nn as nn
import torch.nn.functional as F

from model.ssnet2_att_dropout_fast import DilatedTemporalBlock, dilation_rates


class SSNetNav(nn.Module):
    """Proven SSNetAttDropoutFast classification + back-distance head,
    augmented with one isolated forward-distance head for adaptive
    stride at inference.

    Design note (why there is no window-masking here):
        Three separate attempts to make classification use an
        adaptively-sized temporal window -- the old zero-masking
        variant (msg3d_ssnet_adaptive.py, 70.37% vs 76.14%) and two
        attention-masking variants -- all hurt accuracy. The reason
        is that the tensor fed to this head (see msg3d_ssnet_nav.py)
        has its channel and temporal axes interleaved, exactly as in
        the proven msg3d2_ssnet_att_dropout_fast.py pipeline, so the
        axis a window-mask would act on is NOT clean time; masking it
        removes arbitrary information. We therefore keep the proven
        classification path untouched and realize adaptivity purely
        through the regression outputs:
          - back_distance: current action extent (as in the proven
            model) -> feeds segment boundaries in post-processing.
          - fwd_distance: distance to the next boundary -> drives the
            adaptive stride of the inference walk in main_ssnet_nav.py.
        Both are read from the same pooled feature (one shared trunk),
        so window and stride are still learned together.
    """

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

        # Classification + back-distance heads: identical in structure
        # to the proven SSNetAttDropoutFast so the 76.14% training
        # dynamics are preserved exactly.
        self.cls_fc1 = nn.Linear(hidden_ch, 50)
        self.cls_fc2 = nn.Linear(50, num_classes)
        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

        # New, isolated forward-distance (adaptive-stride) head. Kept
        # separate so its gradient cannot reshape the proven
        # classification/back-distance heads; it only shares the TCN +
        # attention trunk (the representation), which is the intended
        # "learn window and stride together" coupling.
        self.fwd_fc1 = nn.Linear(hidden_ch, 50)
        self.fwd_fc2 = nn.Linear(50, 1)

    def classification_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.cls_fc1(h))
        return self.cls_fc2(h)

    def regression_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.reg_fc1(h))
        h = F.relu(self.reg_fc2(h))
        return F.relu(self.reg_fc3(h))

    def forward_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.fwd_fc1(h))
        return F.relu(self.fwd_fc2(h))

    def temporal_attention_pool(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.attention_pool(x)
        attn = torch.softmax(attn, dim=-1)
        return (x * attn).sum(dim=-1)

    def forward(self, x: torch.Tensor, st_prev: torch.Tensor = None):
        # x: [B, T, C]. Single attention-pooled feature feeds all
        # three heads, matching the proven model's classification path.
        _, T, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        x = self.input_proj(x)

        for layer in self.tcns:
            x = layer(x, T)

        feat = self.temporal_attention_pool(x)
        feat = self.dropout(feat)

        logits = self.classification_head(feat)
        back_distance = self.regression_head(feat)
        fwd_distance = self.forward_head(feat)

        return logits, back_distance, fwd_distance


def asymmetric_smooth_l1(pred, target, over_weight=2.0, beta=0.2):
    """Smooth-L1 that penalizes over-prediction (pred > target) more
    heavily than under-prediction. Used for fwd_distance: jumping
    farther than the true safe stride risks overshooting an action
    boundary, which corrupts the resulting proposal; jumping shorter
    only costs an extra inference step. beta matches the Huber delta
    used for back_distance so the two regression losses share scale.
    """
    residual = pred - target
    abs_residual = residual.abs()
    quadratic = 0.5 * residual ** 2 / beta
    linear = abs_residual - 0.5 * beta
    base = torch.where(abs_residual < beta, quadratic, linear)
    weight = torch.where(
        residual > 0,
        torch.full_like(residual, over_weight),
        torch.ones_like(residual),
    )
    return (base * weight).mean()


class SSNetNavLoss(nn.Module):
    """Joint loss for SSNetNav: classification + back_distance
    (window) regression -- reusing the exact CE + Huber(delta=0.2)
    formulation of the proven SSNetLoss -- plus an asymmetric
    fwd_distance (stride) regression biased toward safe (non-
    overshooting) jumps. lambda_fwd defaults below 1.0 so the new
    head perturbs the proven trunk only gently.
    """

    def __init__(self, lambda_back=1.0, lambda_fwd=0.5, over_weight=2.0):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.huber_loss = nn.HuberLoss(reduction='mean', delta=0.2)
        self.lambda_back = lambda_back
        self.lambda_fwd = lambda_fwd
        self.over_weight = over_weight

    def forward(
        self,
        logits,
        back_distance_pred,
        fwd_distance_pred,
        class_labels,
        back_distance_target,
        fwd_distance_target,
        mask=None,
    ):
        cls_loss = self.ce_loss(logits, class_labels)
        back_distance_pred = back_distance_pred.squeeze(1)
        fwd_distance_pred = fwd_distance_pred.squeeze(1)

        if mask is None or mask.sum() == 0:
            back_loss = torch.tensor(0., device=logits.device)
            fwd_loss = torch.tensor(0., device=logits.device)
        else:
            back_loss = self.huber_loss(
                back_distance_pred[mask], back_distance_target[mask]
            )
            fwd_loss = asymmetric_smooth_l1(
                fwd_distance_pred[mask],
                fwd_distance_target[mask],
                over_weight=self.over_weight,
            )

        total_loss = (
            cls_loss
            + self.lambda_back * back_loss
            + self.lambda_fwd * fwd_loss
        )
        return total_loss, cls_loss, back_loss, fwd_loss
