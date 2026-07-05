import torch
import torch.nn as nn
import torch.nn.functional as F

from model.ssnet2_att_dropout_fast import DilatedTemporalBlock, dilation_rates


class SSNetSeg(nn.Module):
    """Per-frame segmentation head. Same dilated-TCN trunk as the
    optimized SSNetAttDropoutFast (reused DilatedTemporalBlock /
    dilation_rates), but instead of collapsing the window to one
    vector via attention pooling and classifying a single frame, it
    keeps full temporal resolution and emits a label for EVERY frame:
    a 1x1 conv maps the per-frame features to class logits.

    This directly targets the measured failure of the windowed
    classify-last-frame pipeline (precision ~9%, ~10x over-segmented):
    per-frame outputs can be regularized with a temporal smoothing
    loss (see SegLoss) so neighbouring frames agree, which is the
    canonical MS-TCN remedy for over-segmentation.
    """

    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        num_layers: int = 7,
        num_classes: int = 52,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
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
        self.dropout = nn.Dropout(p=dropout)
        self.frame_classifier = nn.Conv1d(hidden_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T'] (channel-first, native backbone time res).
        # Returns per-frame logits [N, num_classes, T'].
        target_len = x.size(2)
        x = self.input_proj(x)
        for layer in self.tcns:
            x = layer(x, target_len)
        x = self.dropout(x)
        logits = self.frame_classifier(x)
        return logits


class SegLoss(nn.Module):
    """MS-TCN segmentation loss: per-frame cross-entropy + a temporal
    smoothing term (truncated MSE on adjacent-frame log-probabilities).

    The smoothing term penalizes abrupt frame-to-frame changes in the
    predicted distribution, which is what suppresses the spurious
    short/fragmented segments responsible for the baseline's false-
    positive explosion. Computed at the backbone's native temporal
    resolution (logits_native), where real transitions live, rather
    than on the interpolated full-resolution logits.
    """

    def __init__(self, lambda_smooth=0.15, tau=4.0, ignore_index=-100):
        super().__init__()
        self.lambda_smooth = lambda_smooth
        self.tau = tau
        self.ignore_index = ignore_index

    def forward(self, logits_full, logits_native, labels):
        # logits_full: [N, C, T] (full res), labels: [N, T]
        # logits_native: [N, C, T'] (native res for smoothing)
        cls_loss = F.cross_entropy(
            logits_full, labels, ignore_index=self.ignore_index
        )

        log_p = F.log_softmax(logits_native, dim=1)
        delta = torch.abs(log_p[:, :, 1:] - log_p[:, :, :-1])
        delta = torch.clamp(delta, min=0.0, max=self.tau)
        smooth_loss = (delta ** 2).mean()

        total = cls_loss + self.lambda_smooth * smooth_loss
        return total, cls_loss, smooth_loss
