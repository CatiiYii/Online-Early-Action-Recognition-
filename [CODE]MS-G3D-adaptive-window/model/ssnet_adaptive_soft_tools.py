import torch
import torch.nn as nn


class SSNetSoftLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 1.0,
        lambda_len: float = 0.02,
        huber_delta: float = 0.2,
    ):
        super().__init__()

        self.classification_loss = nn.CrossEntropyLoss()
        self.regression_loss = nn.HuberLoss(
            reduction="mean",
            delta=huber_delta,
        )
        self.alpha = alpha
        self.lambda_len = lambda_len

    def forward(
        self,
        logits: torch.Tensor,
        distance_pred: torch.Tensor,
        class_labels: torch.Tensor,
        distance_targets: torch.Tensor,
        effective_length: torch.Tensor = None,
        mask: torch.Tensor = None,
    ):
        """
        Args:
            logits:            [N, num_class]
            distance_pred:     [N, 1], normalized to [0, 1]
            class_labels:      [N]
            distance_targets:  [N], normalized to [0, 1]
            effective_length:  [N], mean gate mass in [0, 1] (or None)
            mask:              [N], True for action samples used by the
                               regression and length terms.

        Returns:
            total_loss, cls_loss, reg_loss, len_loss
        """

        cls_loss = self.classification_loss(
            logits,
            class_labels,
        )

        distance_pred = distance_pred.squeeze(1)

        if mask is not None and mask.any():
            reg_loss = self.regression_loss(
                distance_pred[mask],
                distance_targets[mask],
            )
        else:
            reg_loss = distance_pred.sum() * 0.0

        if effective_length is not None and self.lambda_len > 0.0:
            effective_length = effective_length.reshape(-1)
            if mask is not None and mask.any():
                len_loss = effective_length[mask].mean()
            else:
                len_loss = effective_length.mean()
        else:
            # Differentiable zero (keeps the graph valid).
            if effective_length is not None:
                len_loss = effective_length.sum() * 0.0
            else:
                len_loss = distance_pred.sum() * 0.0

        total_loss = (
            cls_loss
            + self.alpha * reg_loss
            + self.lambda_len * len_loss
        )

        return (
            total_loss,
            cls_loss,
            reg_loss,
            len_loss,
        )
