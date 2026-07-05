"""
Loss for the soft-window integration on the att+dropout+fast pipeline.

total = cls
      + alpha  * Huber(head_st_pred, GT)     (unchanged, the head's own boundary)
      + beta   * Huber(gate_dist,   GT)      (anchor the pre-backbone controller)
      + lambda * effective_length            (earliness: shortest sufficient context)

- The head regression (alpha) is exactly what the original SSNetLoss did.
- beta anchors the WindowController so the soft gate does not drift; the
  classification gradient (through the gate) still shapes it.
- lambda gives the gate a reason to be selective (otherwise it just opens to 1).

All regression / length terms are masked to action frames (label != 0).
Set beta=0 and lambda=0 to train the controller by classification gradient only.
"""

import torch
import torch.nn as nn


class SSNetAttSoftLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, lambda_len=0.02, huber_delta=0.2):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.huber_loss = nn.HuberLoss(reduction='mean', delta=huber_delta)
        self.alpha = alpha
        self.beta = beta
        self.lambda_len = lambda_len

    def forward(self, logits, s_pred, gate_dist, effective_length,
                class_labels, distance_targets, mask=None):
        cls_loss = self.ce_loss(logits, class_labels)

        s_pred = s_pred.squeeze(1)
        gate_dist = gate_dist.squeeze(1)
        effective_length = effective_length.reshape(-1)

        has_mask = mask is not None and mask.sum() > 0

        if has_mask:
            reg_head = self.huber_loss(s_pred[mask], distance_targets[mask])
        else:
            reg_head = s_pred.sum() * 0.0

        if self.beta > 0.0 and has_mask:
            reg_gate = self.huber_loss(gate_dist[mask], distance_targets[mask])
        else:
            reg_gate = gate_dist.sum() * 0.0

        if self.lambda_len > 0.0:
            if has_mask:
                len_loss = effective_length[mask].mean()
            else:
                len_loss = effective_length.mean()
        else:
            len_loss = effective_length.sum() * 0.0

        total_loss = (
            cls_loss
            + self.alpha * reg_head
            + self.beta * reg_gate
            + self.lambda_len * len_loss
        )

        return total_loss, cls_loss, reg_head, reg_gate, len_loss
