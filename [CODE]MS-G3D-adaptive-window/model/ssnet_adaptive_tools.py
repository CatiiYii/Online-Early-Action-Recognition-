import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, List


SPATIAL_DILATIONS = {
    1: 1,
    2: 2,
    3: 4,
}

OUTPUT_CHANNELS = 75
INPUT_CHANNELS = 3
NUM_JOINTS = 25


SKELETON_TREE: Dict[int, List[int]] = {
    0: [1, 12, 16],
    1: [20],
    2: [3],
    3: [],
    4: [5],
    5: [6],
    6: [7, 22],
    7: [21],
    8: [9],
    9: [10],
    10: [11, 24],
    11: [23],
    12: [13],
    13: [14],
    14: [15],
    15: [],
    16: [17],
    17: [18],
    18: [19],
    19: [],
    20: [2, 8, 4],
    21: [],
    22: [],
    23: [],
    24: [],
}


class SSNetLoss(nn.Module):
    """
    Combined classification and boundary regression loss.

    Classification:
        CrossEntropyLoss over 52 classes.

    Regression:
        Huber loss over normalized boundary distance [0, 1].

    Total:
        classification_loss + alpha * regression_loss
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()

        self.classification_loss = nn.CrossEntropyLoss()
        self.regression_loss = nn.HuberLoss(
            reduction="mean",
            delta=0.2,
        )
        self.alpha = alpha

    def forward(
        self,
        logits: torch.Tensor,
        distance_pred: torch.Tensor,
        class_labels: torch.Tensor,
        distance_targets: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        """
        Args:
            logits:
                [N, 52]

            distance_pred:
                [N, 1], normalized to [0, 1]

            class_labels:
                [N]

            distance_targets:
                [N], normalized to [0, 1]

            mask:
                [N], True for action samples on which
                regression should be calculated.

        Returns:
            total_loss
            classification_loss
            regression_loss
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
            # Differentiable zero for a batch without action frames.
            reg_loss = distance_pred.sum() * 0.0

        total_loss = (
            cls_loss
            + self.alpha * reg_loss
        )

        return (
            total_loss,
            cls_loss,
            reg_loss,
        )


def GLU(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


class DilatedTreeConvolution:
    def __init__(
        self,
        layer_idx: int,
        input_dim: int,
        output_dim: int,
    ):
        self.d = SPATIAL_DILATIONS[layer_idx]
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.W_P = (
            np.random.randn(output_dim, input_dim)
            * 0.1
        )

        self.W_L = (
            np.random.randn(output_dim, input_dim)
            * 0.1
        )

        self.W_R = (
            np.random.randn(output_dim, input_dim)
            * 0.1
        )

        self.bias = (
            np.random.randn(output_dim)
            * 0.1
        )

    def _get_dilated_descendant(
        self,
        joint_idx: int,
        dilation: int,
    ) -> int:
        return joint_idx + dilation

    def _apply_zero_padding_and_get_inputs(
        self,
        joint_idx: int,
        input_features: Dict[int, np.ndarray],
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        C_parent = input_features.get(
            joint_idx,
            np.zeros(self.input_dim),
        )

        C_left_descendant = np.zeros(
            self.input_dim
        )

        C_right_descendant = np.zeros(
            self.input_dim
        )

        children = SKELETON_TREE.get(
            joint_idx,
            [],
        )

        if not children:
            pass

        elif len(children) == 1:
            child_idx = children[0]

            dilated_descendant_idx = (
                self._get_dilated_descendant(
                    child_idx,
                    self.d - 1,
                )
            )

            C_left_descendant = input_features.get(
                dilated_descendant_idx,
                np.zeros(self.input_dim),
            )

        elif len(children) >= 2:
            left_child_idx = children[0]
            right_child_idx = children[1]

            dilated_left_idx = (
                self._get_dilated_descendant(
                    left_child_idx,
                    self.d - 1,
                )
            )

            dilated_right_idx = (
                self._get_dilated_descendant(
                    right_child_idx,
                    self.d - 1,
                )
            )

            C_left_descendant = input_features.get(
                dilated_left_idx,
                np.zeros(self.input_dim),
            )

            C_right_descendant = input_features.get(
                dilated_right_idx,
                np.zeros(self.input_dim),
            )

        return (
            C_parent,
            C_left_descendant,
            C_right_descendant,
        )

    def forward(
        self,
        input_features: Dict[int, np.ndarray],
    ) -> Dict[int, np.ndarray]:
        output_activations = {}

        for joint_idx in range(NUM_JOINTS):
            (
                C_P,
                C_L,
                C_R,
            ) = self._apply_zero_padding_and_get_inputs(
                joint_idx,
                input_features,
            )

            conv_sum = (
                np.dot(self.W_P, C_P)
                + np.dot(self.W_L, C_L)
                + np.dot(self.W_R, C_R)
                + self.bias
            )

            output_activations[joint_idx] = GLU(
                conv_sum
            )

        return output_activations


class SpatialRepresentationModule:
    def __init__(self):
        self.layer1 = DilatedTreeConvolution(
            layer_idx=1,
            input_dim=INPUT_CHANNELS,
            output_dim=OUTPUT_CHANNELS,
        )

        self.layer2 = DilatedTreeConvolution(
            layer_idx=2,
            input_dim=OUTPUT_CHANNELS,
            output_dim=OUTPUT_CHANNELS,
        )

        self.layer3 = DilatedTreeConvolution(
            layer_idx=3,
            input_dim=OUTPUT_CHANNELS,
            output_dim=OUTPUT_CHANNELS,
        )

    def process_frame(
        self,
        raw_skeleton_input: Dict[int, np.ndarray],
    ) -> np.ndarray:
        C_t_1 = self.layer1.forward(
            raw_skeleton_input
        )

        C_t_2 = self.layer2.forward(
            C_t_1
        )

        C_t_3 = self.layer3.forward(
            C_t_2
        )

        all_activations = []

        for features in [
            C_t_1,
            C_t_2,
            C_t_3,
        ]:
            all_activations.extend(
                list(features.values())
            )

        if not all_activations:
            return np.zeros(
                OUTPUT_CHANNELS
            )

        return np.mean(
            all_activations,
            axis=0,
        )
