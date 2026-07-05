from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def dilation_rates(num_layers: int = 14) -> List[int]:
    return [2 ** (i % 7) for i in range(num_layers)]


def receptive_fields(num_layers: int = 14) -> List[int]:
    fields = []
    scale = 1

    for dilation in dilation_rates(num_layers):
        scale += dilation
        fields.append(scale)

    return fields


class DilatedTemporalBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
    ):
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

    def forward(
        self,
        features: torch.Tensor,
        target_length: int,
    ) -> torch.Tensor:
        residual = features
        features = self.conv(features)

        # Keep only the causal part produced by left padding.
        features = features[:, :, :target_length]
        features = self.norm(features)
        values, gates = features.chunk(2, dim=1)
        features = values * torch.sigmoid(gates)

        return features + residual


class SSNet(nn.Module):
    """
    Fast 14-layer SSNet boundary-distance regressor.

    Input:
        skeleton_sequence: [N, T, in_ch]

    Output:
        distance_norm: [N, 1]
        final_layer_features: [N, 14, hidden_ch]
    """

    def __init__(
        self,
        in_ch: int = 150,
        hidden_ch: int = 50,
        num_layers: int = 14,
        pad_mode: str = "zero",
        dropout: float = 0.3,
    ):
        super().__init__()

        if num_layers != 14:
            raise ValueError(
                "This SSNet implementation expects exactly 14 layers."
            )

        if pad_mode != "zero":
            raise ValueError(
                "The fast causal Conv1d implementation supports "
                "pad_mode='zero' only."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.pad_mode = pad_mode
        self.dilations = dilation_rates(num_layers)
        self.receptive_fields = receptive_fields(num_layers)

        self.input_projection = nn.Sequential(
            nn.Conv1d(
                in_ch,
                hidden_ch,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm1d(hidden_ch),
            nn.ReLU(inplace=True),
        )

        self.layers = nn.ModuleList(
            [
                DilatedTemporalBlock(
                    channels=hidden_ch,
                    dilation=dilation,
                )
                for dilation in self.dilations
            ]
        )

        self.regression_dropout = nn.Dropout(p=dropout)
        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

    def regression_head(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        features = self.regression_dropout(features)
        features = F.relu(self.reg_fc1(features))
        features = F.relu(self.reg_fc2(features))

        return self.reg_fc3(features)

    def forward(
        self,
        skeleton_sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if skeleton_sequence.ndim != 3:
            raise ValueError(
                "SSNet input must have shape [N, T, C], "
                f"received {tuple(skeleton_sequence.shape)}."
            )

        if skeleton_sequence.size(-1) != self.in_ch:
            raise ValueError(
                f"Expected {self.in_ch} input features per frame, "
                f"received {skeleton_sequence.size(-1)}."
            )

        target_length = skeleton_sequence.size(1)
        features = skeleton_sequence.transpose(1, 2).contiguous()
        features = self.input_projection(features)
        final_layer_features = []

        for layer in self.layers:
            features = layer(features, target_length)
            final_layer_features.append(features[:, :, -1])

        final_layer_features = torch.stack(
            final_layer_features,
            dim=1,
        )

        regression_features = final_layer_features.mean(dim=1)
        distance_logits = self.regression_head(regression_features)
        distance_norm = torch.sigmoid(distance_logits)

        return distance_norm, final_layer_features


if __name__ == "__main__":
    model = SSNet(
        in_ch=150,
        hidden_ch=50,
        num_layers=14,
        dropout=0.3,
    )

    inputs = torch.randn(2, 255, 150)
    predicted_distance, layer_features = model(inputs)

    assert predicted_distance.shape == (2, 1)
    assert layer_features.shape == (2, 14, 50)
    assert model.receptive_fields == [
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        129,
        131,
        135,
        143,
        159,
        191,
        255,
    ]
