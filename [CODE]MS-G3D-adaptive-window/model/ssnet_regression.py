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


class GatedCausalLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.delayed_projection = nn.Linear(
            in_channels,
            out_channels * 2,
            bias=False,
        )
        self.current_projection = nn.Linear(
            in_channels,
            out_channels * 2,
            bias=False,
        )

        self.bias = nn.Parameter(torch.zeros(out_channels * 2))
        self.norm = nn.LayerNorm(out_channels * 2)

        nn.init.xavier_uniform_(self.delayed_projection.weight)
        nn.init.xavier_uniform_(self.current_projection.weight)

    def forward(
        self,
        delayed_features: torch.Tensor,
        current_features: torch.Tensor,
    ) -> torch.Tensor:
        features = (
            self.delayed_projection(delayed_features)
            + self.current_projection(current_features)
            + self.bias
        )

        features = self.norm(features)
        values, gates = features.chunk(2, dim=-1)

        return values * torch.sigmoid(gates)


class SSNet(nn.Module):
    """
    SSNet 14-layer boundary-distance regressor.

    Input:
        skeleton_sequence: [N, T, 150]

    Output:
        distance_norm: [N, 1]
            Predicted boundary distance normalized to [0, 1].

        final_layer_features: [N, 14, 50]
            Activation at the final time step of all 14 layers.
    """

    def __init__(
        self,
        in_ch: int = 150,
        hidden_ch: int = 50,
        num_layers: int = 14,
        pad_mode: str = "zero",
    ):
        super().__init__()

        if num_layers != 14:
            raise ValueError(
                "This SSNet implementation expects exactly 14 layers."
            )

        if pad_mode not in {"zero", "replicate"}:
            raise ValueError(
                "pad_mode must be 'zero' or 'replicate'."
            )

        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.pad_mode = pad_mode

        self.dilations = dilation_rates(num_layers)
        self.receptive_fields = receptive_fields(num_layers)

        layers = [
            GatedCausalLayer(
                in_channels=in_ch,
                out_channels=hidden_ch,
            )
        ]

        layers.extend(
            GatedCausalLayer(
                in_channels=hidden_ch,
                out_channels=hidden_ch,
            )
            for _ in range(1, num_layers)
        )

        self.layers = nn.ModuleList(layers)

        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

    def _causal_shift(
        self,
        features: torch.Tensor,
        dilation: int,
    ) -> torch.Tensor:
        """
        Shift features to the right by dilation frames.

        Input/output shape:
            [N, T, C]
        """

        batch_size, time_steps, channels = features.shape

        if dilation >= time_steps:
            if self.pad_mode == "replicate":
                return features[:, :1].expand(
                    batch_size,
                    time_steps,
                    channels,
                )

            return features.new_zeros(features.shape)

        if self.pad_mode == "replicate":
            prefix = features[:, :1].expand(
                batch_size,
                dilation,
                channels,
            )
        else:
            prefix = features.new_zeros(
                batch_size,
                dilation,
                channels,
            )

        return torch.cat(
            [
                prefix,
                features[:, : time_steps - dilation],
            ],
            dim=1,
        )

    def regression_head(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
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

        features = skeleton_sequence
        final_layer_features = []

        for layer, dilation in zip(
            self.layers,
            self.dilations,
        ):
            delayed_features = self._causal_shift(
                features,
                dilation,
            )

            features = layer(
                delayed_features,
                features,
            )

            # Activation C(t, l) at the final time step.
            final_layer_features.append(features[:, -1])

        # [N, 14, 50]
        final_layer_features = torch.stack(
            final_layer_features,
            dim=1,
        )

        # Regression uses all 14 temporal scales.
        # G_st = (1 / L) * sum(C(t, l))
        regression_features = final_layer_features.mean(dim=1)

        # [N, 50] -> [N, 1]
        distance_logits = self.regression_head(
            regression_features
        )

        # Normalize predicted distance to [0, 1].
        distance_norm = torch.sigmoid(distance_logits)

        return distance_norm, final_layer_features


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SSNet(
        in_ch=150,
        hidden_ch=50,
        num_layers=14,
        pad_mode="zero",
    ).to(device)

    inputs = torch.randn(
        2,
        255,
        150,
        device=device,
    )

    predicted_distance, layer_features = model(inputs)

    print("distance_norm:", predicted_distance.shape)
    print("layer_features:", layer_features.shape)
    print("receptive_fields:", model.receptive_fields)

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