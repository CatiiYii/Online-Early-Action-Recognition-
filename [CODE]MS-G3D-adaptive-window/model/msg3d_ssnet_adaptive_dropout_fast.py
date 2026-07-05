import sys

sys.path.insert(0, "")

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import import_class
from model.ms_gcn import MultiScale_GraphConv as MS_GCN
from model.ms_tcn import MultiScale_TemporalConv as MS_TCN
from model.ms_gtcn import (
    SpatialTemporal_MS_GCN,
    UnfoldTemporalWindows,
)
from model.mlp import MLP
from model.ssnet_regression_dropout_fast import SSNet


class MS_G3D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        A_binary,
        num_scales,
        window_size,
        window_stride,
        window_dilation,
        embed_factor=1,
    ):
        super().__init__()

        self.window_size = window_size

        self.embed_channels_in = (
            out_channels // embed_factor
        )
        self.embed_channels_out = (
            out_channels // embed_factor
        )

        if embed_factor == 1:
            self.in1x1 = nn.Identity()

            self.embed_channels_in = in_channels
            self.embed_channels_out = in_channels

            if in_channels == 3:
                self.embed_channels_out = out_channels
        else:
            self.in1x1 = MLP(
                in_channels,
                [self.embed_channels_in],
            )

        self.gcn3d = nn.Sequential(
            UnfoldTemporalWindows(
                window_size,
                window_stride,
                window_dilation,
            ),
            SpatialTemporal_MS_GCN(
                in_channels=self.embed_channels_in,
                out_channels=self.embed_channels_out,
                A_binary=A_binary,
                num_scales=num_scales,
                window_size=window_size,
                use_Ares=True,
            ),
        )

        self.out_conv = nn.Conv3d(
            self.embed_channels_out,
            out_channels,
            kernel_size=(1, self.window_size, 1),
        )

        self.out_bn = nn.BatchNorm2d(out_channels)

    def forward(self, inputs):
        batch_size, _, _, num_joints = inputs.shape

        features = self.in1x1(inputs)
        features = self.gcn3d(features)

        features = features.view(
            batch_size,
            self.embed_channels_out,
            -1,
            self.window_size,
            num_joints,
        )

        features = self.out_conv(features)
        features = features.squeeze(dim=3)
        features = self.out_bn(features)

        return features


class MultiWindow_MS_G3D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        A_binary,
        num_scales,
        window_sizes=(3, 5),
        window_stride=1,
        window_dilations=(1, 1),
    ):
        super().__init__()

        self.gcn3d = nn.ModuleList(
            [
                MS_G3D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    A_binary=A_binary,
                    num_scales=num_scales,
                    window_size=window_size,
                    window_stride=window_stride,
                    window_dilation=window_dilation,
                )
                for window_size, window_dilation in zip(
                    window_sizes,
                    window_dilations,
                )
            ]
        )

    def forward(self, inputs):
        output = 0

        for gcn3d in self.gcn3d:
            output = output + gcn3d(inputs)

        return output


class Model(nn.Module):
    def __init__(
        self,
        num_class,
        num_point,
        num_person,
        num_gcn_scales,
        num_g3d_scales,
        graph,
        in_channels=3,
        max_window=255,
        dropout=0.3,
    ):
        super().__init__()

        if max_window != 255:
            raise ValueError(
                "SSNet fourteen temporal scales require "
                "max_window=255."
            )

        graph_class = import_class(graph)
        A_binary = graph_class().A_binary

        self.num_class = num_class
        self.num_point = num_point
        self.num_person = num_person
        self.in_channels = in_channels
        self.max_window = max_window

        self.register_buffer(
            "temporal_scales",
            torch.tensor(
                [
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
                ],
                dtype=torch.float32,
            ),
        )

        ssnet_input_channels = (
            num_person
            * num_point
            * in_channels
        )

        self.ssnet = SSNet(
            in_ch=ssnet_input_channels,
            hidden_ch=50,
            num_layers=14,
            pad_mode="zero",
            dropout=dropout,
        )

        self.data_bn = nn.BatchNorm1d(
            num_person
            * in_channels
            * num_point
        )

        c1 = 96
        c2 = c1 * 2
        c3 = c2 * 2

        self.gcn3d1 = MultiWindow_MS_G3D(
            in_channels=in_channels,
            out_channels=c1,
            A_binary=A_binary,
            num_scales=num_g3d_scales,
            window_stride=1,
        )

        self.sgcn1 = nn.Sequential(
            MS_GCN(
                num_gcn_scales,
                in_channels,
                c1,
                A_binary,
                disentangled_agg=True,
            ),
            MS_TCN(c1, c1),
            MS_TCN(c1, c1),
        )

        self.sgcn1[-1].act = nn.Identity()
        self.tcn1 = MS_TCN(c1, c1)

        self.gcn3d2 = MultiWindow_MS_G3D(
            in_channels=c1,
            out_channels=c2,
            A_binary=A_binary,
            num_scales=num_g3d_scales,
            window_stride=2,
        )

        self.sgcn2 = nn.Sequential(
            MS_GCN(
                num_gcn_scales,
                c1,
                c1,
                A_binary,
                disentangled_agg=True,
            ),
            MS_TCN(
                c1,
                c2,
                stride=2,
            ),
            MS_TCN(c2, c2),
        )

        self.sgcn2[-1].act = nn.Identity()
        self.tcn2 = MS_TCN(c2, c2)

        self.gcn3d3 = MultiWindow_MS_G3D(
            in_channels=c2,
            out_channels=c3,
            A_binary=A_binary,
            num_scales=num_g3d_scales,
            window_stride=2,
        )

        self.sgcn3 = nn.Sequential(
            MS_GCN(
                num_gcn_scales,
                c2,
                c2,
                A_binary,
                disentangled_agg=True,
            ),
            MS_TCN(
                c2,
                c3,
                stride=2,
            ),
            MS_TCN(c3, c3),
        )

        self.sgcn3[-1].act = nn.Identity()
        self.tcn3 = MS_TCN(c3, c3)

        self.classification_dropout = nn.Dropout(p=dropout)

        self.classifier = nn.Sequential(
            nn.Linear(c3 + 50, 50),
            nn.ReLU(inplace=True),
            nn.Linear(50, num_class),
        )

    def select_temporal_scale(
        self,
        distance_frames,
    ):
        """
        Select the smallest SSNet temporal scale that is
        greater than or equal to the predicted distance.

        Input:
            distance_frames: [N]

        Output:
            layer_index: [N], values from 0 to 13
            selected_scale: [N]
        """

        distance_frames = distance_frames.reshape(-1)

        distance_frames = distance_frames.ceil().clamp(
            min=1,
            max=self.max_window,
        )

        layer_index = torch.bucketize(
            distance_frames,
            self.temporal_scales,
            right=False,
        )

        layer_index = layer_index.clamp(
            max=len(self.temporal_scales) - 1
        )

        selected_scale = self.temporal_scales[
            layer_index
        ].long()

        return layer_index, selected_scale

    @staticmethod
    def build_adaptive_window(
        skeleton,
        selected_scale,
    ):
        """
        Keep selected_scale trailing frames for each sample.

        Frames before the selected temporal window are set
        to zero, which is equivalent to left-padding.

        Input:
            skeleton: [N, C, T, V, M]
            selected_scale: [N]

        Output:
            adaptive_skeleton: [N, C, T, V, M]
        """

        batch_size, _, time_steps, _, _ = skeleton.shape

        selected_scale = selected_scale.clamp(
            min=1,
            max=time_steps,
        )

        frame_index = torch.arange(
            time_steps,
            device=skeleton.device,
        ).view(1, time_steps)

        start_index = (
            time_steps
            - selected_scale.view(batch_size, 1)
        )

        keep_mask = frame_index >= start_index

        keep_mask = keep_mask.view(
            batch_size,
            1,
            time_steps,
            1,
            1,
        )

        keep_mask = keep_mask.to(
            dtype=skeleton.dtype
        )

        adaptive_skeleton = skeleton * keep_mask

        return adaptive_skeleton

    def forward(
        self,
        skeleton,
        selection_distance=None,
    ):
        """
        Input:
            skeleton:
                [N, 3, 255, 25, 2]

            selection_distance:
                Ground-truth distance in frames during
                teacher-forcing training.

                None during inference, so predicted distance
                is used to select the adaptive window.

        Output:
            logits:
                [N, num_class]

            distance_norm:
                [N, 1]

            selected_scale:
                [N]

            layer_index:
                [N]

            ssnet_layer_features:
                [N, 14, 50]

            The selected SSNet layer feature is fused with
            the MS-G3D feature before classification.
        """

        if skeleton.ndim != 5:
            raise ValueError(
                "Model input must have shape "
                "[N, C, T, V, M], "
                f"received {tuple(skeleton.shape)}."
            )

        (
            batch_size,
            channels,
            time_steps,
            num_joints,
            num_people,
        ) = skeleton.shape

        if time_steps != self.max_window:
            raise ValueError(
                f"Expected T={self.max_window}, "
                f"received T={time_steps}. "
                "Set feeder window_size to 255."
            )

        if (
            channels != self.in_channels
            or num_joints != self.num_point
            or num_people != self.num_person
        ):
            raise ValueError(
                "Input skeleton dimensions do not match "
                "model_args."
            )

        # [N, C, T, V, M]
        # -> [N, T, M, V, C]
        # -> [N, T, 150]
        ssnet_input = skeleton.permute(
            0,
            2,
            4,
            3,
            1,
        ).contiguous()

        ssnet_input = ssnet_input.view(
            batch_size,
            time_steps,
            -1,
        )

        (
            distance_norm,
            ssnet_layer_features,
        ) = self.ssnet(ssnet_input)

        predicted_distance = (
            distance_norm.squeeze(1)
            * self.max_window
        )

        # Teacher forcing during training:
        # use ground-truth distance to select the scale.
        #
        # During inference:
        # use predicted distance.
        if selection_distance is None:
            crop_distance = predicted_distance.detach()
        else:
            crop_distance = (
                selection_distance
                .reshape(-1)
                .to(
                    device=skeleton.device,
                    dtype=predicted_distance.dtype,
                )
            )

        (
            layer_index,
            selected_scale,
        ) = self.select_temporal_scale(
            crop_distance
        )

        batch_index = torch.arange(
            batch_size,
            device=ssnet_layer_features.device,
        )

        selected_ssnet_features = ssnet_layer_features[
            batch_index,
            layer_index,
        ]

        adaptive_skeleton = self.build_adaptive_window(
            skeleton,
            selected_scale,
        )

        # MS-G3D input normalization:
        # [N, C, T, V, M]
        # -> [N, M, V, C, T]
        features = adaptive_skeleton.permute(
            0,
            4,
            3,
            1,
            2,
        ).contiguous()

        # [N, M*V*C, T]
        features = features.view(
            batch_size,
            num_people * num_joints * channels,
            time_steps,
        )

        features = self.data_bn(features)

        # BatchNorm can transform zero-padding into nonzero
        # values. Reapply the adaptive temporal mask.
        frame_index = torch.arange(
            time_steps,
            device=features.device,
        ).view(1, time_steps)

        start_index = (
            time_steps
            - selected_scale.view(batch_size, 1)
        )

        keep_mask = (
            frame_index >= start_index
        ).view(
            batch_size,
            1,
            time_steps,
        )

        features = features * keep_mask.to(
            dtype=features.dtype
        )

        # [N*M, C, T, V]
        features = features.view(
            batch_size * num_people,
            num_joints,
            channels,
            time_steps,
        )

        features = features.permute(
            0,
            2,
            3,
            1,
        ).contiguous()

        features = F.relu(
            self.sgcn1(features)
            + self.gcn3d1(features),
            inplace=True,
        )

        features = self.tcn1(features)

        features = F.relu(
            self.sgcn2(features)
            + self.gcn3d2(features),
            inplace=True,
        )

        features = self.tcn2(features)

        features = F.relu(
            self.sgcn3(features)
            + self.gcn3d3(features),
            inplace=True,
        )

        features = self.tcn3(features)

        # [N*M, 384, T', V]
        # -> [N, M, 384, T'*V]
        features = features.view(
            batch_size,
            num_people,
            features.size(1),
            -1,
        )

        # Global average pooling over temporal dimension,
        # joints, and persons.
        features = features.mean(dim=3)
        features = features.mean(dim=1)

        # Fuse the regression-selected SSNet temporal scale
        # with the adaptive-window MS-G3D representation.
        classification_features = torch.cat(
            [
                features,
                selected_ssnet_features,
            ],
            dim=1,
        )

        classification_features = self.classification_dropout(
            classification_features
        )

        # [N, 384 + 50] -> [N, 52]
        logits = self.classifier(classification_features)

        return (
            logits,
            distance_norm,
            selected_scale,
            layer_index,
            ssnet_layer_features,
        )
