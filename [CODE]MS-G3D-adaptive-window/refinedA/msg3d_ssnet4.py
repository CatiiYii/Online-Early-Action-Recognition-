import sys

sys.path.insert(0, "")

import torch
import torch.nn as nn
import torch.nn.functional as F

from refinedA.ssnet4 import AdaptiveWindowSSNet
from model.msg3d2 import MultiWindow_MS_G3D
from model.ms_gcn import MultiScale_GraphConv as MS_GCN
from model.ms_tcn import MultiScale_TemporalConv as MS_TCN
from utils import import_class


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
        ssnet_layers=14,
        ssnet_hidden=150,
        ssnet_max_distance=255.0,
        min_window_size=5,
        detach_layer_selector=True,
    ):
        super().__init__()

        Graph = import_class(graph)
        A_binary = Graph().A_binary

        self.num_class = num_class
        self.num_point = num_point
        self.num_person = num_person
        self.in_channels = in_channels
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        self.adaptive_window = AdaptiveWindowSSNet(
            in_ch=in_channels * num_point * num_person,
            hidden_ch=ssnet_hidden,
            num_layers=ssnet_layers,
            max_distance=ssnet_max_distance,
            min_window_size=min_window_size,
            detach_layer_selector=detach_layer_selector,
        )

        c1 = 96
        c2 = c1 * 2
        c3 = c2 * 2

        self.gcn3d1 = MultiWindow_MS_G3D(3, c1, A_binary, num_g3d_scales, window_stride=1)
        self.sgcn1 = nn.Sequential(
            MS_GCN(num_gcn_scales, 3, c1, A_binary, disentangled_agg=True),
            MS_TCN(c1, c1),
            MS_TCN(c1, c1),
        )
        self.sgcn1[-1].act = nn.Identity()
        self.tcn1 = MS_TCN(c1, c1)

        self.gcn3d2 = MultiWindow_MS_G3D(c1, c2, A_binary, num_g3d_scales, window_stride=2)
        self.sgcn2 = nn.Sequential(
            MS_GCN(num_gcn_scales, c1, c1, A_binary, disentangled_agg=True),
            MS_TCN(c1, c2, stride=2),
            MS_TCN(c2, c2),
        )
        self.sgcn2[-1].act = nn.Identity()
        self.tcn2 = MS_TCN(c2, c2)

        self.gcn3d3 = MultiWindow_MS_G3D(c2, c3, A_binary, num_g3d_scales, window_stride=2)
        self.sgcn3 = nn.Sequential(
            MS_GCN(num_gcn_scales, c2, c2, A_binary, disentangled_agg=True),
            MS_TCN(c2, c3, stride=2),
            MS_TCN(c3, c3),
        )
        self.sgcn3[-1].act = nn.Identity()
        self.tcn3 = MS_TCN(c3, c3)

        self.cls_fc1 = nn.Linear(c3, 50)
        self.cls_fc2 = nn.Linear(50, 50)
        self.cls_fc3 = nn.Linear(50, num_class)

    def _backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v, m = x.size()

        x = x.permute(0, 4, 3, 1, 2).contiguous().view(n, m * v * c, t)
        x = self.data_bn(x)
        x = x.view(n * m, v, c, t).permute(0, 2, 3, 1).contiguous()

        x = F.relu(self.sgcn1(x) + self.gcn3d1(x), inplace=True)
        x = self.tcn1(x)

        x = F.relu(self.sgcn2(x) + self.gcn3d2(x), inplace=True)
        x = self.tcn2(x)

        x = F.relu(self.sgcn3(x) + self.gcn3d3(x), inplace=True)
        x = self.tcn3(x)

        out_channels = x.size(1)
        x = x.view(n, m, out_channels, x.size(2), x.size(3))
        x = x.mean(1).mean(3).mean(2)
        return x

    def classification_head(self, features: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.cls_fc1(features))
        h = F.relu(self.cls_fc2(h))
        return self.cls_fc3(h)

    def forward(self, x, st_prev=None):
        adaptive_x, s_pred, _lpt, _lengths = self.adaptive_window(x)
        features = self._backbone_features(adaptive_x)
        logits = self.classification_head(features)
        return logits, s_pred