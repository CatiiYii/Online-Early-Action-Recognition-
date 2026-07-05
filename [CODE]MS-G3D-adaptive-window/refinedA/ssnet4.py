from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


def dilation_rates(num_layers: int = 14) -> List[int]:
    return [2 ** (i % 7) for i in range(num_layers)]


def receptive_field(num_layers: int = 14) -> List[int]:
    rates = dilation_rates(num_layers)
    fields = []
    size = 1
    for rate in rates:
        size += rate
        fields.append(size)
    return fields


class Conv1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, normalize: bool = True):
        super().__init__()
        self.w1 = nn.Linear(in_ch, out_ch * 2, bias=False)
        self.w2 = nn.Linear(in_ch, out_ch * 2, bias=False)
        self.bias = nn.Parameter(torch.rand(out_ch * 2))
        self.normalize = normalize
        if normalize:
            self.norm = nn.LayerNorm(out_ch * 2)

        init.xavier_uniform_(self.w1.weight, gain=1.0)
        init.xavier_uniform_(self.w2.weight, gain=1.0)

    def forward(self, ctd: torch.Tensor, ctl: torch.Tensor) -> torch.Tensor:
        h = self.w1(ctd) + self.w2(ctl) + self.bias
        if self.normalize:
            h = self.norm(h)
        u, v = h.chunk(2, dim=-1)
        return u * torch.sigmoid(v)


class AdaptiveWindowSSNet(nn.Module):
    """
    SSNet placed before the backbone.

    Input skeleton is flattened to [N, T, C*V*M]. The recurrent SSNet layers
    estimate s_t through the regression branch. The predicted s_t is converted
    to L_pt, then L_pt determines how many recent skeleton frames are passed to
    the backbone as an adaptive window.
    """

    def __init__(
        self,
        in_ch: int = 150,
        hidden_ch: int = 150,
        num_layers: int = 14,
        pad_mode: str = "zero",
        max_distance: float = 255.0,
        min_window_size: int = 5,
        detach_layer_selector: bool = True,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.pad_mode = pad_mode
        self.max_distance = float(max_distance)
        self.min_window_size = int(min_window_size)
        self.detach_layer_selector = detach_layer_selector
        self.dilation_rates = dilation_rates(num_layers)
        self.receptive_fields = receptive_field(num_layers)

        layers = [Conv1D(in_ch, hidden_ch, normalize=True)]
        for _ in range(1, num_layers):
            layers.append(Conv1D(hidden_ch, hidden_ch, normalize=True))
        self.tcns = nn.ModuleList(layers)

        self.reg_reduce = nn.Linear(hidden_ch, hidden_ch)
        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

    def _get_input_t(self, x: torch.Tensor, t: int) -> torch.Tensor:
        batch, steps, channels = x.shape
        if 0 <= t < steps:
            return x[:, t, :]
        if self.pad_mode == "zero":
            return x.new_zeros((batch, channels))
        return x[:, 0, :]

    def _layer_outputs(self, flat_x: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = flat_x.shape
        t_final = steps - 1
        memo: Dict[Tuple[int, int], torch.Tensor] = {}

        def recurse(t: int, layer: int) -> torch.Tensor:
            key = (t, layer)
            if key in memo:
                return memo[key]

            dilation = self.dilation_rates[layer - 1]
            if layer == 1:
                c_td = self._get_input_t(flat_x, t - dilation)
                c_t = self._get_input_t(flat_x, t)
                out = self.tcns[0](c_td, c_t)
            else:
                c_td = recurse(t - dilation, layer - 1)
                c_t = recurse(t, layer - 1)
                out = self.tcns[layer - 1](c_td, c_t)

            memo[key] = out
            return out

        outputs = [recurse(t_final, layer).unsqueeze(1) for layer in range(1, self.num_layers + 1)]
        return torch.cat(outputs, dim=1).view(batch, self.num_layers, self.hidden_ch)

    def regression_head(self, g_s_t: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.reg_reduce(g_s_t))
        h = F.relu(self.reg_fc1(h))
        h = F.relu(self.reg_fc2(h))
        return F.relu(self.reg_fc3(h))

    def _distance_to_layer(self, distance: torch.Tensor) -> torch.Tensor:
        distance = distance.view(-1).float()
        if distance.numel() > 0 and float(distance.detach().max()) <= 2.0:
            distance = distance * self.max_distance

        target = torch.ceil(distance + 1.0).long()
        rf = torch.tensor(self.receptive_fields, device=distance.device, dtype=torch.long)
        layer = torch.bucketize(target, rf, right=False) + 1
        return layer.clamp(min=1, max=self.num_layers)

    def _layer_to_window_length(self, lpt: torch.Tensor, max_t: int) -> torch.Tensor:
        rf = torch.tensor(self.receptive_fields, device=lpt.device, dtype=torch.long)
        lengths = rf[(lpt - 1).clamp(min=0, max=self.num_layers - 1)]
        lengths = lengths.clamp(min=self.min_window_size, max=max_t)
        return lengths

    def _adaptive_crop(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, channels, steps, joints, persons = x.shape
        max_len = int(lengths.max().item())
        out = x.new_zeros((batch, channels, max_len, joints, persons))

        for i in range(batch):
            length = int(lengths[i].item())
            out[i, :, -length:, :, :] = x[i, :, steps - length : steps, :, :]

        return out

    def forward(self, x: torch.Tensor):
        batch, channels, steps, joints, persons = x.shape
        flat_x = x.permute(0, 2, 1, 3, 4).contiguous().view(batch, steps, channels * joints * persons)

        layer_outputs = self._layer_outputs(flat_x)
        g_s_t = layer_outputs.sum(dim=1)
        s_pred = self.regression_head(g_s_t)

        selector = s_pred.detach() if self.detach_layer_selector else s_pred
        lpt = self._distance_to_layer(selector)
        lengths = self._layer_to_window_length(lpt, max_t=steps)
        adaptive_x = self._adaptive_crop(x, lengths)

        return adaptive_x, s_pred, lpt, lengths