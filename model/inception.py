"""Multi-scale Inception blocks for frequency-based feature extraction."""

import torch
from torch import nn


class MultiScaleInceptionBlock(nn.Module):
    """Average parallel square kernels, preserving the original singleton-height layout."""

    def __init__(self, in_channels, out_channels, num_kernels=6, init_weight=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels
        kernels = []
        for i in range(self.num_kernels):
            kernels.append(nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i))
        self.kernels = nn.ModuleList(kernels)
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if x.dim() == 3:
            x = x.permute(0, 2, 1).unsqueeze(2)

        if x.dim() != 4:
            raise RuntimeError(f"Expected a rank 3 or 4 tensor, got {x.shape}")

        original_shape = x.shape

        res_list = []
        for i in range(self.num_kernels):
            y = self.kernels[i](x)
            res_list.append(y)

        res = torch.stack(res_list, dim=-1).mean(-1)

        if original_shape[2] == 1:
            res = res.squeeze(2).permute(0, 2, 1)

        return res
