import math
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

def zero_module(module: nn.Module) -> nn.Module:
    """
    initialize all parameters of a module to zero.
    """
    for name, param in module.named_parameters():
        if 'weight' in name or 'bias' in name:
            nn.init.zeros_(param)
    return module

class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x

class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """
    def __init__(self, channels, use_conv, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        stride = 2
        if use_conv:
            self.op = nn.Conv2d(
                self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = nn.AvgPool2d(kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)
    
class ResBlock2D(nn.Module):
    """
    A 2D residual block with optional up/downsampling and timestep embedding.
    """
    def __init__(
        self,
        in_channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_conv: bool = False,
        use_scale_shift_norm: bool = False,
        up: bool = False,
        down: bool = False,
    ):
        super().__init__()
        # Determine output channels
        out_channels = out_channels or in_channels
        self.use_scale_shift_norm = use_scale_shift_norm
        self.up_or_down = up or down
        
        # Initial normalization, activation and conv
        self.in_norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-5)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Upsample or downsample layers
        if up:
            # self.h_resample = nn.Upsample(scale_factor=2, mode='nearest')
            # self.x_resample = nn.Upsample(scale_factor=2, mode='nearest')
            self.h_resample = Upsample(in_channels, use_conv=False)
            self.x_resample = Upsample(in_channels, use_conv=False)
        elif down:
            # self.h_resample = nn.AvgPool2d(kernel_size=2, stride=2)
            # self.x_resample = nn.AvgPool2d(kernel_size=2, stride=2)
            self.h_resample = Downsample(in_channels, use_conv=False)
            self.x_resample = Downsample(in_channels, use_conv=False)
        else:
            self.h_resample = self.x_resample = nn.Identity()

        # Timestep embedding projection
        emb_out_dim = 2 * out_channels if use_scale_shift_norm else out_channels
        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, emb_out_dim),
        )

        # Output normalization, activation, dropout, and conv
        self.out_norm = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-5)
        self.out_act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # Zero-initialize conv2 weights and biases
        self.conv2 = zero_module(self.conv2)

        # Skip connection
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            kernel = 3 if use_conv else 1
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel//2)

    def forward(self, x: th.Tensor, emb: th.Tensor) -> th.Tensor:
        # Initial path
        if self.up_or_down:
            h = self.in_norm(x)
            h = self.act(h)
            h = self.h_resample(h)
            x_res = self.x_resample(x)
            h = self.conv1(h)
        else:
            h = self.in_norm(x)
            h = self.act(h)
            x_res = x
            h = self.conv1(h)
        
        # Timestep embedding
        emb_out = self.emb_proj(emb).type(h.dtype)
        # Reshape to [B, C, 1, 1] if necessary
        while emb_out.dim() < h.dim():
            emb_out = emb_out.unsqueeze(-1)

        # Apply scale-shift or direct addition
        if self.use_scale_shift_norm:
            scale, shift = emb_out.chunk(2, dim=1)
            h = self.out_norm(h) * (1 + scale) + shift
            h = self.out_act(h)
            h = self.dropout(h)
            h = self.conv2(h)
        else:
            h = h + emb_out
            h = self.out_norm(h)
            h = self.out_act(h)
            h = self.dropout(h)
            h = self.conv2(h)

        return self.skip(x_res) + h