import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Sequence

from src.model.swin_layers import BasicLayer, normalization
from src.model.unet_blocks import Upsample, Downsample, ResBlock2D, zero_module


class ResBlock2DPlain(nn.Module):
    """A 2-D residual block **without** any conditioning or attention.

    It supports optional up/downsampling so the same class can be used across
    the encoder, bottleneck, and decoder portions of a UNet.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        dropout: float = 0.0,
        up: bool = False,
        down: bool = False,
        use_conv: bool = False,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.up_or_down = up or down

        # ----- first norm‑>act‑>conv ------------------------------------
        self.norm1 = nn.GroupNorm(norm_num_groups, in_channels, eps=norm_eps)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # ----- resample ops ---------------------------------------------
        if up:
            self.h_resample = Upsample(in_channels, use_conv=False)
            self.x_resample = Upsample(in_channels, use_conv=False)
        elif down:
            self.h_resample = Downsample(in_channels, use_conv=False)
            self.x_resample = Downsample(in_channels, use_conv=False)
        else:
            self.h_resample = self.x_resample = nn.Identity()

        # ----- second norm‑>act‑>drop‑>conv ------------------------------
        self.norm2 = nn.GroupNorm(norm_num_groups, out_channels, eps=norm_eps)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))

        # ----- skip connection ------------------------------------------
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            kernel = 3 if use_conv else 1
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.up_or_down:
            h = self.norm1(x)
            h = self.act1(h)
            h = self.h_resample(h)
            x_res = self.x_resample(x)
            h = self.conv1(h)
        else:
            h = self.norm1(x)
            h = self.act1(h)
            x_res = x
            h = self.conv1(h)

        h = self.norm2(h)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return self.skip(x_res) + h


class UNetModel_Conv(nn.Module):
    """A *pure* convolutional UNet for direct BF to IF image prediction.

    - No attention
    - No diffusion timesteps / noise-level conditioning
    - Optional concatenation of conditioning images via *cond_bf_images*
    """

    def __init__(
        self,
        # I/O
        sample_size: Optional[Union[int, Tuple[int, int]]] = None,  # not used internally but kept for API parity
        in_channels: int = 5,
        out_channels: int = 5,
        # UNet layout
        block_out_channels: Tuple[int, ...] = (160, 320, 640, 1280),
        layers_per_block: Union[int, Sequence[int]] = 2,
        downsample_padding: int = 1,
        dropout: float = 0.0,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-5,
        cond_bf_images: bool = False,
    ) -> None:
        super().__init__()

        n_resolutions = len(block_out_channels)
        if isinstance(layers_per_block, int):
            layers_per_block = [layers_per_block] * n_resolutions
        else:
            assert len(layers_per_block) == n_resolutions, (
                f"layers_per_block must be an int or list of length {n_resolutions}")

        # ---------------- In‑stem ----------------------------------------
        if cond_bf_images:
            in_channels *= 2  # concat condition image and BF inputs along channel dim
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1)

        # ---------------- Down path --------------------------------------
        self.down_blocks = nn.ModuleList()
        in_ch = block_out_channels[0]
        for i, out_ch in enumerate(block_out_channels):
            for _ in range(layers_per_block[i]):
                self.down_blocks.append(
                    ResBlock2DPlain(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        dropout=dropout,
                        norm_num_groups=norm_num_groups,
                        norm_eps=norm_eps,
                    )
                )
                in_ch = out_ch
            if i < n_resolutions - 1:
                # stride‑2 conv downsamples spatially but keeps channel count
                # self.down_blocks.append(
                #     nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=downsample_padding)
                # )
                self.down_blocks.append(
                    Downsample(in_ch, use_conv=True) # Use Downsample layer for learned downsampling
                )

        # ---------------- Bottleneck -------------------------------------
        self.mid_block = nn.Sequential(
            ResBlock2DPlain(in_ch, dropout=dropout, norm_num_groups=norm_num_groups, norm_eps=norm_eps),
            ResBlock2DPlain(in_ch, dropout=dropout, norm_num_groups=norm_num_groups, norm_eps=norm_eps),
        )

        # ---------------- Up path ----------------------------------------
        self.up_blocks = nn.ModuleList()
        rev_out_channels = list(reversed(block_out_channels))
        rev_layers = list(reversed(layers_per_block))
        for i, out_ch in enumerate(rev_out_channels):
            for _ in range(rev_layers[i]):
                self.up_blocks.append(
                    ResBlock2DPlain(
                        in_channels=in_ch + out_ch,  # skip‑concat
                        out_channels=out_ch,
                        dropout=dropout,
                        norm_num_groups=norm_num_groups,
                        norm_eps=norm_eps,
                    )
                )
                in_ch = out_ch
            if i < n_resolutions - 1:
                # self.up_blocks.append(nn.Upsample(scale_factor=2, mode="nearest"))
                self.up_blocks.append(
                    Upsample(in_ch, use_conv=True)  # Use Upsample layer for learned upsampling
                )

        # ---------------- Out‑head ---------------------------------------
        self.out_norm = nn.GroupNorm(norm_num_groups, in_ch, eps=norm_eps)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1)

    # ---------------------------------------------------------------------
    # Forward pass (no timesteps, no class labels)
    # ---------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Args:
            x: Tensor (B, C, H, W). Returns a tensor of the same spatial size.
        """
        h = self.conv_in(x)
        skips = []
        for layer in self.down_blocks:
            h = layer(h) if isinstance(layer, ResBlock2DPlain) else layer(h)
            if isinstance(layer, ResBlock2DPlain):
                skips.append(h)

        for layer in self.mid_block:
            h = layer(h)

        for layer in self.up_blocks:
            if isinstance(layer, ResBlock2DPlain):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = layer(h)
            else:  # nn.Upsample
                h = layer(h)

        h = self.out_norm(h)
        h = self.out_act(h)
        return self.out_conv(h)
