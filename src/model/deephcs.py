import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ConvBlock(nn.Sequential):
    """Conv -> (optional) Act.  Kernel size 3 with SAME padding by default."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, act: bool = True):
        padding = k // 2  # SAME padding for stride‑1 convs
        ops = [nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=padding)]
        if act:
            ops.append(nn.ReLU(inplace=True))
        super().__init__(*ops)


def upsample_nn(x: torch.Tensor, scale: int = 2) -> torch.Tensor:
    """Nearest-eighbour upsampling that matches TF's `resize_nearest_neighbor`."""
    return F.interpolate(x, scale_factor=scale, mode="nearest")


class Upsample(nn.Module):
    """Learned upsample: nearest-neighbour followed by 3x3 conv (optional)."""

    def __init__(self, channels: int, use_conv: bool = True):
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = upsample_nn(x, 2)
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """Max-pool downsample + optional 3x3 conv (mirrors TF `max_pool`)."""

    def __init__(self, channels: int, use_conv: bool = False):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.pool(x)
        if self.use_conv:
            x = self.conv(x)
        return x


class Residual3Conv(nn.Module):
    """3-conv residual block: conv-relu-conv-relu-conv + skip."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, act=True)
        self.conv2 = ConvBlock(channels, channels, act=True)
        self.conv3 = ConvBlock(channels, channels, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        skip = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x + skip
        return self.relu(x)


# -----------------------------------------------------------------------------
#   Transform (pre‑processor + transformation network)
# -----------------------------------------------------------------------------

class TransformPrep(nn.Module):
    """PyTorch re-implementation of the TF `Transform_prep` network."""

    def __init__(self, in_channels: int = 5, out_channels: int = 5, p_nc: int = 16, nc: int = 64):
        super().__init__()
        self.out_channels = out_channels

        # ----- Pre‑processor encoder ------------------------------------
        self.d1_1 = ConvBlock(in_channels, p_nc)
        self.d1_2 = ConvBlock(p_nc, p_nc)
        self.pool1 = Downsample(p_nc)  # 1/2

        self.d2_1 = ConvBlock(p_nc, p_nc * 2)
        self.d2_2 = ConvBlock(p_nc * 2, p_nc * 2)
        self.pool2 = Downsample(p_nc * 2)  # 1/4

        self.d3_1 = ConvBlock(p_nc * 2, p_nc * 4)
        self.d3_2 = ConvBlock(p_nc * 4, p_nc * 4)
        self.pool3 = Downsample(p_nc * 4)  # 1/8

        self.m1_1 = ConvBlock(p_nc * 4, p_nc * 8)
        self.m1_2 = ConvBlock(p_nc * 8, p_nc * 8)

        # ----- Pre‑processor decoder (UNet‑style) -----------------------
        self.u1_up = Upsample(p_nc * 8, use_conv=False)
        self.u1_1 = ConvBlock(p_nc * 8 + p_nc * 4, p_nc * 4)
        self.u1_2 = ConvBlock(p_nc * 4, p_nc * 4)

        self.u2_up = Upsample(p_nc * 4, use_conv=False)
        self.u2_1 = ConvBlock(p_nc * 4 + p_nc * 2, p_nc * 2)
        self.u2_2 = ConvBlock(p_nc * 2, p_nc * 2)

        self.u3_up = Upsample(p_nc * 2, use_conv=False)
        self.u3_1 = ConvBlock(p_nc * 2 + p_nc, p_nc)
        self.u3_2 = ConvBlock(p_nc, p_nc)

        # ----------------------------------------------------------------
        # Transformation network (deep UNet w/ residual blocks) ----------
        # We replicate the layer naming convention from the TF graph.
        # ----------------------------------------------------------------
        # Down path
        self.d4_1 = ConvBlock(p_nc, nc)
        self.r1 = Residual3Conv(nc)
        self.d4_2 = ConvBlock(nc, nc)
        self.pool4 = Downsample(nc)

        self.d5_1 = ConvBlock(nc, nc * 2)
        self.r2 = Residual3Conv(nc * 2)
        self.d5_2 = ConvBlock(nc * 2, nc * 2)
        self.pool5 = Downsample(nc * 2)

        self.d6_1 = ConvBlock(nc * 2, nc * 4)
        self.r3 = Residual3Conv(nc * 4)
        self.d6_2 = ConvBlock(nc * 4, nc * 4)
        self.pool6 = Downsample(nc * 4)

        self.d7_1 = ConvBlock(nc * 4, nc * 8)
        self.r4 = Residual3Conv(nc * 8)
        self.d7_2 = ConvBlock(nc * 8, nc * 8)
        self.pool7 = Downsample(nc * 8)

        self.d8_1 = ConvBlock(nc * 8, nc * 16)
        self.r5 = Residual3Conv(nc * 16)
        self.d8_2 = ConvBlock(nc * 16, nc * 16)

        # Up path --------------------------------------------------------
        self.u7_up = Upsample(nc * 16)
        self.u7_conv1 = ConvBlock(nc * 16 + nc * 8, nc * 8)
        self.u7_res = Residual3Conv(nc * 8)

        self.u8_up = Upsample(nc * 8)
        self.u8_conv1 = ConvBlock(nc * 8 + nc * 4, nc * 4)
        self.u8_res = Residual3Conv(nc * 4)

        self.u9_up = Upsample(nc * 4)
        self.u9_conv1 = ConvBlock(nc * 4 + nc * 2, nc * 2)
        self.u9_res = Residual3Conv(nc * 2)

        self.u10_up = Upsample(nc * 2)
        self.u10_conv1 = ConvBlock(nc * 2 + nc, nc)
        self.u10_res = Residual3Conv(nc)

        self.out_conv = ConvBlock(nc, out_channels, act=False)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre‑processor encoder
        x1 = self.d1_1(x)
        x1 = self.d1_2(x1)
        p1 = self.pool1(x1)

        x2 = self.d2_1(p1)
        x2 = self.d2_2(x2)
        p2 = self.pool2(x2)

        x3 = self.d3_1(p2)
        x3 = self.d3_2(x3)
        p3 = self.pool3(x3)

        m = self.m1_1(p3)
        m = self.m1_2(m)

        # Decoder
        m = self.u1_up(m)
        m = torch.cat([x3, m], dim=1)
        m = self.u1_1(m)
        m = self.u1_2(m)

        m = self.u2_up(m)
        m = torch.cat([x2, m], dim=1)
        m = self.u2_1(m)
        m = self.u2_2(m)

        m = self.u3_up(m)
        m = torch.cat([x1, m], dim=1)
        m = self.u3_1(m)
        m = self.u3_2(m)

        # ----------------------------------------------------------------
        # Transformation network
        # ----------------------------------------------------------------
        d4 = self.d4_1(m)
        r1 = self.r1(d4)
        d4_2 = self.d4_2(r1)
        p4 = self.pool4(d4_2)

        d5 = self.d5_1(p4)
        r2 = self.r2(d5)
        d5_2 = self.d5_2(r2)
        p5 = self.pool5(d5_2)

        d6 = self.d6_1(p5)
        r3 = self.r3(d6)
        d6_2 = self.d6_2(r3)
        p6 = self.pool6(d6_2)

        d7 = self.d7_1(p6)
        r4 = self.r4(d7)
        d7_2 = self.d7_2(r4)
        p7 = self.pool7(d7_2)

        d8 = self.d8_1(p7)
        r5 = self.r5(d8)
        d8_2 = self.d8_2(r5)

        # Up ---
        u7 = self.u7_up(d8_2)
        u7 = torch.cat([d7_2, u7], dim=1)
        u7 = self.u7_conv1(u7)
        u7 = self.u7_res(u7)

        u8 = self.u8_up(u7)
        u8 = torch.cat([d6_2, u8], dim=1)
        u8 = self.u8_conv1(u8)
        u8 = self.u8_res(u8)

        u9 = self.u9_up(u8)
        u9 = torch.cat([d5_2, u9], dim=1)
        u9 = self.u9_conv1(u9)
        u9 = self.u9_res(u9)

        u10 = self.u10_up(u9)
        u10 = torch.cat([d4_2, u10], dim=1)
        u10 = self.u10_conv1(u10)
        u10 = self.u10_res(u10)

        out = self.out_conv(u10)
        return out


# -----------------------------------------------------------------------------
#   RefineNet (refinement network only)
# -----------------------------------------------------------------------------
class RefineNet(nn.Module):
    """PyTorch re-implementation of the TF `RefineNet` network."""

    def __init__(self, in_channels: int = 10, out_channels: int = 5, nc: int = 64):
        super().__init__()
        self.out_channels = out_channels

        # Down path ------------------------------------------------------
        self.d1_1 = ConvBlock(in_channels, nc)
        self.r1 = Residual3Conv(nc)
        self.d1_2 = ConvBlock(nc, nc)
        self.pool1 = Downsample(nc)

        self.d2_1 = ConvBlock(nc, nc * 2)
        self.r2 = Residual3Conv(nc * 2)
        self.d2_2 = ConvBlock(nc * 2, nc * 2)
        self.pool2 = Downsample(nc * 2)

        self.d3_1 = ConvBlock(nc * 2, nc * 4)
        self.r3 = Residual3Conv(nc * 4)
        self.d3_2 = ConvBlock(nc * 4, nc * 4)
        self.pool3 = Downsample(nc * 4)

        self.d4_1 = ConvBlock(nc * 4, nc * 8)
        self.r4 = Residual3Conv(nc * 8)
        self.d4_2 = ConvBlock(nc * 8, nc * 8)
        self.pool4 = Downsample(nc * 8)

        self.mid_1 = ConvBlock(nc * 8, nc * 16)
        self.r5 = Residual3Conv(nc * 16)
        self.mid_2 = ConvBlock(nc * 16, nc * 16)

        # Up path --------------------------------------------------------
        self.u1_up = Upsample(nc * 16)
        self.u1_conv1 = ConvBlock(nc * 16 + nc * 8, nc * 8)
        self.u1_res = Residual3Conv(nc * 8)

        self.u2_up = Upsample(nc * 8)
        self.u2_conv1 = ConvBlock(nc * 8 + nc * 4, nc * 4)
        self.u2_res = Residual3Conv(nc * 4)

        self.u3_up = Upsample(nc * 4)
        self.u3_conv1 = ConvBlock(nc * 4 + nc * 2, nc * 2)
        self.u3_res = Residual3Conv(nc * 2)

        self.u4_up = Upsample(nc * 2)
        self.u4_conv1 = ConvBlock(nc * 2 + nc, nc)
        self.u4_res = Residual3Conv(nc)

        self.out_conv = ConvBlock(nc, out_channels, act=False)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.d1_1(x)
        d1 = self.r1(d1)
        d1_2 = self.d1_2(d1)
        p1 = self.pool1(d1_2)

        d2 = self.d2_1(p1)
        d2 = self.r2(d2)
        d2_2 = self.d2_2(d2)
        p2 = self.pool2(d2_2)

        d3 = self.d3_1(p2)
        d3 = self.r3(d3)
        d3_2 = self.d3_2(d3)
        p3 = self.pool3(d3_2)

        d4 = self.d4_1(p3)
        d4 = self.r4(d4)
        d4_2 = self.d4_2(d4)
        p4 = self.pool4(d4_2)

        m = self.mid_1(p4)
        m = self.r5(m)
        m = self.mid_2(m)

        u1 = self.u1_up(m)
        u1 = torch.cat([d4_2, u1], dim=1)
        u1 = self.u1_conv1(u1)
        u1 = self.u1_res(u1)

        u2 = self.u2_up(u1)
        u2 = torch.cat([d3_2, u2], dim=1)
        u2 = self.u2_conv1(u2)
        u2 = self.u2_res(u2)

        u3 = self.u3_up(u2)
        u3 = torch.cat([d2_2, u3], dim=1)
        u3 = self.u3_conv1(u3)
        u3 = self.u3_res(u3)

        u4 = self.u4_up(u3)
        u4 = torch.cat([d1_2, u4], dim=1)
        u4 = self.u4_conv1(u4)
        u4 = self.u4_res(u4)

        out = self.out_conv(u4)
        return out


# -----------------------------------------------------------------------------
#   DeepHCS wrapper (Transform + Refine)
# -----------------------------------------------------------------------------
class DeepHCS(nn.Module):
    """Full DeepHCS model: first TransformPrep then RefineNet."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.T = TransformPrep(in_channels, out_channels)
        # RefineNet takes concat of (T(x), x) => 2×in_channels
        self.R = RefineNet(in_channels * 2, out_channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        y1 = self.T(x)
        y2 = self.R(torch.cat([y1, x], dim=1))
        # return y1, y2
        return y2



# def training_step(model: DeepHCS, batch: Tuple[torch.Tensor, torch.Tensor], *, optimizer_T, optimizer_R):
#     """Performs one training iteration and returns the two constituent losses.

#     Args:
#         model: DeepHCS instance
#         batch: tuple (x, y) where x,y are float tensors in [0, 1]
#         optimizer_T: optimizer for Transform network parameters
#         optimizer_R: optimizer for Refine network parameters
#     Returns:
#         l_t, l_r (scalars)
#     """
#     model.train()
#     x, y = batch

#     # ----- Optimize Transform (T) ------------------------------------
#     optimizer_T.zero_grad()
#     y1, _ = model(x)
#     loss_t = model.loss_t(y1, y)
#     loss_t.backward(retain_graph=True)  # retain for second backward pass
#     optimizer_T.step()

#     # ----- Optimize Refine (R) ---------------------------------------
#     optimizer_R.zero_grad()
#     with torch.no_grad():
#         y1_detached = y1.detach()
#     _, y2 = model.R(torch.cat([y1_detached, x], dim=1)),  # type: ignore[misc]
#     y2 = model.R(torch.cat([y1_detached, x], dim=1))
#     loss_r = model.loss_r(y2, y)
#     loss_r.backward()
#     optimizer_R.step()

#     return loss_t.item(), loss_r.item()
