"""
DeepEDH (Deep Encoder-Decoder Hierarchical) surrogate model.

Implements the exact architecture from Table 3 of:
  Ebbs-Picken, Da Silva, Amon, Applied Thermal Engineering 253 (2024) 123599.

Architecture
------------
- Modular encoder-decoder with DenseNet-style dense blocks and skip connections
- Dense blocks: [3, 3, 3, 3, 6, 3, 3, 3, 3]  (encoder[0..3] + bottleneck + decoder[0..3])
- Per-field hyper-parameters (Table 3):
    Pressure  : initial_conv=16, growth_rate=32, dropout=0.01, in=2,  out=1
    Velocity  : initial_conv=48, growth_rate=16, dropout=0.02, in=2,  out=2
    Temperature: initial_conv=16, growth_rate=16, dropout=0.02, in=4,  out=1
- Two-stage inference: P & vel first, then T uses vel output as extra input
- Geometry mask (X_s) applied to P and velocity predictions post-net
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CONFIG, Config, DeepEDHFieldConfig


# --------------------------------------------------------------------------- #
#  Building blocks
# --------------------------------------------------------------------------- #

class _BnReluConv(nn.Sequential):
    """BN -> ReLU -> Conv2d (pre-activation DenseNet convention)."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 dropout: float = 0.0):
        layers: list[nn.Module] = [
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        super().__init__(*layers)


class DenseLayer(nn.Module):
    """Single dense layer: BN-ReLU-Conv; concatenates input and output."""
    def __init__(self, in_ch: int, growth_rate: int, dropout: float = 0.0):
        super().__init__()
        self.conv = _BnReluConv(in_ch, growth_rate, kernel=3, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.conv(x)], dim=1)


class DenseBlock(nn.Module):
    """Stack of L dense layers; output channels = in_ch + L * growth_rate."""
    def __init__(self, in_ch: int, n_layers: int, growth_rate: int,
                 dropout: float = 0.0):
        super().__init__()
        layers = []
        ch = in_ch
        for _ in range(n_layers):
            layers.append(DenseLayer(ch, growth_rate, dropout))
            ch += growth_rate
        self.layers = nn.Sequential(*layers)
        self.out_channels = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransitionDown(nn.Module):
    """1×1 conv (compress) then 2× average pooling for encoder transition."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(F.relu(self.bn(self.conv(x)), inplace=True))


class TransitionUp(nn.Module):
    """Bilinear 2× upsample then 1×1 conv."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x)


# --------------------------------------------------------------------------- #
#  Encoder-Decoder network
# --------------------------------------------------------------------------- #

class DeepEDHNet(nn.Module):
    """
    Single-field encoder-decoder CNN (Table 3).

    Parameters
    ----------
    fc : DeepEDHFieldConfig
        Per-field architecture spec from config.deepedh_fields().
    dense_blocks : list[int]
        Number of dense layers per block (length must be 2*depth+1, where
        depth = 4 for the 9-block config: enc[0..3] + bottleneck + dec[0..3]).
    """

    def __init__(self, fc: DeepEDHFieldConfig):
        super().__init__()
        blocks   = list(fc.dense_blocks)   # [3,3,3,3,6,3,3,3,3]
        k        = fc.growth_rate
        dp       = fc.dropout
        depth    = (len(blocks) - 1) // 2  # 4

        # ---- initial convolution ----------------------------------------- #
        init_ch = fc.initial_conv
        self.init_conv = nn.Conv2d(fc.in_channels, init_ch, kernel_size=3,
                                   padding=1, bias=False)

        # ---- encoder ----------------------------------------------------- #
        self.enc_blocks   : nn.ModuleList = nn.ModuleList()
        self.enc_trans    : nn.ModuleList = nn.ModuleList()
        enc_out_chs: list[int] = []

        ch = init_ch
        for d in range(depth):
            blk = DenseBlock(ch, blocks[d], k, dp)
            enc_out_chs.append(blk.out_channels)
            self.enc_blocks.append(blk)
            # compress to same width before pooling (standard DenseNet practice)
            trans = TransitionDown(blk.out_channels, blk.out_channels // 2)
            self.enc_trans.append(trans)
            ch = blk.out_channels // 2

        # ---- bottleneck -------------------------------------------------- #
        self.bottleneck = DenseBlock(ch, blocks[depth], k, dp)
        ch = self.bottleneck.out_channels

        # ---- decoder ----------------------------------------------------- #
        self.dec_trans  : nn.ModuleList = nn.ModuleList()
        self.dec_blocks : nn.ModuleList = nn.ModuleList()

        for d in range(depth):
            skip_ch = enc_out_chs[depth - 1 - d]
            trans = TransitionUp(ch, ch)
            self.dec_trans.append(trans)
            # concatenate skip connection
            blk = DenseBlock(ch + skip_ch, blocks[depth + 1 + d], k, dp)
            self.dec_blocks.append(blk)
            ch = blk.out_channels

        # ---- output head ------------------------------------------------- #
        self.out_conv = nn.Conv2d(ch, fc.out_channels, kernel_size=1)
        self.apply_mask = fc.apply_geometry_mask
        self.out_channels = fc.out_channels

    # ---------------------------------------------------------------------- #
    def forward(self, x: torch.Tensor,
                fluid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, in_channels, H, W)
        fluid_mask : (B, 1, H, W) float — applied post-net when apply_mask=True
        """
        h = self.init_conv(x)

        # encoder with stored feature maps for skip connections
        skips: list[torch.Tensor] = []
        for blk, trans in zip(self.enc_blocks, self.enc_trans):
            h = blk(h)
            skips.append(h)
            h = trans(h)

        h = self.bottleneck(h)

        # decoder
        for trans, blk, skip in zip(self.dec_trans, self.dec_blocks,
                                     reversed(skips)):
            h = trans(h)
            # spatial size may differ by 1 px due to odd input dims — pad/crop
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:],
                                  mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = blk(h)

        out = self.out_conv(h)

        if self.apply_mask and fluid_mask is not None:
            out = out * fluid_mask

        return out


# --------------------------------------------------------------------------- #
#  Two-stage surrogate model
# --------------------------------------------------------------------------- #

class DeepEDH(nn.Module):
    """
    Full two-stage DeepEDH surrogate (Section 2.2.2).

    Stage 1: geometry + heat-flux -> pressure, velocity (u, v)
    Stage 2: geometry + heat-flux + (u, v) -> temperature

    Inputs
    ------
    geometry : (B, 2, H, W)  [fluid mask, heat-flux map]
    fluid_mask : (B, 1, H, W)  for geometry masking of P/vel outputs

    Outputs
    -------
    P   : (B, 1, H, W)
    vel : (B, 2, H, W)   (u, v)
    T   : (B, 1, H, W)
    """

    def __init__(self, cfg: Config = CONFIG):
        super().__init__()
        fc = cfg.deepedh_fields()
        self.net_P   = DeepEDHNet(fc["pressure"])
        self.net_vel = DeepEDHNet(fc["velocity"])
        self.net_T   = DeepEDHNet(fc["temperature"])

    def forward(
        self,
        geometry: torch.Tensor,
        fluid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        # Stage 1 — pressure and velocity
        P   = self.net_P(geometry, fluid_mask)
        vel = self.net_vel(geometry, fluid_mask)

        # Stage 2 — temperature uses geometry + velocity as input (4 channels)
        T_input = torch.cat([geometry, vel], dim=1)
        T = self.net_T(T_input, fluid_mask=None)

        return P, vel, T

    @staticmethod
    def split_velocity(vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split (B,2,H,W) velocity into u=(B,1,H,W) and v=(B,1,H,W)."""
        return vel[:, :1], vel[:, 1:]


# --------------------------------------------------------------------------- #
#  Quick sanity check
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DeepEDH(CONFIG).to(device)

    B, H, W = 2, 380, 200
    geom  = torch.randn(B, 2, H, W, device=device)
    fmask = torch.ones(B, 1, H, W, device=device)

    with torch.no_grad():
        P, vel, T = model(geom, fmask)

    print(f"Device : {device}")
    print(f"P   : {tuple(P.shape)}   min={P.min():.3f}  max={P.max():.3f}")
    print(f"vel : {tuple(vel.shape)}  min={vel.min():.3f}  max={vel.max():.3f}")
    print(f"T   : {tuple(T.shape)}   min={T.min():.3f}  max={T.max():.3f}")

    n_params = sum(p.numel() for p in model.parameters())
    n_P   = sum(p.numel() for p in model.net_P.parameters())
    n_vel = sum(p.numel() for p in model.net_vel.parameters())
    n_T   = sum(p.numel() for p in model.net_T.parameters())
    print(f"\nParameters: P={n_P:,}  vel={n_vel:,}  T={n_T:,}  total={n_params:,}")
