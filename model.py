"""Minimal EDSR super-resolution model."""

from __future__ import annotations

from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn

from config import ModelConfig


class ResidualBlock(nn.Module):
    """EDSR residual block without BatchNorm and with residual scaling."""

    def __init__(self, num_features: int, res_scale: float) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
        )

    @jaxtyped(typechecker=beartype)
    def forward(self, x: Float[Tensor, "b f h w"]) -> Float[Tensor, "b f h w"]:
        return x + self.body(x) * self.res_scale


class Upsampler(nn.Module):
    """Sub-pixel convolution upsampler."""

    def __init__(self, num_features: int, scale: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                num_features,
                num_features * scale * scale,
                kernel_size=3,
                padding=1,
            ),
            nn.PixelShuffle(scale),
        )

    @jaxtyped(typechecker=beartype)
    def forward(self, x: Float[Tensor, "b f h w"]) -> Float[Tensor, "b f h_out w_out"]:
        return self.block(x)


class EDSR(nn.Module):
    """Minimal EDSR network for single-image super-resolution."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.head = nn.Conv2d(
            cfg.in_channels,
            cfg.num_features,
            kernel_size=3,
            padding=1,
        )
        self.body = nn.Sequential(
            *[
                ResidualBlock(cfg.num_features, cfg.res_scale)
                for _ in range(cfg.num_blocks)
            ],
            nn.Conv2d(cfg.num_features, cfg.num_features, kernel_size=3, padding=1),
        )
        self.upsampler = Upsampler(cfg.num_features, cfg.scale)
        self.tail = nn.Conv2d(
            cfg.num_features,
            cfg.in_channels,
            kernel_size=3,
            padding=1,
        )

    @jaxtyped(typechecker=beartype)
    def forward(self, x: Float[Tensor, "b c h w"]) -> Float[Tensor, "b c h_out w_out"]:
        feat = self.head(x)
        res = self.body(feat) + feat
        return self.tail(self.upsampler(res))
