"""EDSR super-resolution model (Lim et al., CVPRW 2017)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn

from config import ModelConfig


class MeanShift(nn.Conv2d):
    """Fixed 1x1 convolution that subtracts or adds per-channel RGB mean."""

    def __init__(
        self,
        rgb_range: float = 1.0,
        rgb_mean: Sequence[float] = (0.4488, 0.4371, 0.4040),
        rgb_std: Sequence[float] = (1.0, 1.0, 1.0),
        sign: int = -1,
    ) -> None:
        super().__init__(3, 3, kernel_size=1)
        std = torch.tensor(rgb_std, dtype=torch.float32)
        mean = torch.tensor(rgb_mean, dtype=torch.float32)
        self.weight.data = torch.eye(3, dtype=torch.float32).view(
            3, 3, 1, 1
        ) / std.view(3, 1, 1, 1)
        assert self.bias is not None
        self.bias.data = sign * rgb_range * mean / std
        for param in self.parameters():
            param.requires_grad = False


class ResidualBlock(nn.Module):
    """EDSR residual block without BatchNorm and with optional residual scaling."""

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


class Upsampler(nn.Sequential):
    """Sub-pixel convolution upsampler following the original EDSR paper."""

    def __init__(self, num_features: int, scale: int) -> None:
        modules: list[nn.Module] = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log2(scale))):
                modules.append(
                    nn.Conv2d(
                        num_features,
                        4 * num_features,
                        kernel_size=3,
                        padding=1,
                    )
                )
                modules.append(nn.PixelShuffle(2))
        elif scale == 3:
            modules.append(
                nn.Conv2d(
                    num_features,
                    9 * num_features,
                    kernel_size=3,
                    padding=1,
                )
            )
            modules.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f"Unsupported upscaling factor: {scale}")
        super().__init__(*modules)


class EDSR(nn.Module):
    """Original EDSR network for single-image super-resolution."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.use_mean_shift and cfg.in_channels == 3:
            self.sub_mean: nn.Module = MeanShift(
                rgb_range=1.0,
                rgb_mean=cfg.rgb_mean,
                sign=-1,
            )
            self.add_mean: nn.Module = MeanShift(
                rgb_range=1.0,
                rgb_mean=cfg.rgb_mean,
                sign=1,
            )
        else:
            self.sub_mean = nn.Identity()
            self.add_mean = nn.Identity()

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
        x = self.sub_mean(x)
        feat = self.head(x)
        res = self.body(feat) + feat
        out = self.tail(self.upsampler(res))
        return self.add_mean(out)
