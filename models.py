from __future__ import annotations

import math

import timm
import torch
from torch import nn


def _dropout_probability(dropout: bool | float) -> float:
    probability = 0.5 if dropout is True else float(dropout)
    if not 0 <= probability < 1:
        raise ValueError("dropout must be False, True (0.5), or a probability in [0, 1).")
    return probability


class ResidualBlock(nn.Module):
    """Downsample with two convolutions and a projected residual connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.convolutions(images) + self.shortcut(images))


class ResNet6(nn.Module):
    """The assignment's five main convolutions followed by one linear layer."""

    def __init__(
        self,
        num_channels: int,
        num_classes: int,
        dropout: bool | float = False,
        blocks: int = 1,
        width: float = 1.0,
    ) -> None:
        super().__init__()
        channels = [max(8, round(c * width / 8) * 8) for c in (64, 128, 256)]
        self.stem = nn.Sequential(
            nn.Conv2d(num_channels, channels[0], 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        layers = []
        for cin, cout in zip(channels, channels[1:], strict=False):
            layers.append(ResidualBlock(cin, cout))
            layers.extend(ResidualBlock(cout, cout, stride=1) for _ in range(blocks - 1))
        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(_dropout_probability(dropout))
        self.fc = nn.Linear(channels[-1], num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.blocks(self.stem(images))).flatten(1)
        return self.fc(self.dropout(features))

    def get_classifier(self) -> nn.Linear:
        return self.fc


def get_network(
    arch_name: str,
    num_channels: int,
    num_classes: int,
    pretrained: bool = False,
    dropout: bool | float = False,
    *,
    alpha=1.0,
    beta=1.0,
    gamma=1.0,
    phi=0,
) -> nn.Module:
    """timm adapts spectral inputs and resamples pretrained ViT patches/positions."""
    name = arch_name.lower().replace("-", "").replace("_", "")
    probability = _dropout_probability(dropout)
    if name in ("resnet6", "resnet6scaled"):
        if pretrained:
            raise ValueError("ResNet-6 has no pretrained weights; use pretrained=False.")
        blocks, width, _ = scaling_config(alpha, beta, gamma, phi)
        return ResNet6(num_channels, num_classes, probability, blocks, width)
    kwargs = dict(
        pretrained=pretrained,
        in_chans=num_channels,
        num_classes=num_classes,
        drop_rate=probability,
    )
    if name in ("efficientnetb0", "efficientnetb1", "efficientnetb2"):
        return timm.create_model("efficientnet_" + name[-2:], **kwargs)
    if name == "resnet18":
        return timm.create_model("resnet18", **kwargs)
    if name == "vittiny":
        return timm.create_model("vit_tiny_patch16_224", img_size=112, patch_size=8, **kwargs)
    raise ValueError(f"Unknown architecture {arch_name!r}; choose ResNet18, ResNet-6, or ViT-Tiny.")


def scaling_config(alpha=1.0, beta=1.0, gamma=1.0, phi=0):
    """Round depth upward and resolution to pixels; widths round to eight channels."""
    if (
        phi < 0
        or int(phi) != phi
        or any(not math.isfinite(v) or v < 1 for v in (alpha, beta, gamma))
    ):
        raise ValueError("Scaling requires finite coefficients >= 1 and integer phi >= 0")
    return math.ceil(alpha**phi), beta**phi, round(64 * gamma**phi)
