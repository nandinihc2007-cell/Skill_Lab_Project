from typing import Any

import torch
import torch.nn as nn
from torchvision import models

from src.attribute_map import CUISINES, FLAVOURS


class MultiScaleFusion(nn.Module):
    """Combines local, mid-range pooled, and global pooled feature maps."""

    def __init__(self, in_channels: int, proj_channels: int = 256) -> None:
        super().__init__()
        self.branch_local = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.SiLU(inplace=True),
        )
        self.branch_context = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.SiLU(inplace=True),
        )
        self.branch_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_channels = proj_channels * 3

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        local_feat = self.pool(self.branch_local(feat_map)).flatten(1)
        context_feat = self.pool(self.branch_context(feat_map)).flatten(1)
        global_size = feat_map.shape[-2:]
        global_map = self.branch_global(feat_map).expand(-1, -1, *global_size)
        global_feat = self.pool(global_map).flatten(1)
        return torch.cat([local_feat, context_feat, global_feat], dim=1)


class FoodAttributeClassifier(nn.Module):
    """ResNet-50 multi-head classifier returning (cuisine_logits, flavour_logits)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = config.get("model", {})
        pretrained = bool(model_cfg.get("pretrained", True))
        dropout = float(model_cfg.get("dropout", 0.3))
        ms_cfg = model_cfg.get("multi_scale", {})
        self.multi_scale_enabled = bool(ms_cfg.get("enabled", False))
        proj_channels = int(ms_cfg.get("proj_channels", 256))

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        in_channels = backbone.fc.in_features

        if self.multi_scale_enabled:
            self.fusion = MultiScaleFusion(in_channels, proj_channels=proj_channels)
            feat_dim = self.fusion.out_channels
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = in_channels

        self.drop = nn.Dropout(p=dropout)
        self.cuisine_head = nn.Linear(feat_dim, len(CUISINES))
        self.flavour_head = nn.Linear(feat_dim, len(FLAVOURS))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_map = self.stem(x)
        if self.multi_scale_enabled:
            features = self.fusion(feat_map)
        else:
            features = self.pool(feat_map).flatten(1)
        features = self.drop(features)
        return self.cuisine_head(features), self.flavour_head(features)