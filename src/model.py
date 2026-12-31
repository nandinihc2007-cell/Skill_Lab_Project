"""
Multi-Scale ResNet-50 architecture for Food Attribute Classification.

Supports two feature-extraction modes controlled by config.yaml:
- Multi-Scale (model.multi_scale.enabled = True):
    Concatenates GAP-pooled features from layer2 (512), layer3 (1024),
    and layer4 (2048) -> 3584-dimensional representation.
- Single-Scale (model.multi_scale.enabled = False):
    Uses only GAP-pooled features from layer4 -> 2048-dimensional representation.

Both modes feed two MLP classification heads returning raw logits:
    (cuisine_logits, flavour_logits)
"""

from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


# Output channel counts for ResNet-50 bottleneck stages.
_RESNET50_STAGE_CHANNELS = {
    "layer2": 512,
    "layer3": 1024,
    "layer4": 2048,
}

# Early backbone stages frozen by default for transfer learning.
_DEFAULT_FREEZE_LAYERS: Tuple[str, ...] = ("conv1", "bn1", "layer1")


def _build_mlp_head(
    in_features: int,
    hidden_dim: int,
    num_classes: int,
    dropout: float,
) -> nn.Sequential:
    """Create a two-layer MLP classification head outputting raw logits."""
    return nn.Sequential(
        nn.Linear(in_features, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, num_classes),
    )


class FoodAttributeClassifier(nn.Module):
    """
    ResNet-50 dual-head classifier for food cuisine and flavour attributes.

    Args:
        config: Project configuration mapping loaded from ``config.yaml``.
            Expected keys (with safe defaults when omitted):
            - ``model.backbone`` (str): Must be ``"resnet50"`` (default ``"resnet50"``).
            - ``model.num_cuisines`` (int): Cuisine classes (default ``8``).
            - ``model.num_flavours`` (int): Flavour classes (default ``5``).
            - ``model.multi_scale.enabled`` (bool): Enable multi-scale fusion
              across ``layer2``, ``layer3``, and ``layer4`` (default ``True``).
            - ``model.pretrained`` (bool): Load ImageNet weights (default ``True``).
            - ``model.hidden_dim`` (int): Hidden layer size for MLP heads (default ``512``).
            - ``model.dropout`` (float): Dropout probability for MLP heads (default ``0.3``).
            - ``model.freeze_layers`` (Sequence[str]): Backbone attribute names to
              freeze (default ``("conv1", "bn1", "layer1")``).
        num_dishes: Optional compatibility argument accepted for callers such
            as ``src/inference.py``. Stored on the instance without adding a
            third dish head, keeping the two-head training architecture intact.
        num_cuisines: Optional override for ``model.num_cuisines``.
        num_flavours: Optional override for ``model.num_flavours``.
        multi_scale: Optional override for ``model.multi_scale.enabled``.
        pretrained: Optional override for ``model.pretrained``.
    """

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        *,
        num_dishes: Optional[int] = None,
        num_cuisines: Optional[int] = None,
        num_flavours: Optional[int] = None,
        multi_scale: Optional[bool] = None,
        pretrained: Optional[bool] = None,
    ) -> None:
        super().__init__()

        cfg = config or {}
        model_cfg = cfg.get("model", {}) if isinstance(cfg, Mapping) else {}
        multi_scale_cfg = model_cfg.get("multi_scale", {}) if isinstance(model_cfg, Mapping) else {}

        backbone_name = str(model_cfg.get("backbone", "resnet50")).lower()
        if backbone_name != "resnet50":
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Expected 'resnet50'."
            )

        self.backbone_name: str = backbone_name
        self.num_dishes: Optional[int] = int(num_dishes) if num_dishes is not None else None
        self.num_cuisines: int = int(
            num_cuisines if num_cuisines is not None else model_cfg.get("num_cuisines", 8)
        )
        self.num_flavours: int = int(
            num_flavours if num_flavours is not None else model_cfg.get("num_flavours", 5)
        )
        self.multi_scale_enabled: bool = bool(
            multi_scale
            if multi_scale is not None
            else multi_scale_cfg.get("enabled", True)
        )
        self.pretrained: bool = bool(
            pretrained if pretrained is not None else model_cfg.get("pretrained", True)
        )
        self.hidden_dim: int = int(model_cfg.get("hidden_dim", 512))
        self.dropout: float = float(model_cfg.get("dropout", 0.3))

        freeze_layers_cfg: Sequence[str] = model_cfg.get(
            "freeze_layers", _DEFAULT_FREEZE_LAYERS
        )
        self.frozen_layer_names: Tuple[str, ...] = tuple(freeze_layers_cfg)

        if self.num_cuisines <= 0 or self.num_flavours <= 0:
            raise ValueError("num_cuisines and num_flavours must be positive integers.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must satisfy 0.0 <= dropout < 1.0.")

        # Load ResNet-50 backbone without the original 1000-class fc layer.
        weights = ResNet50_Weights.DEFAULT if self.pretrained else None
        backbone = resnet50(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Global Average Pooling collapses each spatial feature map to (B, C, 1, 1).
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze early backbone layers so AdamW in train.py skips their parameters.
        self._freeze_layers(self.frozen_layer_names)

        # Compute fused feature dimension based on selected mode.
        if self.multi_scale_enabled:
            self.feature_dim: int = (
                _RESNET50_STAGE_CHANNELS["layer2"]
                + _RESNET50_STAGE_CHANNELS["layer3"]
                + _RESNET50_STAGE_CHANNELS["layer4"]
            )  # 512 + 1024 + 2048 = 3584
        else:
            self.feature_dim = _RESNET50_STAGE_CHANNELS["layer4"]  # 2048

        # Two independent MLP classification heads returning raw logits.
        self.cuisine_head = _build_mlp_head(
            in_features=self.feature_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_cuisines,
            dropout=self.dropout,
        )
        self.flavour_head = _build_mlp_head(
            in_features=self.feature_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_flavours,
            dropout=self.dropout,
        )

    def _freeze_layers(self, layer_names: Sequence[str]) -> None:
        """Disable gradient computation for the specified backbone modules."""
        for name in layer_names:
            module = getattr(self, name, None)
            if module is None:
                raise ValueError(f"Cannot freeze unknown layer '{name}'.")
            for param in module.parameters():
                param.requires_grad = False

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run the ResNet-50 stem/stages and return pooled feature vector."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        feat2 = self.layer2(x)
        feat3 = self.layer3(feat2)
        feat4 = self.layer4(feat3)

        if self.multi_scale_enabled:
            pooled2 = torch.flatten(self.gap(feat2), 1)
            pooled3 = torch.flatten(self.gap(feat3), 1)
            pooled4 = torch.flatten(self.gap(feat4), 1)
            return torch.cat([pooled2, pooled3, pooled4], dim=1)

        return torch.flatten(self.gap(feat4), 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning raw logits for cuisine and flavour heads.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Tuple ``(cuisine_logits, flavour_logits)`` with shapes
            ``(B, num_cuisines)`` and ``(B, num_flavours)``.
            No softmax or sigmoid is applied.
        """
        features = self.extract_features(x)
        cuisine_logits = self.cuisine_head(features)
        flavour_logits = self.flavour_head(features)
        return cuisine_logits, flavour_logits
