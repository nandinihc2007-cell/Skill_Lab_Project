"""
Food-101 dataset wrapper and PyTorch DataLoaders for Member 1.

Batch contract (matches src/train.py):
    batch_images["img_base"] -> float tensor [B, 3, image_size, image_size]
    cuisine_labels           -> long tensor [B]
    flavour_labels           -> long tensor [B]

This implementation uses one primary flavour label per dish to match the
current training loop's CrossEntropyLoss. If the team switches to multi-label
flavours, update train.py to use BCEWithLogitsLoss and multi-hot targets too.
"""

from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import yaml

from src.attribute_map import (
    CUISINE_TO_IDX,
    DISH_TO_CUISINE,
    DISH_TO_FLAVOUR,
    FLAVOUR_TO_IDX,
)


class FoodAttributeDataset(Dataset):
    """Wrap torchvision Food101 and attach project-defined cuisine/flavour labels."""

    def __init__(
        self,
        root: str = "./data",
        split: str = "train",
        transform: Optional[Any] = None,
        download: bool = False,
        base_dataset: Optional[Dataset] = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split must be either 'train' or 'test'")

        self.split = split
        self.transform = transform
        self.base_dataset = base_dataset or datasets.Food101(
            root=root, split=split, download=download
        )

        # torchvision Food101 exposes class names in the same order as labels.
        self.classes = list(getattr(self.base_dataset, "classes", []))
        if not self.classes:
            raise RuntimeError(
                "Food-101 class names were not found. Check torchvision dataset installation."
            )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        image, dish_target = self.base_dataset[index]

        if isinstance(dish_target, torch.Tensor):
            dish_target = int(dish_target.item())
        dish_name = self.classes[int(dish_target)]

        if self.transform is not None:
            image = self.transform(image)

        cuisine_name = DISH_TO_CUISINE[dish_name]
        flavour_name = DISH_TO_FLAVOUR[dish_name]

        cuisine_target = CUISINE_TO_IDX[cuisine_name]
        flavour_target = FLAVOUR_TO_IDX[flavour_name]

        # train.py reads batch_imgs["img_base"].
        return (
            {"img_base": image},
            torch.tensor(cuisine_target, dtype=torch.long),
            torch.tensor(flavour_target, dtype=torch.long),
        )


def _build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(
                brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return train_transform, eval_transform


def _apply_strided_sampling(dataset: Dataset, stride: int, offset: int = 0):
    """Return every `stride`-th sample; stride=1 keeps the full dataset."""
    if stride < 1:
        raise ValueError("sampling.stride must be >= 1")
    if offset < 0 or offset >= stride:
        raise ValueError("sampling.offset must satisfy 0 <= offset < stride")
    if stride == 1:
        return dataset
    indices = list(range(offset, len(dataset), stride))
    if not indices:
        raise ValueError("Strided sampling produced an empty dataset.")
    return Subset(dataset, indices)


def get_dataloaders(config_path: str = "config.yaml"):
    """Create train/validation DataLoaders and return (train_loader, val_loader, config)."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_file.resolve()}. "
            "Run training from the repository root or pass the correct config path."
        )

    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    sampling_cfg = config.get("sampling", {})

    root = data_cfg.get("root", "./data")
    image_size = int(data_cfg.get("image_size", 224))
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 2))
    download = bool(data_cfg.get("download", True))
    pin_memory = torch.cuda.is_available()

    train_transform, eval_transform = _build_transforms(image_size)

    train_dataset = FoodAttributeDataset(
        root=root, split="train", transform=train_transform, download=download
    )
    val_dataset = FoodAttributeDataset(
        root=root, split="test", transform=eval_transform, download=download
    )

    stride = int(sampling_cfg.get("stride", 1))
    offset = int(sampling_cfg.get("offset", 0))
    train_dataset = _apply_strided_sampling(train_dataset, stride, offset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader, config
