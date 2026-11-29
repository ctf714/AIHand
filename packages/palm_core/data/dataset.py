"""Synchronized PyTorch Dataset using Albumentations for canonical Palm ROI training."""

from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(img_size: int = 512) -> A.Compose:
    """Strong realistic augmentations applied strictly identically to image and mask."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.06, 0.06),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_REPLICATE,
                p=0.8,
            ),
            A.ElasticTransform(alpha=25.0, sigma=6.0, p=0.25),
            # Photometric augmentations to bridge white-bg PLSU -> real phone photos
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=20, val_shift_limit=20, p=0.5),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussNoise(std_range=(0.01, 0.04), p=1.0),
                ],
                p=0.35,
            ),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.25),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_val_transform(img_size: int = 512) -> A.Compose:
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PalmROIDataset(Dataset):
    """Canonical Palm ROI image + binary mask dataset."""

    def __init__(
        self,
        processed_dir: Path,
        split: str = "train",
        img_size: int = 512,
        augment: bool | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        meta_path = self.processed_dir / "splits.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Processed dataset split file not found: {meta_path}. "
                "Run preprocess_plsu.py first."
            )
        splits = json.loads(meta_path.read_text(encoding="utf-8"))
        if split not in splits:
            raise ValueError(f"Unknown split '{split}'. Expected one of {list(splits.keys())}")

        self.samples: list[str] = splits[split]
        self.img_dir = self.processed_dir / "images"
        self.mask_dir = self.processed_dir / "masks"
        use_aug = (split == "train") if augment is None else augment
        self.transform = build_train_transform(img_size) if use_aug else build_val_transform(img_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.samples[idx]
        img_bgr = cv2.imread(str(self.img_dir / f"{stem}.jpg"))
        mask = cv2.imread(str(self.mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or mask is None:
            raise FileNotFoundError(f"Missing ROI image or mask for sample '{stem}'")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_bin = (mask >= 80).astype(np.uint8)

        augmented = self.transform(image=img_rgb, mask=mask_bin)
        img_t = torch.from_numpy(augmented["image"]).permute(2, 0, 1).float()
        mask_t = torch.from_numpy((augmented["mask"] > 0).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t


def create_dataloaders(
    processed_dir: Path,
    batch_size: int = 8,
    img_size: int = 512,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = PalmROIDataset(processed_dir, split="train", img_size=img_size, augment=True)
    val_ds = PalmROIDataset(processed_dir, split="val", img_size=img_size, augment=False)
    test_ds = PalmROIDataset(processed_dir, split="test", img_size=img_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, test_loader
