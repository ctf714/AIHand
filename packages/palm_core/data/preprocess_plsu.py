"""Batch preprocess raw PLSU dataset into canonical MediaPipe-aligned Palm ROIs.

Reads data/raw/plsu/{img, Mask}, runs MediaPipe HandAligner on each image, warps both
image and binary mask into canonical 512x512 upright thumb-on-left Palm ROI, saves
train/val/test splits (75/15/10), and writes a visual QC contact sheet.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from palm_core.config.settings import PROJECT_ROOT
from palm_core.pipeline.aligner import HandAligner


def _save_preview_grid(
    out_path: Path,
    img_dir: Path,
    mask_dir: Path,
    stems: list[str],
    landmarks_map: dict[str, list[list[float]]],
    count: int = 9,
) -> None:
    chosen = stems[:count]
    tiles = []
    for stem in chosen:
        img = cv2.imread(str(img_dir / f"{stem}.jpg"))
        mask = cv2.imread(str(mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        vis = img.copy()
        vis[mask >= 80] = (0, 255, 80)  # overlay GT lines in bright green
        for pt in landmarks_map.get(stem, []):
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (0, 80, 255), -1)
        cv2.putText(
            vis,
            stem,
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )
        tiles.append(cv2.resize(vis, (256, 256)))

    if not tiles:
        return
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((256, 256, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def preprocess_plsu(
    raw_dir: Path,
    out_dir: Path,
    roi_size: int = 512,
    roi_scale: float = 1.65,
    seed: int = 42,
    preview_path: Path | None = None,
) -> dict[str, object]:
    raw_img_dir = raw_dir / "img"
    raw_mask_dir = raw_dir / "Mask"
    out_img_dir = out_dir / "images"
    out_mask_dir = out_dir / "masks"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(raw_img_dir.glob("*.jpg"))
    aligner = HandAligner(roi_size=roi_size, roi_scale=roi_scale, min_detection_confidence=0.25)

    succeeded: list[str] = []
    failed: list[str] = []
    landmarks_map: dict[str, list[list[float]]] = {}
    fg_ratios: list[float] = []
    handedness_counts = {"Left": 0, "Right": 0}

    try:
        for img_path in tqdm(img_files, desc="Aligning PLSU with MediaPipe"):
            stem = img_path.stem
            mask_path = raw_mask_dir / f"{stem}.png"
            if not mask_path.exists():
                failed.append(f"{stem}:missing_mask")
                continue

            img_bgr = cv2.imread(str(img_path))
            mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or mask_raw is None:
                failed.append(f"{stem}:unreadable")
                continue

            alignment = aligner.detect_and_align(img_bgr, canonical_flip=True)
            if alignment is None:
                failed.append(f"{stem}:no_hand")
                continue

            roi_mask_soft = aligner.warp_mask(mask_raw, alignment)
            roi_mask_bin = ((roi_mask_soft >= 64).astype(np.uint8)) * 255
            fg_ratio = float((roi_mask_bin > 0).mean())

            # Filter out broken samples where mask fell outside ROI
            if fg_ratio < 0.002:
                failed.append(f"{stem}:empty_roi_mask")
                continue

            cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), alignment.roi_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out_mask_dir / f"{stem}.png"), roi_mask_bin)

            succeeded.append(stem)
            fg_ratios.append(fg_ratio)
            handedness_counts[alignment.handedness] = handedness_counts.get(alignment.handedness, 0) + 1
            landmarks_map[stem] = alignment.landmarks_roi.round(2).tolist()
    finally:
        aligner.close()

    rng = random.Random(seed)
    shuffled = succeeded.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.75)
    n_val = int(n * 0.15)
    splits = {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }

    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out_dir / "landmarks.json").write_text(json.dumps(landmarks_map), encoding="utf-8")

    summary = {
        "total_raw": len(img_files),
        "succeeded": len(succeeded),
        "failed": len(failed),
        "success_rate": round(len(succeeded) / max(len(img_files), 1), 4),
        "mean_fg_ratio": round(float(np.mean(fg_ratios)), 5) if fg_ratios else 0.0,
        "handedness_counts": handedness_counts,
        "splits": {k: len(v) for k, v in splits.items()},
        "failed_examples": failed[:20],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if preview_path is not None:
        _save_preview_grid(preview_path, out_img_dir, out_mask_dir, splits["val"], landmarks_map)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess PLSU dataset with MediaPipe ROI alignment.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "plsu")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "plsu_roi")
    parser.add_argument("--roi-size", type=int, default=512)
    parser.add_argument("--roi-scale", type=float, default=1.65)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--preview",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "debug" / "plsu_roi_preview.jpg",
    )
    args = parser.parse_args()

    summary = preprocess_plsu(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        roi_size=args.roi_size,
        roi_scale=args.roi_scale,
        seed=args.seed,
        preview_path=args.preview,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
