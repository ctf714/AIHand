"""Training, evaluation, ONNX export, and visual QC for ResNet34-UNet."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

from palm_core.config.settings import PROJECT_ROOT
from palm_core.data.dataset import IMAGENET_MEAN, IMAGENET_STD, create_dataloaders
from palm_core.models.losses import PalmLineLoss, compute_seg_metrics
from palm_core.models.seg_net import ResNet34UNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    arr = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    tp = fp = fn = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        probs = torch.sigmoid(logits.float())
        preds = (probs >= 0.5).float()
        t = (masks.float() >= 0.5).float()
        tp += (preds * t).sum().item()
        fp += (preds * (1.0 - t)).sum().item()
        fn += ((1.0 - preds) * t).sum().item()

    eps = 1e-6
    return {
        "loss": total_loss / max(total_samples, 1),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "f1": (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
    }


@torch.no_grad()
def save_prediction_preview(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    out_path: Path,
    max_samples: int = 6,
) -> None:
    """Save side-by-side [ROI | GT | Prob Heatmap | Overlay(GT=green, Pred=red)] preview."""
    model.eval()
    rows = []
    for images, masks in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        masks_np = masks.numpy()

        for i in range(images.size(0)):
            if len(rows) >= max_samples:
                break
            roi_bgr = _denormalize(images[i])
            gt = (masks_np[i, 0] > 0.5).astype(np.uint8) * 255
            prob = probs[i, 0]
            pred = (prob >= 0.5).astype(np.uint8) * 255

            gt_bgr = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
            heat = cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)

            overlay = roi_bgr.copy()
            overlay[gt > 0] = (0, 220, 0)       # GT green
            overlay[pred > 0] = (0, 60, 255)    # Pred red
            both = (gt > 0) & (pred > 0)
            overlay[both] = (0, 255, 255)       # Overlap yellow

            sz = (256, 256)
            row = np.hstack([
                cv2.resize(roi_bgr, sz),
                cv2.resize(gt_bgr, sz),
                cv2.resize(heat, sz),
                cv2.resize(overlay, sz),
            ])
            rows.append(row)
        if len(rows) >= max_samples:
            break

    if rows:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), np.vstack(rows))


def export_to_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    img_size: int = 512,
) -> None:
    """Export trained model (logits output) to clean ONNX format."""
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )


def train(
    data_dir: Path,
    checkpoint_path: Path,
    onnx_path: Path,
    config_path: Path,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
) -> dict[str, object]:
    os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    img_size = int(cfg.get("img_size", 512))
    batch_size = int(batch_size_override or cfg.get("batch_size", 8))
    num_workers = int(cfg.get("num_workers", 2))
    epochs = int(epochs_override or cfg.get("epochs", 40))
    lr = float(cfg.get("lr", 4e-4))
    min_lr = float(cfg.get("min_lr", 1e-5))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    warmup_epochs = int(cfg.get("warmup_epochs", 3))
    patience = int(cfg.get("patience", 10))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}, Epochs: {epochs}, Batch: {batch_size}, ImgSize: {img_size}")

    train_loader, val_loader, test_loader = create_dataloaders(
        processed_dir=data_dir,
        batch_size=batch_size,
        img_size=img_size,
        num_workers=num_workers,
    )
    print(
        f"[Train] Dataset sizes -> train: {len(train_loader.dataset)}, "
        f"val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}"
    )

    model = ResNet34UNet(out_channels=1, pretrained=True).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Train] ResNet34UNet params: {params_m:.2f}M")

    loss_cfg = cfg.get("loss", {})
    criterion = PalmLineLoss(
        bce_weight=float(loss_cfg.get("bce_weight", 0.25)),
        dice_weight=float(loss_cfg.get("dice_weight", 0.50)),
        cldice_weight=float(loss_cfg.get("cldice_weight", 0.25)),
        pos_weight=float(loss_cfg.get("pos_weight", 6.0)),
        skel_iters=int(loss_cfg.get("skel_iters", 5)),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(warmup_epochs, 1))
        progress = (epoch_idx - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float((min_lr / lr) + (1.0 - min_lr / lr) * cosine)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_csv = checkpoint_path.parent / "train_history.csv"

    best_f1 = -1.0
    best_val: dict[str, float] = {}
    no_improve = 0
    history_rows: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = images.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_n += bs

        scheduler.step()
        train_loss = train_loss_sum / max(train_n, 1)
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_iou": round(val_metrics["iou"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "val_precision": round(val_metrics["precision"], 4),
            "val_recall": round(val_metrics["recall"], 4),
            "lr": round(cur_lr, 6),
            "sec": round(elapsed, 1),
        }
        history_rows.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_iou={row['val_iou']:.4f} "
            f"val_f1={row['val_f1']:.4f} (P={row['val_precision']:.3f}, R={row['val_recall']:.3f}) "
            f"lr={cur_lr:.6f} ({elapsed:.1f}s)",
            flush=True,
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_val = val_metrics
            no_improve = 0
            tmp_ckpt = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "img_size": img_size,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[Train] Early stopping triggered at epoch {epoch} (best val_f1={best_f1:.4f})")
                break

    with log_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    # Reload best weights and evaluate on held-out test set
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"[Test] Best epoch={ckpt['epoch']} | test_metrics={json.dumps({k: round(v, 4) for k, v in test_metrics.items()})}")

    preview_path = PROJECT_ROOT / "artifacts" / "debug" / "test_seg_preview.jpg"
    save_prediction_preview(model, test_loader, device, preview_path, max_samples=6)

    # Export ONNX
    export_to_onnx(model, onnx_path, img_size=img_size)
    pt_mb = checkpoint_path.stat().st_size / (1024 * 1024)
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[Export] Checkpoint={pt_mb:.1f} MB, ONNX={onnx_mb:.1f} MB -> {onnx_path}")

    report = {
        "best_epoch": int(ckpt["epoch"]),
        "params_m": round(params_m, 2),
        "checkpoint_mb": round(pt_mb, 2),
        "onnx_mb": round(onnx_mb, 2),
        "val_metrics": {k: round(v, 4) for k, v in best_val.items()},
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
    }
    (checkpoint_path.parent / "eval_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AIHand v2 ResNet34-UNet segmentation model.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "plsu_roi")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "checkpoints" / "palm_seg_best.pt",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "models" / "palm_seg_best.onnx",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "packages" / "palm_core" / "config" / "train_default.yaml",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        onnx_path=args.onnx,
        config_path=args.config,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
    )


if __name__ == "__main__":
    main()
