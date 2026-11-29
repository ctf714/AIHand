"""Loss functions and metrics tailored for thin curvilinear palm lines.

Combines:
- BCEWithLogitsLoss (with positive class weight for class imbalance)
- Soft Dice Loss (region overlap)
- Soft clDice Loss (topology / centerline continuity, Shit et al., CVPR 2021)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), stride=(1, 1), padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), stride=(1, 1), padding=(1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iterations: int = 5) -> torch.Tensor:
    """Differentiable morphological skeletonization approximation."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(iterations):
        cur = _soft_erode(cur)
        opened = _soft_open(cur)
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class PalmLineLoss(nn.Module):
    """Combined BCE + Soft Dice + Soft clDice loss operating on raw logits."""

    def __init__(
        self,
        bce_weight: float = 0.25,
        dice_weight: float = 0.50,
        cldice_weight: float = 0.25,
        pos_weight: float = 6.0,
        skel_iters: int = 5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight
        self.skel_iters = skel_iters
        self.smooth = smooth
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute losses in fp32 for stability under AMP
        logits_f = logits.float()
        targets_f = targets.float()

        bce = F.binary_cross_entropy_with_logits(
            logits_f, targets_f, pos_weight=self.pos_weight.to(logits_f.device)
        )

        probs = torch.sigmoid(logits_f)
        dims = (1, 2, 3)
        inter = (probs * targets_f).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (denom + self.smooth)).mean()

        if self.cldice_weight > 0:
            skel_pred = soft_skeletonize(probs, self.skel_iters)
            skel_true = soft_skeletonize(targets_f, self.skel_iters)
            tprec = ((skel_pred * targets_f).sum(dim=dims) + self.smooth) / (
                skel_pred.sum(dim=dims) + self.smooth
            )
            tsens = ((skel_true * probs).sum(dim=dims) + self.smooth) / (
                skel_true.sum(dim=dims) + self.smooth
            )
            cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)
            cldice_loss = 1.0 - cl_dice.mean()
        else:
            cldice_loss = torch.zeros((), device=logits_f.device)

        return (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
            + self.cldice_weight * cldice_loss
        )


@torch.no_grad()
def compute_seg_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute batch binary segmentation metrics (IoU, F1/Dice, Precision, Recall)."""
    probs = torch.sigmoid(logits.float())
    preds = (probs >= threshold).float()
    t = (targets.float() >= 0.5).float()

    tp = (preds * t).sum().item()
    fp = (preds * (1.0 - t)).sum().item()
    fn = ((1.0 - preds) * t).sum().item()

    eps = 1e-6
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)

    return {
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }
