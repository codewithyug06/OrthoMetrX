"""
Loss function for medial-meniscus segmentation.

Why not plain BCEWithLogitsLoss alone: medial meniscus occupies a tiny
fraction of even a positive slice's pixels (measured across this project's
10 volumes: total medial-meniscus voxels per volume range ~11k-56k against
512*512*160=~42M voxels per volume, well under 0.15% even ignoring the
slices with zero meniscus). Plain BCE, which weights every pixel equally,
lets a trivial "predict background everywhere" solution reach very low
loss -- it needs to be paired with an overlap-based term that specifically
rewards getting the small positive region right.

Why Dice+BCE rather than Dice+Focal/Tversky: Tversky/Focal losses add
extra hyperparameters (alpha/beta or gamma) that need tuning per-dataset to
outperform simpler alternatives, and with only 10 volumes to validate
against, tuning an extra hyperparameter risks overfitting the *loss
function choice itself* to this small validation set. Dice+BCE is the
standard, well-validated default for small-structure medical segmentation
(this is also what the project's existing nnU-Net model family uses) and
has no extra knobs beyond the two loss weights below, which are kept at a
simple 1:1 rather than tuned, for the same reason.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.reshape(probs.shape[0], -1)
        target_flat = target.reshape(target.shape[0], -1)
        intersection = (probs_flat * target_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """Combined loss with components printed on every call (via
    last_components) so training logs show exactly what's driving the
    total, per the project's transparency convention."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0):
        super().__init__()
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.last_components = {}

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice_loss = self.dice(logits, target)
        bce_loss = self.bce(logits, target)
        total = self.dice_weight * dice_loss + self.bce_weight * bce_loss
        self.last_components = {
            "dice_loss": dice_loss.item(),
            "bce_loss": bce_loss.item(),
            "total_loss": total.item(),
        }
        return total
