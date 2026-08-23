"""
Segmentation metrics -- computed only from (prediction, ground_truth) pairs,
never fabricated. Every formula here is the standard textbook definition;
none are invented for this project.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def _confusion(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gt).sum())
    tn = int(np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    c = _confusion(pred, gt)
    denom = 2 * c["tp"] + c["fp"] + c["fn"]
    if denom == 0:
        return 1.0  # both empty -- perfect agreement, not undefined
    return 2 * c["tp"] / denom


def iou_score(pred: np.ndarray, gt: np.ndarray) -> float:
    c = _confusion(pred, gt)
    denom = c["tp"] + c["fp"] + c["fn"]
    if denom == 0:
        return 1.0
    return c["tp"] / denom


def precision_score(pred: np.ndarray, gt: np.ndarray) -> float:
    c = _confusion(pred, gt)
    denom = c["tp"] + c["fp"]
    if denom == 0:
        return 1.0 if c["fn"] == 0 else 0.0
    return c["tp"] / denom


def recall_score(pred: np.ndarray, gt: np.ndarray) -> float:
    c = _confusion(pred, gt)
    denom = c["tp"] + c["fn"]
    if denom == 0:
        return 1.0 if c["fp"] == 0 else 0.0
    return c["tp"] / denom


def specificity_score(pred: np.ndarray, gt: np.ndarray) -> float:
    c = _confusion(pred, gt)
    denom = c["tn"] + c["fp"]
    if denom == 0:
        return 1.0
    return c["tn"] / denom


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: tuple) -> float:
    """95th-percentile Hausdorff distance in mm, via distance transforms
    (avoids the O(n*m) cost and memory of an explicit boundary-point
    pairwise distance matrix on a 512x512x160 volume). Returns nan when
    either mask is empty -- HD is undefined without two non-empty
    boundaries, and nan (not 0 or a fabricated large number) is the honest
    representation of that."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("nan")

    dt_gt = distance_transform_edt(~gt, sampling=spacing)
    dt_pred = distance_transform_edt(~pred, sampling=spacing)

    pred_to_gt = dt_gt[pred]
    gt_to_pred = dt_pred[gt]
    all_distances = np.concatenate([pred_to_gt, gt_to_pred])
    return float(np.percentile(all_distances, 95))


def volume_diff_mm3(pred: np.ndarray, gt: np.ndarray, spacing: tuple) -> float:
    """Signed volume difference (pred - gt) in mm^3, not absolute -- sign
    tells over- vs under-segmentation, which matters for interpreting bias."""
    voxel_vol = float(np.prod(spacing))
    return (int(pred.sum()) - int(gt.sum())) * voxel_vol


def compute_all_metrics(pred: np.ndarray, gt: np.ndarray, spacing: tuple = None) -> dict:
    """All metrics for one prediction/ground-truth pair (2D slice or 3D
    volume, whichever is passed in). spacing required for hd95/volume_diff;
    if omitted those are skipped (voxel-count-only metrics still returned)."""
    result = {
        "dice": dice_score(pred, gt),
        "iou": iou_score(pred, gt),
        "precision": precision_score(pred, gt),
        "recall": recall_score(pred, gt),
        "specificity": specificity_score(pred, gt),
    }
    if spacing is not None:
        result["hd95_mm"] = hd95(pred, gt, spacing)
        result["volume_diff_mm3"] = volume_diff_mm3(pred, gt, spacing)
    return result
