"""
Post-training evaluation: turns train.py's saved training_results.json and
model checkpoint into the visualizations and metrics files this project's
spec requires under results/.

Deliberately does NOT recompute CV metrics from scratch (train.py already
computed real per-volume metrics on genuinely held-out folds and saved
them) -- this script's job is reporting/visualizing those existing numbers
and generating qualitative outputs (overlays, error maps) from the
deployment checkpoint on its own held-out validation volumes, not
re-deriving numbers that already exist.
"""
import csv
import json
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
import dataset
import measurement
import model as model_module
from train import predict_volume

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_results() -> dict:
    path = os.path.join(config.RESULTS_DIR, "training_results.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- run train.py first.")
    with open(path) as f:
        return json.load(f)


def plot_training_curves(results: dict) -> None:
    """One figure with 3 panels (loss, Dice, per the spec's 'training loss
    curve / validation loss curve / training Dice curve / validation Dice
    curve / IoU curve' -- IoU is per-volume-only in this project, not
    tracked per-epoch, since it isn't part of the per-batch slice-level
    loss/metric loop; see plot_iou_bar for the per-volume IoU report
    instead), one line per fold so fold-to-fold variance is visible rather
    than hidden by averaging.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for fh in results["fold_histories"]:
        epochs = [h["epoch"] for h in fh["history"]]
        train_loss = [h["train_loss"] for h in fh["history"]]
        val_loss = [h["val_loss"] for h in fh["history"]]
        val_dice = [h["val_dice"] for h in fh["history"]]
        label = f"fold {fh['fold']}"
        axes[0].plot(epochs, train_loss, linestyle="--", alpha=0.7, label=f"{label} train")
        axes[0].plot(epochs, val_loss, linestyle="-", alpha=0.9, label=f"{label} val")
        axes[1].plot(epochs, val_dice, label=label)

    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("Dice+BCE loss")
    axes[0].set_title("Training / validation loss (all folds)")
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("slice-level validation Dice")
    axes[1].set_title("Validation Dice per epoch (all folds)")
    axes[1].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "training_history.png"), dpi=150)
    plt.close(fig)
    logger.info("Saved training_history.png")

    # Separate, spec-named dice_curve.png / iou_curve.png: dice_curve.png is
    # the per-epoch validation Dice already shown above (dedicated file, not
    # just a panel); iou_curve.png is per-volume final IoU (the real,
    # fully-held-out metric, not a per-epoch proxy).
    fig, ax = plt.subplots(figsize=(7, 5))
    for fh in results["fold_histories"]:
        epochs = [h["epoch"] for h in fh["history"]]
        val_dice = [h["val_dice"] for h in fh["history"]]
        ax.plot(epochs, val_dice, label=f"fold {fh['fold']}")
    ax.set_xlabel("epoch"); ax.set_ylabel("slice-level validation Dice")
    ax.set_title("Validation Dice curve"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "dice_curve.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    rows = results["per_volume_results"]
    subjects = [r["subject"] for r in rows]
    ious = [r["iou"] for r in rows]
    ax.bar(subjects, ious)
    ax.set_ylabel("IoU (full 3D volume, held-out fold)")
    ax.set_title("Per-volume final IoU (each volume evaluated once, as its fold's held-out case)")
    ax.set_ylim(0, 1)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "iou_curve.png"), dpi=150)
    plt.close(fig)
    logger.info("Saved dice_curve.png and iou_curve.png")


def export_metrics_tables(results: dict) -> None:
    rows = results["per_volume_results"]
    fieldnames = ["subject", "fold", "dice", "iou", "precision", "recall",
                  "specificity", "hd95_mm", "volume_diff_mm3", "tp", "fp", "fn", "tn"]
    csv_path = os.path.join(config.RESULTS_DIR, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})
    logger.info(f"Saved {csv_path}")

    json_path = os.path.join(config.RESULTS_DIR, "metrics.json")
    with open(json_path, "w") as f:
        json.dump({"cv_summary": results["cv_summary"], "per_volume": rows}, f, indent=2)
    logger.info(f"Saved {json_path}")


def _to_uint8(img01: np.ndarray) -> np.ndarray:
    return (np.clip(img01, 0, 1) * 255).astype(np.uint8)


def generate_overlays_and_error_maps(results: dict, device: torch.device, n_examples: int = 2) -> None:
    """Loads the deployed checkpoint, runs it on its OWN held-out validation
    volumes (genuinely unseen by that checkpoint during training), and saves
    MRI | Ground Truth | Prediction | Overlay panels plus an error map for
    the most meniscus-rich slice of each of `n_examples` volumes."""
    ckpt_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    if not os.path.exists(ckpt_path):
        logger.warning(f"{ckpt_path} not found -- skipping overlays/error maps")
        return
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = model_module.build_model().to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()

    val_subjects = ckpt["validated_on_subjects"]
    files = [f for f in dataset.list_subject_files() if dataset.subject_id(f) in val_subjects]

    for i, f in enumerate(files[:n_examples]):
        subj = dataset.subject_id(f)
        echo1_norm, gt_mask = dataset.preprocess_and_cache(f)
        pred_mask = measurement.clean_mask(predict_volume(m, echo1_norm, device))

        # Representative slice: the one with the most ground-truth medial
        # meniscus, so the qualitative figure actually shows the structure
        # rather than an empty slice.
        gt_counts = gt_mask.sum(axis=(0, 1))
        z = int(np.argmax(gt_counts))

        mri_slice = _to_uint8(echo1_norm[:, :, z])
        gt_slice = gt_mask[:, :, z]
        pred_slice = pred_mask[:, :, z]

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(mri_slice, cmap="gray"); axes[0].set_title(f"{subj} MRI (slice {z})")
        axes[1].imshow(mri_slice, cmap="gray")
        axes[1].imshow(np.ma.masked_where(~gt_slice, gt_slice), cmap="autumn", alpha=0.6)
        axes[1].set_title("Ground truth (medial meniscus)")
        axes[2].imshow(mri_slice, cmap="gray")
        axes[2].imshow(np.ma.masked_where(~pred_slice, pred_slice), cmap="cool", alpha=0.6)
        axes[2].set_title("Prediction")
        axes[3].imshow(mri_slice, cmap="gray")
        axes[3].imshow(np.ma.masked_where(~gt_slice, gt_slice), cmap="autumn", alpha=0.5)
        axes[3].imshow(np.ma.masked_where(~pred_slice, pred_slice), cmap="cool", alpha=0.5)
        axes[3].set_title("GT (red) + Prediction (blue) overlay")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        overlay_path = os.path.join(config.RESULTS_DIR, f"test_overlay_{i+1:02d}.png")
        fig.savefig(overlay_path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {overlay_path} (subject={subj}, slice={z})")

        # Error map: TP=green, FP=red (over-segmentation), FN=blue (missed
        # tissue) -- distinguishing FP from FN, not just "wrong", is the
        # actionable part of an error map.
        tp = gt_slice & pred_slice
        fp = pred_slice & ~gt_slice
        fn = gt_slice & ~pred_slice
        error_rgb = np.zeros((*mri_slice.shape, 3), dtype=np.uint8)
        base = np.stack([mri_slice] * 3, axis=-1)
        error_rgb[:] = base
        error_rgb[tp] = [0, 255, 0]
        error_rgb[fp] = [255, 0, 0]
        error_rgb[fn] = [0, 0, 255]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(error_rgb)
        ax.set_title(f"{subj} error map: TP green / FP red / FN blue")
        ax.axis("off")
        fig.tight_layout()
        error_path = os.path.join(config.RESULTS_DIR, f"error_map_{i+1:02d}.png")
        fig.savefig(error_path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {error_path}")


def main():
    results = load_results()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=== Cross-validation summary (from train.py, real held-out volumes) ===")
    for name, s in results["cv_summary"].items():
        logger.info(f"{name}: {s['mean']:.4f} +/- {s['std']:.4f} (n={s['n']})")

    plot_training_curves(results)
    export_metrics_tables(results)
    generate_overlays_and_error_maps(results, device, n_examples=2)
    logger.info(f"All evaluation outputs written to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
