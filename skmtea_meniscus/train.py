"""
Training script: 5-fold patient-level cross-validation for medial-meniscus
segmentation, plus selection of a deployable checkpoint.

Why 5-fold CV over one fixed train/val/test split, given only 10 volumes:
a single split leaves the "test" set as just 1-2 volumes -- one unlucky or
easy volume would swing the reported Dice by a large, misleading margin,
with no way to tell from a single split whether that happened. 5-fold CV
evaluates every volume exactly once as held-out data (across all 5 folds,
all 10 volumes serve as validation for exactly one fold), giving a
mean+-std that reflects real across-subject variability rather than one
arbitrary draw -- the project's own explicitly preferred approach at this
data size.

Deployment checkpoint: rather than a 6th from-scratch training run on all
10 volumes (a real extra time cost for a small marginal data increase --
10 vs 8 volumes), the fold with the best slice-level validation Dice is
reused as the deployed checkpoint. Its provenance (trained on 8 of 10
volumes, its own val Dice measured on the 2 it never trained on) is saved
into the checkpoint file itself and must be reported wherever this model's
origin is discussed -- it is not a model trained on "all the data."
"""
import copy
import json
import logging
import os
import random
import time

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

import config
import dataset
import measurement
import metrics
import model as model_module
from losses import DiceBCELoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        d = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {props.total_memory / 1e9:.1f} GB")
    else:
        d = torch.device("cpu")
        logger.info("No CUDA available -- using CPU (will be slow)")
    return d


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_folds(files: list, n_folds: int, seed: int) -> list:
    """Volume-level KFold -- splits the list of files, never touches
    individual slices, so no slice from a validation-fold volume can ever
    appear in that fold's training set."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    files_arr = np.array(files)
    return [(list(files_arr[tr]), list(files_arr[va])) for tr, va in kf.split(files_arr)]


def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler) -> dict:
    model.train()
    totals = {"loss": 0.0, "dice_loss": 0.0, "bce_loss": 0.0}
    n_batches = 0
    for images, targets, _subj, _z in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
            loss = loss_fn(logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        totals["loss"] += loss_fn.last_components["total_loss"]
        totals["dice_loss"] += loss_fn.last_components["dice_loss"]
        totals["bce_loss"] += loss_fn.last_components["bce_loss"]
        n_batches += 1

    return {k: v / n_batches for k, v in totals.items()}


@torch.no_grad()
def validate_slices(model, loader, loss_fn, device) -> dict:
    """Slice-level validation loss + Dice for early stopping / LR
    scheduling -- fast (2D), evaluated on the full unsampled slice set of
    the held-out volumes so it reflects real class balance, but this is
    NOT the final reported metric (that's predict_volume's full 3D
    reconstruction, evaluated once after training via run_fold)."""
    model.eval()
    total_loss = 0.0
    all_pred, all_gt = [], []
    n_batches = 0
    for images, targets, _subj, _z in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
            loss = loss_fn(logits, targets)
        total_loss += loss_fn.last_components["total_loss"]
        n_batches += 1
        probs = torch.sigmoid(logits)
        all_pred.append((probs > 0.5).cpu().numpy())
        all_gt.append((targets > 0.5).cpu().numpy())

    pred_cat = np.concatenate(all_pred, axis=0)
    gt_cat = np.concatenate(all_gt, axis=0)
    return {"loss": total_loss / n_batches, "dice": metrics.dice_score(pred_cat, gt_cat)}


@torch.no_grad()
def predict_volume(model, echo1_norm: np.ndarray, device) -> np.ndarray:
    """Full-volume inference: runs the 2.5D model slice-by-slice over an
    entire volume (batched) and reconstructs a 3D binary prediction mask,
    thresholded at p=0.5."""
    model.eval()
    Z = echo1_norm.shape[-1]
    pred_vol = np.zeros(echo1_norm.shape, dtype=bool)
    batch_size = config.BATCH_SIZE
    for start in range(0, Z, batch_size):
        end = min(start + batch_size, Z)
        batch = []
        for z in range(start, end):
            z_prev = max(z - 1, 0)
            z_next = min(z + 1, Z - 1)
            stack = np.stack(
                [echo1_norm[:, :, z_prev], echo1_norm[:, :, z], echo1_norm[:, :, z_next]], axis=0
            ).astype(np.float32)
            batch.append(stack)
        batch_t = torch.from_numpy(np.stack(batch, axis=0)).to(device)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(batch_t)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        for i, z in enumerate(range(start, end)):
            pred_vol[:, :, z] = probs[i, 0] > 0.5
    return pred_vol


def run_fold(fold_idx: int, train_files: list, val_files: list, device: torch.device) -> dict:
    logger.info(
        f"=== Fold {fold_idx}: train={[dataset.subject_id(f) for f in train_files]} "
        f"val={[dataset.subject_id(f) for f in val_files]} ==="
    )
    rng = np.random.default_rng(config.RANDOM_SEED + fold_idx)

    train_refs_all = []
    for f in train_files:
        train_refs_all.extend(dataset.build_slice_index(f))
    train_refs = dataset.sample_training_slices(train_refs_all, config.NEGATIVE_TO_POSITIVE_RATIO, rng)

    val_refs = []
    for f in val_files:
        val_refs.extend(dataset.build_slice_index(f))

    logger.info(
        f"Fold {fold_idx}: {len(train_refs)} training slices "
        f"({sum(r.positive for r in train_refs)} positive), "
        f"{len(val_refs)} validation slices (all, unsampled)"
    )

    train_ds = dataset.MedialMeniscusSliceDataset(train_refs, augment=True)
    val_ds = dataset.MedialMeniscusSliceDataset(val_refs, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS
    )

    model = model_module.build_model().to(device)
    loss_fn = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_val_dice = -1.0
    best_state = None
    last_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(config.MAX_EPOCHS):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        val_metrics = validate_slices(model, val_loader, loss_fn, device)
        scheduler.step(val_metrics["dice"])
        epoch_time = time.time() - t0
        last_state = copy.deepcopy(model.state_dict())

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice_loss": train_metrics["dice_loss"],
            "train_bce_loss": train_metrics["bce_loss"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_sec": epoch_time,
        })
        logger.info(
            f"Fold {fold_idx} epoch {epoch}: train_loss={train_metrics['loss']:.4f} "
            f"(dice={train_metrics['dice_loss']:.4f} bce={train_metrics['bce_loss']:.4f}) "
            f"val_loss={val_metrics['loss']:.4f} val_dice={val_metrics['dice']:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} time={epoch_time:.1f}s"
        )

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_state = copy.deepcopy(last_state)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOP_PATIENCE:
                logger.info(f"Fold {fold_idx}: early stopping at epoch {epoch} "
                            f"(no improvement for {config.EARLY_STOP_PATIENCE} epochs)")
                break

    model.load_state_dict(best_state)  # full-volume eval uses the BEST checkpoint, not the last epoch

    per_volume_metrics = []
    for f in val_files:
        echo1_norm, gt_mask = dataset.preprocess_and_cache(f)
        pred_mask = predict_volume(model, echo1_norm, device)
        cleaned_pred = measurement.clean_mask(pred_mask)
        vol_metrics = metrics.compute_all_metrics(cleaned_pred, gt_mask, spacing=config.VOXEL_SPACING_MM)
        vol_metrics["subject"] = dataset.subject_id(f)
        per_volume_metrics.append(vol_metrics)
        logger.info(
            f"Fold {fold_idx} volume {dataset.subject_id(f)} (full 3D): "
            f"dice={vol_metrics['dice']:.4f} iou={vol_metrics['iou']:.4f} "
            f"precision={vol_metrics['precision']:.4f} recall={vol_metrics['recall']:.4f} "
            f"specificity={vol_metrics['specificity']:.4f} hd95={vol_metrics['hd95_mm']:.2f}mm "
            f"vol_diff={vol_metrics['volume_diff_mm3']:.1f}mm3"
        )

    return {
        "fold": fold_idx,
        "train_subjects": [dataset.subject_id(f) for f in train_files],
        "val_subjects": [dataset.subject_id(f) for f in val_files],
        "best_val_dice_sliceLevel": best_val_dice,
        "history": history,
        "per_volume_metrics": per_volume_metrics,
        "best_model_state": best_state,
        "last_model_state": last_state,
        "n_epochs_trained": len(history),
    }


def main():
    set_seed(config.RANDOM_SEED)
    device = get_device()

    files = dataset.list_subject_files()
    logger.info(f"Found {len(files)} subject files: {[dataset.subject_id(f) for f in files]}")

    probe_model = model_module.build_model()
    param_counts = model_module.count_parameters(probe_model)
    logger.info(
        f"Model: U-Net(encoder={config.ENCODER_NAME}, pretrained={config.ENCODER_WEIGHTS}), "
        f"in_channels={config.IN_CHANNELS}, params total={param_counts['total']:,} "
        f"trainable={param_counts['trainable']:,}, input_size={config.SLICE_SIZE}, "
        f"batch_size={config.BATCH_SIZE}"
    )
    del probe_model

    folds = build_folds(files, config.N_FOLDS, config.RANDOM_SEED)

    all_fold_results = []
    for fold_idx, (train_files, val_files) in enumerate(folds):
        all_fold_results.append(run_fold(fold_idx, train_files, val_files, device))

    all_volume_rows = []
    for fr in all_fold_results:
        for vm in fr["per_volume_metrics"]:
            row = dict(vm)
            row["fold"] = fr["fold"]
            all_volume_rows.append(row)

    metric_names = ["dice", "iou", "precision", "recall", "specificity", "hd95_mm", "volume_diff_mm3"]
    summary = {}
    for name in metric_names:
        values = [r[name] for r in all_volume_rows if not (isinstance(r[name], float) and np.isnan(r[name]))]
        summary[name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "n": len(values)}

    logger.info("=== Cross-validation summary (mean +/- std across all 10 held-out volumes, one fold each) ===")
    for name, s in summary.items():
        logger.info(f"{name}: {s['mean']:.4f} +/- {s['std']:.4f} (n={s['n']})")

    best_fold = max(all_fold_results, key=lambda fr: fr["best_val_dice_sliceLevel"])
    logger.info(
        f"Deployment checkpoint: fold {best_fold['fold']} "
        f"(trained on {best_fold['train_subjects']}, "
        f"slice-level val Dice={best_fold['best_val_dice_sliceLevel']:.4f} "
        f"on held-out {best_fold['val_subjects']})"
    )

    best_model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    last_model_path = os.path.join(config.MODELS_DIR, "last_model.pth")
    checkpoint_meta = {
        "encoder_name": config.ENCODER_NAME,
        "in_channels": config.IN_CHANNELS,
        "trained_on_subjects": best_fold["train_subjects"],
        "validated_on_subjects": best_fold["val_subjects"],
        "fold": best_fold["fold"],
        "val_dice_sliceLevel": best_fold["best_val_dice_sliceLevel"],
        "voxel_spacing_mm": list(config.VOXEL_SPACING_MM),
        "medial_meniscus_channel": config.MEDIAL_MENISCUS_CHANNEL,
    }
    torch.save({"state_dict": best_fold["best_model_state"], **checkpoint_meta}, best_model_path)
    torch.save({"state_dict": best_fold["last_model_state"], **checkpoint_meta}, last_model_path)
    logger.info(f"Saved {best_model_path} and {last_model_path}")

    results_payload = {
        "cv_summary": summary,
        "per_volume_results": all_volume_rows,
        "fold_histories": [
            {
                "fold": fr["fold"], "train_subjects": fr["train_subjects"],
                "val_subjects": fr["val_subjects"], "n_epochs_trained": fr["n_epochs_trained"],
                "best_val_dice_sliceLevel": fr["best_val_dice_sliceLevel"], "history": fr["history"],
            }
            for fr in all_fold_results
        ],
        "deployment_checkpoint": {
            "fold": best_fold["fold"], "train_subjects": best_fold["train_subjects"],
            "val_subjects": best_fold["val_subjects"],
            "val_dice_sliceLevel": best_fold["best_val_dice_sliceLevel"],
        },
        "model_param_counts": param_counts,
        "config": {
            "encoder_name": config.ENCODER_NAME, "in_channels": config.IN_CHANNELS,
            "batch_size": config.BATCH_SIZE, "max_epochs": config.MAX_EPOCHS,
            "learning_rate": config.LEARNING_RATE, "n_folds": config.N_FOLDS,
            "random_seed": config.RANDOM_SEED, "early_stop_patience": config.EARLY_STOP_PATIENCE,
        },
    }
    results_path = os.path.join(config.RESULTS_DIR, "training_results.json")
    with open(results_path, "w") as fh:
        json.dump(results_payload, fh, indent=2)
    logger.info(f"Saved {results_path}")

    return results_payload


if __name__ == "__main__":
    main()
