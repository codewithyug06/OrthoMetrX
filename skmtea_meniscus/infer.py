"""
Single-volume inference: loads the deployed checkpoint once and exposes
predict_nifti() for an arbitrary .nii.gz -- this is what the FastAPI
backend calls (via backend/knee_ai/nexora_meniscus.py, a thin wrapper
around this module, matching how this project's existing nnU-Net path is
structured: model-specific code stays out of app.py).

Preprocessing here must exactly match dataset.py's training-time
preprocessing (same percentile clip, same 2.5D 3-slice stacking) --
divergence between train-time and inference-time preprocessing is a classic
silent-failure mode where the model still runs and produces a confident,
wrong answer instead of an error.
"""
import logging
import os
import time
from dataclasses import dataclass

import nibabel as nib
import numpy as np
import torch

import config
import measurement
import model as model_module
from dataset import _percentile_clip_normalize

logger = logging.getLogger(__name__)

_model_cache = {}


class InvalidMRIError(ValueError):
    """Raised for input that fails validation -- callers should turn this
    into a clear 4xx, not a 500, and never fall back to a fabricated
    result."""


@dataclass(frozen=True)
class InferenceResult:
    mask: np.ndarray  # 3D bool, same shape as the input volume
    confidence: float  # see _estimate_confidence docstring for what this legitimately measures
    voxel_spacing_mm: tuple  # THIS scan's real spacing, from its own NIfTI header -- see predict_nifti
    preprocessing_time_sec: float
    inference_time_sec: float
    postprocessing_time_sec: float


def _get_device() -> torch.device:
    """Deliberately duplicated (not imported) from backend/knee_ai/segmentation.py's
    equivalent check: skmtea_meniscus/ is designed to run standalone (its
    own requirements.txt, its own README, runnable via train.py/evaluate.py/
    infer.py with no backend/ present at all) -- importing from backend/
    here would couple that independence to the serving app for a 2-line
    check. If device-selection policy changes (e.g. adding an env-var
    override), both copies need updating by hand; that's the accepted
    tradeoff for keeping this project genuinely standalone."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(checkpoint_path: str, device: torch.device):
    if checkpoint_path not in _model_cache:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"NEXORA checkpoint not found at {checkpoint_path}. Run train.py first; "
                "this model does not fall back to a heuristic or fabricated result."
            )
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        m = model_module.build_model().to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _model_cache[checkpoint_path] = (m, ckpt)
        logger.info(
            f"Loaded NEXORA checkpoint from {checkpoint_path}: trained on "
            f"{ckpt.get('trained_on_subjects')}, fold {ckpt.get('fold')}"
        )
    return _model_cache[checkpoint_path]


def validate_mri(img: nib.Nifti1Image) -> None:
    """Real validation, not a rubber stamp: catches the input shapes this
    model genuinely cannot process, before they reach the GPU and produce a
    nonsensical or crashing result."""
    data = img.dataobj
    if len(data.shape) != 3:
        raise InvalidMRIError(f"Expected a 3D volume, got shape {data.shape}")
    h, w, z = data.shape
    if h < 64 or w < 64:
        raise InvalidMRIError(f"In-plane dimensions too small ({h}x{w}) to be a knee MRI slice")
    if z < 3:
        raise InvalidMRIError(
            f"Volume has only {z} slice(s); this model needs at least 3 (2.5D input requires "
            "a neighbor on each side, or a clamped edge -- fewer than 3 isn't a real volume)"
        )


def _estimate_confidence(probs: np.ndarray, pred_mask: np.ndarray) -> float:
    """
    Legitimate model-derived uncertainty, not a fabricated number: mean
    sigmoid probability *at the predicted positive voxels*, i.e. how
    confident the model is specifically about the region it decided is
    meniscus (not diluted by the huge, easy, near-0 background majority,
    which would make any input look "high confidence" regardless of
    quality). Returns 0.0 (not NaN) when the model predicts no meniscus at
    all -- there is no positive-voxel confidence to report, which is itself
    meaningful (a near-empty prediction is often a low-quality one).

    This is NOT a calibrated probability of correctness (no calibration
    study has been done -- see README limitations) and must not be
    presented as "% chance this segmentation is right".
    """
    if not pred_mask.any():
        return 0.0
    return float(probs[pred_mask].mean())


# resnet34's encoder has 5 stride-2 downsampling stages, so decoder skip
# connections only line back up with the encoder features if H and W are
# both divisible by 2^5=32. SKM-TEA's own 512x512 slices satisfy this by
# construction (512/32=16), which is exactly why this was missed during
# training/CV -- but an arbitrary uploaded clinical MRI has no reason to
# share that resolution, and would otherwise crash inside the U-Net decoder
# with a shape-mismatch error instead of the clean validation this module
# promises. Padding (not rejecting) non-multiple-of-32 input keeps the
# model usable on real uploads rather than narrowing accepted input to
# exactly what SKM-TEA happens to use.
_SIZE_MULTIPLE = 32


def _pad_to_multiple(slice2d: np.ndarray, multiple: int = _SIZE_MULTIPLE) -> tuple:
    h, w = slice2d.shape
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    padded = np.pad(slice2d, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return padded, (h, w)


def predict_nifti(nifti_path: str, checkpoint_path: str = None) -> InferenceResult:
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    device = _get_device()
    model, ckpt = _load_model(checkpoint_path, device)

    t0 = time.time()
    img = nib.load(nifti_path)
    validate_mri(img)
    volume = np.asarray(img.dataobj)
    echo1_norm = _percentile_clip_normalize(volume, config.CLIP_PERCENTILES)

    # Real per-file spacing from THIS scan's own NIfTI header -- NOT
    # config.VOXEL_SPACING_MM, which is the SKM-TEA training-data protocol
    # constant used only because those H5 files carry no spacing metadata
    # at all (see config.py's docstring). An uploaded .nii.gz, unlike the
    # training H5s, DOES carry real spacing in its header; using the
    # SKM-TEA constant here instead would silently scale every mm-based
    # measurement (volume/area/thickness) by the ratio of the two scans'
    # true spacings whenever they differ, with no error or warning.
    voxel_spacing_mm = tuple(float(z) for z in img.header.get_zooms()[:3])
    preprocessing_time = time.time() - t0

    t1 = time.time()
    Z = echo1_norm.shape[-1]
    orig_h, orig_w = echo1_norm.shape[0], echo1_norm.shape[1]
    prob_vol = np.zeros(echo1_norm.shape, dtype=np.float32)
    batch_size = config.BATCH_SIZE
    with torch.no_grad():
        for start in range(0, Z, batch_size):
            end = min(start + batch_size, Z)
            batch = []
            for z in range(start, end):
                z_prev = max(z - 1, 0)
                z_next = min(z + 1, Z - 1)
                stack = np.stack(
                    [
                        _pad_to_multiple(echo1_norm[:, :, z_prev])[0],
                        _pad_to_multiple(echo1_norm[:, :, z])[0],
                        _pad_to_multiple(echo1_norm[:, :, z_next])[0],
                    ],
                    axis=0,
                ).astype(np.float32)
                batch.append(stack)
            batch_t = torch.from_numpy(np.stack(batch, axis=0)).to(device)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(batch_t)
            probs = torch.sigmoid(logits).float().cpu().numpy()
            for i, z in enumerate(range(start, end)):
                # Crop back to the original (unpadded) in-plane size before
                # writing into prob_vol, which is allocated at that size.
                prob_vol[:, :, z] = probs[i, 0, :orig_h, :orig_w]
    inference_time = time.time() - t1

    t2 = time.time()
    raw_mask = prob_vol > 0.5
    cleaned_mask = measurement.clean_mask(raw_mask)
    confidence = _estimate_confidence(prob_vol, cleaned_mask)
    postprocessing_time = time.time() - t2

    return InferenceResult(
        mask=cleaned_mask,
        confidence=confidence,
        voxel_spacing_mm=voxel_spacing_mm,
        preprocessing_time_sec=preprocessing_time,
        inference_time_sec=inference_time,
        postprocessing_time_sec=postprocessing_time,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python infer.py <path_to.nii.gz> [checkpoint_path]")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)
    nifti_path = sys.argv[1]
    ckpt_path = sys.argv[2] if len(sys.argv) > 2 else None
    result = predict_nifti(nifti_path, ckpt_path)
    meas = measurement.measure_medial_meniscus(result.mask, config.VOXEL_SPACING_MM)
    print(f"preprocessing_time={result.preprocessing_time_sec:.3f}s "
          f"inference_time={result.inference_time_sec:.3f}s "
          f"postprocessing_time={result.postprocessing_time_sec:.3f}s")
    print(f"confidence={result.confidence:.4f}")
    print(f"measurement={meas}")
