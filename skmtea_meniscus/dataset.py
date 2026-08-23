"""
SKM-TEA H5 -> 2.5D slice dataset for medial-meniscus segmentation.

Why cache preprocessed volumes to .npy instead of reading the H5 + percentile
-clipping on every __getitem__: each H5 file is ~420MB (echo1+echo2+seg at
512x512x160), and percentile computation over a full volume is not free.
Re-doing that on every slice access, every epoch, would make data loading
the training bottleneck rather than the GPU. Caching the normalized echo1
volume and the binary medial-meniscus mask once, as float16/bool .npy, cuts
repeat-epoch I/O to a fast memory-mapped read.
"""
import glob
import logging
import os
from dataclasses import dataclass

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

import config

logger = logging.getLogger(__name__)


def list_subject_files() -> list:
    """All SKM-TEA .h5 files under config.DATA_DIR, sorted for determinism."""
    files = sorted(glob.glob(os.path.join(config.DATA_DIR, "*.h5")))
    if not files:
        raise FileNotFoundError(
            f"No .h5 files found under {config.DATA_DIR} (set SKMTEA_DATA_DIR env "
            "var to override). Cannot proceed without the dataset."
        )
    return files


def subject_id(filepath: str) -> str:
    return os.path.splitext(os.path.basename(filepath))[0]


def _percentile_clip_normalize(volume: np.ndarray, percentiles: tuple) -> np.ndarray:
    """Per-volume percentile clip then min-max scale to [0, 1] float32.
    Per-volume (not a global constant) because different scans/coils can
    have different intensity scales -- see config.py's CLIP_PERCENTILES
    docstring for why percentile clipping specifically."""
    lo, hi = np.percentile(volume, percentiles)
    clipped = np.clip(volume, lo, hi).astype(np.float32)
    span = hi - lo
    if span < 1e-6:
        return np.zeros_like(clipped)
    return (clipped - lo) / span


def _cache_paths(subj: str) -> tuple:
    return (
        os.path.join(config.CACHE_DIR, f"{subj}_echo1_norm.npy"),
        os.path.join(config.CACHE_DIR, f"{subj}_medial_men_mask.npy"),
    )


def preprocess_and_cache(filepath: str) -> tuple:
    """Returns (echo1_norm [H,W,Z] float32 in [0,1], medial_men_mask [H,W,Z]
    bool), reading from cache if already computed for this subject."""
    subj = subject_id(filepath)
    img_path, mask_path = _cache_paths(subj)
    if os.path.exists(img_path) and os.path.exists(mask_path):
        return np.load(img_path), np.load(mask_path)

    with h5py.File(filepath, "r") as f:
        echo1 = f["echo1"][:]
        # Mask conversion to binary medial-meniscus: NOT interpolated, just
        # a direct channel index into the existing one-hot bool array --
        # no resampling happens anywhere in this pipeline (native-resolution
        # slices throughout, per config.py), so the "use nearest-neighbor for
        # mask resizing" concern doesn't arise here; flagged in case a future
        # change adds resizing.
        mask = f["seg"][..., config.MEDIAL_MENISCUS_CHANNEL].astype(bool)

    echo1_norm = _percentile_clip_normalize(echo1, config.CLIP_PERCENTILES)

    np.save(img_path, echo1_norm.astype(np.float32))
    np.save(mask_path, mask)
    logger.info(f"Cached {subj}: shape={echo1_norm.shape}")
    return echo1_norm, mask


@dataclass(frozen=True)
class SliceRef:
    subject: str
    filepath: str
    z: int
    positive: bool  # whether this slice contains any medial-meniscus voxel


def build_slice_index(filepath: str) -> list:
    """One SliceRef per z-slice in the volume, flagged positive/negative by
    whether medial meniscus is present -- used both for train.py's
    positive/negative sampling and for reporting exactly which slices exist."""
    subj = subject_id(filepath)
    _, mask = preprocess_and_cache(filepath)
    refs = []
    for z in range(mask.shape[-1]):
        positive = bool(mask[:, :, z].any())
        refs.append(SliceRef(subject=subj, filepath=filepath, z=z, positive=positive))
    return refs


class MedialMeniscusSliceDataset(Dataset):
    """
    2.5D dataset: each item is a 3-channel stack of neighboring echo1 slices
    (z-1, z, z+1) and the corresponding binary medial-meniscus mask at z.

    Why 3 neighboring slices as channels rather than a single slice or a
    full 3D volume: see model.py's module docstring for the full
    architecture rationale -- in short, this lets a 2D pretrained-encoder
    U-Net see a small amount of through-plane context (meniscus continuity
    across slices) without the memory/data cost of true 3D convolutions,
    which isn't affordable at 512x512x160 on 6.4GB VRAM with only 10 volumes
    to train on.

    Edge handling: slices at z=0 or z=Z-1 don't have a real neighbor on one
    side -- the boundary slice is repeated (clamped) rather than zero-padded,
    so the model always sees real tissue in every channel, never a
    synthetic all-black slice that doesn't correspond to any real scan
    position.
    """

    def __init__(self, slice_refs: list, augment: bool = False):
        self.slice_refs = slice_refs
        self.augment = augment
        self._volume_cache = {}  # filepath -> (echo1_norm, mask), avoids re-loading per slice

    def _get_volume(self, filepath: str) -> tuple:
        if filepath not in self._volume_cache:
            self._volume_cache[filepath] = preprocess_and_cache(filepath)
        return self._volume_cache[filepath]

    def __len__(self) -> int:
        return len(self.slice_refs)

    def __getitem__(self, idx: int):
        ref = self.slice_refs[idx]
        echo1, mask = self._get_volume(ref.filepath)
        z_last = echo1.shape[-1] - 1

        z_prev = max(ref.z - 1, 0)
        z_next = min(ref.z + 1, z_last)
        stack = np.stack(
            [echo1[:, :, z_prev], echo1[:, :, ref.z], echo1[:, :, z_next]], axis=0
        ).astype(np.float32)
        target = mask[:, :, ref.z].astype(np.float32)[None, ...]  # [1, H, W]

        if self.augment:
            stack, target = _augment(stack, target)

        return torch.from_numpy(stack.copy()), torch.from_numpy(target.copy()), ref.subject, ref.z


def _augment(image: np.ndarray, mask: np.ndarray) -> tuple:
    """
    Medically-reasonable augmentation only -- see config.py's neighboring
    docstrings for the broader project convention of justifying every
    numeric choice. Applied identically to image and mask (mask via
    nearest-neighbor-equivalent operations only: flips/rotations/translation
    are exact for a binary mask, no interpolation introduced) except
    intensity/noise transforms, which only touch the image.

    Horizontal flip: knee MRI is naturally left-right asymmetric (medial vs
    lateral compartment), and this dataset's target is specifically the
    MEDIAL meniscus -- flipping the image left-right would turn a medial
    view into what looks like a lateral one, which is exactly the
    distinction this model needs to learn, not something to augment away.
    Horizontal (in-plane AP-axis, i.e. up/down in the sagittal slice as
    stored) flip is not anatomically meaningful either for a single 2D
    slice's meniscus shape. So: NO axis flips at all here, only
    small geometric jitter and intensity augmentation.
    """
    rng = np.random.default_rng()

    # Small rotation (+/-10deg) and translation (+/-5% of size) -- large
    # enough to add real positional/orientation variability given only 10
    # source volumes, small enough that it can't plausibly move meniscus
    # tissue to an anatomically impossible location within one slice.
    if rng.random() < 0.5:
        from scipy.ndimage import rotate, shift

        angle = rng.uniform(-10, 10)
        image = rotate(image, angle, axes=(1, 2), reshape=False, order=1, mode="nearest")
        mask = rotate(mask, angle, axes=(1, 2), reshape=False, order=0, mode="constant")

    if rng.random() < 0.5:
        from scipy.ndimage import shift

        dy = rng.uniform(-0.05, 0.05) * image.shape[1]
        dx = rng.uniform(-0.05, 0.05) * image.shape[2]
        image = shift(image, (0, dy, dx), order=1, mode="nearest")
        mask = shift(mask, (0, dy, dx), order=0, mode="constant")

    # Intensity shift/scale: simulates scanner/coil intensity variability
    # across the only-10-subjects this model sees, without altering shape.
    if rng.random() < 0.5:
        shift_amt = rng.uniform(-0.05, 0.05)
        scale_amt = rng.uniform(0.9, 1.1)
        image = np.clip(image * scale_amt + shift_amt, 0.0, 1.0)

    # Mild Gaussian noise -- MRI is genuinely noisy; a small amount makes
    # the model robust to real acquisition noise rather than memorizing
    # noise-free training intensities.
    if rng.random() < 0.3:
        image = np.clip(image + rng.normal(0, 0.01, image.shape), 0.0, 1.0).astype(np.float32)

    mask = (mask > 0.5).astype(np.float32)
    return image.astype(np.float32), mask


def sample_training_slices(slice_refs: list, negative_ratio: float, rng: np.random.Generator) -> list:
    """Positive slices (has medial meniscus) all kept; negative slices
    subsampled to negative_ratio x len(positives) -- see config.py's
    NEGATIVE_TO_POSITIVE_RATIO docstring for why."""
    positives = [r for r in slice_refs if r.positive]
    negatives = [r for r in slice_refs if not r.positive]
    n_neg = min(len(negatives), int(round(len(positives) * negative_ratio)))
    sampled_neg = list(rng.choice(negatives, size=n_neg, replace=False)) if n_neg > 0 else []
    combined = positives + sampled_neg
    rng.shuffle(combined)
    return combined
