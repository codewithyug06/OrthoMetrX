"""
Medial-meniscus geometric measurement from a predicted binary 3D mask.

Method: local-thickness via medial-axis skeletonization + Euclidean
distance transform (Hildebrand & Ruegsegger-style local thickness, as used
e.g. in BoneJ/ImageJ for cartilage/trabecular thickness). Chosen over the
alternatives explicitly because:
  - A single global "bounding box" thickness (as this project's existing
    orientation.py/measurements.py uses for femur/tibia width) is wrong for
    a curved, C-shaped structure like meniscus -- its bounding box mixes
    genuine local thickness with the structure's overall curvature/extent.
  - A fixed anterior/middle/posterior-region approach (as the existing
    nnU-Net-based pipeline uses, in measurements.py) requires knowing the
    AP anatomical axis, which isn't recoverable here -- these SKM-TEA H5
    files carry no NIfTI affine/orientation metadata (verified: only
    intensity stats, no spacing or orientation fields), so this module
    can't reproduce that axis-aware approach even if it wanted to.
  - Distance-transform-based local thickness needs no anatomical axis
    knowledge at all: it directly measures, at each point on the
    structure's medial axis (skeleton), the diameter of the locally
    inscribed sphere. This is exactly the "distance transform" /
    "skeleton-based thickness" option this project's own spec calls out as
    anatomically defensible, and it's the right choice given the metadata
    this dataset format actually provides.

Voxel spacing: uses config.VOXEL_SPACING_MM, which is SKM-TEA's published
protocol spacing, not per-file metadata (none exists in these H5 files --
see config.py's docstring). All mm-based outputs here inherit that
citation-not-measurement caveat.
"""
import logging

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage.morphology import skeletonize

import config

logger = logging.getLogger(__name__)


def clean_mask(mask: np.ndarray, min_component_voxels: int = 20) -> np.ndarray:
    """Removes small false-positive connected components. Keeps every
    component >= min_component_voxels rather than only the single largest,
    because the medial meniscus's anterior and posterior horns are
    genuinely two separate connected components in many slices/volumes (the
    C-shape isn't always one connected blob in a given crop) -- discarding
    every component but the largest would incorrectly delete real anterior-
    or posterior-horn tissue, not just noise. min_component_voxels=20 is a
    small-speckle filter (a handful of isolated mispredicted voxels), well
    below any real horn-fragment size (measured medial-meniscus components
    in this project's ground truth are consistently in the thousands of
    voxels)."""
    labeled, n = label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    keep = np.zeros_like(mask, dtype=bool)
    for component_id in range(1, n + 1):
        if sizes[component_id] >= min_component_voxels:
            keep |= labeled == component_id
    return keep


def volume_mm3(mask: np.ndarray, spacing: tuple = config.VOXEL_SPACING_MM) -> float:
    voxel_vol = float(np.prod(spacing))
    return float(mask.sum()) * voxel_vol


def max_cross_sectional_area_mm2(
    mask: np.ndarray, spacing: tuple = config.VOXEL_SPACING_MM, slice_axis: int = 2
) -> float:
    """
    Max cross-sectional area over slices along `slice_axis`, in mm^2.

    slice_axis=2 (the 160-deep axis, not the two 512-wide axes) is used
    because SKM-TEA's qDESS protocol is a sagittal 3D acquisition with a
    512x512 in-plane matrix and ~160 sagittal slices -- the 160-sized axis
    is very likely the sagittal (ML) slice-select direction, consistent
    with this project's own 10 files all having shape (512, 512, 160). This
    is a documented ASSUMPTION, not a verified fact: these H5 files carry
    no orientation/axcodes metadata to confirm it (unlike the project's
    existing NIfTI-based pipeline, which reads this from the affine -- see
    orientation.py). If that assumption is wrong for a given file, this
    number would describe a coronal/axial cross-section instead of a true
    sagittal one.
    """
    other_axes = tuple(a for a in range(3) if a != slice_axis)
    pixel_area_mm2 = spacing[other_axes[0]] * spacing[other_axes[1]]
    areas = mask.sum(axis=other_axes) * pixel_area_mm2
    return float(areas.max()) if areas.size else 0.0


def local_thickness_mm(mask: np.ndarray, spacing: tuple = config.VOXEL_SPACING_MM) -> dict:
    """
    Returns {"max_thickness_mm", "mean_thickness_mm", "n_skeleton_points"}.

    At each skeleton (medial-axis) voxel, local thickness = 2 * distance to
    the nearest background voxel (the radius of the locally inscribed
    sphere, doubled to a diameter). Evaluated only at skeleton points, not
    every foreground voxel, because thickness is a property of the
    structure's cross-section at a given position along its length -- every
    non-skeleton foreground voxel's distance-transform value is a smaller,
    off-center reading of the same local thickness, and including them
    would bias the mean toward the (smaller) near-edge values.
    """
    if not mask.any():
        return {"max_thickness_mm": 0.0, "mean_thickness_mm": 0.0, "n_skeleton_points": 0}

    edt = distance_transform_edt(mask, sampling=spacing)
    skeleton = skeletonize(mask)

    if not skeleton.any():
        # Structure too small/thin for skeletonize to extract a 1-voxel-wide
        # medial axis (can happen for a handful of isolated voxels after
        # clean_mask) -- fall back to the single best estimate available:
        # twice the single largest inscribed-sphere radius in the mask.
        logger.warning("Empty skeleton on non-empty mask; falling back to global max EDT")
        max_r = float(edt.max())
        return {"max_thickness_mm": 2 * max_r, "mean_thickness_mm": 2 * max_r, "n_skeleton_points": 0}

    local_thickness = 2.0 * edt[skeleton]
    return {
        "max_thickness_mm": float(local_thickness.max()),
        "mean_thickness_mm": float(local_thickness.mean()),
        "n_skeleton_points": int(skeleton.sum()),
    }


def measure_medial_meniscus(
    raw_mask: np.ndarray, spacing: tuple = config.VOXEL_SPACING_MM
) -> dict:
    """Full measurement pipeline: clean -> thickness -> volume -> area.
    `raw_mask` is the model's binary prediction before cleanup; the cleaned
    mask is what all reported numbers are computed from."""
    cleaned = clean_mask(raw_mask)
    thickness = local_thickness_mm(cleaned, spacing)
    return {
        "meniscus_volume_mm3": volume_mm3(cleaned, spacing),
        "meniscus_area_mm2": max_cross_sectional_area_mm2(cleaned, spacing),
        "max_thickness_mm": thickness["max_thickness_mm"],
        "mean_thickness_mm": thickness["mean_thickness_mm"],
        "n_skeleton_points": thickness["n_skeleton_points"],
        "raw_voxel_count": int(raw_mask.sum()),
        "cleaned_voxel_count": int(cleaned.sum()),
    }
