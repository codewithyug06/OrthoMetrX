"""
CT segmentation via TotalSegmentator (Track 2, CT/TKA addendum).

The original plan derived implant sizing from MRI femur/tibia measurements.
That is superseded: implant templating in real TKA practice comes from CT
(or calibrated X-ray), not MRI -- MRI's clinical role here is soft tissue
(meniscus/cartilage, Track 1). This module segments bone from CT instead.

Femur comes from the free `total` task (Apache 2.0, no license needed).
Tibia would come from the `appendicular_bones` task, which requires a free
academic/non-commercial license (https://backend.totalsegmentator.com/license-academic/).
This module does not depend on that license being present -- get_ct_bones()
simply omits tibia when the license/task is unavailable, and the femur-only
result is still a complete, honestly-sourced result on its own.
"""
import os

import nibabel as nib
import numpy as np

FEMUR_ROI = ["femur_left", "femur_right"]
TIBIA_TASK = "appendicular_bones"
TIBIA_ROI = ["tibia"]
DEFAULT_DEVICE = os.environ.get("ORTHOMETRX_TOTALSEG_DEVICE", "cpu")


class NoFemurFoundError(RuntimeError):
    """Raised when a CT's field of view doesn't include either femur -- a
    real, expected case (e.g. a chest/abdomen-only CT), not a bug. Callers
    should turn this into a clear user-facing message rather than a 500."""


def _load_side_masks(output_dir: str, roi_names: list) -> dict:
    """Loads each per-structure NIfTI TotalSegmentator writes. Returns
    {name: bool_array} for whichever files were actually produced."""
    masks = {}
    for name in roi_names:
        path = os.path.join(output_dir, f"{name}.nii.gz")
        if os.path.exists(path):
            masks[name] = np.asarray(nib.load(path).dataobj) > 0
    return masks


def _select_single_side(side_masks: dict) -> np.ndarray:
    """
    Real single-knee pre-op CT only has one leg in the field of view, so
    exactly one side mask will be non-empty -- that's the expected case.
    A whole-body/multi-leg CT (e.g. test data) can have both non-empty;
    OR-ing them together would corrupt an ML bounding-box measurement into
    the left-to-right leg separation instead of one femur's width. For that
    ambiguous case, deterministically pick the side with more segmented
    voxels (the more completely-imaged leg) rather than merging.
    """
    non_empty = {name: m for name, m in side_masks.items() if m.sum() > 0}
    if not non_empty:
        raise NoFemurFoundError(
            "No femur was detected in this scan's field of view. This tool expects "
            "a knee or full-leg CT that includes at least one femur."
        )
    if len(non_empty) == 1:
        return next(iter(non_empty.values()))
    return max(non_empty.values(), key=lambda m: m.sum())


def segment_femur(ct_path: str, output_dir: str, device: str | None = None) -> tuple:
    """
    Runs TotalSegmentator's free `total` task restricted to the femur ROIs.
    Returns (femur_mask, reference_nifti_image) where reference_nifti_image
    carries the affine/header to build orientation info from.
    """
    from totalsegmentator.python_api import totalsegmentator

    os.makedirs(output_dir, exist_ok=True)
    totalsegmentator(
        input=ct_path,
        output=output_dir,
        task="total",
        roi_subset=FEMUR_ROI,
        device=device or DEFAULT_DEVICE,
        quiet=True,
    )
    side_masks = _load_side_masks(output_dir, FEMUR_ROI)
    if not side_masks:
        raise RuntimeError(f"TotalSegmentator produced no femur output in {output_dir}")
    return _select_single_side(side_masks), nib.load(ct_path)


def tibia_license_available() -> bool:
    """Checks whether an appendicular_bones-capable license is set up
    (via `totalseg_set_license`), using TotalSegmentator's own check."""
    try:
        from totalsegmentator.config import has_valid_license
    except ModuleNotFoundError:
        return False

    status, _ = has_valid_license()
    return status == "yes"


def segment_tibia(ct_path: str, output_dir: str, device: str | None = None) -> np.ndarray:
    """Runs the licensed appendicular_bones task for tibia. Raises if the
    license isn't set up -- callers should treat this as optional/bonus."""
    from totalsegmentator.python_api import totalsegmentator

    os.makedirs(output_dir, exist_ok=True)
    totalsegmentator(
        input=ct_path,
        output=output_dir,
        task=TIBIA_TASK,
        roi_subset=TIBIA_ROI,
        device=device or DEFAULT_DEVICE,
        quiet=True,
    )
    side_masks = _load_side_masks(output_dir, TIBIA_ROI)
    if not side_masks:
        raise RuntimeError(f"TotalSegmentator produced no tibia output in {output_dir}")
    return side_masks["tibia"]


def get_ct_bones(ct_path: str, output_dir: str, device: str | None = None) -> dict:
    """
    Returns {"masks": {"femur": bool_array, "tibia": bool_array | None},
    "reference_image": nib.Nifti1Image}. Tibia is None (not an error) when
    the appendicular_bones license isn't available -- the femur-only result
    is still complete and usable on its own (see module docstring).
    """
    device = device or DEFAULT_DEVICE
    femur_mask, ref_img = segment_femur(ct_path, os.path.join(output_dir, "femur"), device=device)
    masks = {"femur": femur_mask, "tibia": None}

    # Check the license before attempting the tibia task: TotalSegmentator's
    # own unlicensed-task path calls sys.exit(1) (raises SystemExit, not a
    # normal Exception) rather than returning an error, so we avoid tripping
    # that entirely rather than relying on catching it.
    if tibia_license_available():
        try:
            masks["tibia"] = segment_tibia(ct_path, os.path.join(output_dir, "tibia"), device=device)
        except (Exception, SystemExit):
            pass  # tibia is bonus-only, per the addendum -- never block on it

    return {"masks": masks, "reference_image": ref_img}
