"""
Orientation & units utility.

Knee MRI volumes are rarely acquired axis-aligned (scans are often sagittal
oblique), and matplotlib/numpy know nothing about anatomy. This module reads
the NIfTI affine to figure out, for each of the three anatomical axes
(medial-lateral, anterior-posterior, superior-inferior), which array axis it
corresponds to and how many millimeters one voxel step along it covers. Every
downstream measurement (Steps 3-4) goes through this instead of assuming a
fixed axis order, so it survives differently-oriented scans.
"""
from dataclasses import dataclass

import nibabel as nib
import numpy as np

# nibabel's axis codes describe the direction of *increasing* array index.
# Group the six possible codes into the three anatomical axes we care about.
_CODE_TO_ANATOMICAL_AXIS = {
    "L": "ML", "R": "ML",
    "A": "AP", "P": "AP",
    "I": "SI", "S": "SI",
}


@dataclass(frozen=True)
class AxisInfo:
    axis_index: int   # which array axis (0, 1, or 2) this anatomical axis maps to
    direction: str     # nibabel code for the direction of increasing index, e.g. 'P', 'R', 'I'
    spacing_mm: float  # voxel spacing in mm along this array axis


def get_axis_info(affine: np.ndarray) -> dict:
    """
    Returns {'ML': AxisInfo, 'AP': AxisInfo, 'SI': AxisInfo} mapping each
    anatomical axis to the array axis that best represents it, using the
    nearest-axis approximation from nib.aff2axcodes (adequate for oblique
    sagittal acquisitions where the obliquity is a few degrees).
    """
    axcodes = nib.aff2axcodes(affine)
    spacings = nib.affines.voxel_sizes(affine)

    info = {}
    for axis_index, code in enumerate(axcodes):
        anatomical_axis = _CODE_TO_ANATOMICAL_AXIS[code]
        info[anatomical_axis] = AxisInfo(
            axis_index=axis_index,
            direction=code,
            spacing_mm=float(spacings[axis_index]),
        )

    missing = {"ML", "AP", "SI"} - info.keys()
    if missing:
        raise ValueError(f"Could not resolve anatomical axes {missing} from affine")

    return info


def extent_mm(shape: tuple, axis_info: dict, anatomical_axis: str) -> float:
    """Total extent in mm of the volume along the given anatomical axis."""
    ai = axis_info[anatomical_axis]
    return shape[ai.axis_index] * ai.spacing_mm


def mask_bbox_extent_mm(mask: np.ndarray, axis_info: dict, anatomical_axis: str) -> float:
    """
    Bounding-box extent in mm of a boolean mask along the given anatomical
    axis (distance from the first to the last voxel where the mask is set,
    inclusive of the near/far voxel faces).
    """
    ai = axis_info[anatomical_axis]
    other_axes = tuple(a for a in range(mask.ndim) if a != ai.axis_index)
    present = np.where(mask.any(axis=other_axes))[0]
    if present.size == 0:
        return 0.0
    return float((present[-1] - present[0] + 1) * ai.spacing_mm)


if __name__ == "__main__":
    img = nib.load("test_image.nii.gz")
    axis_info = get_axis_info(img.affine)
    for axis, info in axis_info.items():
        print(f"{axis}: array axis {info.axis_index}, direction {info.direction}, "
              f"spacing {info.spacing_mm:.4f} mm")
    print("AP extent (mm):", extent_mm(img.shape, axis_info, "AP"))
    print("ML extent (mm):", extent_mm(img.shape, axis_info, "ML"))
    print("SI extent (mm):", extent_mm(img.shape, axis_info, "SI"))
