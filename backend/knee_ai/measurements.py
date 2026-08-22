"""
Femur/tibia bounding-box measurements (Step 3) and meniscus regional
thickness (Step 4), built on top of orientation.py so every measurement is
in real millimeters regardless of how the scan is oriented in the array.

Why axis-aligned bounding box x voxel spacing, and not a landmark/affine
distance measurement (transforming two chosen voxel points to scanner
coordinates and taking their Euclidean distance): the two are equivalent in
rigor for a knee-level cross-section where the anatomical ML/AP/SI axes
already line up with the image's array axes -- true for a standard knee
protocol. Bounding box is simpler and faster to implement/verify, which is
why it's what's built here; the landmark/affine approach would matter for a
genuinely oblique/rotated acquisition, which is out of scope for this build.
This assumption breaks down if the *mask itself* isn't confined to a local
knee-level cross-section -- see crop_to_distal_segment() below, needed
specifically because a whole-femur CT segmentation is not local.

Label mapping is from model/dataset.json:
  0 background, 1 pat_cart, 2 fem_cart, 3 med_tib_cart, 4 lat_tib_cart,
  5 med_men, 6 lat_men, 7 femur, 8 tibia, 9 patella
"""
import numpy as np

from .orientation import mask_bbox_extent_mm

LABELS = {
    "pat_cart": 1,
    "fem_cart": 2,
    "med_tib_cart": 3,
    "lat_tib_cart": 4,
    "med_men": 5,
    "lat_men": 6,
    "femur": 7,
    "tibia": 8,
    "patella": 9,
}


def masks_from_prediction(pred_data: np.ndarray) -> dict:
    """Split a label-encoded prediction volume into one boolean mask per structure."""
    return {name: (pred_data == lbl) for name, lbl in LABELS.items()}


def bone_measurements(mask: np.ndarray, axis_info: dict) -> dict:
    """Bounding-box extent of a bone mask along the ML and AP axes, in mm."""
    return {
        "ML_mm": mask_bbox_extent_mm(mask, axis_info, "ML"),
        "AP_mm": mask_bbox_extent_mm(mask, axis_info, "AP"),
    }


def crop_to_distal_segment(mask: np.ndarray, axis_info: dict, segment_length_mm: float) -> np.ndarray:
    """
    Keeps only the distal-most `segment_length_mm` of a bone mask along the
    craniocaudal (SI) axis, zeroing out everything more proximal.

    Why this exists: bone_measurements()'s bounding box assumes the mask is
    already confined to a local knee-level cross-section, which is true for
    the MRI track (the model's input FOV is knee-cropped by construction)
    but NOT guaranteed for CT, where a general-purpose segmenter (e.g.
    TotalSegmentator's `total` task) returns the WHOLE femur -- hip to knee,
    commonly 400+mm. The femur has a real anatomical shaft angle (varus/
    valgus tilt), so over that length the bone drifts several mm medio-
    laterally end to end; a bounding box over the whole shaft measures that
    drift, not the true local width, and can produce numbers far outside
    the physically possible ~55-95mm adult epicondylar range (we measured
    145.5mm on a real full-femur CT before this fix). Restricting to the
    distal ~80-100mm -- enough to comfortably include both femoral condyles
    without reaching so far proximal that shaft-angle drift creeps back in
    -- recovers the epicondylar-width measurement implant sizing actually
    needs.

    "Distal" is anatomically invariant (always the inferior end of the
    femur, hip-to-knee) regardless of how the scan's SI axis direction code
    reads, so the low/high end to keep depends on that direction.
    """
    si = axis_info["SI"]
    other_axes = tuple(a for a in range(mask.ndim) if a != si.axis_index)
    present = np.where(mask.any(axis=other_axes))[0]
    if present.size == 0:
        return mask

    segment_voxels = max(1, int(round(segment_length_mm / si.spacing_mm)))
    lo_bound, hi_bound = int(present[0]), int(present[-1])

    if si.direction == "S":
        # increasing index = more superior, so distal (inferior) is the low end
        lo, hi = lo_bound, min(lo_bound + segment_voxels, hi_bound + 1)
    else:
        # direction 'I': increasing index = more inferior, so distal is the high end
        hi, lo = hi_bound + 1, max(hi_bound + 1 - segment_voxels, lo_bound)

    cropped = np.zeros_like(mask)
    idx = [slice(None)] * mask.ndim
    idx[si.axis_index] = slice(lo, hi)
    cropped[tuple(idx)] = mask[tuple(idx)]
    return cropped


def _consecutive_run_lengths(column: np.ndarray) -> list:
    """Lengths (in voxels) of maximal runs of True in a 1D boolean array."""
    lengths = []
    run = 0
    for v in column:
        if v:
            run += 1
        else:
            if run > 0:
                lengths.append(run)
            run = 0
    if run > 0:
        lengths.append(run)
    return lengths


def meniscus_thickness_by_region(mask: np.ndarray, axis_info: dict, n_bins: int = 3) -> dict:
    """
    Bins the meniscus mask's AP extent into `n_bins` equal-width regions
    (anterior/middle/posterior for n_bins=3). Within each bin, for every
    (AP position, ML slice) pair, takes the longest run of consecutive mask
    voxels along the SI axis as the local through-thickness at that point,
    then reports the max and mean of those local thicknesses in mm.
    """
    ap_info = axis_info["AP"]
    si_info = axis_info["SI"]
    ap_axis, si_axis = ap_info.axis_index, si_info.axis_index

    other_axes = tuple(a for a in range(mask.ndim) if a != ap_axis)
    present_ap = np.where(mask.any(axis=other_axes))[0]

    region_names = ["anterior", "middle", "posterior"][:n_bins]
    empty = {"max_mm": 0.0, "mean_mm": 0.0, "n_columns": 0}
    if present_ap.size == 0:
        return {name: dict(empty) for name in region_names}

    ap_lo, ap_hi = int(present_ap[0]), int(present_ap[-1])
    bin_edges = np.linspace(ap_lo, ap_hi + 1, n_bins + 1).astype(int)

    # 'P' direction means increasing AP index = more posterior, so bin 0 (lowest
    # index) is anterior-most; 'A' direction means the opposite.
    if ap_info.direction == "P":
        ordered_names = ["anterior", "middle", "posterior"][:n_bins]
    else:
        ordered_names = list(reversed(["anterior", "middle", "posterior"][:n_bins]))

    results = {}
    for bin_idx, region in enumerate(ordered_names):
        lo, hi = int(bin_edges[bin_idx]), int(bin_edges[bin_idx + 1])
        idx = [slice(None)] * mask.ndim
        idx[ap_axis] = slice(lo, hi)
        sub = mask[tuple(idx)]

        moved = np.moveaxis(sub, si_axis, -1)
        flat = moved.reshape(-1, moved.shape[-1])

        thicknesses_mm = []
        for column in flat:
            if not column.any():
                continue
            runs = _consecutive_run_lengths(column)
            thicknesses_mm.append(max(runs) * si_info.spacing_mm)

        if thicknesses_mm:
            results[region] = {
                "max_mm": float(max(thicknesses_mm)),
                "mean_mm": float(np.mean(thicknesses_mm)),
                "n_columns": len(thicknesses_mm),
            }
        else:
            results[region] = dict(empty)

    return results


if __name__ == "__main__":
    import nibabel as nib
    from .orientation import get_axis_info

    img = nib.load("test_image.nii.gz")
    pred = nib.load("model/test_data/test_prediction_cascade.nii.gz")
    axis_info = get_axis_info(img.affine)
    masks = masks_from_prediction(np.asarray(pred.dataobj))

    for bone in ("femur", "tibia"):
        m = bone_measurements(masks[bone], axis_info)
        print(bone, m)

    for men in ("med_men", "lat_men"):
        t = meniscus_thickness_by_region(masks[men], axis_info)
        print(men, t)
