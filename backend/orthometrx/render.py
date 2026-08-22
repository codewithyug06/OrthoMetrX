"""
Renders representative sagittal slices (plain + segmentation overlay) as
PNGs for the API/frontend, using orientation.py so the display is
anatomically consistent (superior up, anterior left) regardless of how the
source scan is oriented in its array.

Why three views, not one: the menisci are medial/lateral peripheral
structures (roughly the outer third of the joint's ML extent on each side),
while the previous single-slice choice here was the sagittal slice at the
femur/tibia *overlap midpoint* -- the intercondylar notch, dead center
between the two menisci. On the bundled sample case that slice contains 0
meniscus voxels while showing femur/tibia clearly, which is exactly the
"femur/tibia look fine, meniscus looks unscanned" symptom this was fixed
for -- the underlying measurement code (measurements.py) was already
computing real, non-zero meniscus thickness in every case; the rendered
image just never showed it. "central" keeps the original bone-centric
slice (still useful context); "medial"/"lateral" each pick the ML slice
with the most voxels of that side's meniscus mask, i.e. the slice most
representative of that structure, the same principle already used for
picking the CT femur slice in render_ct_case below. When a mask is empty
(e.g. a scan/segmentation with no detected meniscus), the compartment view
falls back to the central slice rather than a division-by-zero or blank
image.

Cartilage (labels 1-4: patellar, femoral, medial/lateral tibial) is drawn
too, not just bone and meniscus -- cartilage thinning is itself a primary
imaging sign of osteoarthritis (alongside meniscal change), and the
segmentation model already produces these masks; leaving them off the
overlay silently discarded OA-relevant information that was already
computed.
"""
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.environ.get("ORTHOMETRX_MPLCONFIGDIR", tempfile.gettempdir()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from .measurements import masks_from_prediction
from .orientation import get_axis_info

OVERLAY_COLORS = {
    "femur": (0.2, 0.4, 1.0),
    "tibia": (0.2, 0.9, 0.3),
    "med_men": (1.0, 0.2, 0.2),
    "lat_men": (1.0, 0.9, 0.1),
    "fem_cart": (0.5, 0.75, 1.0),
    "med_tib_cart": (1.0, 0.55, 0.75),
    "lat_tib_cart": (1.0, 0.8, 0.35),
    "pat_cart": (0.75, 0.5, 1.0),
}


def _reorient_to_SI_AP_ML(volume: np.ndarray, axis_info: dict) -> np.ndarray:
    """Reorders/flips a volume to a canonical (SI, AP, ML) layout where
    index 0 along axis 0 is superior, index 0 along axis 1 is anterior."""
    si, ap, ml = axis_info["SI"], axis_info["AP"], axis_info["ML"]
    ordered = np.moveaxis(volume, [si.axis_index, ap.axis_index, ml.axis_index], [0, 1, 2])
    if si.direction == "S":
        ordered = ordered[::-1, :, :]
    if ap.direction == "A":
        ordered = ordered[:, ::-1, :]
    return ordered


def _save_slice_pngs(base_norm: np.ndarray, masks_2d: dict, colors: dict,
                      out_image_path: str, out_seg_path: str, pixel_aspect: float = 1.0) -> None:
    """
    pixel_aspect is (row spacing mm) / (column spacing mm) -- i.e. how many
    mm one row-step covers relative to one mm one column-step covers.
    Passed straight to imshow's `aspect` so anisotropic voxels (e.g. a
    native axial CT with ~1mm in-plane pixels but >3mm slice thickness)
    render at their true physical proportions instead of being squished/
    stretched as if every voxel were a cube.
    """
    fig = plt.figure(figsize=(5, 5))
    plt.imshow(base_norm, cmap="gray", origin="upper", aspect=pixel_aspect)
    plt.axis("off")
    plt.tight_layout(pad=0)
    fig.savefig(out_image_path, dpi=150)
    plt.close(fig)

    rgb = np.stack([base_norm] * 3, axis=-1)
    for name, color in colors.items():
        m = masks_2d.get(name)
        if m is None:
            continue
        for c in range(3):
            rgb[..., c] = np.where(m, 0.6 * color[c] + 0.4 * rgb[..., c], rgb[..., c])

    fig = plt.figure(figsize=(5, 5))
    plt.imshow(rgb, origin="upper", aspect=pixel_aspect)
    plt.axis("off")
    plt.tight_layout(pad=0)
    fig.savefig(out_seg_path, dpi=150)
    plt.close(fig)


def _slice_of_max_coverage(mask_oriented: np.ndarray):
    """ML-axis index with the most voxels of `mask_oriented` set, or None if
    the mask is empty everywhere (structure not present in this scan)."""
    counts = mask_oriented.sum(axis=(0, 1))
    if counts.max() == 0:
        return None
    return int(np.argmax(counts))


def _central_bone_slice(masks_oriented: dict, ml_size: int) -> int:
    """Sagittal slice at the femur/tibia overlap midpoint -- the
    intercondylar notch. Good for showing overall bone alignment; by
    anatomical construction it is roughly equidistant from, and mostly
    excludes, both menisci, so it is kept as one of three views rather than
    the only view (see module docstring)."""
    overlap = masks_oriented["femur"].any(axis=(0, 1)) & masks_oriented["tibia"].any(axis=(0, 1))
    idxs = np.where(overlap)[0]
    return int(idxs[len(idxs) // 2]) if idxs.size else ml_size // 2


def render_case(mri_path: str, seg_img: nib.Nifti1Image, out_paths: dict) -> None:
    """
    out_paths: {"central": (image_png, seg_png), "medial": (...), "lateral": (...)}
    Renders all three sagittal views (see module docstring for why three).
    """
    img = nib.load(mri_path)
    img_data = np.asarray(img.dataobj)
    pred_data = np.asarray(seg_img.dataobj)
    axis_info = get_axis_info(img.affine)
    masks = masks_from_prediction(pred_data)

    img_oriented = _reorient_to_SI_AP_ML(img_data, axis_info)
    masks_oriented = {name: _reorient_to_SI_AP_ML(m, axis_info) for name, m in masks.items()}
    ml_size = img_oriented.shape[2]
    pixel_aspect = axis_info["SI"].spacing_mm / axis_info["AP"].spacing_mm

    central_s = _central_bone_slice(masks_oriented, ml_size)
    slices = {
        "central": central_s,
        "medial": _slice_of_max_coverage(masks_oriented["med_men"]),
        "lateral": _slice_of_max_coverage(masks_oriented["lat_men"]),
    }

    for view, s in slices.items():
        if view not in out_paths:
            continue
        if s is None:
            s = central_s  # structure absent -- fall back rather than error
        out_image_path, out_seg_path = out_paths[view]
        base = img_oriented[:, :, s].astype(np.float64)
        base_norm = np.clip(base / (np.percentile(base, 99) + 1e-6), 0, 1)
        masks_2d = {name: m[:, :, s] for name, m in masks_oriented.items()}
        _save_slice_pngs(base_norm, masks_2d, OVERLAY_COLORS, out_image_path, out_seg_path, pixel_aspect)


CT_OVERLAY_COLORS = {
    "femur": (0.2, 0.4, 1.0),
    "tibia": (0.2, 0.9, 0.3),
}


def render_ct_case(ct_path: str, femur_mask: np.ndarray, tibia_mask, out_image_path: str, out_seg_path: str) -> None:
    """Same idea as render_case but for the CT/TKA track: bone-window CT
    slice through the femur (blue) and, if available, tibia (green)."""
    img = nib.load(ct_path)
    ct_data = np.asarray(img.dataobj)
    axis_info = get_axis_info(img.affine)

    masks = {"femur": femur_mask}
    if tibia_mask is not None:
        masks["tibia"] = tibia_mask

    ct_oriented = _reorient_to_SI_AP_ML(ct_data, axis_info)
    masks_oriented = {name: _reorient_to_SI_AP_ML(m, axis_info) for name, m in masks.items()}

    ml_axis_size = ct_oriented.shape[2]
    present = np.where(masks_oriented["femur"].any(axis=(0, 1)))[0]
    s = int(present[len(present) // 2]) if present.size else ml_axis_size // 2

    # CT bone window: center ~400 HU, width ~1500 HU.
    base_norm = np.clip((ct_oriented[:, :, s].astype(np.float64) + 350) / 1500, 0, 1)
    masks_2d = {name: m[:, :, s] for name, m in masks_oriented.items()}

    pixel_aspect = axis_info["SI"].spacing_mm / axis_info["AP"].spacing_mm
    _save_slice_pngs(base_norm, masks_2d, CT_OVERLAY_COLORS, out_image_path, out_seg_path, pixel_aspect)


def render_ct_implant_fit_overlay(
    ct_path: str,
    femur_mask: np.ndarray,
    implant_fit: dict,
    femur_measurements: dict,
    out_path: str,
) -> dict:
    """
    Renders an axial AP x ML footprint overlay for the top femoral candidate.

    The synthetic demo implant table only contains ML width, so the AP
    footprint uses the patient's measured femoral AP extent. This is a visual
    fit aid for the research prototype, not real manufacturer templating.
    """
    img = nib.load(ct_path)
    ct_data = np.asarray(img.dataobj)
    axis_info = get_axis_info(img.affine)

    ct_oriented = _reorient_to_SI_AP_ML(ct_data, axis_info)
    femur_oriented = _reorient_to_SI_AP_ML(femur_mask, axis_info)

    present_si = np.where(femur_oriented.any(axis=(1, 2)))[0]
    s = int(present_si[len(present_si) // 2]) if present_si.size else ct_oriented.shape[0] // 2
    bone = femur_oriented[s, :, :]
    base_norm = np.clip((ct_oriented[s, :, :].astype(np.float64) + 350) / 1500, 0, 1)

    ap_spacing = axis_info["AP"].spacing_mm
    ml_spacing = axis_info["ML"].spacing_mm
    ap_radius_vox = max(1.0, float(femur_measurements["AP_mm"]) / ap_spacing / 2.0)
    ml_radius_vox = max(1.0, float(implant_fit["size_ml_mm"]) / ml_spacing / 2.0)

    coords = np.argwhere(bone)
    if coords.size:
        center_ap, center_ml = coords.mean(axis=0)
    else:
        center_ap, center_ml = np.array(bone.shape) / 2.0

    ap_grid, ml_grid = np.ogrid[:bone.shape[0], :bone.shape[1]]
    implant = (
        ((ap_grid - center_ap) / ap_radius_vox) ** 2
        + ((ml_grid - center_ml) / ml_radius_vox) ** 2
        <= 1.0
    )

    overlap = implant & bone
    overhang = implant & ~bone
    undercoverage = bone & ~implant
    stripes_a = ((ap_grid + ml_grid) % 12) < 5
    stripes_b = ((ap_grid - ml_grid) % 12) < 5

    rgb = np.stack([base_norm] * 3, axis=-1)
    rgb[overlap] = (0.15, 0.85, 0.36)
    rgb[overhang & stripes_a] = (0.9, 0.18, 0.16)
    rgb[undercoverage & stripes_b] = (1.0, 0.72, 0.18)

    fig = plt.figure(figsize=(5, 5))
    plt.imshow(rgb, origin="upper", aspect=ap_spacing / ml_spacing)
    plt.axis("off")
    plt.tight_layout(pad=0)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "label": implant_fit["label"],
        "size_ml_mm": implant_fit["size_ml_mm"],
        "fit_score_pct": implant_fit["fit_score_pct"],
        "overlay_note": (
            "Synthetic research/demo footprint overlay. Green marks overlap, red hatching marks "
            "candidate overhang, and amber hatching marks bone undercoverage. AP footprint uses "
            "the measured femoral AP extent because the demo size table only defines ML width."
        ),
    }
