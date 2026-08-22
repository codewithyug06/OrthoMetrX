"""
Track 2 pipeline (CT/TKA addendum): CT -> femur (+ tibia if licensed) ->
implant sizing. Independent from the MRI pipeline (pipeline.py) -- soft
tissue analysis (meniscus/OA) stays on MRI; bone geometry for implant
templating comes from CT, the modality actually used for that in practice.

Reuses measurements.bone_measurements (bounding box x voxel spacing)
unchanged -- CT and MRI both carry real spacing metadata, so the same
measurement code works on either modality's mask output. The femur mask IS
cropped before that reused measurement runs, though -- see
crop_to_distal_segment's docstring in measurements.py for why: a
general-purpose CT segmenter returns the whole femur, not a knee-local
crop, and the bounding box needs a local region to mean anything.
"""
import os
import tempfile
import uuid

from .ct_segmentation import get_ct_bones, tibia_license_available
from .implant import match_femoral, match_tibial
from .interpretation import interpret_ct_result
from .measurements import bone_measurements, crop_to_distal_segment
from .orientation import get_axis_info

# How much of the distal femur to keep before measuring ML/AP width. Needs
# to comfortably span both femoral condyles (the epicondylar line implant
# sizing actually cares about) without reaching so far proximal that the
# femur's natural shaft angle re-introduces mediolateral drift into the
# bounding box. 90mm is generously larger than the condylar region itself
# (real epicondylar-to-joint-line distances are well under that) while
# still short enough, relative to a ~400mm+ whole femur, that shaft-angle
# drift over that short a segment stays negligible next to the ~55-95mm
# widths being measured.
DISTAL_FEMUR_SEGMENT_MM = float(os.environ.get("ORTHOMETRX_DISTAL_FEMUR_SEGMENT_MM", "90.0"))
DEFAULT_CT_DEVICE = os.environ.get("ORTHOMETRX_TOTALSEG_DEVICE", "cpu")


def analyze_from_bones(bones: dict, patient_id: str = None, patient_sex: str = None) -> dict:
    """Turns a get_ct_bones() result into the analysis dict. Split out from
    run_ct_analysis so a caller (e.g. the API, which also needs the masks
    for rendering) can call get_ct_bones() once and reuse it here rather
    than re-running TotalSegmentator."""
    if patient_id is None:
        patient_id = str(uuid.uuid4())

    masks = bones["masks"]
    axis_info = get_axis_info(bones["reference_image"].affine)

    distal_femur_mask = crop_to_distal_segment(masks["femur"], axis_info, DISTAL_FEMUR_SEGMENT_MM)
    femur = bone_measurements(distal_femur_mask, axis_info)
    implant = {"femoral": [f.__dict__ for f in match_femoral(femur["ML_mm"])]}

    result = {
        "patient_id": patient_id,
        "patient_sex": patient_sex,
        "modality": "CT",
        "femur": femur,
        "tibia": None,
        "implant": implant,
    }

    if masks["tibia"] is not None:
        # Tibia doesn't get the same distal-crop treatment: TotalSegmentator's
        # appendicular_bones task labels the tibia as a shorter proximal
        # segment already (see ct_segmentation.py), so its bounding box is
        # already local to the joint. Revisit if that stops holding once the
        # license is active and this is tested against real tibia masks.
        tibia = bone_measurements(masks["tibia"], axis_info)
        result["tibia"] = tibia
        implant["tibial"] = [t.__dict__ for t in match_tibial(tibia["ML_mm"])]
    else:
        result["tibia_note"] = (
            "tibia omitted -- appendicular_bones license not active "
            f"(license_available={tibia_license_available()}). "
            "Femoral sizing above does not depend on this."
        )

    result["interpretation"] = interpret_ct_result(result)
    return result


def run_ct_analysis(ct_path: str, patient_id: str = None, patient_sex: str = None, device: str | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="ct_seg_") as tmp_out:
        bones = get_ct_bones(ct_path, tmp_out, device=device or DEFAULT_CT_DEVICE)
    return analyze_from_bones(bones, patient_id=patient_id, patient_sex=patient_sex)


if __name__ == "__main__":
    import json
    import os

    ct_path = os.path.join(os.path.dirname(__file__), "..", "..", "ct_test_data", "s0011", "ct.nii.gz")
    result = run_ct_analysis(ct_path)
    print(json.dumps(result, indent=2))
