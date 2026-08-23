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
import tempfile
import uuid

from .ct_segmentation import get_ct_bones, tibia_license_available
from .implant import estimate_tibial_from_femoral, match_femoral, match_tibial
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
DISTAL_FEMUR_SEGMENT_MM = 90.0


def analyze_from_bones(
    bones: dict, patient_id: str = None, patient_sex: str = None, mri_tibia_fallback: dict = None
) -> dict:
    """
    Turns a get_ct_bones() result into the analysis dict. Split out from
    run_ct_analysis so a caller (e.g. the API, which also needs the masks
    for rendering) can call get_ct_bones() once and reuse it here rather
    than re-running TotalSegmentator.

    mri_tibia_fallback: optional {"ml_mm": float, "source_case_id": str} --
    when CT's own tibia is unavailable (no appendicular_bones license) AND
    this is supplied, implant.tibial is computed from it instead of being
    omitted. This is deliberately a FALLBACK, not a second opinion: real CT
    tibia data, when available, is always used and this parameter is
    ignored entirely -- MRI's cortical bone edges are less precise than
    CT's bone-window imaging, so a real CT measurement always wins over an
    MRI-derived one when both exist. Every result derived this way carries
    result["tibia_source"] = "mri_linked" (vs "ct") so nothing downstream
    -- the API response, the frontend, a future reader of a saved result --
    can mistake it for a direct CT measurement.

    Tibial sizing has three tiers, each used only when the one above it is
    unavailable, so implant.tibial is populated whenever ANY usable geometry
    exists rather than requiring the licensed model specifically:
      1. "ct"          -- real appendicular_bones tibia segmentation.
      2. "mri_linked"   -- mri_tibia_fallback, above.
      3. "femur_ratio"  -- this CT's own femur ML width as a same-scan proxy
                           (see implant.py's FEMUR_TO_TIBIA_ML_RATIO); the
                           least confident tier, used only when neither 1 nor
                           2 apply. Since femoral measurement is a hard
                           prerequisite for reaching this function at all
                           (NoFemurFoundError stops the pipeline earlier
                           otherwise), this tier is almost always available
                           -- true tibial omission is now rare, reserved for
                           a femur measurement that is somehow still None.
    """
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
        "tibia_source": None,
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
        result["tibia_source"] = "ct"
        implant["tibial"] = [t.__dict__ for t in match_tibial(tibia["ML_mm"])]
    elif mri_tibia_fallback is not None:
        ml_mm = mri_tibia_fallback["ml_mm"]
        result["tibia_source"] = "mri_linked"
        result["tibia_note"] = (
            "CT tibia unavailable -- appendicular_bones license not active "
            f"(license_available={tibia_license_available()}). Sizing below is estimated "
            f"from a linked MRI case ({mri_tibia_fallback['source_case_id']}, tibia ML "
            f"{ml_mm:.1f}mm) instead. MRI's cortical bone edges are less precise than CT's "
            "bone-window imaging -- treat this as lower-confidence than a direct CT "
            "measurement, and only valid if that MRI and this CT are genuinely the same knee."
        )
        implant["tibial"] = [t.__dict__ for t in match_tibial(ml_mm)]
    elif femur.get("ML_mm") is not None:
        # Last resort before a bare omission: this CT's own femoral
        # measurement, always available by this point (a NoFemurFoundError
        # upstream would have stopped the whole analysis before we got
        # here), used as a proxy via implant.py's FEMUR_TO_TIBIA_ML_RATIO.
        # Genuinely a fallback, not a second opinion: real CT tibia data or
        # a linked MRI (checked above) both win over this when available.
        result["tibia_source"] = "femur_ratio"
        result["tibia_note"] = (
            "CT tibia unavailable -- appendicular_bones license not active "
            f"(license_available={tibia_license_available()}) and no MRI case linked. "
            f"Sizing below is estimated directly from this scan's own femoral ML "
            f"measurement ({femur['ML_mm']:.1f}mm) instead, using a 1:1 femur-to-tibia "
            "width proxy (not a validated clinical ratio -- see implant.py's "
            "FEMUR_TO_TIBIA_ML_RATIO). Treat this as the least confident of the three "
            "tibial sizing paths this project supports."
        )
        implant["tibial"] = [t.__dict__ for t in estimate_tibial_from_femoral(femur["ML_mm"])]
    else:
        result["tibia_note"] = (
            "tibia omitted -- no usable geometry available for this case "
            f"(appendicular_bones license_available={tibia_license_available()}, no MRI linked, "
            "no femoral measurement). Femoral sizing above does not depend on this."
        )

    result["interpretation"] = interpret_ct_result(result)
    return result


def run_ct_analysis(
    ct_path: str, patient_id: str = None, patient_sex: str = None, device: str = "cpu",
    mri_tibia_fallback: dict = None,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="ct_seg_") as tmp_out:
        bones = get_ct_bones(ct_path, tmp_out, device=device)
    return analyze_from_bones(
        bones, patient_id=patient_id, patient_sex=patient_sex, mri_tibia_fallback=mri_tibia_fallback
    )


if __name__ == "__main__":
    import json
    import os

    # extra_test_data/ct_dicom_leg/leg_ct.nii.gz, not ct_test_data/s0011 --
    # s0011 is a torso/abdominal CT that happens to include both femurs in
    # its field of view (its own docstring elsewhere in this project
    # acknowledges this: "whole-body/multi-leg CT (e.g. test data)"), not a
    # real knee-focused scan. ct_dicom_leg is an actual leg CT (originally a
    # real DICOM series -- see ct_ingest.py, which was built and tested
    # against this exact case) with a pre-converted .nii.gz sitting right
    # here; it was unused by this dev script until now.
    ct_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "extra_test_data", "ct_dicom_leg", "leg_ct.nii.gz"
    )
    result = run_ct_analysis(ct_path)
    print(json.dumps(result, indent=2))
