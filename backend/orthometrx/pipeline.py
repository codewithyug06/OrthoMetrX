"""
End-to-end MRI analysis pipeline / Track 1 (Step 7): chains segmentation
(Step 1) and orientation (Step 2) into the measurements (Steps 3-4) and OA
heuristic (Step 5), returning one JSON-serializable dict.

Per the CT/TKA addendum, implant sizing no longer comes from these MRI
femur/tibia measurements -- see ct_pipeline.py (Track 2). MRI's role here is
soft tissue (meniscus/OA); femur/tibia bone geometry is still reported below
as informational anatomy, but is not fed into implant matching.
"""
import uuid

import numpy as np

from .interpretation import interpret_mri_result
from .measurements import bone_measurements, masks_from_prediction, meniscus_thickness_by_region
from .oa_score import oa_probability
from .orientation import get_axis_info
from .segmentation import get_segmentation


def run_analysis(
    mri_path: str,
    age_years: float = 60.0,
    patient_id: str = None,
    patient_sex: str = None,
    seg_img=None,
    segmentation_metadata: dict | None = None,
) -> dict:
    if patient_id is None:
        patient_id = str(uuid.uuid4())

    if seg_img is None:
        seg_img = get_segmentation(mri_path)
    pred_data = np.asarray(seg_img.dataobj)
    axis_info = get_axis_info(seg_img.affine)
    masks = masks_from_prediction(pred_data)

    femur = bone_measurements(masks["femur"], axis_info)
    tibia = bone_measurements(masks["tibia"], axis_info)

    meniscus = {
        "medial": meniscus_thickness_by_region(masks["med_men"], axis_info),
        "lateral": meniscus_thickness_by_region(masks["lat_men"], axis_info),
    }

    # Use the overall mean thickness across both menisci and all regions as
    # the single scalar input to the OA heuristic.
    all_means = [
        region["mean_mm"]
        for side in meniscus.values()
        for region in side.values()
        if region["n_columns"] > 0
    ]
    overall_mean_thickness_mm = float(np.mean(all_means)) if all_means else 0.0

    oa = {
        "overall_mean_meniscus_thickness_mm": overall_mean_thickness_mm,
        "probability": oa_probability(overall_mean_thickness_mm, age_years),
        "label": "unvalidated research heuristic",
        "validation_status": "not trained or cohort-calibrated in this repository",
    }

    result = {
        "patient_id": patient_id,
        "patient_sex": patient_sex,
        "age_years": age_years,
        "femur": femur,
        "tibia": tibia,
        "meniscus": meniscus,
        "oa": oa,
        "segmentation": segmentation_metadata or {},
    }
    result["interpretation"] = interpret_mri_result(result)
    return result


if __name__ == "__main__":
    import json

    result = run_analysis("test_image.nii.gz", age_years=60.0)
    print(json.dumps(result, indent=2))
