"""
Thin wrapper around skmtea_meniscus/ (a sibling project directory, not a
package under backend/) exposing the trained NEXORA medial-meniscus model
to the FastAPI app -- mirrors how segmentation.py/ct_segmentation.py keep
model-specific code out of app.py for the existing nnU-Net/TotalSegmentator
paths.

Why this is a second, additive result rather than a replacement of the
existing meniscus pipeline (pipeline.py, via the nnU-Net model): the
existing model is trained on 342 cases and reports both menisci plus bone
geometry; NEXORA is trained on 10 SKM-TEA volumes (5-fold cross-validated,
see skmtea_meniscus/results/training_results.json for the real numbers)
and targets only the medial meniscus. Given the large gap in training data
size, NEXORA is not expected to outperform the existing model on
segmentation quality -- it's exposed here as an independently-trained,
independently-measured second opinion with its own honestly-reported
metrics, not a silent swap.
"""
import logging
import os
import sys
import time

_SKMTEA_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skmtea_meniscus"))
if _SKMTEA_DIR not in sys.path:
    sys.path.insert(0, _SKMTEA_DIR)

logger = logging.getLogger(__name__)

_CHECKPOINT_PATH = os.path.join(_SKMTEA_DIR, "models", "best_model.pth")


class NexoraUnavailableError(RuntimeError):
    """Raised when the NEXORA checkpoint isn't present (e.g. train.py
    hasn't been run) -- callers should surface this as a clear, honest
    'model not available' response, never fall back to a fabricated
    result."""


def analyze_medial_meniscus(nifti_path: str) -> dict:
    """
    Runs the trained NEXORA model on an arbitrary knee MRI .nii.gz and
    returns the exact response schema this project's spec defines. dice/iou
    are always null here -- this is inference on an unknown patient scan
    with no ground truth available, and this project's rule is to never
    fabricate those numbers for a case where they can't actually be
    computed (real cross-validated dice/iou for the MODEL, as opposed to
    this particular scan, are in skmtea_meniscus/results/metrics.json).
    """
    if not os.path.exists(_CHECKPOINT_PATH):
        raise NexoraUnavailableError(
            f"NEXORA checkpoint not found at {_CHECKPOINT_PATH}. Train it first via "
            "skmtea_meniscus/train.py."
        )

    import measurement as nexora_measurement
    from infer import InvalidMRIError, predict_nifti

    t_total_start = time.time()
    try:
        result = predict_nifti(nifti_path, checkpoint_path=_CHECKPOINT_PATH)
    except InvalidMRIError as e:
        return {
            "status": "error",
            "model": "NEXORA_medial_meniscus_segmentation",
            "message": str(e),
        }

    # Real spacing from this scan's own header (result.voxel_spacing_mm),
    # NOT the SKM-TEA training-data default measurement.py falls back to --
    # see infer.py's predict_nifti docstring for why using the wrong one
    # would silently scale every mm-based number here.
    meas = nexora_measurement.measure_medial_meniscus(result.mask, spacing=result.voxel_spacing_mm)
    total_time = time.time() - t_total_start

    response = {
        "status": "success",
        "model": "NEXORA_medial_meniscus_segmentation",
        "dice": None,
        "iou": None,
        "meniscus_area": meas["meniscus_area_mm2"],
        "meniscus_volume": meas["meniscus_volume_mm3"],
        "mean_thickness_mm": meas["mean_thickness_mm"],
        "max_thickness_mm": meas["max_thickness_mm"],
        "oa_reference": None,
        "confidence": result.confidence,
        "message": "Research prototype only. Trained on 10 SKM-TEA volumes via 5-fold "
                    "cross-validation -- see skmtea_meniscus/results/metrics.json for real, "
                    "held-out-volume Dice/IoU. This is not a diagnostic system.",
        "timing_sec": {
            "preprocessing_time": result.preprocessing_time_sec,
            "inference_time": result.inference_time_sec,
            "postprocessing_time": result.postprocessing_time_sec,
            "total_time": total_time,
        },
    }
    logger.info(
        f"NEXORA inference on {os.path.basename(nifti_path)}: "
        f"preprocessing={result.preprocessing_time_sec:.2f}s inference={result.inference_time_sec:.2f}s "
        f"postprocessing={result.postprocessing_time_sec:.2f}s total={total_time:.2f}s "
        f"confidence={result.confidence:.3f}"
    )
    return response
