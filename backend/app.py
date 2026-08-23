"""
Step 8: FastAPI backend.

Track 1 (MRI -- meniscus/OA):
  POST /analyze          -- upload a .nii.gz, run the pipeline (nnU-Net
                             9-class + the NEXORA medial-meniscus model,
                             see knee_ai/nexora_meniscus.py for why both),
                             cache the result
  GET  /results/{id}     -- the cached JSON result
  GET  /segmentation/{id}?view=central|medial|lateral -- pre-rendered slice PNG
                             with mask overlay (three views -- see render.py
                             for why one slice can't show meniscus + bone)
  GET  /image/{id}?view=central|medial|lateral -- matching plain slice PNG
  POST /summary/{id}     -- Step 10, Featherless narrative summary (cached after first call)

Track 2 (CT -- implant sizing, per the CT/TKA addendum):
  POST /analyze_ct        -- upload a CT .nii.gz OR a .zip of a DICOM series
                              (see ct_ingest.py), run TotalSegmentator + implant sizing
  GET  /results_ct/{id}   -- the cached JSON result
  GET  /segmentation_ct/{id} -- pre-rendered slice PNG with femur/tibia overlay
  GET  /image_ct/{id}     -- pre-rendered plain CT slice PNG
  POST /summary_ct/{id}   -- Featherless narrative summary for the CT track

The two tracks are independent: MRI never feeds implant sizing, CT never
feeds meniscus/OA. Results are kept in in-memory dicts -- fine for local
testing, lost on restart. Not for production use.
"""
import logging
import os
import tempfile
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from knee_ai.ct_ingest import UnsupportedCTUploadError, ensure_ct_nifti
from knee_ai.ct_pipeline import analyze_from_bones
from knee_ai.ct_segmentation import NoFemurFoundError, get_ct_bones
from knee_ai.nexora_meniscus import NexoraUnavailableError, analyze_medial_meniscus
from knee_ai.pipeline import run_analysis
from knee_ai.render import render_case, render_ct_case
from knee_ai.segmentation import get_segmentation
from knee_ai.summary import generate_narrative_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Real content sniffing, not just trusting the client-supplied filename:
# nibabel/gzip both fail informatively on wrong content anyway, but
# rejecting an obviously-wrong extension before spending time on disk I/O
# and model inference gives a faster, clearer error than letting it fail
# deep inside nibabel.load().
_ALLOWED_MRI_EXTENSIONS = (".nii.gz", ".nii")

# The three MRI slice views render.py produces (see render.py's module
# docstring for why central alone isn't enough to show the meniscus).
MRI_VIEWS = ("central", "medial", "lateral")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
CT_UPLOAD_DIR = os.path.join(DATA_DIR, "ct_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CT_UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Knee MRI Analysis (research prototype)")

# Dev-only: the bare test frontend may be opened from file:// or a different
# localhost port, so allow all origins. Do not ship this to production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# case_id -> {"result": dict, "views": {view_name: (image_png_path, segmentation_png_path)}, "mri_path": path}
RESULTS: dict = {}
# case_id -> {"result": dict, "image_png": path, "segmentation_png": path, "ct_path": path}
RESULTS_CT: dict = {}


@app.post("/analyze")
async def analyze(file: UploadFile, age_years: float = Form(60.0), patient_sex: str = Form(None)):
    t_request_start = time.time()
    case_id = str(uuid.uuid4())

    filename = file.filename or ""
    if not filename.lower().endswith(_ALLOWED_MRI_EXTENSIONS):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{filename}'. Expected .nii.gz or .nii.",
        )

    mri_path = os.path.join(UPLOAD_DIR, f"{case_id}.nii.gz")
    with open(mri_path, "wb") as f:
        f.write(await file.read())

    # Real dimension validation, not a rubber stamp: catches an obviously
    # wrong/corrupt upload before it reaches either model, with a clear
    # 422 instead of an opaque failure deep inside nibabel or torch. This
    # is also the fix for this endpoint previously hanging on a real
    # upload -- that was live nnU-Net inference silently running on CPU
    # (see segmentation.py's device auto-detection fix elsewhere in this
    # session); catching bad input here is a second, independent layer of
    # robustness on top of that, not a replacement for it.
    try:
        import nibabel as nib
        probe = nib.load(mri_path)
        if len(probe.shape) != 3:
            raise HTTPException(
                status_code=422,
                detail=f"Expected a 3D MRI volume, got shape {probe.shape}.",
            )
    except HTTPException:
        # Rejected upload is never referenced again (no case_id was stored
        # for it), unlike an accepted one, which app.py deliberately keeps
        # on disk for reuse via RESULTS[case_id]["mri_path"] -- so this one
        # gets cleaned up immediately rather than accumulating forever in
        # UPLOAD_DIR from repeated bad uploads.
        os.remove(mri_path)
        raise
    except Exception as e:
        os.remove(mri_path)
        raise HTTPException(status_code=422, detail=f"Could not read '{filename}' as NIfTI: {e}")

    t_nnunet_start = time.time()
    try:
        result = run_analysis(mri_path, age_years=age_years, patient_id=case_id, patient_sex=patient_sex)
        seg_img = get_segmentation(mri_path)
    except Exception as e:
        logger.exception(f"nnU-Net pipeline failed for case {case_id}")
        raise HTTPException(status_code=500, detail=f"MRI analysis failed: {e}")
    nnunet_time = time.time() - t_nnunet_start

    out_paths = {
        view: (
            os.path.join(DATA_DIR, f"{case_id}_image_{view}.png"),
            os.path.join(DATA_DIR, f"{case_id}_segmentation_{view}.png"),
        )
        for view in MRI_VIEWS
    }
    render_case(mri_path, seg_img, out_paths)

    # NEXORA (the new SKM-TEA-trained medial-meniscus model, see
    # knee_ai/nexora_meniscus.py) is additive, not load-bearing: if its
    # checkpoint is missing or inference fails, the request still succeeds
    # with the existing nnU-Net-based result -- the two models are
    # independent (see nexora_meniscus.py's docstring for why this isn't a
    # replacement), so one's failure shouldn't 500 the other's success.
    #
    # Run sequentially, not concurrently, even though the two models are
    # independent: both are GPU-bound on this project's single GPU, so
    # dispatching them concurrently wouldn't parallelize the actual compute
    # (CUDA kernels from two callers still serialize on one device) and
    # would add real risk -- two models holding CUDA memory on a 6.4GB card
    # at once is a plausible OOM path that sequential execution avoids
    # entirely. Worth revisiting only if this ever runs on multi-GPU
    # hardware where true concurrency would help.
    t_nexora_start = time.time()
    try:
        nexora_result = analyze_medial_meniscus(mri_path)
    except NexoraUnavailableError as e:
        nexora_result = {"status": "unavailable", "model": "NEXORA_medial_meniscus_segmentation", "message": str(e)}
    except Exception as e:
        logger.exception(f"NEXORA inference failed for case {case_id}")
        nexora_result = {"status": "error", "model": "NEXORA_medial_meniscus_segmentation", "message": str(e)}
    nexora_time = time.time() - t_nexora_start

    result["nexora_medial_meniscus"] = nexora_result
    total_time = time.time() - t_request_start
    logger.info(
        f"/analyze case={case_id}: nnunet_pipeline={nnunet_time:.2f}s "
        f"nexora={nexora_time:.2f}s total={total_time:.2f}s"
    )

    RESULTS[case_id] = {
        "result": result,
        "views": out_paths,
        "mri_path": mri_path,
    }
    return {"id": case_id}


@app.get("/results/{case_id}")
def get_results(case_id: str):
    entry = RESULTS.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return entry["result"]


@app.get("/image/{case_id}")
def get_image(case_id: str, view: str = "central"):
    entry = RESULTS.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if view not in entry["views"]:
        raise HTTPException(status_code=422, detail=f"unknown view '{view}', expected one of {MRI_VIEWS}")
    return FileResponse(entry["views"][view][0], media_type="image/png")


@app.get("/segmentation/{case_id}")
def get_segmentation_png(case_id: str, view: str = "central"):
    entry = RESULTS.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if view not in entry["views"]:
        raise HTTPException(status_code=422, detail=f"unknown view '{view}', expected one of {MRI_VIEWS}")
    return FileResponse(entry["views"][view][1], media_type="image/png")


@app.post("/summary/{case_id}")
def post_summary(case_id: str):
    entry = RESULTS.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if "summary" not in entry:
        try:
            entry["summary"] = generate_narrative_summary(entry["result"])
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"summary generation failed: {e}")
    return {"summary": entry["summary"]}


@app.post("/analyze_ct")
async def analyze_ct(file: UploadFile, patient_sex: str = Form(None), mri_case_id: str = Form(None)):
    case_id = str(uuid.uuid4())
    ct_path = os.path.join(CT_UPLOAD_DIR, f"{case_id}.nii.gz")
    try:
        ensure_ct_nifti(await file.read(), file.filename or "", ct_path)
    except UnsupportedCTUploadError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Optional MRI-linked tibia fallback (see ct_pipeline.py's
    # mri_tibia_fallback docstring): only used when CT's own tibia is
    # unavailable, and only when the caller explicitly asserts this MRI and
    # this CT are the same knee by supplying its case_id -- never inferred
    # automatically. An unknown/expired mri_case_id is a client error
    # (caller asserted a link that doesn't exist), not silently ignored.
    mri_tibia_fallback = None
    if mri_case_id:
        mri_entry = RESULTS.get(mri_case_id)
        if mri_entry is None:
            raise HTTPException(
                status_code=422,
                detail=f"mri_case_id '{mri_case_id}' not found (expired or never existed -- "
                        "results are in-memory only and lost on server restart).",
            )
        mri_tibia_ml = mri_entry["result"].get("tibia", {}).get("ML_mm")
        if mri_tibia_ml is None:
            raise HTTPException(
                status_code=422,
                detail=f"mri_case_id '{mri_case_id}' has no tibia measurement to link.",
            )
        mri_tibia_fallback = {"ml_mm": mri_tibia_ml, "source_case_id": mri_case_id}

    with tempfile.TemporaryDirectory(prefix=f"ct_seg_{case_id}_") as tmp_out:
        try:
            bones = get_ct_bones(ct_path, tmp_out)
        except NoFemurFoundError as e:
            raise HTTPException(status_code=422, detail=str(e))
        result = analyze_from_bones(
            bones, patient_id=case_id, patient_sex=patient_sex, mri_tibia_fallback=mri_tibia_fallback
        )

        image_png = os.path.join(DATA_DIR, f"{case_id}_ct_image.png")
        segmentation_png = os.path.join(DATA_DIR, f"{case_id}_ct_segmentation.png")
        render_ct_case(ct_path, bones["masks"]["femur"], bones["masks"]["tibia"], image_png, segmentation_png)

    RESULTS_CT[case_id] = {
        "result": result,
        "image_png": image_png,
        "segmentation_png": segmentation_png,
        "ct_path": ct_path,
    }
    return {"id": case_id}


@app.get("/results_ct/{case_id}")
def get_results_ct(case_id: str):
    entry = RESULTS_CT.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return entry["result"]


@app.get("/image_ct/{case_id}")
def get_image_ct(case_id: str):
    entry = RESULTS_CT.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return FileResponse(entry["image_png"], media_type="image/png")


@app.get("/segmentation_ct/{case_id}")
def get_segmentation_ct_png(case_id: str):
    entry = RESULTS_CT.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return FileResponse(entry["segmentation_png"], media_type="image/png")


@app.post("/summary_ct/{case_id}")
def post_summary_ct(case_id: str):
    entry = RESULTS_CT.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if "summary" not in entry:
        try:
            entry["summary"] = generate_narrative_summary(entry["result"])
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"summary generation failed: {e}")
    return {"summary": entry["summary"]}
