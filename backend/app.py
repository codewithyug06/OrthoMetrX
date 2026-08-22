"""
Step 8: FastAPI backend.

Track 1 (MRI -- meniscus/OA):
  POST /analyze          -- upload a .nii.gz, run the pipeline, cache the result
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
import os
import tempfile
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from knee_ai.ct_ingest import UnsupportedCTUploadError, ensure_ct_nifti
from knee_ai.ct_pipeline import analyze_from_bones
from knee_ai.ct_segmentation import NoFemurFoundError, get_ct_bones
from knee_ai.pipeline import run_analysis
from knee_ai.render import render_case, render_ct_case
from knee_ai.segmentation import get_segmentation
from knee_ai.summary import generate_narrative_summary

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
    case_id = str(uuid.uuid4())
    mri_path = os.path.join(UPLOAD_DIR, f"{case_id}.nii.gz")
    with open(mri_path, "wb") as f:
        f.write(await file.read())

    result = run_analysis(mri_path, age_years=age_years, patient_id=case_id, patient_sex=patient_sex)

    seg_img = get_segmentation(mri_path)
    out_paths = {
        view: (
            os.path.join(DATA_DIR, f"{case_id}_image_{view}.png"),
            os.path.join(DATA_DIR, f"{case_id}_segmentation_{view}.png"),
        )
        for view in MRI_VIEWS
    }
    render_case(mri_path, seg_img, out_paths)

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
async def analyze_ct(file: UploadFile, patient_sex: str = Form(None)):
    case_id = str(uuid.uuid4())
    ct_path = os.path.join(CT_UPLOAD_DIR, f"{case_id}.nii.gz")
    try:
        ensure_ct_nifti(await file.read(), file.filename or "", ct_path)
    except UnsupportedCTUploadError as e:
        raise HTTPException(status_code=422, detail=str(e))

    with tempfile.TemporaryDirectory(prefix=f"ct_seg_{case_id}_") as tmp_out:
        try:
            bones = get_ct_bones(ct_path, tmp_out)
        except NoFemurFoundError as e:
            raise HTTPException(status_code=422, detail=str(e))
        result = analyze_from_bones(bones, patient_id=case_id, patient_sex=patient_sex)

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
