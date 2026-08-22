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
feeds meniscus/OA. Results are cached in memory and persisted to SQLite
alongside analyze-time rendered PNG paths. This is still a research
prototype, not production clinical infrastructure.
"""
import os
import tempfile
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from orthometrx.ct_ingest import UnsupportedCTUploadError, ensure_ct_nifti
from orthometrx.ct_pipeline import analyze_from_bones
from orthometrx.ct_segmentation import NoFemurFoundError, get_ct_bones
from orthometrx.pipeline import run_analysis
from orthometrx.render import render_case, render_ct_case, render_ct_implant_fit_overlay
from orthometrx.segmentation import get_segmentation_result
from orthometrx.storage import get_case as get_stored_case
from orthometrx.storage import init_db, save_case, update_summary
from orthometrx.summary import generate_narrative_summary

# The three MRI slice views render.py produces (see render.py's module
# docstring for why central alone isn't enough to show the meniscus).
MRI_VIEWS = ("central", "medial", "lateral")

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("ORTHOMETRX_DATA_DIR", os.path.join(_BACKEND_DIR, "data"))
UPLOAD_DIR = os.environ.get("ORTHOMETRX_UPLOAD_DIR", os.path.join(DATA_DIR, "uploads"))
CT_UPLOAD_DIR = os.environ.get("ORTHOMETRX_CT_UPLOAD_DIR", os.path.join(DATA_DIR, "ct_uploads"))
DB_PATH = os.environ.get("ORTHOMETRX_DB_PATH", os.path.join(DATA_DIR, "orthometrx.sqlite3"))
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CT_UPLOAD_DIR, exist_ok=True)
init_db(DB_PATH)

app = FastAPI(title="OrthoMetrX")


def _cors_origins() -> list[str]:
    raw = os.environ.get("ORTHOMETRX_CORS_ORIGINS", "*").strip()
    if raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)

# case_id -> {"result": dict, "views": {view_name: (image_png_path, segmentation_png_path)}, "mri_path": path}
RESULTS: dict = {}
# case_id -> {"result": dict, "image_png": path, "segmentation_png": path, "ct_path": path}
RESULTS_CT: dict = {}


def _entry_from_storage(case_id: str, modality: str):
    stored = get_stored_case(DB_PATH, case_id)
    if stored is None or stored["modality"] != modality:
        return None
    paths = stored["render_paths"]
    if modality == "MRI":
        return {
            "result": stored["result"],
            "views": paths["views"],
            "mri_path": stored["input_path"],
            "summary": stored.get("summary"),
            "summary_status": stored.get("summary_status"),
        }
    return {
        "result": stored["result"],
        "image_png": paths["image_png"],
        "segmentation_png": paths["segmentation_png"],
        "implant_overlay_png": paths.get("implant_overlay_png"),
        "ct_path": stored["input_path"],
        "summary": stored.get("summary"),
        "summary_status": stored.get("summary_status"),
    }


def _get_mri_entry(case_id: str):
    entry = RESULTS.get(case_id)
    if entry is None:
        entry = _entry_from_storage(case_id, "MRI")
        if entry is not None:
            RESULTS[case_id] = entry
    return entry


def _get_ct_entry(case_id: str):
    entry = RESULTS_CT.get(case_id)
    if entry is None:
        entry = _entry_from_storage(case_id, "CT")
        if entry is not None:
            RESULTS_CT[case_id] = entry
    return entry


def _summary_response(entry: dict, case_id: str, modality: str):
    if entry.get("summary"):
        return {"summary": entry["summary"], "available": True, "status": "complete"}
    try:
        entry["summary"] = generate_narrative_summary(entry["result"])
        entry["summary_status"] = "complete"
        update_summary(DB_PATH, case_id, entry["summary"], "complete")
        return {"summary": entry["summary"], "available": True, "status": "complete"}
    except Exception as e:
        detail = (
            f"Featherless summary unavailable: {e}. The computed {modality} measurements "
            "and rendered images remain available; the summary is not required."
        )
        entry["summary_status"] = "unavailable"
        update_summary(DB_PATH, case_id, None, "unavailable")
        return {"summary": "", "available": False, "status": "unavailable", "detail": detail}


@app.post("/analyze")
async def analyze(file: UploadFile, age_years: float = Form(60.0), patient_sex: str = Form(None)):
    case_id = str(uuid.uuid4())
    mri_path = os.path.join(UPLOAD_DIR, f"{case_id}.nii.gz")
    with open(mri_path, "wb") as f:
        f.write(await file.read())

    try:
        seg = get_segmentation_result(mri_path)
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e))

    result = run_analysis(
        mri_path,
        age_years=age_years,
        patient_id=case_id,
        patient_sex=patient_sex,
        seg_img=seg.image,
        segmentation_metadata={
            "source": seg.source,
            "live_status": seg.live_status,
            "note": seg.message,
        },
    )

    out_paths = {
        view: (
            os.path.join(DATA_DIR, f"{case_id}_image_{view}.png"),
            os.path.join(DATA_DIR, f"{case_id}_segmentation_{view}.png"),
        )
        for view in MRI_VIEWS
    }
    render_case(mri_path, seg.image, out_paths)

    RESULTS[case_id] = {
        "result": result,
        "views": out_paths,
        "mri_path": mri_path,
    }
    save_case(
        DB_PATH,
        case_id=case_id,
        modality="MRI",
        input_path=mri_path,
        result=result,
        render_paths={"views": out_paths},
    )
    return {"id": case_id}


@app.get("/results/{case_id}")
def get_results(case_id: str):
    entry = _get_mri_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return entry["result"]


@app.get("/image/{case_id}")
def get_image(case_id: str, view: str = "central"):
    entry = _get_mri_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if view not in entry["views"]:
        raise HTTPException(status_code=422, detail=f"unknown view '{view}', expected one of {MRI_VIEWS}")
    return FileResponse(entry["views"][view][0], media_type="image/png")


@app.get("/segmentation/{case_id}")
def get_segmentation_png(case_id: str, view: str = "central"):
    entry = _get_mri_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if view not in entry["views"]:
        raise HTTPException(status_code=422, detail=f"unknown view '{view}', expected one of {MRI_VIEWS}")
    return FileResponse(entry["views"][view][1], media_type="image/png")


@app.post("/summary/{case_id}")
def post_summary(case_id: str):
    entry = _get_mri_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return _summary_response(entry, case_id, "MRI")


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
        except ModuleNotFoundError as e:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"CT segmentation dependency is missing: {e.name}. Install TotalSegmentator "
                    "for the femur task; tibia remains optional until an appendicular_bones license is active."
                ),
            )
        except NoFemurFoundError as e:
            raise HTTPException(status_code=422, detail=str(e))
        result = analyze_from_bones(bones, patient_id=case_id, patient_sex=patient_sex)

        image_png = os.path.join(DATA_DIR, f"{case_id}_ct_image.png")
        segmentation_png = os.path.join(DATA_DIR, f"{case_id}_ct_segmentation.png")
        implant_overlay_png = os.path.join(DATA_DIR, f"{case_id}_ct_implant_fit.png")
        render_ct_case(ct_path, bones["masks"]["femur"], bones["masks"]["tibia"], image_png, segmentation_png)
        result["implant_fit_overlay"] = render_ct_implant_fit_overlay(
            ct_path,
            bones["masks"]["femur"],
            result["implant"]["femoral"][0],
            result["femur"],
            implant_overlay_png,
        )

    RESULTS_CT[case_id] = {
        "result": result,
        "image_png": image_png,
        "segmentation_png": segmentation_png,
        "implant_overlay_png": implant_overlay_png,
        "ct_path": ct_path,
    }
    save_case(
        DB_PATH,
        case_id=case_id,
        modality="CT",
        input_path=ct_path,
        result=result,
        render_paths={
            "image_png": image_png,
            "segmentation_png": segmentation_png,
            "implant_overlay_png": implant_overlay_png,
        },
    )
    return {"id": case_id}


@app.get("/results_ct/{case_id}")
def get_results_ct(case_id: str):
    entry = _get_ct_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return entry["result"]


@app.get("/image_ct/{case_id}")
def get_image_ct(case_id: str):
    entry = _get_ct_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return FileResponse(entry["image_png"], media_type="image/png")


@app.get("/segmentation_ct/{case_id}")
def get_segmentation_ct_png(case_id: str):
    entry = _get_ct_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return FileResponse(entry["segmentation_png"], media_type="image/png")


@app.get("/implant_overlay_ct/{case_id}")
def get_implant_overlay_ct_png(case_id: str):
    entry = _get_ct_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    if not entry.get("implant_overlay_png"):
        raise HTTPException(status_code=404, detail="implant overlay unavailable for this case")
    return FileResponse(entry["implant_overlay_png"], media_type="image/png")


@app.post("/summary_ct/{case_id}")
def post_summary_ct(case_id: str):
    entry = _get_ct_entry(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="unknown case id")
    return _summary_response(entry, case_id, "CT")
