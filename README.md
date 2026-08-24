# OrthoMetrX

OrthoMetrX is a research-prototype orthopedic imaging workstation for knee MRI and CT review. It combines a React/Vite frontend with a FastAPI backend that can analyze knee MRI studies for meniscus and osteoarthritis-related geometry, and CT studies for femur/tibia geometry and synthetic implant-size ranking.

The project is designed to make automated imaging output inspectable: measurements, overlays, interpretation notes, optional narrative summaries, and raw JSON remain visible to the reviewer.

> Clinical status: OrthoMetrX is not production clinical infrastructure and is not a diagnostic device. The current codebase contains research heuristics, prototype implant matching, and model dependencies that must be validated before any clinical use.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Core Capabilities](#core-capabilities)
- [System Architecture](#system-architecture)
- [Workflow](#workflow)
- [Model Architecture](#model-architecture)
- [Measurement Logic](#measurement-logic)
- [Frontend Architecture](#frontend-architecture)
- [Backend Architecture](#backend-architecture)
- [API Reference](#api-reference)
- [Repository Structure](#repository-structure)
- [Data and Storage](#data-and-storage)
- [Environment Variables](#environment-variables)
- [Local Setup](#local-setup)
- [Running the Project](#running-the-project)
- [Testing and Validation](#testing-and-validation)
- [Limitations](#limitations)
- [Deployment Notes](#deployment-notes)
- [Security and Privacy Notes](#security-and-privacy-notes)
- [Roadmap](#roadmap)

## Problem Statement

Orthopedic knee imaging review often requires switching between scan viewers, segmentation outputs, measurement tables, templating tools, and narrative reports. This fragmentation makes it harder to inspect the evidence behind a measurement and harder to separate validated findings from prototype output.

OrthoMetrX addresses this by placing upload, analysis, image overlays, measurements, interpretation notes, optional summaries, and raw API payloads into one review-focused workspace.

## Objectives

- Provide a clear MRI workflow for meniscus regional thickness, basic bone geometry, and an osteoarthritis-related research heuristic.
- Provide a separate CT workflow for bone geometry and total knee arthroplasty sizing support.
- Keep CT implant sizing independent from MRI soft-tissue analysis.
- Preserve evidence visibility through plain images, segmentation overlays, implant-fit overlays, structured measurements, and raw JSON.
- Make model and clinical limitations explicit in both code and interface.
- Support local experimentation with NIfTI MRI/CT files and zipped CT DICOM series.

## Core Capabilities

### MRI Track

- Accepts knee MRI uploads in `.nii.gz` format.
- Uses nnU-Net segmentation output with 9 anatomical labels.
- Reports femur and tibia mediolateral/AP measurements.
- Splits medial and lateral meniscus masks into anterior, middle, and posterior regions.
- Computes regional mean and maximum meniscus thickness.
- Computes an unvalidated OA probability heuristic from age and mean meniscus thickness.
- Renders central, medial, and lateral plain/segmentation overlay images.
- Provides deterministic interpretation notes and optional Featherless narrative summaries.

### CT Track

- Accepts CT uploads as `.nii.gz` or zipped DICOM series.
- Converts supported zipped DICOM series to NIfTI.
- Uses TotalSegmentator for femur segmentation.
- Uses licensed TotalSegmentator `appendicular_bones` tibia segmentation when available.
- Crops the distal femur before measuring to avoid whole-femur bounding-box distortion.
- Ranks synthetic femoral and optional tibial implant sizes by ML-width fit score.
- Renders plain CT slice, segmentation overlay, and femoral implant-fit overlay.
- Provides deterministic interpretation notes and optional Featherless narrative summaries.

## System Architecture

```text
User
  |
  v
React + Vite frontend
  |  upload file / request summaries / render results
  v
FastAPI backend
  |
  +-- MRI pipeline
  |     +-- nnU-Net fallback or live cascade inference
  |     +-- anatomical measurements
  |     +-- OA heuristic
  |     +-- PNG rendering
  |
  +-- CT pipeline
  |     +-- DICOM-to-NIfTI ingestion when needed
  |     +-- TotalSegmentator femur/tibia masks
  |     +-- distal femur crop
  |     +-- implant-size ranking
  |     +-- PNG rendering
  |
  +-- SQLite persistence
  |
  +-- optional Featherless summary API
```

## Workflow

### MRI Workflow

1. Reviewer opens the workspace and selects the MRI meniscus/OA tab.
2. Reviewer uploads a knee MRI NIfTI file and optionally enters age/sex context.
3. Backend saves the upload under `backend/data/uploads`.
4. Segmentation is loaded from a known fallback prediction when the file fingerprint matches a bundled sample, or live nnU-Net cascade inference is started for other files.
5. The pipeline extracts anatomical masks for cartilage, meniscus, femur, tibia, and patella.
6. Measurements are computed in millimeters from image affine/orientation metadata.
7. The backend renders plain and segmentation overlay PNGs for central, medial, and lateral views.
8. Result JSON and render paths are persisted to SQLite.
9. Frontend displays case summary, measurements, overlays, deterministic interpretation, optional AI summary, and raw JSON.

### CT Workflow

1. Reviewer selects the CT implant sizing tab.
2. Reviewer uploads CT as `.nii.gz` or a zipped DICOM series.
3. Backend normalizes the input to a CT NIfTI file under `backend/data/ct_uploads`.
4. TotalSegmentator segments femur using the free `total` task.
5. Tibia segmentation runs only when the `appendicular_bones` license is available.
6. Femur mask is cropped to the distal segment before ML/AP measurement.
7. Synthetic femoral and optional tibial implant tables are ranked by distance from measured ML width.
8. Backend renders CT image, segmentation overlay, and implant-fit overlay.
9. Frontend displays sizing candidates, evidence images, interpretation notes, optional summary, and raw JSON.

## Model Architecture

### MRI Segmentation

The MRI segmentation path is built around nnU-Net v2 with a two-stage cascade:

- Stage 1: `3d_lowres` model localizes the joint.
- Stage 2: `3d_cascade_fullres` model refines segmentation using the low-resolution prediction as context.
- Default trainer/plans: `nnUNetTrainer__nnUNetResEncUNetMPlans`.
- Default checkpoint: `checkpoint_final.pth`.
- Default fold: `1`.
- Default device: CPU, configurable through `ORTHOMETRX_NNUNET_DEVICE`.

The code intentionally uses the cascade path for live uploads so real-upload behavior matches the bundled fallback/demo prediction path as closely as possible. CPU inference can be slow; GPU inference is recommended for meaningful interactive use.

### MRI Segmentation Classes

| Label | Structure |
| --- | --- |
| 0 | Background |
| 1 | Patellar cartilage |
| 2 | Femoral cartilage |
| 3 | Medial tibial cartilage |
| 4 | Lateral tibial cartilage |
| 5 | Medial meniscus |
| 6 | Lateral meniscus |
| 7 | Femur bone |
| 8 | Tibia bone |
| 9 | Patella bone |

### CT Segmentation

The CT track uses TotalSegmentator:

- Femur: `total` task with `femur_left` and `femur_right` ROI subset.
- Tibia: optional `appendicular_bones` task with `tibia` ROI subset.
- If both femurs are present, the pipeline selects the side with more segmented voxels instead of merging both sides.
- If no femur is detected, the API returns a user-facing 422 error.
- Tibia is treated as optional because the relevant task requires a license.

### Narrative Summary Model

Narrative summaries are optional and generated through the Featherless chat-completions API. The backend instructs the model to summarize only numbers already present in the JSON and to avoid diagnostic language.

## Measurement Logic

### Orientation-Aware Measurements

Measurements use scan affine/orientation metadata so reported values are in millimeters rather than raw voxel counts.

### Bone Geometry

Femur and tibia ML/AP values are computed from segmentation-mask bounding-box extents along anatomical axes. For MRI, the knee-cropped field of view makes local bounding boxes suitable for the prototype.

For CT, the femur may be a whole-femur segmentation. The pipeline crops to the distal femur segment before measuring to reduce shaft-angle drift in ML bounding-box width.

### Meniscus Thickness

Each meniscus mask is divided across the AP axis into:

- Anterior
- Middle
- Posterior

Within each region, the pipeline measures the longest SI-axis run of meniscus voxels for each local column, then reports:

- `max_mm`
- `mean_mm`
- `n_columns`

### OA Heuristic

The OA output is an unvalidated research heuristic. It uses:

- Overall mean meniscus thickness across valid meniscus regions.
- Patient age.
- Static coefficients defined in the backend.

It is not trained or cohort-calibrated in this repository.

### Implant Sizing

The implant ranking is a simplified synthetic sizing table:

- 10 femoral sizes.
- 10 tibial sizes.
- ML-width range: 55-95 mm.
- Fit score decreases with distance from the size reference width.

This is not a vendor chart and is not a substitute for clinical templating.

## Frontend Architecture

The frontend is a single React application built with Vite and TypeScript.

Key files:

- `frontend/src/App.tsx`: application shell, landing page, workspace, MRI/CT workflows, result rendering, summary actions, raw JSON display.
- `frontend/src/styles.css`: clinical workstation visual system, responsive layout, buttons, panels, image/result surfaces.
- `frontend/src/main.tsx`: React entry point.
- `frontend/vite.config.ts`: Vite config with optional host/port environment support.
- `frontend/public/assets`: static images and branding assets used by the UI.

Frontend routes are client-side:

- `/`: landing page.
- `/app`: analysis workspace.

The frontend API base defaults to `window.location.origin` and can be overridden with `VITE_API_BASE_URL`.

## Backend Architecture

The backend is a FastAPI application.

Key files:

- `backend/app.py`: API server, upload handling, CORS, case cache, persistence calls, route definitions.
- `backend/orthometrx/segmentation.py`: MRI segmentation fallback registry and live nnU-Net cascade inference.
- `backend/orthometrx/pipeline.py`: MRI analysis pipeline.
- `backend/orthometrx/ct_ingest.py`: CT upload normalization and DICOM zip ingestion.
- `backend/orthometrx/ct_segmentation.py`: TotalSegmentator femur/tibia segmentation.
- `backend/orthometrx/ct_pipeline.py`: CT geometry and implant sizing pipeline.
- `backend/orthometrx/measurements.py`: mask splitting, bone dimensions, meniscus regional thickness, distal femur crop.
- `backend/orthometrx/orientation.py`: anatomical axis/orientation helpers.
- `backend/orthometrx/implant.py`: synthetic implant-size tables and fit scoring.
- `backend/orthometrx/oa_score.py`: OA probability heuristic.
- `backend/orthometrx/interpretation.py`: deterministic explanation layer.
- `backend/orthometrx/render.py`: PNG rendering for plain images, segmentation overlays, and implant overlay.
- `backend/orthometrx/storage.py`: SQLite persistence for cases, results, render paths, and summary status.
- `backend/orthometrx/summary.py`: optional Featherless narrative summary generation.

## API Reference

### MRI Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/analyze` | Upload MRI `.nii.gz`, run MRI pipeline, return case ID |
| `GET` | `/results/{case_id}` | Fetch MRI result JSON |
| `GET` | `/image/{case_id}?view=central|medial|lateral` | Fetch plain MRI slice PNG |
| `GET` | `/segmentation/{case_id}?view=central|medial|lateral` | Fetch MRI segmentation overlay PNG |
| `POST` | `/summary/{case_id}` | Generate or fetch MRI narrative summary |

### CT Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/analyze_ct` | Upload CT `.nii.gz` or zipped DICOM series, run CT pipeline, return case ID |
| `GET` | `/results_ct/{case_id}` | Fetch CT result JSON |
| `GET` | `/image_ct/{case_id}` | Fetch plain CT slice PNG |
| `GET` | `/segmentation_ct/{case_id}` | Fetch CT segmentation overlay PNG |
| `GET` | `/implant_overlay_ct/{case_id}` | Fetch femoral implant-fit overlay PNG |
| `POST` | `/summary_ct/{case_id}` | Generate or fetch CT narrative summary |

## Repository Structure

```text
.
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── data/
│   └── orthometrx/
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.ts
│   ├── public/assets/
│   └── src/
├── model/
│   ├── README.md
│   ├── config.json
│   ├── dataset.json
│   ├── plans.json
│   ├── nnUNet_raw/
│   ├── nnUNet_preprocessed/
│   ├── nnUNet_results/
│   └── training_logs/
├── ct_test_data/
├── extra_test_data/
├── DESIGN.md
├── UX-CONTRACT.md
├── premium-ui.json
├── skills-lock.json
├── .env.example
└── README.md
```

### Folder Notes

- `backend/data` is runtime data: uploads, CT uploads, rendered PNGs, and SQLite database.
- `ct_test_data` contains CT sample data and output femur masks.
- `extra_test_data/mri` contains additional MRI images, labels, and live prediction examples.
- `extra_test_data/ct_dicom_leg` contains CT DICOM-series test data and derived NIfTI/mask outputs.
- `model` contains nnU-Net metadata and local model/data directories. The model README states that weights and local validation reports are not fully published in this checkout.

## Data and Storage

The API stores:

- Uploaded MRI files in `backend/data/uploads`.
- Uploaded or converted CT files in `backend/data/ct_uploads`.
- Rendered PNG images in `backend/data`.
- Case metadata, result JSON, render paths, summaries, and summary status in `backend/data/orthometrx.sqlite3`.

The backend also keeps in-memory caches for recently analyzed cases, but SQLite is the durable local source used by the API when a case is not in memory.

## Environment Variables

Copy `.env.example` to `backend/.env` or export equivalent variables before running the backend.

### Frontend

| Variable | Purpose |
| --- | --- |
| `VITE_API_BASE_URL` | Backend API base URL. Example: `http://127.0.0.1:8000` |
| `VITE_DEV_HOST` | Optional Vite dev host |
| `VITE_DEV_PORT` | Optional Vite dev port |

### Backend Storage and CORS

| Variable | Default |
| --- | --- |
| `ORTHOMETRX_DATA_DIR` | `backend/data` |
| `ORTHOMETRX_UPLOAD_DIR` | `backend/data/uploads` |
| `ORTHOMETRX_CT_UPLOAD_DIR` | `backend/data/ct_uploads` |
| `ORTHOMETRX_DB_PATH` | `backend/data/orthometrx.sqlite3` |
| `ORTHOMETRX_CORS_ORIGINS` | `*` |

### MRI nnU-Net

| Variable | Default |
| --- | --- |
| `ORTHOMETRX_MODEL_DIR` | `model` |
| `ORTHOMETRX_SAMPLE_IMAGE` | `model/test_data/test_image.nii.gz` |
| `ORTHOMETRX_SAMPLE_PREDICTION` | `model/test_data/test_prediction_cascade.nii.gz` |
| `ORTHOMETRX_EXTRA_MRI_DIR` | `extra_test_data/mri` |
| `ORTHOMETRX_NNUNET_DATASET` | `Dataset500_KneeMRI` |
| `ORTHOMETRX_NNUNET_TRAINER_PLANS` | `nnUNetTrainer__nnUNetResEncUNetMPlans` |
| `ORTHOMETRX_NNUNET_LOWRES_CONFIG` | `3d_lowres` |
| `ORTHOMETRX_NNUNET_CASCADE_CONFIG` | `3d_cascade_fullres` |
| `ORTHOMETRX_NNUNET_CHECKPOINT` | `checkpoint_final.pth` |
| `ORTHOMETRX_NNUNET_FOLDS` | `1` |
| `ORTHOMETRX_NNUNET_DEVICE` | `cpu` |

### CT / TotalSegmentator

| Variable | Default |
| --- | --- |
| `ORTHOMETRX_TOTALSEG_DEVICE` | `cpu` |
| `ORTHOMETRX_DISTAL_FEMUR_SEGMENT_MM` | `90.0` |

### Featherless Summary

| Variable | Default |
| --- | --- |
| `FEATHERLESS_API_URL` | `https://api.featherless.ai/v1/chat/completions` |
| `FEATHERLESS_MODEL` | `Qwen/Qwen2.5-7B-Instruct` |
| `FEATHERLESS_MAX_TOKENS` | `350` |
| `FEATHERLESS_TIMEOUT_SECONDS` | `45` |
| `FEATHERLESS_API_KEY` | empty |

If `FEATHERLESS_API_KEY` is not set, measurement results and images still work. Summary endpoints return an unavailable status.

## Local Setup

### Prerequisites

- Python 3.10+ recommended.
- Node.js and npm.
- For MRI live inference: PyTorch and nnU-Net v2-compatible model files.
- For CT segmentation: TotalSegmentator.
- For optional tibia segmentation: valid TotalSegmentator `appendicular_bones` license.

### Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
```

Edit `backend/.env` as needed for model paths, API keys, CORS, and device settings.

### Frontend Setup

```bash
cd frontend
npm install
```

For local development with the backend on port 8000, create `frontend/.env`:

```bash
VITE_API_BASE_URL=http://127.0.0.1:8000
```

## Running the Project

### Start Backend

```bash
cd backend
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open API docs at:

```text
http://127.0.0.1:8000/docs
```

### Start Frontend

```bash
cd frontend
npm run dev
```

Open the Vite URL shown in the terminal, usually:

```text
http://127.0.0.1:5173
```

### Production Frontend Build

```bash
cd frontend
npm run build
```

The built frontend is emitted to `frontend/dist`.

## Testing and Validation

Current lightweight validation options:

```bash
cd frontend
npm run build
```

Manual backend checks:

```bash
cd backend
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then use `/docs` or the frontend workspace to upload sample MRI/CT files.

Important validation gap: this repository does not include a full clinical validation report. Do not claim segmentation accuracy, diagnostic performance, implant-sizing accuracy, runtime benchmarks, DSC, AUC, sensitivity, or specificity from this checkout unless those numbers are generated and documented separately.

## Limitations

- Research prototype only; not approved or validated for clinical diagnosis.
- MRI OA probability is a heuristic, not a trained or cohort-calibrated disease model.
- MRI pipeline does not detect meniscal tears, extrusion, signal abnormality, effusion, or bone marrow lesions.
- CT pipeline does not assess bone density, rotational alignment, or mechanical axis.
- Implant sizing uses a synthetic size table, not a vendor-specific chart.
- CPU nnU-Net inference can be slow.
- TotalSegmentator tibia segmentation requires a license and is optional.
- The model directory in this checkout contains metadata and local directories, but no complete published validation package.
- Uploaded studies are stored on local disk unless storage paths are changed.

## Deployment Notes

- Configure `ORTHOMETRX_CORS_ORIGINS` for the deployed frontend origin instead of using `*`.
- Set durable paths for `ORTHOMETRX_DATA_DIR` and `ORTHOMETRX_DB_PATH`.
- Use GPU-backed infrastructure for practical live MRI/CT segmentation workloads.
- Keep PHI out of local/test deployments unless the environment has appropriate controls.
- Ensure API keys such as `FEATHERLESS_API_KEY` are provided through secret management, not committed files.
- Serve `frontend/dist` through a static host or reverse proxy, with API requests routed to the FastAPI service.

## Security and Privacy Notes

- Uploaded medical images can contain sensitive health information.
- The prototype stores input files, rendered images, and result JSON locally.
- There is no authentication or authorization layer in the current FastAPI app.
- There is no automatic retention policy or deletion workflow.
- Summary generation can send result JSON to an external API if enabled.

Any production path should add authentication, authorization, audit logging, encryption, retention controls, deployment hardening, and formal privacy review.

## Roadmap

- Add automated backend tests for MRI and CT API flows.
- Add documented model-weight acquisition and validation procedure.
- Add runtime job queue for long-running segmentation tasks.
- Add authenticated case management.
- Add configurable retention/deletion workflows.
- Add vendor-specific implant templates only when properly licensed and clinically reviewed.
- Add deployment manifests for a controlled environment.
- Add formal evaluation reports for segmentation quality and measurement reproducibility.

## License

The model README references MIT licensing for the nnU-Net knee model documentation. Confirm licensing for all datasets, model weights, third-party dependencies, and sample imaging data before redistribution or production use.

