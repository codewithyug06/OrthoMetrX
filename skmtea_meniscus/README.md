# NEXORA medial-meniscus segmentation

A real, trained deep-learning model for medial-meniscus segmentation from
knee MRI, trained on 10 real SKM-TEA volumes and integrated into the
existing OrthoMetrX FastAPI backend's `/analyze` endpoint.

**This is a research prototype, not a diagnostic system.** See
[Limitations](#limitations) below, especially regarding sample size.

## 1. Dataset structure

10 SKM-TEA HDF5 files (`D:/hack/MTR_*.h5` by default; override with the
`SKMTEA_DATA_DIR` env var). Each file:

| Dataset | Shape | Dtype |
|---|---|---|
| `echo1` | (512, 512, 160) | int16 |
| `echo2` | (512, 512, 160) | int16 |
| `seg` | (512, 512, 160, 6) | bool (one-hot) |

`seg` channel order (confirmed against SKM-TEA's own published DATASET.md
*and* sanity-checked against this project's actual files by per-channel
voxel counts, since these H5 files carry no in-file label-name metadata):
0=patellar cartilage, 1=femoral cartilage, 2=tibial cartilage-medial,
3=tibial cartilage-lateral, **4=meniscus-medial (this project's target)**,
5=meniscus-lateral.

**Voxel spacing is not embedded in these H5 files** (verified directly --
the `stats` group holds only intensity min/max/mean/std, no
spacing/orientation fields). All mm-based outputs use SKM-TEA's published
qDESS protocol spacing, `(0.3125, 0.3125, 0.8)` mm, as a cited constant
(`config.VOXEL_SPACING_MM`), not a per-file measurement.

## 2. Preprocessing

Per volume (`dataset.py`):
1. Percentile-clip `echo1` at (0.5, 99.5) percentile, per-volume (not a
   global constant -- intensity scale varies by scan).
2. Min-max scale the clipped range to `[0, 1]` float32.
3. Extract the medial-meniscus channel (`seg[..., 4]`) as a binary mask --
   no resizing/interpolation anywhere in this pipeline, so the "use
   nearest-neighbor for masks" concern doesn't arise.
4. Cache both to `.npy` per subject under `cache/` (420MB H5 read +
   percentile computation is too slow to repeat every epoch).

**Input design: 2.5D, 3 channels** = `echo1(z-1), echo1(z), echo1(z+1)`,
native 512x512 resolution (no downsampling -- meniscus is already only a
few pixels thick in-plane; shrinking further fights the entire point of
this project). Boundary slices (z=0, z=last) clamp their missing neighbor
rather than zero-pad, so every channel always shows real tissue.

Native-resolution slices with only-3 stacked channels (not `echo1+echo2`,
not a wider 5-slice stack) was chosen specifically because 3 channels
matches a pretrained ImageNet encoder's expected input shape exactly --
see [Model architecture](#3-model-architecture) for why that pairing
matters at this data scale.

## 3. Model architecture

U-Net (`segmentation_models_pytorch`) with a **pretrained ResNet34
encoder** (ImageNet weights), `in_channels=3`, 1 output class (logits).
~24.4M parameters.

With only 10 volumes, data scarcity -- not architecture capacity -- is the
binding constraint. A pretrained encoder already has generic low-level
visual features (edges, textures); training only has to adapt those to MRI
intensities and learn the meniscus-specific decoder, a far easier problem
at this sample size than learning features from scratch. An Attention
U-Net's extra gating parameters would need data to fit well, which isn't
available here; a full 3D U-Net doesn't fit in 6.4GB VRAM at
512x512x160 and would need far more than 10 volumes to avoid severe
overfitting at its much larger parameter count.

## 4. Loss function

`DiceLoss + BCEWithLogitsLoss`, equal 1:1 weight (`losses.py`). Medial
meniscus is a tiny fraction of even a positive slice (measured:
11k-56k voxels out of ~42M per volume) -- plain BCE alone lets
"predict background everywhere" reach deceptively low loss. Dice+BCE
(not Dice+Focal/Tversky) was used specifically to avoid tuning an extra
hyperparameter (alpha/beta/gamma) against a validation set of only 10
volumes, where that tuning would risk overfitting the loss-function choice
itself.

## 5. Training command

```bash
cd skmtea_meniscus
python train.py
```

Runs 5-fold **patient-level** (not slice-level) cross-validation --
`sklearn.model_selection.KFold` splits the 10 *files*, so no slice from a
held-out volume can appear in that fold's training set. AdamW,
`ReduceLROnPlateau` on validation Dice, mixed precision (`torch.autocast`
+ `GradScaler`), gradient clipping (max norm 1.0), early stopping (patience
10, max 60 epochs), seed 42 throughout. Saves `models/best_model.pth`
(best-validation-epoch weights) and `models/last_model.pth` (final-epoch
weights) from whichever fold had the best slice-level validation Dice --
that fold's own 2 held-out volumes are that checkpoint's real, unseen
validation set (see [Limitations](#limitations) on what "deployed model"
means here).

## 6. Evaluation command

```bash
python evaluate.py
```

Reads `results/training_results.json` (already contains real per-volume
metrics computed by `train.py` on genuinely held-out folds -- this script
does not recompute them) and writes: `training_history.png`,
`dice_curve.png`, `iou_curve.png`, `metrics.json`, `metrics.csv`, plus
qualitative `test_overlay_0N.png` (MRI | Ground Truth | Prediction |
Overlay) and `error_map_0N.png` (TP green / FP red / FN blue) for the
deployment checkpoint's own held-out volumes.

## 7. Inference command

```bash
python infer.py path/to/scan.nii.gz [checkpoint_path]
```

## 8. API startup command

```bash
cd ../backend
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## 9. Website integration

`backend/knee_ai/nexora_meniscus.py` wraps `infer.py` + `measurement.py`
and is called from `backend/app.py`'s existing `POST /analyze` endpoint.
**Additive, not a replacement**: the existing nnU-Net-based result
(femur/tibia geometry, both menisci, OA heuristic -- trained on 342 cases)
is unchanged; NEXORA's output is attached under a new
`"nexora_medial_meniscus"` key in the same response. If the NEXORA
checkpoint is missing or inference fails, `/analyze` still returns
successfully with the existing result -- the two models are independent by
design (see `nexora_meniscus.py`'s docstring for why outright replacing a
342-case model with a 10-case one is not a scientifically defensible
default).

Response schema for `nexora_medial_meniscus`:
```json
{
  "status": "success",
  "model": "NEXORA_medial_meniscus_segmentation",
  "dice": null,
  "iou": null,
  "meniscus_area": 0.0,
  "meniscus_volume": 0.0,
  "mean_thickness_mm": 0.0,
  "max_thickness_mm": 0.0,
  "oa_reference": null,
  "confidence": 0.0,
  "message": "Research prototype only. ...",
  "timing_sec": {"preprocessing_time": 0.0, "inference_time": 0.0, "postprocessing_time": 0.0, "total_time": 0.0}
}
```
`dice`/`iou` are always `null` for a real inference request -- there is no
ground truth for an unknown patient scan, and this project's rule is never
to fabricate them. Real, cross-validated dice/iou for the *model* (not this
particular scan) live in `results/metrics.json`.

`confidence` is the mean sigmoid probability **at the predicted positive
voxels only** (not diluted by the easy, vast background majority) -- a
legitimate model-derived signal, but NOT a calibrated probability of
correctness (no calibration study was performed). Do not present it as
"% chance this is right."

## 10. Limitations

- **10 training volumes is a small-data regime.** 5-fold cross-validation
  (not one arbitrary split) is used specifically because a single 1-2
  volume "test set" at this scale would be dominated by which particular
  volume(s) landed in it. Even so, mean±std across 10 held-out volumes is
  not a claim of clinical-grade generalization.
- **The deployed checkpoint trained on 8 of the 10 available volumes**,
  not all 10 -- see `models/best_model.pth`'s saved metadata
  (`trained_on_subjects`, `validated_on_subjects`) for exactly which.
- **Voxel spacing is a cited protocol constant, not measured per-file**
  (see [Dataset structure](#1-dataset-structure)).
- **This model is very likely NOT more accurate than the project's
  existing nnU-Net-based meniscus segmentation**, which is trained on 342
  cases (vs. 10 here) and covers both menisci plus bone geometry. NEXORA is
  exposed as an independent, independently-measured second opinion, not
  presented as an upgrade.
- **The OA-analysis-vs-KL-grade correlation part of the original spec is
  not implemented.** No OAI clinical data (Kellgren-Lawrence grades) was
  found anywhere on the development machine -- this was verified by
  searching before starting, not assumed. `oa_reference` in the API
  response is always `null` for this reason.
- **`confidence` is not calibrated** -- see [Website integration](#9-website-integration)
  above.
- No hard request timeout is implemented on the FastAPI side (this
  project's existing architecture uses in-memory dicts and synchronous
  request handling throughout -- "not for production use" per `app.py`'s
  own docstring). GPU inference is fast enough in practice that this
  hasn't been a problem in testing, but a genuinely production-grade
  deployment would need a background task queue.
