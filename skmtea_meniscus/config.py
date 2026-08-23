"""
Configuration for the NEXORA medial-meniscus segmentation pipeline.

Why a separate config module rather than scattering constants across
train.py/evaluate.py/infer.py: every one of those scripts needs the same
paths, split seed, and preprocessing constants, and they must agree
exactly -- e.g. if train.py and infer.py disagreed on CLIP_PERCENTILES,
the model would see differently-normalized inputs at inference than it
was trained on, silently degrading predictions with no error raised.
"""
import os

# ---------------------------------------------------------------------------
# Paths. No hardcoded absolute paths in the pipeline code itself -- these are
# the one place they live, and DATA_DIR is overridable via env var so this
# runs on another machine without editing source.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_THIS_DIR)  # Nexora_1/

DATA_DIR = os.environ.get("SKMTEA_DATA_DIR", "D:/hack")  # where the .h5 files live
CACHE_DIR = os.path.join(_THIS_DIR, "cache")
MODELS_DIR = os.path.join(_THIS_DIR, "models")
RESULTS_DIR = os.path.join(_THIS_DIR, "results")

# ---------------------------------------------------------------------------
# Dataset / label semantics.
#
# Channel order confirmed two ways, not assumed: (1) SKM-TEA's own published
# DATASET.md lists the 6-class seg order as patellar cartilage, femoral
# cartilage, tibial cartilage-medial, tibial cartilage-lateral, meniscus-
# medial, meniscus-lateral; (2) directly sanity-checked against this
# project's actual 10 files by per-channel voxel counts -- channels 2/3
# (tibial cartilage medial/lateral) and 4/5 (meniscus medial/lateral) come
# out as expected similarly-sized *pairs*, which a wrong channel assignment
# would not produce.
# ---------------------------------------------------------------------------
MEDIAL_MENISCUS_CHANNEL = 4
LATERAL_MENISCUS_CHANNEL = 5  # not the training target; kept for reference only

# qDESS acquisition voxel spacing in mm (row, col, slice), i.e. (ML/AP
# in-plane, SI slice thickness) for the 512x512x160 volumes here. NOT read
# from these 10 files -- verified directly that this project's H5 'stats'
# group contains only intensity statistics (min/max/mean/std for
# echo1/echo2/rss), no spacing field. This value is SKM-TEA's published
# qDESS protocol spacing from the dataset's own documentation, cited rather
# than measured per-file. Self-consistency check: 512*0.3125=160mm in-plane
# FOV and 160*0.8=128mm slice-direction coverage are both physically
# plausible for a knee-joint qDESS scan, which is why it's used here instead
# of leaving physical units unimplemented -- but if a future scan turns out
# to differ, mm-based outputs from this pipeline would silently inherit
# that error, which is why every function that uses it accepts spacing as
# an explicit parameter rather than a hidden global.
VOXEL_SPACING_MM = (0.3125, 0.3125, 0.8)

# ---------------------------------------------------------------------------
# Preprocessing.
# ---------------------------------------------------------------------------
# Percentile clipping before intensity normalization: raw qDESS echo1
# intensities have a long high-intensity tail (fluid, vessels) that would
# otherwise dominate min-max scaling and compress the cartilage/meniscus
# intensity range into a narrow band. Clipping at the 0.5/99.5 percentile
# (computed per-volume, not globally, since intensity scale varies by scan)
# is a standard, mild robust-normalization choice -- aggressive enough to
# remove the tail's effect, mild enough not to clip real anatomy.
CLIP_PERCENTILES = (0.5, 99.5)

# Slices are used at native 512x512 resolution -- NOT downsampled. Meniscus
# cross-sections are already only a few pixels thick in-plane at native
# res; downsampling to e.g. 256x256 would shrink genuinely thin meniscus
# regions toward single-pixel width, directly fighting the "make meniscus
# measurable" goal of this whole project. Native resolution is affordable
# because the architecture is 2.5D (2D convolutions over a 3-channel
# slice stack), not full 3D -- see model.py's docstring.
SLICE_SIZE = (512, 512)

# ---------------------------------------------------------------------------
# Model / training.
# ---------------------------------------------------------------------------
ENCODER_NAME = "resnet34"
ENCODER_WEIGHTS = "imagenet"
IN_CHANNELS = 3  # echo1(z-1), echo1(z), echo1(z+1) -- see model.py docstring

RANDOM_SEED = 42
N_FOLDS = 5  # patient-level CV; see train.py docstring for why over one fixed split

# Measured directly (not guessed) on this project's GPU (RTX 4050 Laptop,
# 6.4GB VRAM): batch=16 peaks at 3.91GB forward+backward, batch=24 at
# 5.79GB (too close to the ceiling once DataLoader/CUDA-context/augmentation
# overhead is added), batch=32 at 7.67GB (would OOM). 16 leaves ~2.5GB
# headroom for that overhead while still being 4x fewer optimizer steps per
# epoch than the naive batch=4 default.
BATCH_SIZE = 16
# 0, not >0: Windows multiprocessing DataLoader workers use spawn, which
# re-imports this module tree per worker and has caused real, observed
# instability in this project's session (a segfault in an unrelated
# inference process earlier). Each __getitem__ here is cheap (a slice of an
# already-cached, memory-mapped-by-numpy array plus lightweight scipy
# augmentation), so single-process loading isn't the bottleneck training
# speed depends on -- the GPU forward/backward pass is.
NUM_WORKERS = 0
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 1.0

# Slice sampling: training on all 160 slices/volume unfiltered would be
# ~75-85% empty-of-meniscus slices (measured: 25-54 of 160 slices per volume
# actually contain medial meniscus). Oversampling positives (all positive
# slices + an equal-ish count of negative slices per epoch) keeps the
# effective per-batch class balance sane without discarding the negative
# examples entirely -- the model still needs to see "no meniscus here" to
# avoid a trivial always-predict-something bias.
NEGATIVE_TO_POSITIVE_RATIO = 1.0

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
