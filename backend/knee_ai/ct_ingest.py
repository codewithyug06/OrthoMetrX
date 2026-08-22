"""
CT upload ingestion: accepts either a pre-made NIfTI (.nii/.nii.gz) or a
zipped DICOM series, and always hands ct_pipeline a real .nii.gz path.

Why this exists: real CT acquisitions leave the scanner as a DICOM series
(one file per slice, typically tens to hundreds of files), not a single
.nii.gz -- .nii.gz is a research-tooling convenience format, not what a
clinical CT export actually looks like. Before this module, /analyze_ct
wrote whatever bytes were uploaded straight to a path ending in .nii.gz
regardless of their actual format; a real DICOM upload would silently fail
or be misread as corrupt NIfTI rather than being converted, which is the
"CT isn't using proper images" problem this fixes. `pydicom`/`dicom2nifti`
were already project dependencies (used nowhere before this module), so
this wires up tooling that was already intended to be here.

Why dicom2nifti specifically, and not a hand-rolled pydicom loop: getting
slice ORDER, spacing, and orientation right from a raw DICOM series is
exactly the kind of thing worth not reimplementing -- every downstream
measurement in this project (ML/AP/SI bounding boxes, the distal-femur
crop) is computed in millimeters straight from the NIfTI affine, so a
subtly wrong slice order or spacing here would silently corrupt every
number the pipeline reports without raising an error. dicom2nifti reads
the DICOM position/orientation tags to get this right and is already a
declared dependency.

Why a .zip for the DICOM case rather than accepting many files: the
existing /analyze_ct endpoint (and the bare test frontend) is built around
a single-file upload. A DICOM series is inherently many files, so some
container is required either way; a single .zip keeps the upload a
one-file operation with no API/frontend shape change beyond accepting a
second extension, at the cost of asking the user to zip their DICOM folder
first.
"""
import os
import shutil
import tempfile
import zipfile

NIFTI_EXTENSIONS = (".nii.gz", ".nii")


class UnsupportedCTUploadError(ValueError):
    """Raised when the upload is neither a NIfTI file, a .zip of a DICOM
    series, nor a single DICOM file -- callers should turn this into a
    clear 4xx, not a 500."""


def _looks_like_dicom(path: str) -> bool:
    """DICOM Part 10 files carry the magic bytes b'DICM' at offset 128,
    regardless of extension -- the standard, extension-independent way to
    detect one."""
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def ensure_ct_nifti(upload_bytes: bytes, original_filename: str, dest_nifti_path: str) -> str:
    """
    Given the raw bytes of a CT upload and its original filename, produces
    a real .nii.gz at dest_nifti_path and returns that path.

    - original_filename ending in .nii/.nii.gz: bytes are already NIfTI,
      written through as-is.
    - original_filename ending in .zip: treated as a zipped DICOM series,
      extracted and converted via dicom2nifti.
    - anything else: sniffed for the DICOM magic bytes; a single DICOM
      file is a real but unsupported case (one slice cannot make a volume)
      and raises a clear, actionable error rather than silently
      mis-loading it as NIfTI.
    """
    name_lower = original_filename.lower()

    if name_lower.endswith(NIFTI_EXTENSIONS):
        with open(dest_nifti_path, "wb") as f:
            f.write(upload_bytes)
        return dest_nifti_path

    if name_lower.endswith(".zip"):
        return _convert_dicom_zip(upload_bytes, dest_nifti_path)

    tmp_probe = dest_nifti_path + ".probe"
    with open(tmp_probe, "wb") as f:
        f.write(upload_bytes)
    try:
        if _looks_like_dicom(tmp_probe):
            raise UnsupportedCTUploadError(
                "This looks like a single DICOM slice, not a full series. A CT scan "
                "is normally tens to hundreds of DICOM files (one per slice) -- please "
                "zip the whole series folder and upload the .zip, or upload a .nii.gz."
            )
        raise UnsupportedCTUploadError(
            f"Unrecognized CT upload format for '{original_filename}'. Expected a "
            ".nii.gz/.nii file or a .zip of a DICOM series."
        )
    finally:
        os.remove(tmp_probe)


def _convert_dicom_zip(upload_bytes: bytes, dest_nifti_path: str) -> str:
    import dicom2nifti

    tmp_root = tempfile.mkdtemp(prefix="ct_dicom_")
    try:
        zip_path = os.path.join(tmp_root, "upload.zip")
        with open(zip_path, "wb") as f:
            f.write(upload_bytes)

        dicom_dir = os.path.join(tmp_root, "dicom")
        os.makedirs(dicom_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dicom_dir)

        # A zip may contain the DICOM files at its root or nested one level
        # deep (e.g. zipping the containing folder) -- find the shallowest
        # directory that actually contains .dcm files rather than assuming
        # a fixed layout.
        series_dir = _find_dicom_series_dir(dicom_dir)
        if series_dir is None:
            raise UnsupportedCTUploadError(
                "No DICOM files (.dcm) were found inside the uploaded .zip."
            )

        try:
            dicom2nifti.dicom_series_to_nifti(series_dir, output_file=dest_nifti_path, reorient_nifti=True)
        except dicom2nifti.exceptions.ConversionValidationError as e:
            # Deliberately not caught-and-ignored: dicom2nifti's geometry
            # checks exist specifically to catch a series whose slice
            # spacing isn't actually uniform (missing slices, gantry tilt,
            # a mixed/incomplete export) -- assuming uniform spacing anyway
            # would silently corrupt the SI-axis mm scale that every
            # downstream measurement in this pipeline depends on (see this
            # module's docstring). A hard failure here is the intended,
            # honest outcome, not a bug to route around; only the message
            # is translated out of dicom2nifti's internal error codes.
            code = str(e)
            if "SLICE_INCREMENT_INCONSISTENT" in code:
                raise UnsupportedCTUploadError(
                    "This DICOM series has inconsistent slice spacing (e.g. missing "
                    "slices, gantry tilt, or a mixed/incomplete export) -- the geometry "
                    "isn't reliable enough to convert safely. Please re-export the full, "
                    "unmodified series from the scanner/PACS."
                ) from e
            raise UnsupportedCTUploadError(f"This DICOM series failed a geometry validation check ({code}).") from e
        except Exception as e:
            raise UnsupportedCTUploadError(f"Could not convert the uploaded DICOM series: {e}") from e

        return dest_nifti_path
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _find_dicom_series_dir(root: str):
    for dirpath, _dirnames, filenames in os.walk(root):
        if any(f.lower().endswith(".dcm") for f in filenames):
            return dirpath
    return None
