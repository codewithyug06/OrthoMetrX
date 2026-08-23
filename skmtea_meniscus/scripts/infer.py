"""Thin entry point -- see scripts/train.py's docstring for why."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infer import predict_nifti  # noqa: F401 -- re-exported for `from scripts.infer import predict_nifti`

if __name__ == "__main__":
    import runpy
    runpy.run_module("infer", run_name="__main__")
