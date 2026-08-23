"""Thin entry point -- the real implementation lives in skmtea_meniscus/train.py
(a sibling of config.py/dataset.py/model.py, not nested under scripts/, so
those modules import each other directly without a package-relative dance).
This file exists to match the requested scripts/train.py layout."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import main

if __name__ == "__main__":
    main()
