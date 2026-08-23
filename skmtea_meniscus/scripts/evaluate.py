"""Thin entry point -- see scripts/train.py's docstring for why."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import main

if __name__ == "__main__":
    main()
