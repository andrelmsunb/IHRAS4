"""Stage 3 of the manuscript framework (Fig. 1): stratified_split.

Runs every pipeline step this stage depends on, prints its tables and points
to the matching calculation file.   Usage: python scripts/stage3_stratified_split.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heartcdss.stages import run_stage  # noqa: E402

if __name__ == "__main__":
    run_stage(3)
