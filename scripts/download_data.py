"""Download the dataset cited in the manuscript (UCI dataset 45, archive of
https://archive.ics.uci.edu/dataset/45/heart+disease) and verify the SHA-256 of
the processed file of each of the four hospitals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heartcdss.config import load_config  # noqa: E402
from heartcdss.data import download  # noqa: E402

if __name__ == "__main__":
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "four_hospitals.yaml")
    for site, path in download(cfg).items():
        print(f"verified {site:12s} {path}")
