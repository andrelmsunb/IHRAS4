"""Step 1 - acquisition and binarisation of the UCI Heart Disease data cited in
the manuscript (ref. b1: Janosi, Steinbrunn, Pfisterer & Detrano, UCI Machine
Learning Repository, dataset 45, https://archive.ics.uci.edu/dataset/45/heart+disease).

The archive of that page is downloaded once; the processed file of each
hospital is extracted and checked against its SHA-256 before use."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import ROOT

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLUMNS[:-1]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]   # Table 4

SITES = {   # hospital -> file inside the UCI archive
    "cleveland": "processed.cleveland.data",          # Cleveland Clinic Foundation
    "hungarian": "processed.hungarian.data",          # Hungarian Institute of Cardiology, Budapest
    "switzerland": "processed.switzerland.data",      # University Hospitals Zurich and Basel
    "va": "processed.va.data",                        # V.A. Medical Center, Long Beach
}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def download(cfg):
    """Fetch the archive cited in the manuscript, extract the needed files and
    verify each one. Returns {site: path}."""
    d = cfg["data"]
    folder = ROOT / d["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    archive = folder / "heart+disease.zip"
    for site in d["sites"]:
        path = folder / SITES[site]
        if not path.exists():
            if not archive.exists():
                urllib.request.urlretrieve(d["archive_url"], archive)
            with zipfile.ZipFile(archive) as z:
                path.write_bytes(z.read(SITES[site]))     # read a known member by name (no extractall)
        digest = sha256_bytes(path.read_bytes())
        if digest != d["sha256"][site]:
            raise RuntimeError(f"checksum mismatch for {path.name}: {digest}")
        paths[site] = path
    return paths


def load(cfg):
    """Return X (13 raw predictors, '?' -> NaN), binary y (num > 0) and the raw
    frame (with a `site` column, never used as a predictor)."""
    frames = []
    for site, path in download(cfg).items():
        f = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
        f.insert(0, "site", site)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    for c in cfg["data"].get("zero_as_missing", []):    # physiologically impossible zeros
        df.loc[df[c] == 0, c] = float("nan")
    y = (df["num"] > 0).astype(int).rename("target")
    return df[FEATURES].astype(float), y, df
