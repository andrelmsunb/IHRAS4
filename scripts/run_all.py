"""Reproduce every number, table and figure of the manuscript and write the
step-by-step calculation demonstration.

    python scripts/run_all.py                                   # main analysis (Cleveland, 303)
    python scripts/run_all.py --config configs/four_hospitals.yaml   # four-hospital pool (920)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heartcdss.config import load_config  # noqa: E402
from heartcdss.pipeline import Run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="default: cfg['out'] or outputs")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run = Run(cfg, a.out or cfg.get("out", "outputs")).run()
    if not a.no_report:
        from heartcdss import figures, report
        figures.make_all(run)
        if cfg.get("report", "full") == "full":
            report.write_all(run)
        else:
            report.write_variant(run)
    print(f"done in {run.R['runtime_s']} s -> {run.out}")


if __name__ == "__main__":
    main()
