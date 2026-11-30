"""Protocol tests on the real data (downloaded on first use, SHA-256 verified)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heartcdss.config import load_config  # noqa: E402
from heartcdss.models import ORDER, make_model  # noqa: E402
from heartcdss.pipeline import Run  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    r = Run(load_config(), out=str(tmp_path_factory.mktemp("o")))
    r.step_01_data(), r.step_03_split()
    return r


def test_data_counts(run):
    assert run.R["data"]["n"] == 303
    assert (run.R["data"]["n_disease"], run.R["data"]["n_no_disease"]) == (139, 164)
    assert run.R["data"]["missing"] == {"ca": 4, "thal": 2}


def test_split_sizes_and_disjoint(run):
    assert [run.R["split"][k]["n"] for k in ("train", "validation", "test")] == [182, 61, 60]
    idx = [set(run.X_tr.index), set(run.X_va.index), set(run.X_te.index)]
    assert not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2])


def test_split_is_deterministic(run):
    r2 = Run(load_config(), out=str(run.out))
    r2.step_01_data(), r2.step_03_split()
    assert list(r2.X_te.index) == list(run.X_te.index)


def test_preprocessing_fitted_on_training_rows_only(run):
    m = make_model("logreg", 42).fit(run.X_tr, run.y_tr)
    sc = m.named_steps["prep"].named_transformers_["rest"]
    assert np.allclose(sc.mean_, run.X_tr[list(sc.feature_names_in_)].mean().values)
    assert not np.allclose(sc.mean_, run.X[list(sc.feature_names_in_)].mean().values)


@pytest.mark.parametrize("key", ORDER)
def test_every_model_fits(run, key):
    p = make_model(key, 42).fit(run.X_tr, run.y_tr).predict_proba(run.X_va)[:, 1]
    assert p.shape == (61,) and np.all((p >= 0) & (p <= 1))


def test_stage_dependencies():
    from heartcdss.pipeline import STEPS
    from heartcdss.stages import STAGES, required_steps
    assert required_steps(1) == STEPS[:2]
    assert required_steps(8) == STEPS
    assert set(STEPS) == {s for st in STAGES.values() for s in st["steps"]}


def test_four_hospital_pool_of_cited_dataset():
    from heartcdss import data as D
    X, y, raw = D.load(load_config(Path(__file__).resolve().parents[1] / "configs" / "four_hospitals.yaml"))
    assert len(X) == 920 and int(y.sum()) == 509
    assert raw.site.value_counts().to_dict() == {"cleveland": 303, "hungarian": 294, "va": 200, "switzerland": 123}
    assert (X["chol"] == 0).sum() == 0          # impossible zeros recoded as missing
