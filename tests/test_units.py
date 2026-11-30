"""Unit tests of every hand-written calculation. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heartcdss.metrics import clopper_pearson, confusion, proportions, youden  # noqa: E402
from heartcdss.stats import delong_components, delong_test, holm  # noqa: E402


def _brute_delong(y, a, b):
    """Direct O(m n) implementation of DeLong et al. (1988), for cross-checking."""
    def comps(s):
        X, Y = s[y == 1], s[y == 0]
        psi = (X[:, None] > Y[None, :]) + 0.5 * (X[:, None] == Y[None, :])
        return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)
    (A, v10a, v01a), (B, v10b, v01b) = comps(a), comps(b)
    m, n = (y == 1).sum(), (y == 0).sum()
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    S = s10 / m + s01 / n
    z = (A - B) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return A, B, 2 * norm.sf(abs(z))


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    a = y + rng.normal(0, 0.9, 80)
    b = np.round(y + rng.normal(0, 1.2, 80), 1)    # with ties
    return y, a, b


def test_delong_auc_equals_sklearn(toy):
    y, a, b = toy
    auc, _ = delong_components(y, np.vstack([a, b]))
    assert auc[0] == pytest.approx(roc_auc_score(y, a))
    assert auc[1] == pytest.approx(roc_auc_score(y, b))


def test_delong_matches_bruteforce(toy):
    y, a, b = toy
    A, B, p = _brute_delong(y, a, b)
    t = delong_test(y, a, b)
    assert t["auc_a"] == pytest.approx(A) and t["auc_b"] == pytest.approx(B)
    assert t["p"] == pytest.approx(p, rel=1e-9)


def test_delong_identical_scores(toy):
    y, a, _ = toy
    assert delong_test(y, a, a)["p"] == 1.0


def test_holm_hand_example():
    # p = (0.01, 0.04, 0.03, 0.005), m = 4 -> sorted 0.005*4, 0.01*3, 0.03*2, 0.04*1 -> 0.02, 0.03, 0.06, 0.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_clopper_pearson_reference_values():
    # Reference: exact binomial interval, e.g. R binom.test(22, 27)$conf.int = 0.6192, 0.9370
    lo, hi = clopper_pearson(22, 27)
    assert (round(lo, 4), round(hi, 4)) == (0.6192, 0.9370)
    assert clopper_pearson(0, 10)[0] == 0.0 and clopper_pearson(10, 10)[1] == 1.0


def test_manuscript_confusion_matrix_derivations():
    cm = dict(TN=31, TP=22, FP=3, FN=5)
    P = {k: a / b for k, (a, b) in proportions(cm).items()}
    assert sum(cm.values()) == 61
    assert round(P["accuracy"], 3) == 0.869 and round(P["precision"], 3) == 0.880
    assert round(P["recall"], 3) == 0.815 and round(P["specificity"], 3) == 0.912
    assert round(P["f1"], 3) == 0.846 and round(P["npv"], 3) == 0.861


def test_confusion_and_youden():
    y = np.array([0, 0, 1, 1])
    assert confusion(y, [0, 1, 1, 0]) == dict(TP=1, TN=1, FP=1, FN=1)
    j = youden(y, np.array([0.1, 0.4, 0.35, 0.8]))
    assert j["J"] == pytest.approx(0.5)


def test_integer_consistency_of_printed_table3():
    from heartcdss.forensics import integer_consistency
    ic = integer_consistency()
    assert ic[ic.N == 61].accuracy_is_k_over_N.all()
    svm = ic[(ic.N == 61) & (ic.model == "svm_rbf")].iloc[0]
    assert "binary: TP 22, FP 3, FN 5, TN 31" in svm.matrices
    assert (ic[ic.N == 60].n_matrices == 0).all()
