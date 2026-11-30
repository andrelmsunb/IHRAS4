"""Reconciliation of the printed results with the cited data.

1. integer_consistency(): for every row of Table 3, enumerate all confusion
   matrices of N = 60 (stated test size) and N = 61 (size implied by the printed
   confusion matrix) and keep those that reproduce the printed accuracy,
   precision and F1 to one decimal (binary, macro, weighted and negative-class
   averaging are all tried).
2. protocol_search(): a bounded, pre-declared grid of plausible protocol
   readings (label coding x split recipe x stratification x evaluated subset),
   each run with seed 42 and the manuscript hyperparameters, scored by how many
   printed Table 3 accuracies and whether the printed confusion matrix appear.

Purpose: to find out whether ANY reasonable reading of the described protocol
yields the printed numbers. Nothing found here is used to change the main results.
"""
import itertools

import pandas as pd
from sklearn.model_selection import train_test_split as tts

from .metrics import confusion
from .models import LABELS, ORDER

TABLE3 = {"svm_rbf": (86.9, 88.0, 84.6), "adaboost": (85.2, 84.6, 82.4), "logreg": (85.2, 87.5, 83.0),
          "knn": (83.6, 85.7, 82.1), "svm_linear": (82.0, 83.3, 80.0), "gboost": (82.0, 84.0, 80.0),
          "nbayes": (80.3, 82.1, 78.6), "rforest": (77.0, 78.9, 75.0), "dtree": (73.8, 75.0, 72.4)}
PRINTED_CM = dict(TP=22, FP=3, FN=5, TN=31)


def _r1(x):
    return round(100 * x + 1e-9, 1)


def _averaged(TP, FP, FN, TN):
    N = TP + FP + FN + TN
    p1 = TP / (TP + FP) if TP + FP else 0.0
    q1 = TP / (TP + FN) if TP + FN else 0.0
    p0 = TN / (TN + FN) if TN + FN else 0.0
    q0 = TN / (TN + FP) if TN + FP else 0.0
    f1 = 2 * p1 * q1 / (p1 + q1) if p1 + q1 else 0.0
    f0 = 2 * p0 * q0 / (p0 + q0) if p0 + q0 else 0.0
    w1, w0 = (TP + FN) / N, (TN + FP) / N
    return {"binary": (p1, f1), "macro": ((p1 + p0) / 2, (f1 + f0) / 2),
            "weighted": (w1 * p1 + w0 * p0, w1 * f1 + w0 * f0), "negative class": (p0, f0)}


def integer_consistency():
    rows = []
    for N in (60, 61):
        for m, (a, p, f) in TABLE3.items():
            k = round(a / 100 * N)
            sols = []
            for P in range(1, N):
                for TP in range(P + 1):
                    for FP in range(N - P + 1):
                        FN, TN = P - TP, N - P - FP
                        if _r1((TP + TN) / N) != a:
                            continue
                        for avg, (pp, ff) in _averaged(TP, FP, FN, TN).items():
                            if _r1(pp) == p and _r1(ff) == f:
                                sols.append(f"{avg}: TP {TP}, FP {FP}, FN {FN}, TN {TN}")
            rows.append(dict(N=N, model=m, label=LABELS[m], accuracy=a, precision=p, f1=f,
                             accuracy_is_k_over_N=_r1(k / N) == a, k=k if _r1(k / N) == a else None,
                             n_matrices=len(sols), matrices="; ".join(sols)))
    return pd.DataFrame(rows)


SPLITS = {
    "A: test 60, then val 61 (Table 2 sizes)": lambda X, y, s: _two(X, y, 60, 61, s),
    "B: test 0.2, then val 0.25": lambda X, y, s: _two(X, y, 0.2, 0.25, s),
    "C: hold-out 0.4, halved into val/test": lambda X, y, s: _halves(X, y, s),
    "D: test 0.2, then val 0.2": lambda X, y, s: _two(X, y, 0.2, 0.2, s),
}


def _two(X, y, t, v, strat):
    Xd, Xt, yd, yt = tts(X, y, test_size=t, stratify=y if strat else None, random_state=42)
    Xa, Xv, ya, yv = tts(Xd, yd, test_size=v, stratify=yd if strat else None, random_state=42)
    return Xa, ya, Xv, yv, Xt, yt


def _halves(X, y, strat):
    Xa, Xr, ya, yr = tts(X, y, test_size=0.4, stratify=y if strat else None, random_state=42)
    Xv, Xt, yv, yt = tts(Xr, yr, test_size=0.5, stratify=yr if strat else None, random_state=42)
    return Xa, ya, Xv, yv, Xt, yt


def protocol_search(run):
    """Every reading is evaluated on each 61-row subset it produces (the printed matrix has 61 patients)."""
    printed_k = {m: round(v[0] / 100 * 61) for m, v in TABLE3.items()}
    rows = []
    for coding, split, strat in itertools.product(["num > 0 (UCI)", "num == 0 (inverted)"], SPLITS, [True, False]):
        y = run.y if coding.startswith("num > 0") else 1 - run.y
        Xa, ya, Xv, yv, Xt, yt = SPLITS[split](run.X, y, strat)
        for subset, (Xe, ye), refit in [("validation", (Xv, yv), False), ("test", (Xt, yt), True)]:
            if len(ye) != 61:
                continue
            correct, hits = {}, 0
            for k in ORDER:
                pr = (run.model(k, 42).fit(Xa, ya).predict_proba(Xe)[:, 1] >= 0.5).astype(int)
                correct[k] = int((pr == ye.values).sum())
                hits += correct[k] == printed_k[k]
            m = run.model("svm_rbf", 42, clf__C=0.1, clf__gamma="scale")
            if refit:
                m.fit(pd.concat([Xa, Xv]), pd.concat([ya, yv]))
            else:
                m.fit(Xa, ya)
            cm = confusion(ye, (m.predict_proba(Xe)[:, 1] >= 0.5).astype(int))
            rows.append(dict(label_coding=coding, split=split, stratified=strat, subset=subset,
                             positives=int(ye.sum()), table3_accuracies_matched=f"{hits}/9",
                             svm_manuscript_params_cm=f"TP {cm['TP']}, FP {cm['FP']}, FN {cm['FN']}, TN {cm['TN']}",
                             printed_cm_reproduced=cm == PRINTED_CM,
                             correct_counts=", ".join(f"{k}:{v}" for k, v in correct.items())))
    return pd.DataFrame(rows).sort_values(["printed_cm_reproduced", "table3_accuracies_matched"],
                                          ascending=False)
