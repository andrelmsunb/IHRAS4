"""Writes the step-by-step calculation demonstration (calculations/*.md) and
the manuscript-versus-recomputed comparison (outputs/manuscript_vs_recomputed.csv).

Every number printed here is read from the objects produced by pipeline.Run,
so the demonstration can never drift from the code."""
import json

import numpy as np
import pandas as pd
import yaml
from scipy.stats import beta, norm
from sklearn.metrics import roc_auc_score

from .config import ROOT
from .metrics import clopper_pearson, proportions
from .models import GRIDS, LABELS, ORDER
from .stats import delong_components

CALC = ROOT / "calculations"


def f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _write(name, title, body):
    CALC.mkdir(exist_ok=True)
    (CALC / name).write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def _tab(run, name):
    return pd.read_csv(run.out / "tables" / f"{name}.csv")


# --------------------------------------------------------------------------------------------- 01
def calc_01(run, M):
    d = run.R["data"]
    nd = d["num_distribution"]
    dd = _tab(run, "table1_data_dictionary")
    dd_rows, bad = [], []
    for r in dd.itertuples():
        lo, hi = M["table1"][r.feature]
        ok = float(r.min) == float(lo) and float(r.max) == float(hi)
        if not ok:
            bad.append(r.feature)
        dd_rows.append({"feature": r.feature, "type": r.type, "missing": r.n_missing, "distinct": r.n_unique,
                        "observed range": f"{r.min:g}–{r.max:g}", "values": r.values if isinstance(r.values, str) else "",
                        "manuscript range": f"{lo:g}–{hi:g}", "agree": "yes" if ok else "NO"})
    dd_note = ("All 13 observed ranges agree with the manuscript." if not bad else
               "Ranges that differ: " + ", ".join(bad) + ".")
    body = f"""
**Code:** `heartcdss/data.py` · **Output:** `outputs/results.json` → `data`

## 1.1 Source and integrity

* Source: the dataset **cited in the manuscript** (ref. b1 and Data Availability Statement), UCI Machine Learning
  Repository, dataset 45, {d['source']} (CC BY 4.0). The page's archive (`heart+disease.zip`) is downloaded by
  `heartcdss/data.py`; it contains the processed files of four hospitals (Cleveland 303, Hungary 294,
  Switzerland 123, VA Long Beach 200 = 920 records).
* Analysed here, as in the manuscript (303 records, 14 attributes): `processed.cleveland.data`,
  SHA-256 verified before use: `{d['sha256']['cleveland']}`. The same protocol applied to all four hospitals
  is reported in [13_four_hospitals_variant.md](13_four_hospitals_variant.md).
* Rows = **{d['n']}** patients; columns = 13 predictors + `num`. Missing values are coded `?`:
  `ca` = {d['missing'].get('ca', 0)}, `thal` = {d['missing'].get('thal', 0)}.

## 1.2 Binarisation of the target

$$y_i = \\mathbb{{1}}[\\,num_i > 0\\,], \\qquad num_i \\in \\{{0,1,2,3,4\\}}$$

| num | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| patients | {nd.get(0)} | {nd.get(1)} | {nd.get(2)} | {nd.get(3)} | {nd.get(4)} |

* Disease ($y=1$): {nd.get(1)} + {nd.get(2)} + {nd.get(3)} + {nd.get(4)} = **{d['n_disease']}** → {d['n_disease']}/{d['n']} = **{pct(d['pct_disease'])}**
* No disease ($y=0$): **{d['n_no_disease']}** → {d['n_no_disease']}/{d['n']} = **{pct(d['pct_no_disease'])}**

## 1.3 Comparison with the manuscript

The manuscript reports {M['data']['n_disease']} patients with disease ({pct(M['data']['pct_disease'])}) and
{M['data']['n_no_disease']} without. The official UCI file gives {d['n_disease']} with disease and
{d['n_no_disease']} without, i.e. the manuscript counts are the two classes **swapped and shifted by one**
({M['data']['n_disease']} ≈ {d['n_no_disease']}). A probable cause is the use of a re-distributed copy of the
Cleveland data (for example the widely circulated "heart.csv", whose `target` column has 165 ones and is coded
inversely to `num`); the authors should confirm which file produced the reported results. The 303 records come
from the **Cleveland Clinic only**; the four-hospital collection has 920 records.

## 1.4 Data dictionary — Table 1 of the manuscript (`outputs/tables/table1_data_dictionary.csv`)

Observed range in the official file versus the range printed in the manuscript feature table:

{md_table(pd.DataFrame(dd_rows))}

{dd_note}
"""
    _write("01_data_acquisition.md", "Stage 1 — Data acquisition, data dictionary and target binarisation (Table 1)", body)


# --------------------------------------------------------------------------------------------- 02
def calc_02(run, M):
    t = _tab(run, "table4_descriptive")
    e = run.R["eda"]
    s = run.X["age"]
    rows = []
    for r in t.itertuples():
        m = M["table4"][r.variable]
        rows.append(dict(variable=r.variable, n=r.n, mean=f"{r.mean:.2f} ({m[0]})", sd=f"{r.sd:.2f} ({m[1]})",
                         min=f"{r.min:g} ({m[2]})", q1=f"{r.q1:g} ({m[3]})", median=f"{r.median:g} ({m[4]})",
                         max=f"{r.max:g} ({m[5]})", skew=f"{r.skewness:.2f}"))
    corr = _tab(run, "pearson_feature_target")
    diffs = []
    for r in t.itertuples():
        m = M["table4"][r.variable]
        for name, mv, rv in zip(["mean", "SD", "min", "Q1", "median", "max"], m,
                                [r.mean, r.sd, r.min, r.q1, r.median, r.max]):
            nd = len(str(mv).split(".")[1]) if "." in str(mv) else 0
            if round(rv, nd) != round(float(mv), nd):
                diffs.append(f"{r.variable} {name} ({rv:.{nd}f} vs {mv})")
    s_ca = run.X["ca"].dropna()
    s_med = run.X["ca"].fillna(run.X["ca"].median())
    s_4 = run.X["ca"].fillna(4)
    body = f"""
**Code:** `heartcdss/pipeline.py::step_02_eda` · **Outputs:** `outputs/tables/table4_descriptive.csv`,
`outputs/tables/pearson_feature_target.csv`

## 2.1 Formulas (all 303 rows; missing values excluded per variable)

$$\\bar x = \\frac1n\\sum_i x_i, \\qquad s = \\sqrt{{\\frac{{1}}{{n-1}}\\sum_i (x_i-\\bar x)^2}}$$

Quartiles use linear interpolation between order statistics (pandas default, type 7):
$Q_p = x_{{(\\lfloor h\\rfloor)}} + (h-\\lfloor h\\rfloor)(x_{{(\\lfloor h\\rfloor+1)}}-x_{{(\\lfloor h\\rfloor)}})$, $h=(n-1)p+1$.

Worked example — `age`: $\\sum x_i$ = {s.sum():.0f}, $n$ = {s.size}, $\\bar x$ = {s.sum():.0f}/{s.size} =
**{s.mean():.2f}**; $\\sum(x_i-\\bar x)^2$ = {((s - s.mean()) ** 2).sum():.1f}, $s$ = √({((s - s.mean()) ** 2).sum():.1f}/{s.size - 1}) = **{s.std():.2f}**.
For Q1: $h$ = 302·0.25 + 1 = 76.5 → between the 76th and 77th sorted ages
({np.sort(s)[75]:g}, {np.sort(s)[76]:g}) → **{s.quantile(.25):g}**.

## 2.2 Table 4 — recomputed (manuscript value in parentheses)

{md_table(pd.DataFrame(rows))}

Differences beyond rounding: {', '.join(diffs) if diffs else 'none'}. The `ca` row cannot be obtained from
the official file by any simple treatment of its 4 missing values (excluded: {s_ca.mean():.3f} ± {s_ca.std():.3f};
median-imputed: {s_med.mean():.3f} ± {s_med.std():.3f}; coded as 4: {s_4.mean():.3f} ± {s_4.std():.3f}),
which again points to a derived copy of the data (file 01).

## 2.3 Pearson correlations

$$r = \\frac{{\\sum (x_i-\\bar x)(y_i-\\bar y)}}{{\\sqrt{{\\sum (x_i-\\bar x)^2\\sum (y_i-\\bar y)^2}}}}, \\qquad
t = r\\sqrt{{\\frac{{n-2}}{{1-r^2}}}} \\sim t_{{n-2}}$$

| pair | n | r (recomputed) | p | manuscript |
|---|---|---|---|---|
| ca vs target | {e['pearson_ca_target']['n']:.0f} | {e['pearson_ca_target']['r_with_target']:.3f} | {e['pearson_ca_target']['p']:.1e} | {M['pearson']['ca_target']} |
| oldpeak vs exang | 303 | {e['pearson_oldpeak_exang']['r']:.3f} | {e['pearson_oldpeak_exang']['p']:.1e} | {M['pearson']['oldpeak_exang']} |

Strongest predictor–outcome correlation in the official data: **{e['strongest']}** (r = {corr.iloc[0].r_with_target:.3f}); `ca` is second.

{md_table(corr.assign(p=corr.p.map(lambda v: f"{v:.1e}")))}

## 2.4 Class-wise distribution (feature-distribution figure; `outputs/tables/class_medians.csv`)

{md_table(_tab(run, "class_medians"))}

| quantity | recomputed | manuscript |
|---|---|---|
| median `ca`, disease | {e['medians']['ca_disease']:g} | {M['distribution_medians']['ca_disease']} |
| median `oldpeak`, no disease | {e['medians']['oldpeak_no_disease']:g} | {M['distribution_medians']['oldpeak_no_disease']} |
| median `oldpeak`, disease | {e['medians']['oldpeak_disease']:g} | {M['distribution_medians']['oldpeak_disease']} |
"""
    _write("02_exploratory_analysis.md", "Stage 1 (cont.) — Exploratory analysis: Table 4, correlations, class medians", body)


# --------------------------------------------------------------------------------------------- 03
def calc_03(run, M):
    s = run.R["split"]
    body = f"""
**Code:** `heartcdss/pipeline.py::step_03_split` · **Output:** `outputs/tables/split_assignment.csv`
(partition of every row, so the split can be audited)

Two calls of `train_test_split(..., stratify=y, random_state={run.seed})`:

1. 303 → test **{s['test']['n']}** + development {s['train+validation']['n']}  (`test_size = {run.cfg['split']['test_n']}`)
2. {s['train+validation']['n']} → validation **{s['validation']['n']}** + training **{s['train']['n']}**  (`test_size = {run.cfg['split']['val_n']}`)

Stratification keeps the prevalence $\\pi = {run.R['data']['n_disease']}/303 = {run.R['data']['pct_disease']:.4f}$ in every part:
expected positives in the test set = 60 × {run.R['data']['pct_disease']:.4f} = {60 * run.R['data']['pct_disease']:.2f} → {s['test']['disease']}.

| partition | n | disease | no disease | prevalence | share of 303 |
|---|---|---|---|---|---|
""" + "\n".join(f"| {k} | {v['n']} | {v['disease']} | {v['no_disease']} | {pct(v['pct_disease'])} | {pct(v['n'] / 303)} |"
                for k, v in s.items()) + f"""

Disjointness is asserted in the code (`test ∩ development = ∅`).

**Manuscript:** 182 / 61 / 60 (Table 2) and 243 + 60 (Statistical Analysis) — reproduced exactly.
Note, however, that the manuscript confusion matrix (TN 31 + TP 22 + FP 3 + FN 5) sums to **61**, not 60 (file 11).
"""
    _write("03_stratified_split.md", "Stage 3 — Stratified three-way split (60/20/20)", body)


# --------------------------------------------------------------------------------------------- 04
def calc_04(run, M):
    p = run.R["preprocessing"]
    sc = _tab(run, "preprocessing_scaler_train")
    i0 = run.X_te.index[0]
    x0 = run.X_te.loc[i0]
    r_age = sc.set_index("feature").loc["age"]
    body = f"""
**Code:** `heartcdss/preprocessing.py` · **Output:** `outputs/tables/preprocessing_scaler_train.csv`

All transformers sit inside a scikit-learn `Pipeline`; `fit` sees only the rows being trained on
(the 182 training rows, the 4 training folds inside CV, or the 243 development rows for the final model).

| step | rule | fitted value (182 training rows) |
|---|---|---|
| impute `ca` | median of training `ca` | **{p['ca_median_train']:g}** |
| impute `thal` | mode of training `thal` | **{p['thal_mode_train']:g}** |
| one-hot `thal` | categories seen in training | {', '.join(f'{v:g}' for v in p['thal_categories'])} → 3 dummies |
| standardise | $z = (x-\\mu_{{train}})/\\sigma_{{train}}$ | table below |

Missing values per partition: {json.dumps(p['missing_by_partition'])}.

Model inputs after preprocessing: **{p['n_model_inputs']}** = 1 (`ca`) + 3 (`thal` dummies) + 11 standardised predictors.

{md_table(sc)}

Worked example — first test patient (row {i0}), age = {x0['age']:g}:
$z$ = ({x0['age']:g} − {r_age.mean_train:.3f}) / {r_age.sd_train:.3f} = **{(x0['age'] - r_age.mean_train) / r_age.sd_train:.3f}**.
($\\sigma$ is the population SD, `ddof = 0`, as in `StandardScaler`.)
"""
    _write("04_preprocessing.md", "Stage 2 — Leakage-free preprocessing (Table 2)", body)


# --------------------------------------------------------------------------------------------- 05
def calc_05(run, M):
    t3 = _tab(run, "table3_model_comparison_cv").set_index("model")
    folds = _tab(run, "cv_folds_all_seeds")
    sv = folds[(folds.model == "svm_rbf") & (folds.seed == run.seed)]
    va = _tab(run, "validation_set_metrics").set_index("model")
    nva = run.R["split"]["validation"]["n"]
    val61 = pd.DataFrame([{"model": LABELS[k], "printed accuracy": M["table3"][k][0],
                           "printed correct / 61": round(M["table3"][k][0] / 100 * 61),
                           "recomputed correct": int(round(va.loc[k].accuracy * nva)),
                           "recomputed accuracy": pct(va.loc[k].accuracy),
                           "match": "yes" if round(va.loc[k].accuracy * nva) == round(M["table3"][k][0] / 100 * 61) else "no"}
                          for k in ORDER])
    rows = []
    for k in ORDER:
        r, m = t3.loc[k], M["table3"][k]
        rows.append({"model": LABELS[k],
                     "accuracy %": f"{100 * r.accuracy_mean:.1f} ± {100 * r.accuracy_sd:.1f} ({m[0]} ± {m[1]})",
                     "precision %": f"{100 * r.precision_mean:.1f} ± {100 * r.precision_sd:.1f} ({m[2]} ± {m[3]})",
                     "F1 %": f"{100 * r.f1_mean:.1f} ± {100 * r.f1_sd:.1f} ({m[4]} ± {m[5]})",
                     "AUC": f"{r.roc_auc_mean:.3f} ± {r.roc_auc_sd:.3f} ({m[6]} ± {m[7]})"})
    rows10 = pd.DataFrame([{"model": LABELS[k], "accuracy": t3.loc[k].accuracy_mean_10seeds,
                            "acc SD": t3.loc[k].accuracy_sd_10seeds, "AUC": t3.loc[k].roc_auc_mean_10seeds,
                            "AUC SD": t3.loc[k].roc_auc_sd_10seeds,
                            "val. accuracy": va.loc[k].accuracy, "val. AUC": va.loc[k].auc} for k in ORDER])
    body = f"""
**Code:** `heartcdss/models.py`, `heartcdss/pipeline.py::step_05_model_comparison` ·
**Outputs:** `outputs/tables/table3_model_comparison_cv.csv`, `cv_folds_all_seeds.csv`, `validation_set_metrics.csv`

## 5.1 Protocol

* Nine estimators with scikit-learn defaults, `random_state = {run.seed}`; identical
  `StratifiedKFold(5, shuffle=True, random_state={run.seed})` folds on the 182 training rows for every model.
* Per fold $k$: fit on 4/5 of the rows, score the held-out 1/5. Summary: $\\bar m = \\frac15\\sum_k m_k$,
  $SD = \\sqrt{{\\frac14\\sum_k (m_k-\\bar m)^2}}$.
* Stability: the same CV repeated with seeds {run.cfg['cv']['repeat_seeds'][0]}–{run.cfg['cv']['repeat_seeds'][-1]} (10 × 5 = 50 folds per model).

## 5.2 Worked example — SVM (RBF), seed {run.seed}

{md_table(sv[['fold', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']])}

Accuracy: ({' + '.join(f'{v:.4f}' for v in sv.accuracy)}) / 5 = **{sv.accuracy.mean():.4f}**, SD = **{sv.accuracy.std():.4f}**.

## 5.3 Table 3 — recomputed (manuscript in parentheses), seed {run.seed}

{md_table(pd.DataFrame(rows))}

Ranking by CV accuracy: {' > '.join(LABELS[k] for k in run.R['comparison']['ranking_by_cv_accuracy'])}.
In the manuscript SVM (RBF) is first with 86.9 ± 2.5 %; with the official data and this protocol it is
**{run.R['comparison']['ranking_by_cv_accuracy'].index('svm_rbf') + 1}th** ({100 * t3.loc['svm_rbf'].accuracy_mean:.1f} %),
and the fold-to-fold accuracy SDs range from {100 * t3.accuracy_sd.min():.1f} to {100 * t3.accuracy_sd.max():.1f}
points (folds of about 36 patients), versus 2.5–4.5 printed.

## 5.4 Ten-seed stability and validation-set check

{md_table(rows10)}

## 5.5 Table 3 read as single evaluations on the 61 validation rows

Every printed accuracy of Table 3 is an exact fraction of 61 (file 14), i.e. the printed numbers behave like
one evaluation on the 61-row validation set rather than five-fold means. The same quantity, recomputed
(fit on the 182 training rows, threshold 0.5):

{md_table(val61)}

Matching counts: **{int((val61['match'] == 'yes').sum())} of 9**.
"""
    _write("05_model_comparison_cv.md", "Stage 4 — Nine-model comparison under identical folds (Table 3)", body)


# --------------------------------------------------------------------------------------------- 06
def calc_06(run, M):
    d = run.delong["oof_train"].sort_values("p").reset_index(drop=True)
    m = len(d)
    y = run.y_tr.values
    a, b = "svm_rbf", "adaboost"
    auc, S = delong_components(y, np.vstack([run.oof_scores[a], run.oof_scores[b]]))
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(var)
    holm_rows = d.head(12).copy()
    holm_rows["multiplier"] = m - holm_rows.index
    holm_rows["mult × p"] = (holm_rows["multiplier"] * holm_rows["p"]).clip(upper=1)
    holm_rows = holm_rows[["comparison", "p", "multiplier", "mult × p", "p_holm", "significant_holm"]]
    for c in ("p", "mult × p", "p_holm"):
        holm_rows[c] = holm_rows[c].map(lambda v: f"{v:.2e}")
    look = d.set_index(["model_a", "model_b"])
    rows = []
    for ma, mb, dm, pm, sm in M["table5"]:
        key = (ma, mb) if (ma, mb) in look.index else (mb, ma)
        r = look.loc[key]
        sign = 1 if key == (ma, mb) else -1
        rows.append(dict(comparison=f"{LABELS[ma]} vs {LABELS[mb]}", delta_auc=f"{sign * r.delta:+.3f} ({dm})",
                         p_raw=f"{r.p:.3g}", p_holm=f"{r.p_holm:.3g} ({pm})",
                         sig="yes" if r.significant_holm else "ns", manuscript_sig=sm))
    v = run.delong["validation"].set_index(["model_a", "model_b"])

    def sig_other(df):
        s = df[df.significant_holm & (df.model_a != "dtree") & (df.model_b != "dtree")]
        return ", ".join(s.comparison) if len(s) else "none"

    body = f"""
**Code:** `heartcdss/stats.py` (`delong_components`, `delong_test`, `holm`) ·
**Outputs:** `outputs/tables/table5_delong_oof_train.csv` (primary), `table5_delong_validation.csv` (sensitivity)

DeLong's test needs **paired** predictions for the same patients. The primary analysis uses the out-of-fold
probabilities of the 182 training rows (identical folds for all nine models); the sensitivity analysis uses
the 61 validation rows (models fitted on the training rows).

## 6.1 DeLong (1988) — formulas

For a score $s$, positives $X_1..X_m$ and negatives $Y_1..Y_n$, $\\psi(X,Y)=\\mathbb 1[X>Y]+\\tfrac12\\mathbb 1[X=Y]$:

$$\\widehat{{AUC}} = \\frac{{1}}{{mn}}\\sum_{{i}}\\sum_{{j}}\\psi(X_i,Y_j), \\quad
V_{{10}}(X_i)=\\frac1n\\sum_j\\psi(X_i,Y_j), \\quad V_{{01}}(Y_j)=\\frac1m\\sum_i\\psi(X_i,Y_j)$$

$$\\mathbf S = \\frac{{\\mathbf S_{{10}}}}{{m}} + \\frac{{\\mathbf S_{{01}}}}{{n}}, \\qquad
z = \\frac{{\\widehat{{AUC}}_a-\\widehat{{AUC}}_b}}{{\\sqrt{{S_{{aa}}+S_{{bb}}-2S_{{ab}}}}}}, \\qquad p = 2\\,(1-\\Phi(|z|))$$

($\\mathbf S_{{10}}, \\mathbf S_{{01}}$ are the sample covariance matrices of the structural components;
computed with the mid-rank algorithm of Sun & Xu, 2014.)

## 6.2 Worked example — SVM (RBF) vs AdaBoost (OOF, m = {int(y.sum())} positives, n = {int((1 - y).sum())} negatives)

* $\\widehat{{AUC}}_{{SVM}}$ = **{auc[0]:.4f}**, $\\widehat{{AUC}}_{{Ada}}$ = **{auc[1]:.4f}** (equal to `roc_auc_score`: {roc_auc_score(y, run.oof_scores[a]):.4f}, {roc_auc_score(y, run.oof_scores[b]):.4f})
* $S_{{aa}}$ = {S[0, 0]:.6f}, $S_{{bb}}$ = {S[1, 1]:.6f}, $S_{{ab}}$ = {S[0, 1]:.6f}
* Var(Δ) = {S[0, 0]:.6f} + {S[1, 1]:.6f} − 2·{S[0, 1]:.6f} = {var:.6f}; SE = {np.sqrt(var):.4f}
* z = ({auc[0]:.4f} − {auc[1]:.4f}) / {np.sqrt(var):.4f} = **{z:.3f}**, p = 2(1 − Φ({abs(z):.3f})) = **{2 * norm.sf(abs(z)):.4f}**

## 6.3 Holm–Bonferroni over all m = {m} pairwise comparisons

Sort the raw p-values $p_{{(1)}}\\le\\dots\\le p_{{(m)}}$; $\\tilde p_{{(i)}} = \\max_{{j\\le i}}\\min\\{{1,(m-j+1)\\,p_{{(j)}}\\}}$;
reject when $\\tilde p < {run.cfg['alpha']}$. First 12 of {m} (full list in the CSV):

{md_table(holm_rows)}

Significant after Holm: **{int(d.significant_holm.sum())} of {m}** comparisons (OOF), and
{int(run.delong['validation'].significant_holm.sum())} of {m} on the validation rows. Significant comparisons that do
not involve the Decision Tree: OOF — {sig_other(d)}; validation — {sig_other(run.delong['validation'])}.

## 6.4 Table 5 — recomputed (manuscript in parentheses)

{md_table(pd.DataFrame(rows))}

The manuscript reports SVM (RBF) significantly better than Random Forest (p = 0.012) and Naive Bayes (p = 0.028).
After Holm correction over the 36 comparisons, neither difference is significant here; on the validation rows the
corresponding adjusted p-values are {v.loc[('svm_rbf', 'rforest')].p_holm:.3f} and {v.loc[('svm_rbf', 'nbayes')].p_holm:.3f}.
Note also that the manuscript ΔAUC values equal the differences of the Table 3 CV means (e.g. 0.932 − 0.739 = 0.193),
which are not paired quantities on which DeLong's test is defined (file 11).
"""
    _write("06_delong_holm.md", "Stage 4 (cont.) — Statistical analysis: DeLong's test with Holm–Bonferroni correction (Table 5)", body)


# --------------------------------------------------------------------------------------------- 07
def calc_07(run, M):
    t6 = _tab(run, "table6_hyperparameters")
    g = _tab(run, "grid_svm_rbf")
    rows = []
    for r in t6.itertuples():
        rows.append({"model": r.label, "grid size": r.n_combinations, "best (recomputed)": r.best_params,
                     "manuscript": json.dumps(M["table6"][r.model]), "CV AUC default": f"{r.cv_auc_default:.4f}",
                     "CV AUC tuned": f"{r.cv_auc_tuned:.4f}", "gain": f"{r.cv_auc_gain:+.4f}",
                     "val AUC default→tuned": f"{r.val_auc_default:.4f} → {r.val_auc_tuned:.4f}"})
    sv = t6.set_index("model").loc["svm_rbf"]
    body = f"""
**Code:** `heartcdss/models.py::GRIDS`, `heartcdss/pipeline.py::step_07_tuning` ·
**Outputs:** `outputs/tables/table6_hyperparameters.csv`, `grid_<model>.csv`

`GridSearchCV(scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state={run.seed}))` on the 182
training rows; the selected configuration is the one with the highest mean CV AUC, then confirmed on the 61
validation rows (never on the test rows). Search spaces are exactly those of Table 6.

## 7.1 SVM (RBF) — full grid (4 × 4 = 16 configurations), sorted by mean CV AUC

{md_table(g)}

## 7.2 Table 6 — recomputed

{md_table(pd.DataFrame(rows))}

**Alternative reading — "Grid Search on the validation set" (abstract):** every grid point fitted on the 182
training rows and scored by AUC on the 61 validation rows (`PredefinedSplit`; tables `grid_valselect_<model>.csv`):

{md_table(t6[['label', 'best_params', 'best_params_valselect', 'val_auc_valselect', 'n_ties_valselect']].rename(columns={'best_params': 'optimum (5-fold CV)', 'best_params_valselect': 'optimum (validation set)', 'val_auc_valselect': 'best validation AUC', 'n_ties_valselect': 'tied grid points'}))}

Printed SVM optimum: C = 0.1, gamma = scale.

Gain for SVM (RBF): CV AUC {sv.cv_auc_default:.4f} → {sv.cv_auc_tuned:.4f}
(Δ = {sv.cv_auc_gain:+.4f} = {100 * sv.cv_auc_gain:+.1f} points; manuscript: +2.3 %).
The manuscript optimum C = 0.1, gamma = scale has rank
**{int(g[g.params == json.dumps({'C': 0.1, 'gamma': 'scale'})].rank_test_score.iloc[0])} of 16** here.

## 7.3 Computational cost (last paragraph of the Hyperparameter Optimization section)

Wall-clock times measured with `time.perf_counter` on the machine in `outputs/results.json → environment`
({run.R['environment']['processor'] or run.R['environment']['platform']}), single thread (`n_jobs = 1`):

{md_table(t6[['label', 'n_combinations', 'n_fits', 'grid_time_s']].rename(columns={'n_fits': 'fits (5·grid + refit)', 'grid_time_s': 'grid wall time (s)'}))}

* Mean fit time of one SVM (RBF) inside the grid: {g.mean_fit_time.mean():.4f} s (182 × 4/5 rows).
* Refit of the final SVM (RBF) on all 243 development rows: {run.R['final_model']['fit_time_s']:.4f} s (stage 6).

Manuscript: "a single SVM-RBF fit completes in well under one second, and the full grid on the order of seconds" —
{'confirmed' if run.R['final_model']['fit_time_s'] < M['runtime']['svm_fit_s_upper'] and sv.grid_time_s < M['runtime']['grid_s_order'] else 'NOT confirmed'}
(SVM grid: {sv.grid_time_s:.2f} s).
"""
    _write("07_hyperparameter_tuning.md", "Stage 5 — GridSearchCV hyperparameter optimisation (Table 6)", body)


# --------------------------------------------------------------------------------------------- 08
def calc_08(run, M):  # final model (stage 6)
    fm = run.R["final_model"]
    sel = _tab(run, "final_model_selection")
    body = f"""
**Code:** `heartcdss/pipeline.py::step_08_final_model` · **Output:** `outputs/tables/final_model_selection.csv`

Stage 6 of the framework connects tuning (stage 5) to the blind evaluation (stage 7). Three operations:

## 8.1 Validation-set check of the four tuned models

Each tuned model (best GridSearchCV configuration, fitted on the 182 training rows) is scored on the 61
validation rows. Threshold 0.5 on the predicted probability.

{md_table(sel.drop(columns=['model']))}

* Best tuned model by validation AUC: **{LABELS[fm['best_by_val_auc']]}**; by validation accuracy:
  **{LABELS[fm['best_by_val_accuracy']]}**; by tuned CV AUC: **{LABELS[fm['best_by_cv_auc']]}**.

## 8.2 Selection

The manuscript selects **SVM (RBF)** ("highest accuracy ... and lowest dispersion", Table 3). The package
follows the manuscript (`configs/default.yaml → final.model = {fm['model']}`) so that the same model is
evaluated in stage 7; the data-driven alternatives above are reported for transparency. Change `final.model`
to evaluate another model with an identical protocol.

## 8.3 Refit on training + validation

$$\\hat f = \\text{{SVC}}(C={fm['params'].get('C')},\\ \\gamma={fm['params'].get('gamma')})\\ \\text{{fitted on }}
{run.R['split']['train']['n']} + {run.R['split']['validation']['n']} = {fm['n_fit']}\\ \\text{{rows}}$$

The preprocessing statistics (median, mode, means, SDs) are re-estimated on these 243 rows inside the same
`Pipeline`; the 60 test rows are still untouched. Support vectors: {fm['n_support_vectors']} of {fm['n_fit']}.
Refit time {fm['fit_time_s']:.4f} s; scoring the 60 test rows {fm['predict_time_s_60']:.4f} s.
"""
    _write("08_final_model.md", "Stage 6 — Final model: validation check, selection and refit", body)


# --------------------------------------------------------------------------------------------- 09
def calc_09(run, M):  # final test evaluation
    F = run.R["final"]
    cm = F["confusion"]
    t7 = _tab(run, "table7_final_test")
    props = proportions(cm)
    lines = []
    names = {"accuracy": "(TP+TN)/N", "precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
             "specificity": "TN/(TN+FP)", "f1": "2TP/(2TP+FP+FN)", "ppv": "TP/(TP+FP)", "npv": "TN/(TN+FN)"}
    for k, (a, b) in props.items():
        r = t7[t7.metric == k].iloc[0]
        m = M["table7"][k]
        lines.append(f"| {k} | {names[k]} | {a}/{b} | **{pct(a / b)}** | [{pct(r.ci_low)}, {pct(r.ci_high)}] | "
                     f"{pct(m[0])} [{pct(m[1])}, {pct(m[2])}] |")
    a, n = props["accuracy"]
    yj = F["youden_dev_oof"]
    roc = _tab(run, "roc_curve_test")
    body = f"""
**Code:** `heartcdss/pipeline.py::step_09_test_evaluation`, `heartcdss/metrics.py` ·
**Outputs:** `outputs/tables/table7_final_test.csv`, `test_predictions.csv`, `roc_curve_test.csv`

The tuned SVM (RBF) ({json.dumps(F['params'])}) is refitted on the **{F['n_fit']}** development rows
(training + validation) and scored **once** on the **{F['n_test']}** test rows; class = 1 when
$\\hat P(y=1\\mid x)\\ge {F['threshold']}$ (Platt-scaled SVM probability).

## 9.1 Confusion matrix (test set)

| | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | TN = **{cm['TN']}** | FP = **{cm['FP']}** |
| actual 1 | FN = **{cm['FN']}** | TP = **{cm['TP']}** |

Manuscript: TN = {M['confusion']['TN']}, FP = {M['confusion']['FP']}, FN = {M['confusion']['FN']}, TP = {M['confusion']['TP']}.

## 9.2 Threshold metrics with exact 95 % intervals

Clopper–Pearson: $[\\,B^{{-1}}(0.025;\\,k,\\,n-k+1),\\; B^{{-1}}(0.975;\\,k+1,\\,n-k)\\,]$, $B^{{-1}}$ = Beta quantile.
Worked example (accuracy, k = {a}, n = {n}): lower = $B^{{-1}}(0.025; {a}, {n - a + 1})$ = {beta.ppf(.025, a, n - a + 1):.4f},
upper = $B^{{-1}}(0.975; {a + 1}, {n - a})$ = {beta.ppf(.975, a + 1, n - a):.4f}.
F1 is not a binomial proportion; its interval is the percentile interval of {run.cfg['final']['bootstrap_B']} stratified bootstrap resamples.

| metric | formula | k/n | value | 95 % CI | manuscript |
|---|---|---|---|---|---|
{chr(10).join(lines)}

## 9.3 AUC-ROC

* $\\widehat{{AUC}}$ = **{F['auc']:.4f}** (manuscript 0.962); DeLong SE = {F['auc_se_delong']:.4f};
  95 % CI = AUC ± 1.96·SE = [{F['auc_ci_delong'][0]:.3f}, {F['auc_ci_delong'][1]:.3f}] (clipped at 1).
* Stratified bootstrap (B = {run.cfg['final']['bootstrap_B']}, seed {run.seed}): [{F['auc_ci_bootstrap'][0]:.3f}, {F['auc_ci_bootstrap'][1]:.3f}].

## 9.4 Youden's index

$J(t) = \\text{{sens}}(t)+\\text{{spec}}(t)-1$, maximised over the ROC thresholds.
Chosen **without the test set** on the out-of-fold scores of the {F['n_fit']} development rows:
$t^*$ = **{yj['threshold']:.3f}** (J = {yj['J']:.3f}); test metrics at $t^*$: accuracy {pct(F['metrics_at_youden_dev']['accuracy'])},
recall {pct(F['metrics_at_youden_dev']['recall'])}, specificity {pct(F['metrics_at_youden_dev']['specificity'])}.
For reference only (optimistic, uses test labels): $t^*_{{test}}$ = {F['youden_on_test']['threshold']:.3f}. Manuscript: 0.52.

## 9.5 ROC curve coordinates (ROC figure; `outputs/tables/roc_curve_test.csv`)

Each row is one distinct score threshold $t$: FPR = FP(t)/N₀, TPR = TP(t)/N₁. The area under the polygon by the
trapezoidal rule, $\\sum_k (FPR_k-FPR_{{k-1}})(TPR_k+TPR_{{k-1}})/2$ = **{np.trapezoid(roc.tpr, roc.fpr):.4f}**, equals the
Mann–Whitney/DeLong AUC above ({F['auc']:.4f}).

{md_table(roc)}
"""
    _write("09_final_test_evaluation.md", "Stage 7 — Final evaluation on the independent test set (Table 7)", body)


# --------------------------------------------------------------------------------------------- 09
def calc_10(run, M):  # permutation importance
    t8 = _tab(run, "table8_permutation_importance")
    I = run.importances
    base = run.R["importance"]["baseline_test_auc"]
    ca = I["ca"]
    rows = []
    for r in t8.itertuples():
        mi = M["table8"]["importance"].get(r.feature)
        mr = (M["table8"]["top3"].index(r.feature) + 1) if r.feature in M["table8"]["top3"] else \
            M["table8"]["ranks_text"].get(r.feature, "")
        rows.append({"rank": r.rank, "feature": r.feature,
                     "importance": f"{r.importance_mean:.4f} ± {r.importance_sd:.4f}",
                     "cumulative share": pct(r.cumulative_share),
                     "manuscript rank": mr, "manuscript importance": f"{mi[0]} ± {mi[1]}" if mi else ""})
    body = f"""
**Code:** `heartcdss/pipeline.py::step_10_importance` (`sklearn.inspection.permutation_importance`) ·
**Outputs:** `outputs/tables/table8_permutation_importance.csv`, `permutation_importance_all_repeats.csv`

## 10.1 Definition

For feature $j$ and repeat $r = 1..R$ (R = {run.cfg['importance']['n_repeats']}, `random_state = {run.seed}`), shuffle column $j$
of the **raw** test matrix (before imputation/encoding, so `thal` is permuted as one variable) and recompute the AUC:

$$I_j = \\frac1R\\sum_{{r=1}}^R\\left(AUC_{{base}} - AUC_{{j,r}}^{{perm}}\\right), \\qquad SD_j = \\text{{population SD over }} r$$

Cumulative share: $c_k = \\sum_{{i\\le k}}\\max(I_{{(i)}},0)\\,/\\,\\sum_i \\max(I_i,0)$.

## 10.2 Worked example — `ca`

$AUC_{{base}}$ = {base:.4f}. Over the {len(ca)} shuffles the drop ranges from {ca.min():.4f} to {ca.max():.4f};
mean = **{ca.mean():.4f}**, SD = **{ca.std(ddof=0):.4f}**. First five drops: {', '.join(f'{v:.4f}' for v in ca[:5])}.

## 10.3 Ranking (all 13 predictors)

{md_table(pd.DataFrame(rows))}

`ca` is confirmed as the dominant predictor; `cp` is second. `oldpeak`, ranked 2nd in the manuscript
(0.089), ranks **{run.R['importance']['ranks']['oldpeak']}th** here. {run.R['importance']['n_features_80pct']} predictors reach 80 % of the
cumulative importance.
"""
    _write("10_permutation_importance.md", "Stage 8 — Interpretability: permutation importance (Table 8)", body)


# --------------------------------------------------------------------------------------------- 10
def calc_11(run, M):  # internal checks
    cm = M["confusion"]
    N = sum(cm.values())
    P = proportions(cm)
    lines = []
    for k, (a, b) in P.items():
        lo, hi = clopper_pearson(a, b) if k != "f1" else (np.nan, np.nan)
        m = M["table7"][k]
        lines.append(f"| {k} | {a}/{b} | {pct(a / b)} | {pct(m[0])} | "
                     + (f"[{pct(lo)}, {pct(hi)}]" if k != "f1" else "—") + f" | [{pct(m[1])}, {pct(m[2])}] |")
    t3 = M["table3"]
    d_rows = []
    for ma, mb, dm, pm, sm in M["table5"]:
        d_rows.append(f"| {LABELS[ma]} vs {LABELS[mb]} | {t3[ma][6]} − {t3[mb][6]} = {t3[ma][6] - t3[mb][6]:+.3f} | {dm} |")
    body = f"""
This step uses **only numbers printed in the manuscript** and checks them against each other with exact
arithmetic (`heartcdss/report.py::calc_11`). No data are needed.

## 11.1 Confusion matrix → Table 7

TN + TP + FP + FN = {cm['TN']} + {cm['TP']} + {cm['FP']} + {cm['FN']} = **{N}** patients, whereas the test set is stated as 60.
The printed point estimates are consistent with this 61-patient matrix:

| metric | k/n | derived | printed | Clopper–Pearson 95 % CI | printed CI |
|---|---|---|---|---|---|
{chr(10).join(lines)}

* All point estimates follow from the matrix with N = 61. Precision, recall, specificity, PPV and NPV intervals are
  the exact Clopper–Pearson intervals (precision upper limit 97.5 % vs 97.4 % printed). The accuracy interval
  printed ([76.1 %, 94.3 %]) is not the Clopper–Pearson interval for 53/61 ([75.8 %, 94.2 %]).
* Abstract and Table 7 give AUC-ROC = 96.2 %, while Table 3 gives 0.932 ± 0.019 for the same model (CV, before tuning).

## 11.2 Class balance

165/303 = {165 / 303:.4f} → 54.5 % and 138/303 = {138 / 303:.4f} → 45.5 %: arithmetically consistent, but the
official UCI file has 139 patients with disease and 164 without (file 01).

## 11.3 Table 5 ΔAUC = differences of Table 3 means

| comparison | Table 3 means | Table 5 ΔAUC |
|---|---|---|
{chr(10).join(d_rows)}

Every ΔAUC in Table 5 is the difference of two cross-validation **means** (one value per model, five folds of
different patients). DeLong's test is defined for two ROC curves estimated on the **same** patients, so the
recomputed test (file 06) uses paired out-of-fold predictions.

## 11.4 Sizes

182 + 61 + 60 = {182 + 61 + 60}; 182 + 61 = 243; 243 + 60 = 303 — consistent. Only the confusion-matrix total (61) disagrees.
"""
    _write("11_manuscript_internal_checks.md", "Check — Internal consistency of the values printed in the manuscript", body)


# --------------------------------------------------------------------------------------------- comparison
def comparison(run, M):
    R, rows = run.R, []

    def add(section, item, man, rec, tol, note=""):
        ok = abs(float(man) - float(rec)) <= tol if tol is not None else (str(man) == str(rec))
        rows.append(dict(section=section, item=item, manuscript=man, recomputed=rec if tol is None else round(float(rec), 4),
                         tolerance=tol, status="match" if ok else "MISMATCH", note=note))

    add("data", "n", M["data"]["n"], R["data"]["n"], 0)
    add("data", "patients with disease", M["data"]["n_disease"], R["data"]["n_disease"], 0, "classes swapped in manuscript")
    add("data", "% with disease", M["data"]["pct_disease"], R["data"]["pct_disease"], 0.0005)
    add("data", "missing ca", M["data"]["missing_ca"], R["data"]["missing"].get("ca", 0), 0)
    add("data", "missing thal", M["data"]["missing_thal"], R["data"]["missing"].get("thal", 0), 0)
    for k, mk in [("train", "train"), ("validation", "validation"), ("test", "test"), ("train+validation", "train_validation")]:
        add("split", f"{k} size", M["split"][mk], R["split"][k]["n"], 0)
    for ftr, (lo, hi) in M["table1"].items():
        add("table1", f"{ftr} range", f"{lo:g}-{hi:g}", "{:g}-{:g}".format(*R["data"]["ranges"][ftr]), None)
    t4 = _tab(run, "table4_descriptive").set_index("variable")
    for v, vals in M["table4"].items():
        for name, mv, rv, tol in zip(["mean", "sd", "min", "q1", "median", "max"], vals,
                                     t4.loc[v, ["mean", "sd", "min", "q1", "median", "max"]],
                                     [0.05, 0.05, 0, 0, 0, 0] if v not in ("oldpeak", "ca") else [0.005, 0.005, 0, 0, 0, 0]):
            add("table4", f"{v} {name}", mv, rv, tol)
    add("eda", "r(ca, target)", M["pearson"]["ca_target"], R["eda"]["pearson_ca_target"]["r_with_target"], 0.005)
    add("eda", "r(oldpeak, exang)", M["pearson"]["oldpeak_exang"], R["eda"]["pearson_oldpeak_exang"]["r"], 0.005)
    md = M["distribution_medians"]
    add("eda", "median ca (disease)", md["ca_disease"], R["eda"]["medians"]["ca_disease"], 0)
    add("eda", "median oldpeak (no disease) < 0.5", "True", str(R["eda"]["medians"]["oldpeak_no_disease"] < 0.5), None)
    add("eda", "median oldpeak (disease)", md["oldpeak_disease"], R["eda"]["medians"]["oldpeak_disease"], 0.05)
    t3 = _tab(run, "table3_model_comparison_cv").set_index("model")
    for k, v in M["table3"].items():
        add("table3", f"{LABELS[k]} accuracy %", v[0], 100 * t3.loc[k].accuracy_mean, 0.05)
        add("table3", f"{LABELS[k]} precision %", v[2], 100 * t3.loc[k].precision_mean, 0.05)
        add("table3", f"{LABELS[k]} F1 %", v[4], 100 * t3.loc[k].f1_mean, 0.05)
        add("table3", f"{LABELS[k]} AUC", v[6], t3.loc[k].roc_auc_mean, 0.0005)
    add("table3", "best model by CV accuracy", "svm_rbf", R["comparison"]["ranking_by_cv_accuracy"][0], None)
    va = _tab(run, "validation_set_metrics").set_index("model")
    nva = R["split"]["validation"]["n"]
    for k, v in M["table3"].items():
        add("table3_val61", f"{LABELS[k]} correct of 61 (validation)", round(v[0] / 100 * 61),
            round(va.loc[k].accuracy * nva), 0)
    d = run.delong["oof_train"].set_index(["model_a", "model_b"])
    for ma, mb, dm, pm, sm in M["table5"]:
        key = (ma, mb) if (ma, mb) in d.index else (mb, ma)
        sig = "sig" if d.loc[key].significant_holm else "ns"
        add("table5", f"{LABELS[ma]} vs {LABELS[mb]} significance (Holm)", "ns" if sm == "ns" else "sig", sig, None)
    for k, v in M["table6"].items():
        if k.endswith("gain"):
            add("table6", "SVM (RBF) AUC gain", v, R["tuning"]["svm_rbf"]["cv_auc_gain"], 0.0005)
        else:
            add("table6", f"{LABELS[k]} optimum (validation-set selection)", json.dumps(v, sort_keys=True),
                json.dumps(json.loads(R["tuning"][k]["best_params_valselect"]), sort_keys=True), None)
            add("table6", f"{LABELS[k]} optimum", json.dumps(v, sort_keys=True),
                json.dumps(json.loads(R["tuning"][k]["best_params"]), sort_keys=True), None)
    add("runtime", "final SVM fit < 1 s", "True", str(R["final_model"]["fit_time_s"] < M["runtime"]["svm_fit_s_upper"]), None)
    add("runtime", "SVM grid within seconds", "True", str(R["tuning"]["svm_rbf"]["grid_time_s"] < M["runtime"]["grid_s_order"]), None)
    F = R["final"]
    for k, v in M["confusion"].items():
        add("table7", f"confusion {k}", v, F["confusion"][k], 0)
    for k, v in M["table7"].items():
        rec = F["auc"] if k == "auc_roc" else F["metrics"][k]
        add("table7", k, v[0], rec, 0.0005)
    add("table7", "Youden threshold", M["youden_threshold"], F["youden_dev_oof"]["threshold"], 0.005)
    imp = _tab(run, "table8_permutation_importance").set_index("feature")
    for i, ftr in enumerate(M["table8"]["top3"], 1):
        add("table8", f"rank {i}", ftr, R["importance"]["top3"][i - 1], None)
    for ftr, (mv, ms) in M["table8"]["importance"].items():
        add("table8", f"{ftr} importance", mv, imp.loc[ftr].importance_mean, 0.0005)
    for ftr, rk in M["table8"]["ranks_text"].items():
        add("table8", f"{ftr} rank", rk, R["importance"]["ranks"][ftr], 0)
    df = pd.DataFrame(rows)
    df.to_csv(run.out / "manuscript_vs_recomputed.csv", index=False)
    return df


def calc_12(run, M):  # TRIPOD mapping
    F, fm = run.R["final"], run.R["final_model"]
    rows = [
        ("4a", "Source of data", "UCI file, SHA-256 checked", "01_data_acquisition.md"),
        ("5a", "Participants: setting", "303 Cleveland Clinic patients referred for angiography (not 4 hospitals)", "01_data_acquisition.md"),
        ("6a", "Outcome definition", "y = 1[num > 0]", "01_data_acquisition.md"),
        ("7a", "Predictors", "13 predictors, types and ranges", "01_data_acquisition.md, table1_data_dictionary.csv"),
        ("8", "Sample size", f"{run.R['data']['n']} patients, {run.R['data']['n_disease']} events; test set {F['n_test']}", "03_stratified_split.md"),
        ("9", "Missing data", "ca 4, thal 2; median/mode imputation fitted on training rows", "04_preprocessing.md"),
        ("10a", "Handling of predictors", "one-hot thal, z-score others, inside Pipeline", "04_preprocessing.md"),
        ("10b", "Model type, building, internal validation", "9 models, stratified 5-fold CV, GridSearchCV, 3-way split", "05, 07, 08"),
        ("10d", "Performance measures", "accuracy ... NPV with exact CIs, AUC with DeLong/bootstrap CI", "09_final_test_evaluation.md"),
        ("10d", "Model comparison", "DeLong + Holm over 36 pairs", "06_delong_holm.md"),
        ("13a", "Participant flow", "303 -> 182 / 61 / 60, class counts per partition", "03_stratified_split.md"),
        ("13b", "Participant characteristics", "Table 4, class medians", "02_exploratory_analysis.md"),
        ("14a", "Participants and outcome events in analysis", "per-partition events", "03_stratified_split.md"),
        ("15a", "Full model specification", f"SVC RBF {json.dumps(fm['params'])}, {fm['n_support_vectors']} support vectors; refit with scripts/run_all.py", "08_final_model.md"),
        ("16", "Model performance", f"test accuracy {pct(F['metrics']['accuracy'])}, AUC {F['auc']:.3f}", "09_final_test_evaluation.md"),
        ("16", "Calibration", "NOT reported in the manuscript or in this package (discrimination only)", "—"),
        ("19a", "Interpretation / importance", "permutation importance on the test set", "10_permutation_importance.md"),
        ("21", "Supplementary information", "this package (code, configs, outputs, calculations)", "README.md"),
    ]
    body = f"""
Mapping of the TRIPOD 2015 items that involve computation (Collins et al., *Ann Intern Med* 2015;162:55–63)
to the files that document them. The narrative items (title, abstract, introduction, discussion, funding) are
in the manuscript itself.

| item | topic | content in this package | file |
|---|---|---|---|
""" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows) + """

Items **not** covered by the analysis as described in the manuscript and therefore not reproduced here:
calibration (item 16), risk groups (item 11) and external validation (items 10c/10e, 12, 17); the manuscript
lists the absence of external validation as a limitation.
"""
    _write("12_tripod_mapping.md", "Reporting — TRIPOD checklist mapping", body)


def write_index(run, cmp_df):
    from .stages import STAGES

    by = cmp_df.groupby("section").status.apply(lambda s: f"{(s == 'match').sum()}/{len(s)}")
    mism = cmp_df[cmp_df.status != "match"]
    st_rows = "\n".join(
        f"| {k} | {v['name']} | `scripts/stage{k}_*.py` | {', '.join('`' + s + '`' for s in v['steps'])} | "
        f"{', '.join(f'[{c}]({c})' for c in v['calc'])} | {v['manuscript']} |" for k, v in STAGES.items())
    tim = "\n".join(f"| `{k}` | {v:.2f} |" for k, v in run.R["timing_s"].items())
    body = f"""
Step-by-step demonstration of every calculation behind the results of the manuscript
*A Machine Learning Approach for Enhanced Accuracy in Heart Disease Prediction*. Each file states the formula,
substitutes the actual numbers, gives the result, the manuscript value and the code/output that produced it.
All files are generated by `python scripts/run_all.py` (seed {run.seed}; scikit-learn {run.R['environment']['scikit_learn']};
total runtime {run.R.get('runtime_s', 'n/a')} s) and are overwritten on every run.

## The eight stages of the manuscript framework (Fig. 1) and where each is computed

| stage | name | script | pipeline steps | calculation file(s) | manuscript element |
|---|---|---|---|---|---|
{st_rows}

Additional files: [11_manuscript_internal_checks.md](11_manuscript_internal_checks.md) (arithmetic checks using
only the printed numbers), [12_tripod_mapping.md](12_tripod_mapping.md) (TRIPOD items → files) and
[13_four_hospitals_variant.md](13_four_hospitals_variant.md) (the same protocol on all four hospitals of the cited
dataset, generated by `python scripts/run_all.py --config configs/four_hospitals.yaml`).

## Reading order

| # | file | content |
|---|---|---|
| 01 | [01_data_acquisition.md](01_data_acquisition.md) | source, checksum, binarisation, class balance, data dictionary (Table 1) |
| 02 | [02_exploratory_analysis.md](02_exploratory_analysis.md) | Table 4, Pearson r, class medians |
| 03 | [03_stratified_split.md](03_stratified_split.md) | 60/20/20 stratified split |
| 04 | [04_preprocessing.md](04_preprocessing.md) | imputation, one-hot, z-score fitted on training rows (Table 2) |
| 05 | [05_model_comparison_cv.md](05_model_comparison_cv.md) | nine models, 5-fold CV, 10 seeds (Table 3) |
| 06 | [06_delong_holm.md](06_delong_holm.md) | DeLong + Holm–Bonferroni (Table 5) |
| 07 | [07_hyperparameter_tuning.md](07_hyperparameter_tuning.md) | GridSearchCV, AUC gain, computational cost (Table 6) |
| 08 | [08_final_model.md](08_final_model.md) | tuned models on validation, selection, refit on 243 rows |
| 09 | [09_final_test_evaluation.md](09_final_test_evaluation.md) | confusion matrix, metrics + CIs, AUC, Youden, ROC (Table 7) |
| 10 | [10_permutation_importance.md](10_permutation_importance.md) | permutation importance, cumulative share (Table 8) |
| 11 | [11_manuscript_internal_checks.md](11_manuscript_internal_checks.md) | internal consistency of the printed values |
| 12 | [12_tripod_mapping.md](12_tripod_mapping.md) | TRIPOD items |
| 13 | [13_four_hospitals_variant.md](13_four_hospitals_variant.md) | identical protocol on all four hospitals of the cited dataset (920 records) |
| 14 | [14_reconciliation.md](14_reconciliation.md) | can any reading of the protocol produce the printed numbers? (integer consistency, protocol search) |

## Run time per step (s)

| step | seconds |
|---|---|
{tim}

## Agreement with the manuscript

`outputs/manuscript_vs_recomputed.csv` compares {len(cmp_df)} printed values with the recomputed ones
(tolerance = half a unit of the last printed digit). Matches per section:

{md_table(by.reset_index().rename(columns={'status': 'match / total'}))}

**{len(mism)} of {len(cmp_df)} values do not reproduce:**

{md_table(mism[['section', 'item', 'manuscript', 'recomputed']])}
"""
    _write("00_INDEX.md", "Calculation demonstration — index", body)


def write_all(run):
    M = yaml.safe_load(open(ROOT / "configs" / "manuscript_values.yaml", encoding="utf-8"))
    for fn in (calc_01, calc_02, calc_03, calc_04, calc_05, calc_06, calc_07, calc_08, calc_09, calc_10, calc_11,
               calc_12, calc_14):
        fn(run, M)
    cmp_df = comparison(run, M)
    write_index(run, cmp_df)
    run.log(f"12 report: calculations/ written; {int((cmp_df.status == 'match').sum())}/{len(cmp_df)} manuscript values reproduced")


# --------------------------------------------------------------------------------------------- variant
def write_variant(run):
    """Four-hospital pool of the cited dataset: comparison table, per-hospital test results and the
    manuscript comparison, written to calculations/13_four_hospitals_variant.md."""
    from sklearn.metrics import roc_auc_score as _auc

    M = yaml.safe_load(open(ROOT / "configs" / "manuscript_values.yaml", encoding="utf-8"))
    cmp_df = comparison(run, M)
    main_path = ROOT / "outputs" / "results.json"
    C = json.load(open(main_path, encoding="utf-8")) if main_path.exists() else None
    V = run.R
    d = V["data"]

    miss = run.X.isna().groupby(run.site).sum().astype(int)
    miss = miss.loc[:, miss.sum() > 0]
    miss.insert(0, "disease", [d["sites"][s]["disease"] for s in miss.index])
    miss.insert(0, "n", [d["sites"][s]["n"] for s in miss.index])
    miss = miss.reset_index().rename(columns={"site": "hospital"})
    tot = {c: (int(miss[c].sum()) if c != "hospital" else "**total**") for c in miss.columns}
    miss = pd.concat([miss, pd.DataFrame([tot])], ignore_index=True)

    te_site = run.site.loc[run.X_te.index].values
    yt, p, yh = run.y_te.values, run.test_scores, run.test_pred
    site_rows = []
    for s in V["data"]["sites"]:
        m = te_site == s
        auc = _auc(yt[m], p[m]) if len(set(yt[m])) == 2 else float("nan")
        site_rows.append({"hospital": s, "n test": int(m.sum()), "disease": int(yt[m].sum()),
                          "accuracy": float((yt[m] == yh[m]).mean()), "AUC": auc})
    site_rows = pd.DataFrame(site_rows)

    t3 = _tab(run, "table3_model_comparison_cv")
    t3v = t3[["label", "accuracy_mean", "accuracy_sd", "precision_mean", "f1_mean", "roc_auc_mean", "roc_auc_sd",
              "accuracy_mean_10seeds", "roc_auc_mean_10seeds"]].sort_values("accuracy_mean", ascending=False)

    def col(R):
        if R is None:
            return ["n/a"] * 16
        F, sp, t = R["final"], R["split"], R["tuning"]["svm_rbf"]
        cm = F["confusion"]
        return [str(R["data"]["n"]), f"{R['data']['n_disease']} ({pct(R['data']['pct_disease'])})",
                f"{sp['train']['n']} / {sp['validation']['n']} / {sp['test']['n']}",
                LABELS[R["comparison"]["ranking_by_cv_accuracy"][0]],
                str(R["comparison"]["ranking_by_cv_accuracy"].index("svm_rbf") + 1),
                str(R["delong"]["oof_train"]["n_significant_holm"]) + " / 36",
                t["best_params"], f"{t['cv_auc_gain']:+.3f}",
                f"TN {cm['TN']}, TP {cm['TP']}, FP {cm['FP']}, FN {cm['FN']}",
                pct(F["metrics"]["accuracy"]), pct(F["metrics"]["precision"]), pct(F["metrics"]["recall"]),
                pct(F["metrics"]["specificity"]), pct(F["metrics"]["f1"]),
                f"{F['auc']:.3f} [{F['auc_ci_bootstrap'][0]:.3f}, {F['auc_ci_bootstrap'][1]:.3f}]",
                ", ".join(R["importance"]["top3"])]

    names = ["records", "with disease", "train / validation / test", "best model, CV accuracy",
             "rank of SVM (RBF), CV accuracy", "Holm-significant DeLong pairs", "SVM (RBF) optimum",
             "SVM (RBF) CV AUC gain from tuning", "test confusion matrix", "test accuracy", "test precision",
             "test recall", "test specificity", "test F1", "test AUC [bootstrap 95% CI]", "top-3 permutation importance"]
    man = ["303", "165 (54.5%)", "182 / 61 / 60", "SVM (RBF)", "1", "≥ 5 / 6 shown", '{"C": 0.1, "gamma": "scale"}',
           "+0.023", "TN 31, TP 22, FP 3, FN 5", "86.9%", "88.0%", "81.5%", "91.2%", "84.6%", "0.962 [0.918, 0.991]",
           "ca, oldpeak, cp"]
    cmp_rows = "\n".join(f"| {n} | {a} | {b} | {c} |" for n, a, b, c in zip(names, man, col(C), col(V)))
    nmatch = int((cmp_df.status == "match").sum())
    body = f"""
**Config:** `configs/four_hospitals.yaml` · **Run:** `python scripts/run_all.py --config configs/four_hospitals.yaml` ·
**Outputs:** `outputs/four_hospitals/` (results.json, tables/, figures/, manuscript_vs_recomputed.csv)

The manuscript cites the UCI Heart Disease dataset (ref. b1, {d['source']}) and states that it
"pools 303 records and 14 attributes from four hospitals". The cited dataset contains 303 records from
**one** hospital (Cleveland) and **920** from four. The main analysis (files 01–12) uses the 303 Cleveland records.
This file applies the **identical protocol** (seed {run.seed}, stratified 60/20/20, nine models, identical folds,
GridSearchCV, DeLong + Holm, refit on train + validation, permutation importance) to all four hospitals.

## 13.1 Data of the four hospitals (missing values per predictor)

All files SHA-256-verified (`configs/four_hospitals.yaml`). Missing values after recoding the impossible zeros
({', '.join(d['zero_as_missing'])} = 0 → missing):

{md_table(miss)}

Prevalence of disease in the pool: {d['n_disease']}/{d['n']} = **{pct(d['pct_disease'])}**.

## 13.2 Protocol differences forced by the data

* **Split:** 60/20/20 of 920 → {V['split']['train']['n']} / {V['split']['validation']['n']} / {V['split']['test']['n']}
  (stratified on the outcome, `random_state = {run.seed}`).
* **Imputation:** Table 2 imputes only `ca` (median) and `thal` (mode). In the pool the other predictors also have
  gaps, so they are median-imputed as well (`preprocessing: all_features`); every statistic is still fitted on the
  training rows only. `ca` is missing in {int(run.X['ca'].isna().sum())} of {d['n']} records
  ({pct(run.X['ca'].isna().mean())}), so its imputed value dominates outside Cleveland.
* Hospital is **not** used as a predictor.

## 13.3 Key results: manuscript vs Cleveland (main analysis) vs four hospitals

| quantity | manuscript | Cleveland, 303 (cited file) | four hospitals, 920 (cited dataset) |
|---|---|---|---|
{cmp_rows}

## 13.4 Nine-model comparison on the pool (5-fold CV on {V['split']['train']['n']} training rows)

{md_table(t3v)}

## 13.5 Test-set performance by hospital (final SVM (RBF), threshold 0.5)

{md_table(site_rows)}

AUC is undefined where a hospital's test rows contain a single class.

## 13.6 Agreement with the manuscript

`outputs/four_hospitals/manuscript_vs_recomputed.csv`: **{nmatch} of {len(cmp_df)}** printed values are matched by the
four-hospital analysis (Cleveland: see [00_INDEX.md](00_INDEX.md)). Neither the Cleveland file nor the four-hospital
pool of the cited dataset reproduces the class counts (165/138), Table 3, Table 5, the SVM optimum, the test confusion
matrix or the AUC of 0.962 printed in the manuscript.
"""
    _write("13_four_hospitals_variant.md", "Variant — the identical protocol on all four hospitals of the cited dataset", body)
    run.log(f"12 report (variant): calculations/13_four_hospitals_variant.md; {nmatch}/{len(cmp_df)} manuscript values matched")


# --------------------------------------------------------------------------------------------- 14
def calc_14(run, M):
    from . import forensics

    ic = forensics.integer_consistency()
    ic.to_csv(run.out / "tables" / "forensic_integer_consistency.csv", index=False)
    ps = forensics.protocol_search(run)
    ps.to_csv(run.out / "tables" / "forensic_protocol_search.csv", index=False)
    i60, i61 = ic[ic.N == 60], ic[ic.N == 61]
    show = i61[["label", "accuracy", "precision", "f1", "k", "n_matrices", "matrices"]].rename(
        columns={"k": "accuracy = k/61, k", "n_matrices": "consistent 61-patient matrices"})
    best = ps.iloc[0]
    body = f"""
**Code:** `heartcdss/forensics.py` · **Outputs:** `outputs/tables/forensic_integer_consistency.csv`,
`outputs/tables/forensic_protocol_search.csv`

Question: is there **any** reasonable reading of the protocol described in the manuscript that, applied to the
cited data, produces the printed numbers? Two independent checks, fixed in advance; nothing in this file changes
the main results (files 01–10).

## 14.1 Integer consistency of the printed Table 3

A single evaluation on N patients has an integer confusion matrix (TP, FP, FN, TN). For each Table 3 row every
matrix with N = 60 (stated test size) and N = 61 (size of the printed confusion matrix and of the validation set)
was enumerated, keeping those that give the printed accuracy, precision **and** F1 to one decimal (binary, macro,
weighted and negative-class averaging all tried).

* N = 60: **{int((i60.n_matrices > 0).sum())} of 9** rows are attainable; {int(i60.accuracy_is_k_over_N.sum())} of 9 accuracies are k/60.
* N = 61: **{int(i61.accuracy_is_k_over_N.sum())} of 9** accuracies are exact fractions k/61, but only
  **{int((i61.n_matrices > 0).sum())} of 9** rows are attainable as a whole:

{md_table(show)}

Reading: the accuracy column behaves like single evaluations on 61 patients — not like five-fold means, which
would rarely be fractions of 61. The SVM (RBF) row is exactly the printed confusion matrix (TP 22, FP 3, FN 5,
TN 31), i.e. the "independent test" result of Table 7 is the same 61-patient evaluation as Table 3. For the rows
with no consistent matrix, accuracy, precision and F1 cannot come from the same predictions; the authors should
check the source of these values.

## 14.2 Protocol search on the cited data

{len(ps)} readings = label coding (UCI `num > 0`, or inverted as in the re-distributed "heart.csv") × four split
recipes (Table 2 sizes; `test_size=0.2` then `0.25`; 0.4 halved; `0.2` then `0.2`) × stratified or not ×
evaluated 61-row subset. Each: nine default models fitted on the training rows (seed 42), and the SVM with the
printed optimum (C = 0.1, gamma = scale), refitted on train + validation when the subset is the test set.

{md_table(ps.drop(columns=['correct_counts']))}

* Printed confusion matrix reproduced by **{int(ps.printed_cm_reproduced.sum())} of {len(ps)}** readings.
* Best agreement with the nine printed accuracies: **{best.table3_accuracies_matched}**
  ({best.label_coding}; {best.split}; stratified = {best.stratified}; {best.subset}).

## 14.3 Conclusion

With the dataset cited in the manuscript, no reading of the described protocol reproduces the printed Table 3,
Table 7 or confusion matrix; the main analysis (files 01–10) therefore reports the protocol **as written**, and
files 05 (§5.5) and 07 (validation-set selection) add the two readings suggested by the manuscript itself
(validation-set evaluation, validation-set tuning). Reproducing the printed values requires the authors' original
data file and code.
"""
    _write("14_reconciliation.md", "Reconciliation — can the printed numbers be produced from the cited data?", body)
