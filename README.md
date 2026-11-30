# heartcdss — reproducibility package

**A Machine Learning Approach for Enhanced Accuracy in Heart Disease Prediction**
(manuscript `2 IHRAS_HeartDisease_revised_CLEAN.tex`; blue-revision copy `…_BLUE.tex`;
version with authors `…_CLEAN_WITH_AUTHORS.tex`).

This package recomputes **every number, table and figure of the Results section** from the public UCI
Heart Disease data, following the protocol described in the manuscript (seed `random_state = 42`,
stratified 60/20/20 split, nine models under identical folds, GridSearchCV, DeLong + Holm–Bonferroni,
permutation importance). It also writes a **step-by-step demonstration of every calculation**
(`calculations/`). Each step gives the formula, the numbers substituted into it, the result, the value
printed in the manuscript, and the file that produced it.

> **Status (2026-11-29).** All eight stages of the manuscript framework (Fig. 1) are implemented and run end to end
> in about 35 s on a laptop CPU. With the official UCI file and the protocol as written, **59 of the 148 values
> checked in the manuscript are reproduced** (see §2 and `outputs/manuscript_vs_recomputed.csv`). Every mismatch is
> reported; none has been adjusted away.

---

## 1. Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py                      # archive of the cited UCI page + SHA-256 check per file
python scripts/run_all.py                            # all stages, figures, calculations/ (~35 s)
python scripts/run_all.py --config configs/four_hospitals.yaml   # same protocol, all 4 hospitals (~50 s)
python scripts/stage4_model_comparison.py            # optional: one stage at a time (see §3)
python -m pytest tests -q                            # 23 tests (DeLong, Holm, CIs, leakage, split, stages, cited dataset)
```

`run_all.py` downloads the data automatically if `data/` is empty. Every output is regenerated on each run.

## 2. Results at a glance (recomputed vs manuscript)

| Element | Manuscript | Recomputed (official UCI data) |
|---|---|---|
| Class balance | 165 disease (54.5 %) / 138 | **139 disease (45.9 %) / 164** |
| Split train / val / test | 182 / 61 / 60 | 182 / 61 / 60 ✔ |
| Best model, 5-fold CV accuracy | SVM (RBF) 86.9 ± 2.5 % | AdaBoost = Log. Reg. 79.1 %; SVM (RBF) 7th, 76.3 ± 10.9 % |
| SVM (RBF) CV AUC | 0.932 ± 0.019 | 0.841 ± 0.084 |
| Holm-significant DeLong comparisons | incl. SVM > RF (p = .012), SVM > NB (p = .028) | only the 8 comparisons against the Decision Tree |
| SVM (RBF) optimum | C = 0.1, gamma = scale | C = 10, gamma = 0.01 (CV AUC 0.841 → 0.867) |
| Test confusion matrix | TN 31, TP 22, FP 3, FN 5 (sum = **61**) | TN 26, TP 26, FP 6, FN 2 (n = 60) |
| Test accuracy | 86.9 % [76.1, 94.3] | 86.7 % [75.4, 94.1] |
| Test precision / recall / specificity | 88.0 / 81.5 / 91.2 % | 81.2 / 92.9 / 81.2 % |
| Test AUC-ROC | 0.962 [0.918, 0.991] | 0.943 [0.879, 1.000] (DeLong); [0.867, 0.996] (bootstrap) |
| Youden threshold | 0.52 | 0.463 (out-of-fold, development rows) |
| Top-3 permutation importance | ca, oldpeak, cp | ca, cp, slope (oldpeak 9th) |

Values printed in the manuscript that **do** reproduce include all 13 feature ranges of the feature table, the split
sizes, the missing-value counts, most of Table 4 (all of `thalach` and `oldpeak`), the class medians of `ca` and the
low `oldpeak` median of the healthy class, the computational-cost statement (SVM fit 0.01 s, SVM grid 1.2 s), the
optimum of the Linear SVM, `ca` as the dominant predictor
and the significance of every comparison with the Decision Tree.

**Four hospitals of the cited dataset.** The manuscript cites UCI dataset 45 and says the data come from four
hospitals. That dataset has 303 Cleveland records (the main analysis) and 920 from four hospitals. The identical
protocol on all 920 records (`configs/four_hospitals.yaml`, `calculations/13_four_hospitals_variant.md`) gives
509 disease cases (55.3 %), Random Forest ≈ SVM (RBF) as best CV models, SVM optimum C = 0.1, gamma = 0.01,
test accuracy 79.9 %, AUC 0.886 [0.838, 0.931] and top-3 cp, exang, sex. It matches **28 of 135** printed values,
fewer than the Cleveland analysis (58), so the pooled data are not the source of the printed results either.

**Reconciliation (`calculations/14_reconciliation.md`).** All nine Table 3 accuracies are exact fractions of 61
(single evaluations on 61 patients, not five-fold means), and the SVM (RBF) row equals the printed "test" confusion
matrix; for 7 of the 9 rows no 61-patient confusion matrix gives the printed accuracy, precision and F1 together.
A pre-declared search over 24 readings of the protocol (label coding × split recipe × stratification × evaluated
subset) reproduces the printed confusion matrix in **0** cases (best: 3 of 9 accuracies). The package also reports
the two readings suggested by the manuscript itself: Table 3 on the 61 validation rows (`05`, §5.5) and grid
search scored on the validation set (`07`).

Probable causes of the mismatches, documented in `calculations/01`, `02` and `11`:

1. **Different data file.** The class counts (165/138) and the `ca` row of Table 4 cannot be obtained from the
   official file. They are consistent with a re-distributed copy of the Cleveland data (e.g. "heart.csv",
   whose `target` is coded inversely to `num`). The authors should confirm which file was used.
2. **The confusion matrix has 61 patients**, the size of the validation set, while the test set has 60.
3. **Table 5 ΔAUC values are differences of the Table 3 CV means**, not paired DeLong estimates.
4. The 303 records are from the **Cleveland Clinic only**, not from four hospitals (the four-site collection has 920).

## 3. The eight stages of the manuscript (Fig. 1) in the package

| Stage | Manuscript (Fig. 1) | Script | Pipeline step(s) | Calculation file(s) | Tables |
|---|---|---|---|---|---|
| 1 | Data acquisition (UCI) | `stage1_data_acquisition.py` | `step_01_data`, `step_02_eda` | 01, 02 | `table1_data_dictionary`, `table4_descriptive`, `pearson_feature_target`, `class_medians` |
| 2 | Preprocessing | `stage2_preprocessing.py` | `step_04_preprocessing` | 04 | `preprocessing_scaler_train` |
| 3 | Stratified splitting | `stage3_stratified_split.py` | `step_03_split` | 03 | `split_assignment` |
| 4 | Model comparison (9 algorithms) + statistical analysis | `stage4_model_comparison.py` | `step_05_model_comparison`, `step_06_delong` | 05, 06 | `table3_model_comparison_cv`, `cv_folds_all_seeds`, `validation_set_metrics`, `table5_delong_*` |
| 5 | Hyperparameter tuning | `stage5_hyperparameter_tuning.py` | `step_07_tuning` | 07 | `table6_hyperparameters`, `grid_*` |
| 6 | Final model | `stage6_final_model.py` | `step_08_final_model` | 08 | `final_model_selection` |
| 7 | Final evaluation (test set) | `stage7_final_evaluation.py` | `step_09_test_evaluation` | 09 | `table7_final_test`, `roc_curve_test`, `test_predictions` |
| 8 | Interpretability | `stage8_interpretability.py` | `step_10_importance` | 10 | `table8_permutation_importance`, `permutation_importance_all_repeats` |

The data are split (stage 3) before any preprocessing statistic is estimated (stage 2), so stage 2 runs after
stage 3 in the code even though Fig. 1 draws it first. A stage script runs every step it depends on, prints its
tables and writes to `outputs/stages/stage<N>/` (not committed); the canonical outputs come from `run_all.py`.

## 4. Calculation demonstration (`calculations/`)

| File | Manuscript element | Calculations shown |
|---|---|---|
| `00_INDEX.md` | — | index + agreement summary per section |
| `01_data_acquisition.md` | Dataset, feature table | checksum, `num` distribution, binarisation, prevalence, data dictionary vs printed ranges |
| `02_exploratory_analysis.md` | Table 4, Pearson r, distribution figure | mean, SD, quartiles (worked for `age`), r and its t-test, class medians |
| `03_stratified_split.md` | Table 2, Fig. 1 | two stratified splits, class counts per partition |
| `04_preprocessing.md` | Table 2 | training-only median/mode/one-hot/z-score, worked z for one patient |
| `05_model_comparison_cv.md` | Table 3, Figs. 2–4 | fold-level metrics, mean ± SD, 10-seed stability, validation check |
| `06_delong_holm.md` | Table 5 | DeLong formulas, worked SVM vs AdaBoost (variances, covariance, z, p), Holm step-down table |
| `07_hyperparameter_tuning.md` | Table 6, computational cost | full 16-point SVM grid, optimum and AUC gain for each model, measured fit and grid times |
| `08_final_model.md` | Final model (stage 6) | tuned models on the validation set, selection rule, refit on 243 rows |
| `09_final_test_evaluation.md` | Table 7, ROC, confusion matrix | 7 metrics with exact Clopper–Pearson CIs (worked), AUC CI (DeLong, bootstrap), Youden, ROC coordinates with trapezoid check |
| `10_permutation_importance.md` | Table 8, importance figures | definition, worked example for `ca`, ranking and cumulative share |
| `11_manuscript_internal_checks.md` | Tables 3, 5, 7 | arithmetic checks using **only** the numbers printed in the manuscript |
| `12_tripod_mapping.md` | TRIPOD statement | TRIPOD items that involve computation → files (and what is not covered) |
| `14_reconciliation.md` | Tables 3 and 7 | integer consistency of the printed values; pre-declared protocol search |
| `13_four_hospitals_variant.md` | "four hospitals" (Sec. Dataset) | identical protocol on the 920 records of the cited dataset; per-hospital test results |

## 5. Repository map

```
zenodo/
├── configs/default.yaml           single source of every design choice (seed, split sizes, CV, grids, B, repeats)
├── configs/four_hospitals.yaml    same protocol on the four-hospital pool of the cited dataset
├── configs/manuscript_values.yaml values printed in the manuscript (used only for the comparison)
├── heartcdss/                     the package
│   ├── data.py            step 1  download, SHA-256, binarisation
│   ├── preprocessing.py   step 4  leakage-free ColumnTransformer
│   ├── models.py          step 5  nine estimators + Table 6 grids
│   ├── metrics.py                 confusion metrics, Clopper–Pearson, Youden, bootstrap
│   ├── stats.py                   DeLong (fast mid-rank), Holm–Bonferroni
│   ├── forensics.py               reconciliation of printed values with the cited data
│   ├── pipeline.py        steps 01–10 (with timing of each step)
│   ├── stages.py          the eight manuscript stages → steps, tables, calculation files
│   ├── figures.py         recomputed figures
│   └── report.py          calculations/*.md and manuscript_vs_recomputed.csv
├── scripts/download_data.py, scripts/run_all.py, scripts/stage1_…py … stage8_…py
├── tests/                         unit tests (brute-force DeLong cross-check, Holm, CIs) + protocol tests
├── calculations/                  generated demonstration (Markdown, renders on GitHub/Zenodo)
├── outputs/results.json           every scalar result + software versions
├── outputs/tables/*.csv           tables 1–8, all folds of all seeds, all grids, model selection, ROC coordinates,
│                                  split assignment, test predictions, all permutation repeats
├── outputs/figures/*.png          recomputed figures
├── outputs/manuscript_vs_recomputed.csv
└── outputs/four_hospitals/        results, tables, figures and comparison of the four-hospital variant
```

| Manuscript figure | Recomputed file |
|---|---|
| Stability violin (accuracy across folds) | `fig_cv_accuracy_violin.png` (10 seeds × 5 folds) |
| Performance comparison | `fig_model_comparison.png` |
| AUC-ROC comparison with 0.90/0.95 lines | `fig_auc_comparison.png` |
| ROC curve of the final model | `fig_roc_final.png` |
| Confusion matrix | `fig_confusion_matrix.png` |
| Top-10 permutation importance | `fig_feature_importance.png` |
| Individual and cumulative contribution | `fig_cumulative_importance.png` |
| Feature distribution by class | `fig_feature_distribution.png` |

## 6. Protocol details and choices not fixed by the manuscript

* **Data:** the dataset cited in the manuscript (ref. b1; https://archive.ics.uci.edu/dataset/45/heart+disease, CC BY 4.0).
  Its archive `heart+disease.zip` is downloaded and the processed file of each hospital is checked by SHA-256
  (`configs/default.yaml`). Main analysis: `processed.cleveland.data` (SHA-256 `a74b7efa…0427c8`, identical to the
  file in the legacy UCI folder); target `num > 0`. Variant: the four processed files pooled (920), with
  `chol = 0` / `trestbps = 0` recoded as missing and median imputation of every predictor.
* **Split:** `train_test_split(test_size=60, stratify=y, random_state=42)`, then `test_size=61` on the remaining 243.
* **Preprocessing:** median (`ca`) and mode (`thal`) imputation, one-hot `thal`, z-score for the other 12 inputs. All
  of it sits inside a `Pipeline`, so it is re-fitted on the training part of every fit.
* **Models:** scikit-learn defaults with `random_state=42`; SVMs use Platt-scaled probabilities (`probability=True`).
* **CV:** `StratifiedKFold(5, shuffle=True, random_state=seed)` on the 182 training rows; seeds 42–51 for stability.
* **DeLong:** the manuscript does not say which predictions were compared. The primary analysis uses out-of-fold
  probabilities on the training rows, with identical folds for all models. A sensitivity analysis uses the
  validation rows. Holm is applied over all 36 pairs.
* **Tuning:** GridSearchCV with AUC on the training folds; the best configuration is refit on train + validation (243)
  and evaluated once on the test set (60).
* **Intervals:** exact Clopper–Pearson for proportions; stratified bootstrap (B = 2000) for F1 and AUC; DeLong SE for AUC.
* **Youden:** chosen on out-of-fold scores of the development rows (no test labels); the test-based value is shown only for reference.
* **Permutation importance:** `permutation_importance(scoring="roc_auc", n_repeats=30, random_state=42)` on the raw test columns.

## 7. Environment

Tested with Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1 and Matplotlib 3.11.2
(Windows 11, CPU only). In scikit-learn 1.9, `SVC(probability=True)` is deprecated, and it will be removed in 1.11.
The package silences that warning and pins `scikit-learn<1.11`. Exact numbers may change slightly with other
library versions (Platt scaling and tree ensembles); `outputs/results.json` records the versions used.

## 8. Licence and data

Code: MIT (`LICENSE`). A copy of the data is included in `data/` (redistributed under CC BY 4.0); `scripts/download_data.py` re-fetches them from the page cited
in the manuscript (Janosi, Steinbrunn, Pfisterer & Detrano, 1989, *Heart Disease*, UCI Machine Learning Repository,
https://doi.org/10.24432/C52P4X, CC BY 4.0). Cite this package with `CITATION.cff`.
