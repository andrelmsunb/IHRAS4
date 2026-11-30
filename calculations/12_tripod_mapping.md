# Reporting — TRIPOD checklist mapping

Mapping of the TRIPOD 2015 items that involve computation (Collins et al., *Ann Intern Med* 2015;162:55–63)
to the files that document them. The narrative items (title, abstract, introduction, discussion, funding) are
in the manuscript itself.

| item | topic | content in this package | file |
|---|---|---|---|
| 4a | Source of data | UCI file, SHA-256 checked | 01_data_acquisition.md |
| 5a | Participants: setting | 303 Cleveland Clinic patients referred for angiography (not 4 hospitals) | 01_data_acquisition.md |
| 6a | Outcome definition | y = 1[num > 0] | 01_data_acquisition.md |
| 7a | Predictors | 13 predictors, types and ranges | 01_data_acquisition.md, table1_data_dictionary.csv |
| 8 | Sample size | 303 patients, 139 events; test set 60 | 03_stratified_split.md |
| 9 | Missing data | ca 4, thal 2; median/mode imputation fitted on training rows | 04_preprocessing.md |
| 10a | Handling of predictors | one-hot thal, z-score others, inside Pipeline | 04_preprocessing.md |
| 10b | Model type, building, internal validation | 9 models, stratified 5-fold CV, GridSearchCV, 3-way split | 05, 07, 08 |
| 10d | Performance measures | accuracy ... NPV with exact CIs, AUC with DeLong/bootstrap CI | 09_final_test_evaluation.md |
| 10d | Model comparison | DeLong + Holm over 36 pairs | 06_delong_holm.md |
| 13a | Participant flow | 303 -> 182 / 61 / 60, class counts per partition | 03_stratified_split.md |
| 13b | Participant characteristics | Table 4, class medians | 02_exploratory_analysis.md |
| 14a | Participants and outcome events in analysis | per-partition events | 03_stratified_split.md |
| 15a | Full model specification | SVC RBF {"C": 10, "gamma": 0.01}, 111 support vectors; refit with scripts/run_all.py | 08_final_model.md |
| 16 | Model performance | test accuracy 86.7%, AUC 0.943 | 09_final_test_evaluation.md |
| 16 | Calibration | NOT reported in the manuscript or in this package (discrimination only) | — |
| 19a | Interpretation / importance | permutation importance on the test set | 10_permutation_importance.md |
| 21 | Supplementary information | this package (code, configs, outputs, calculations) | README.md |

Items **not** covered by the analysis as described in the manuscript and therefore not reproduced here:
calibration (item 16), risk groups (item 11) and external validation (items 10c/10e, 12, 17); the manuscript
lists the absence of external validation as a limitation.
