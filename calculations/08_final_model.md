# Stage 6 — Final model: validation check, selection and refit

**Code:** `heartcdss/pipeline.py::step_08_final_model` · **Output:** `outputs/tables/final_model_selection.csv`

Stage 6 of the framework connects tuning (stage 5) to the blind evaluation (stage 7). Three operations:

## 8.1 Validation-set check of the four tuned models

Each tuned model (best GridSearchCV configuration, fitted on the 182 training rows) is scored on the 61
validation rows. Threshold 0.5 on the predicted probability.

| label | val_auc | cv_auc_tuned | accuracy | precision | recall | specificity | f1 | ppv | npv |
|---|---|---|---|---|---|---|---|---|---|
| SVM (RBF) | 0.923 | 0.867 | 0.836 | 0.846 | 0.786 | 0.879 | 0.815 | 0.846 | 0.829 |
| AdaBoost | 0.897 | 0.861 | 0.754 | 0.724 | 0.750 | 0.758 | 0.737 | 0.724 | 0.781 |
| Logistic Reg. | 0.919 | 0.871 | 0.836 | 0.846 | 0.786 | 0.879 | 0.815 | 0.846 | 0.829 |
| Linear SVM | 0.912 | 0.869 | 0.803 | 0.767 | 0.821 | 0.788 | 0.793 | 0.767 | 0.839 |

* Best tuned model by validation AUC: **SVM (RBF)**; by validation accuracy:
  **SVM (RBF)**; by tuned CV AUC: **Logistic Reg.**.

## 8.2 Selection

The manuscript selects **SVM (RBF)** ("highest accuracy ... and lowest dispersion", Table 3). The package
follows the manuscript (`configs/default.yaml → final.model = svm_rbf`) so that the same model is
evaluated in stage 7; the data-driven alternatives above are reported for transparency. Change `final.model`
to evaluate another model with an identical protocol.

## 8.3 Refit on training + validation

$$\hat f = \text{SVC}(C=10,\ \gamma=0.01)\ \text{fitted on }
182 + 61 = 243\ \text{rows}$$

The preprocessing statistics (median, mode, means, SDs) are re-estimated on these 243 rows inside the same
`Pipeline`; the 60 test rows are still untouched. Support vectors: 111 of 243.
Refit time 0.0112 s; scoring the 60 test rows 0.0039 s.
