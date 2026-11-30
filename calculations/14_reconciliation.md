# Reconciliation — can the printed numbers be produced from the cited data?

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

* N = 60: **0 of 9** rows are attainable; 0 of 9 accuracies are k/60.
* N = 61: **9 of 9** accuracies are exact fractions k/61, but only
  **2 of 9** rows are attainable as a whole:

| label | accuracy | precision | f1 | accuracy = k/61, k | consistent 61-patient matrices | matrices |
|---|---|---|---|---|---|---|
| SVM (RBF) | 86.900 | 88.000 | 84.600 | 53.000 | 2 | binary: TP 22, FP 3, FN 5, TN 31; negative class: TP 31, FP 5, FN 3, TN 22 |
| AdaBoost | 85.200 | 84.600 | 82.400 | 52.000 | 0 |  |
| Logistic Reg. | 85.200 | 87.500 | 83.000 | 52.000 | 0 |  |
| KNN | 83.600 | 85.700 | 82.100 | 51.000 | 0 |  |
| Linear SVM | 82.000 | 83.300 | 80.000 | 50.000 | 0 |  |
| Gradient Boost. | 82.000 | 84.000 | 80.000 | 50.000 | 0 |  |
| Naive Bayes | 80.300 | 82.100 | 78.600 | 49.000 | 0 |  |
| Random Forest | 77.000 | 78.900 | 75.000 | 47.000 | 0 |  |
| Decision Tree | 73.800 | 75.000 | 72.400 | 45.000 | 2 | binary: TP 21, FP 7, FN 9, TN 24; negative class: TP 24, FP 9, FN 7, TN 21 |

Reading: the accuracy column behaves like single evaluations on 61 patients — not like five-fold means, which
would rarely be fractions of 61. The SVM (RBF) row is exactly the printed confusion matrix (TP 22, FP 3, FN 5,
TN 31), i.e. the "independent test" result of Table 7 is the same 61-patient evaluation as Table 3. For the rows
with no consistent matrix, accuracy, precision and F1 cannot come from the same predictions; the authors should
check the source of these values.

## 14.2 Protocol search on the cited data

24 readings = label coding (UCI `num > 0`, or inverted as in the re-distributed "heart.csv") × four split
recipes (Table 2 sizes; `test_size=0.2` then `0.25`; 0.4 halved; `0.2` then `0.2`) × stratified or not ×
evaluated 61-row subset. Each: nine default models fitted on the training rows (seed 42), and the SVM with the
printed optimum (C = 0.1, gamma = scale), refitted on train + validation when the subset is the test set.

| label_coding | split | stratified | subset | positives | table3_accuracies_matched | svm_manuscript_params_cm | printed_cm_reproduced |
|---|---|---|---|---|---|---|---|
| num > 0 (UCI) | B: test 0.2, then val 0.25 | True | validation | 28 | 3/9 | TP 23, FP 6, FN 5, TN 27 | False |
| num > 0 (UCI) | B: test 0.2, then val 0.25 | True | test | 28 | 2/9 | TP 28, FP 7, FN 0, TN 26 | False |
| num > 0 (UCI) | B: test 0.2, then val 0.25 | False | test | 32 | 2/9 | TP 27, FP 4, FN 5, TN 25 | False |
| num == 0 (inverted) | B: test 0.2, then val 0.25 | False | test | 29 | 2/9 | TP 25, FP 5, FN 4, TN 27 | False |
| num == 0 (inverted) | C: hold-out 0.4, halved into val/test | True | validation | 33 | 2/9 | TP 26, FP 8, FN 7, TN 20 | False |
| num > 0 (UCI) | A: test 60, then val 61 (Table 2 sizes) | True | validation | 28 | 1/9 | TP 23, FP 8, FN 5, TN 25 | False |
| num > 0 (UCI) | A: test 60, then val 61 (Table 2 sizes) | False | validation | 22 | 1/9 | TP 20, FP 10, FN 2, TN 29 | False |
| num > 0 (UCI) | C: hold-out 0.4, halved into val/test | True | test | 28 | 1/9 | TP 23, FP 5, FN 5, TN 28 | False |
| num > 0 (UCI) | C: hold-out 0.4, halved into val/test | False | validation | 31 | 1/9 | TP 27, FP 5, FN 4, TN 25 | False |
| num > 0 (UCI) | D: test 0.2, then val 0.2 | True | test | 28 | 1/9 | TP 28, FP 7, FN 0, TN 26 | False |
| num == 0 (inverted) | A: test 60, then val 61 (Table 2 sizes) | False | validation | 39 | 1/9 | TP 31, FP 3, FN 8, TN 19 | False |
| num == 0 (inverted) | B: test 0.2, then val 0.25 | True | validation | 33 | 1/9 | TP 30, FP 4, FN 3, TN 24 | False |
| num == 0 (inverted) | B: test 0.2, then val 0.25 | False | validation | 30 | 1/9 | TP 26, FP 6, FN 4, TN 25 | False |
| num == 0 (inverted) | C: hold-out 0.4, halved into val/test | True | test | 33 | 1/9 | TP 24, FP 7, FN 9, TN 21 | False |
| num == 0 (inverted) | C: hold-out 0.4, halved into val/test | False | validation | 30 | 1/9 | TP 26, FP 5, FN 4, TN 26 | False |
| num == 0 (inverted) | D: test 0.2, then val 0.2 | True | test | 33 | 1/9 | TP 26, FP 5, FN 7, TN 23 | False |
| num > 0 (UCI) | B: test 0.2, then val 0.25 | False | validation | 31 | 0/9 | TP 25, FP 4, FN 6, TN 26 | False |
| num > 0 (UCI) | C: hold-out 0.4, halved into val/test | True | validation | 28 | 0/9 | TP 25, FP 7, FN 3, TN 26 | False |
| num > 0 (UCI) | C: hold-out 0.4, halved into val/test | False | test | 27 | 0/9 | TP 25, FP 7, FN 2, TN 27 | False |
| num > 0 (UCI) | D: test 0.2, then val 0.2 | False | test | 32 | 0/9 | TP 27, FP 4, FN 5, TN 25 | False |
| num == 0 (inverted) | A: test 60, then val 61 (Table 2 sizes) | True | validation | 33 | 0/9 | TP 27, FP 4, FN 6, TN 24 | False |
| num == 0 (inverted) | B: test 0.2, then val 0.25 | True | test | 33 | 0/9 | TP 26, FP 5, FN 7, TN 23 | False |
| num == 0 (inverted) | C: hold-out 0.4, halved into val/test | False | test | 34 | 0/9 | TP 27, FP 2, FN 7, TN 25 | False |
| num == 0 (inverted) | D: test 0.2, then val 0.2 | False | test | 29 | 0/9 | TP 25, FP 5, FN 4, TN 27 | False |

* Printed confusion matrix reproduced by **0 of 24** readings.
* Best agreement with the nine printed accuracies: **3/9**
  (num > 0 (UCI); B: test 0.2, then val 0.25; stratified = True; validation).

## 14.3 Conclusion

With the dataset cited in the manuscript, no reading of the described protocol reproduces the printed Table 3,
Table 7 or confusion matrix; the main analysis (files 01–10) therefore reports the protocol **as written**, and
files 05 (§5.5) and 07 (validation-set selection) add the two readings suggested by the manuscript itself
(validation-set evaluation, validation-set tuning). Reproducing the printed values requires the authors' original
data file and code.
