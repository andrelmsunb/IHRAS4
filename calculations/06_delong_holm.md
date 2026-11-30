# Stage 4 (cont.) — Statistical analysis: DeLong's test with Holm–Bonferroni correction (Table 5)

**Code:** `heartcdss/stats.py` (`delong_components`, `delong_test`, `holm`) ·
**Outputs:** `outputs/tables/table5_delong_oof_train.csv` (primary), `table5_delong_validation.csv` (sensitivity)

DeLong's test needs **paired** predictions for the same patients. The primary analysis uses the out-of-fold
probabilities of the 182 training rows (identical folds for all nine models); the sensitivity analysis uses
the 61 validation rows (models fitted on the training rows).

## 6.1 DeLong (1988) — formulas

For a score $s$, positives $X_1..X_m$ and negatives $Y_1..Y_n$, $\psi(X,Y)=\mathbb 1[X>Y]+\tfrac12\mathbb 1[X=Y]$:

$$\widehat{AUC} = \frac{1}{mn}\sum_{i}\sum_{j}\psi(X_i,Y_j), \quad
V_{10}(X_i)=\frac1n\sum_j\psi(X_i,Y_j), \quad V_{01}(Y_j)=\frac1m\sum_i\psi(X_i,Y_j)$$

$$\mathbf S = \frac{\mathbf S_{10}}{m} + \frac{\mathbf S_{01}}{n}, \qquad
z = \frac{\widehat{AUC}_a-\widehat{AUC}_b}{\sqrt{S_{aa}+S_{bb}-2S_{ab}}}, \qquad p = 2\,(1-\Phi(|z|))$$

($\mathbf S_{10}, \mathbf S_{01}$ are the sample covariance matrices of the structural components;
computed with the mid-rank algorithm of Sun & Xu, 2014.)

## 6.2 Worked example — SVM (RBF) vs AdaBoost (OOF, m = 83 positives, n = 99 negatives)

* $\widehat{AUC}_{SVM}$ = **0.8363**, $\widehat{AUC}_{Ada}$ = **0.8587** (equal to `roc_auc_score`: 0.8363, 0.8587)
* $S_{aa}$ = 0.000917, $S_{bb}$ = 0.000762, $S_{ab}$ = 0.000692
* Var(Δ) = 0.000917 + 0.000762 − 2·0.000692 = 0.000296; SE = 0.0172
* z = (0.8363 − 0.8587) / 0.0172 = **-1.302**, p = 2(1 − Φ(1.302)) = **0.1929**

## 6.3 Holm–Bonferroni over all m = 36 pairwise comparisons

Sort the raw p-values $p_{(1)}\le\dots\le p_{(m)}$; $\tilde p_{(i)} = \max_{j\le i}\min\{1,(m-j+1)\,p_{(j)}\}$;
reject when $\tilde p < 0.05$. First 12 of 36 (full list in the CSV):

| comparison | p | multiplier | mult × p | p_holm | significant_holm |
|---|---|---|---|---|---|
| AdaBoost vs Decision Tree | 4.45e-10 | 36 | 1.60e-08 | 1.60e-08 | True |
| Random Forest vs Decision Tree | 4.81e-10 | 35 | 1.68e-08 | 1.68e-08 | True |
| Gradient Boost. vs Decision Tree | 8.65e-10 | 34 | 2.94e-08 | 2.94e-08 | True |
| Naive Bayes vs Decision Tree | 1.20e-09 | 33 | 3.95e-08 | 3.95e-08 | True |
| Linear SVM vs Decision Tree | 4.08e-09 | 32 | 1.31e-07 | 1.31e-07 | True |
| Logistic Reg. vs Decision Tree | 6.61e-09 | 31 | 2.05e-07 | 2.05e-07 | True |
| SVM (RBF) vs Decision Tree | 8.03e-08 | 30 | 2.41e-06 | 2.41e-06 | True |
| KNN vs Decision Tree | 7.78e-06 | 29 | 2.26e-04 | 2.26e-04 | True |
| KNN vs Naive Bayes | 2.35e-02 | 28 | 6.57e-01 | 6.57e-01 | False |
| KNN vs Linear SVM | 2.59e-02 | 27 | 7.00e-01 | 7.00e-01 | False |
| AdaBoost vs KNN | 2.92e-02 | 26 | 7.58e-01 | 7.58e-01 | False |
| Logistic Reg. vs KNN | 4.46e-02 | 25 | 1.00e+00 | 1.00e+00 | False |

Significant after Holm: **8 of 36** comparisons (OOF), and
8 of 36 on the validation rows. Significant comparisons that do
not involve the Decision Tree: OOF — none; validation — none.

## 6.4 Table 5 — recomputed (manuscript in parentheses)

| comparison | delta_auc | p_raw | p_holm | sig | manuscript_sig |
|---|---|---|---|---|---|
| SVM (RBF) vs Decision Tree | +0.186 (0.193) | 8.03e-08 | 2.41e-06 (<0.001) | yes | *** |
| SVM (RBF) vs Random Forest | -0.005 (0.043) | 0.734 | 1 (0.012) | ns | * |
| SVM (RBF) vs Naive Bayes | -0.021 (0.035) | 0.228 | 1 (0.028) | ns | * |
| AdaBoost vs Decision Tree | +0.208 (0.203) | 4.45e-10 | 1.6e-08 (<0.001) | yes | *** |
| Logistic Reg. vs Decision Tree | +0.199 (0.199) | 6.61e-09 | 2.05e-07 (<0.001) | yes | *** |
| SVM (RBF) vs AdaBoost | -0.022 (0.01) | 0.193 | 1 (0.156) | ns | ns |

The manuscript reports SVM (RBF) significantly better than Random Forest (p = 0.012) and Naive Bayes (p = 0.028).
After Holm correction over the 36 comparisons, neither difference is significant here; on the validation rows the
corresponding adjusted p-values are 1.000 and 1.000.
Note also that the manuscript ΔAUC values equal the differences of the Table 3 CV means (e.g. 0.932 − 0.739 = 0.193),
which are not paired quantities on which DeLong's test is defined (file 11).
