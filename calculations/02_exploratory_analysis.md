# Stage 1 (cont.) — Exploratory analysis: Table 4, correlations, class medians

**Code:** `heartcdss/pipeline.py::step_02_eda` · **Outputs:** `outputs/tables/table4_descriptive.csv`,
`outputs/tables/pearson_feature_target.csv`

## 2.1 Formulas (all 303 rows; missing values excluded per variable)

$$\bar x = \frac1n\sum_i x_i, \qquad s = \sqrt{\frac{1}{n-1}\sum_i (x_i-\bar x)^2}$$

Quartiles use linear interpolation between order statistics (pandas default, type 7):
$Q_p = x_{(\lfloor h\rfloor)} + (h-\lfloor h\rfloor)(x_{(\lfloor h\rfloor+1)}-x_{(\lfloor h\rfloor)})$, $h=(n-1)p+1$.

Worked example — `age`: $\sum x_i$ = 16495, $n$ = 303, $\bar x$ = 16495/303 =
**54.44**; $\sum(x_i-\bar x)^2$ = 24672.6, $s$ = √(24672.6/302) = **9.04**.
For Q1: $h$ = 302·0.25 + 1 = 76.5 → between the 76th and 77th sorted ages
(48, 48) → **48**.

## 2.2 Table 4 — recomputed (manuscript value in parentheses)

| variable | n | mean | sd | min | q1 | median | max | skew |
|---|---|---|---|---|---|---|---|---|
| age | 303 | 54.44 (54.4) | 9.04 (9.0) | 29 (29) | 48 (47.5) | 56 (55.0) | 77 (77) | -0.21 |
| trestbps | 303 | 131.69 (131.6) | 17.60 (17.5) | 94 (94) | 120 (120.0) | 130 (130.0) | 200 (200) | 0.71 |
| chol | 303 | 246.69 (246.3) | 51.78 (51.8) | 126 (126) | 211 (211.0) | 241 (240.0) | 564 (564) | 1.14 |
| thalach | 303 | 149.61 (149.6) | 22.88 (22.9) | 71 (71) | 133.5 (133.5) | 153 (153.0) | 202 (202) | -0.54 |
| oldpeak | 303 | 1.04 (1.04) | 1.16 (1.16) | 0 (0.0) | 0 (0.0) | 0.8 (0.8) | 6.2 (6.2) | 1.27 |
| ca | 299 | 0.67 (0.73) | 0.94 (1.02) | 0 (0) | 0 (0.0) | 0 (0.0) | 3 (3) | 1.19 |

Differences beyond rounding: age Q1 (48.0 vs 47.5), age median (56.0 vs 55.0), trestbps mean (131.7 vs 131.6), trestbps SD (17.6 vs 17.5), chol mean (246.7 vs 246.3), chol median (241.0 vs 240.0), ca mean (0.67 vs 0.73), ca SD (0.94 vs 1.02). The `ca` row cannot be obtained from
the official file by any simple treatment of its 4 missing values (excluded: 0.672 ± 0.937;
median-imputed: 0.663 ± 0.934; coded as 4: 0.716 ± 1.006),
which again points to a derived copy of the data (file 01).

## 2.3 Pearson correlations

$$r = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum (x_i-\bar x)^2\sum (y_i-\bar y)^2}}, \qquad
t = r\sqrt{\frac{n-2}{1-r^2}} \sim t_{n-2}$$

| pair | n | r (recomputed) | p | manuscript |
|---|---|---|---|---|
| ca vs target | 299 | 0.460 | 4.3e-17 | 0.58 |
| oldpeak vs exang | 303 | 0.288 | 3.3e-07 | 0.42 |

Strongest predictor–outcome correlation in the official data: **thal** (r = 0.526); `ca` is second.

| feature | n | r_with_target | p |
|---|---|---|---|
| thal | 301 | 0.526 | 8.7e-23 |
| ca | 299 | 0.460 | 4.3e-17 |
| exang | 303 | 0.432 | 3.4e-15 |
| oldpeak | 303 | 0.425 | 1.1e-14 |
| thalach | 303 | -0.417 | 3.5e-14 |
| cp | 303 | 0.414 | 5.3e-14 |
| slope | 303 | 0.339 | 1.4e-09 |
| sex | 303 | 0.277 | 9.9e-07 |
| age | 303 | 0.223 | 9.0e-05 |
| restecg | 303 | 0.169 | 3.1e-03 |
| trestbps | 303 | 0.151 | 8.5e-03 |
| chol | 303 | 0.085 | 1.4e-01 |
| fbs | 303 | 0.025 | 6.6e-01 |

## 2.4 Class-wise distribution (feature-distribution figure; `outputs/tables/class_medians.csv`)

| variable | cls | n | mean | median | q1 | q3 |
|---|---|---|---|---|---|---|
| age | no_disease | 164 | 52.585 | 52.000 | 44.750 | 59.000 |
| age | disease | 139 | 56.626 | 58.000 | 52.000 | 62.000 |
| trestbps | no_disease | 164 | 129.250 | 130.000 | 120.000 | 140.000 |
| trestbps | disease | 139 | 134.568 | 130.000 | 120.000 | 145.000 |
| chol | no_disease | 164 | 242.640 | 234.500 | 208.750 | 267.250 |
| chol | disease | 139 | 251.475 | 249.000 | 217.500 | 283.500 |
| thalach | no_disease | 164 | 158.378 | 161.000 | 148.750 | 172.000 |
| thalach | disease | 139 | 139.259 | 142.000 | 125.000 | 156.500 |
| oldpeak | no_disease | 164 | 0.587 | 0.200 | 0.000 | 1.025 |
| oldpeak | disease | 139 | 1.574 | 1.400 | 0.550 | 2.500 |
| ca | no_disease | 161 | 0.273 | 0.000 | 0.000 | 0.000 |
| ca | disease | 138 | 1.138 | 1.000 | 0.000 | 2.000 |

| quantity | recomputed | manuscript |
|---|---|---|
| median `ca`, disease | 1 | 1.0 |
| median `oldpeak`, no disease | 0.2 | <0.5 |
| median `oldpeak`, disease | 1.4 | 1.5 |
