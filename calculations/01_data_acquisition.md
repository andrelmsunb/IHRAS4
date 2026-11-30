# Stage 1 — Data acquisition, data dictionary and target binarisation (Table 1)

**Code:** `heartcdss/data.py` · **Output:** `outputs/results.json` → `data`

## 1.1 Source and integrity

* Source: the dataset **cited in the manuscript** (ref. b1 and Data Availability Statement), UCI Machine Learning
  Repository, dataset 45, https://archive.ics.uci.edu/dataset/45/heart+disease (CC BY 4.0). The page's archive (`heart+disease.zip`) is downloaded by
  `heartcdss/data.py`; it contains the processed files of four hospitals (Cleveland 303, Hungary 294,
  Switzerland 123, VA Long Beach 200 = 920 records).
* Analysed here, as in the manuscript (303 records, 14 attributes): `processed.cleveland.data`,
  SHA-256 verified before use: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`. The same protocol applied to all four hospitals
  is reported in [13_four_hospitals_variant.md](13_four_hospitals_variant.md).
* Rows = **303** patients; columns = 13 predictors + `num`. Missing values are coded `?`:
  `ca` = 4, `thal` = 2.

## 1.2 Binarisation of the target

$$y_i = \mathbb{1}[\,num_i > 0\,], \qquad num_i \in \{0,1,2,3,4\}$$

| num | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| patients | 164 | 55 | 36 | 35 | 13 |

* Disease ($y=1$): 55 + 36 + 35 + 13 = **139** → 139/303 = **45.9%**
* No disease ($y=0$): **164** → 164/303 = **54.1%**

## 1.3 Comparison with the manuscript

The manuscript reports 165 patients with disease (54.5%) and
138 without. The official UCI file gives 139 with disease and
164 without, i.e. the manuscript counts are the two classes **swapped and shifted by one**
(165 ≈ 164). A probable cause is the use of a re-distributed copy of the
Cleveland data (for example the widely circulated "heart.csv", whose `target` column has 165 ones and is coded
inversely to `num`); the authors should confirm which file produced the reported results. The 303 records come
from the **Cleveland Clinic only**; the four-hospital collection has 920 records.

## 1.4 Data dictionary — Table 1 of the manuscript (`outputs/tables/table1_data_dictionary.csv`)

Observed range in the official file versus the range printed in the manuscript feature table:

| feature | type | missing | distinct | observed range | values | manuscript range | agree |
|---|---|---|---|---|---|---|---|
| age | numeric | 0 | 41 | 29–77 |  | 29–77 | yes |
| sex | categorical | 0 | 2 | 0–1 | 0, 1 | 0–1 | yes |
| cp | categorical | 0 | 4 | 1–4 | 1, 2, 3, 4 | 1–4 | yes |
| trestbps | numeric | 0 | 50 | 94–200 |  | 94–200 | yes |
| chol | numeric | 0 | 152 | 126–564 |  | 126–564 | yes |
| fbs | categorical | 0 | 2 | 0–1 | 0, 1 | 0–1 | yes |
| restecg | categorical | 0 | 3 | 0–2 | 0, 1, 2 | 0–2 | yes |
| thalach | numeric | 0 | 91 | 71–202 |  | 71–202 | yes |
| exang | categorical | 0 | 2 | 0–1 | 0, 1 | 0–1 | yes |
| oldpeak | numeric | 0 | 40 | 0–6.2 |  | 0–6.2 | yes |
| slope | categorical | 0 | 3 | 1–3 | 1, 2, 3 | 1–3 | yes |
| ca | numeric | 4 | 4 | 0–3 | 0, 1, 2, 3 | 0–3 | yes |
| thal | categorical | 2 | 3 | 3–7 | 3, 6, 7 | 3–7 | yes |

All 13 observed ranges agree with the manuscript.
