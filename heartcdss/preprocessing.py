"""Step 4 - preprocessing (Table 2).

Every transformer lives inside the model Pipeline, so it is fitted on the
training rows only: no statistic of the validation rows, the test rows or the
held-out cross-validation fold ever reaches the model (no leakage).

mode = "manuscript"   : Table 2 exactly (Cleveland has missing values only in ca and thal)
mode = "all_features" : same rules, plus median imputation of the other 11 predictors,
                        needed for the four-hospital pool, where they also have gaps
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES

SCALED = [f for f in FEATURES if f not in ("ca", "thal")]


def make_preprocessor(mode="manuscript"):
    if mode == "manuscript":
        rest = StandardScaler()
    elif mode == "all_features":
        rest = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    else:
        raise ValueError(mode)
    return ColumnTransformer([
        # ca: missing values -> median of the training rows, then standardised
        ("ca", Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())]), ["ca"]),
        # thal: missing values -> mode of the training rows, then one-hot (3, 6, 7)
        ("thal", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         ["thal"]),
        # remaining 11 predictors: z = (x - mean_train) / sd_train
        ("rest", rest, SCALED),
    ])


def rest_scaler(prep):
    """The fitted StandardScaler of the 11 'rest' predictors, whatever the mode."""
    r = prep.named_transformers_["rest"]
    return r.named_steps["scale"] if isinstance(r, Pipeline) else r
