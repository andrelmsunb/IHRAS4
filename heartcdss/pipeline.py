"""End-to-end pipeline. Each step_XX method reproduces one block of the
manuscript, stores its numbers in `R` (saved as outputs/results.json) and its
tables in outputs/tables/*.csv. The mapping to the eight stages of the
manuscript framework (Fig. 1) is in heartcdss/stages.py."""
import itertools
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import pearsonr
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from . import data as D
from .config import ROOT
from .metrics import clopper_pearson, confusion, proportions, stratified_bootstrap_auc, threshold_metrics, youden
from .models import GRIDS, LABELS, ORDER, make_model
from .preprocessing import SCALED, rest_scaler
from .stats import delong_ci, delong_test, holm

SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}

TYPES = {"age": "numeric", "sex": "categorical", "cp": "categorical", "trestbps": "numeric", "chol": "numeric",
         "fbs": "categorical", "restecg": "categorical", "thalach": "numeric", "exang": "categorical",
         "oldpeak": "numeric", "slope": "categorical", "ca": "numeric", "thal": "categorical"}

STEPS = ["step_01_data", "step_02_eda", "step_03_split", "step_04_preprocessing", "step_05_model_comparison",
         "step_06_delong", "step_07_tuning", "step_08_final_model", "step_09_test_evaluation",
         "step_10_importance"]


class Run:
    def __init__(self, cfg, out=None):
        self.cfg, self.seed = cfg, cfg["seed"]
        self.out = ROOT / (out or "outputs")
        (self.out / "tables").mkdir(parents=True, exist_ok=True)
        self.done = []
        self.R = {"environment": dict(python=platform.python_version(), platform=platform.platform(),
                                      processor=platform.processor(), numpy=np.__version__, pandas=pd.__version__,
                                      scipy=scipy.__version__, scikit_learn=sklearn.__version__, seed=self.seed),
                  "timing_s": {}}

    def table(self, name, df):
        df.to_csv(self.out / "tables" / f"{name}.csv", index=False)
        return df

    def log(self, msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def model(self, key, seed, **params):
        return make_model(key, seed, prep=self.cfg.get("preprocessing", "manuscript"), **params)

    def _cv(self, seed):
        return StratifiedKFold(self.cfg["cv"]["n_splits"], shuffle=True, random_state=seed)

    # ------------------------------------------------------------------ 1  data acquisition
    def step_01_data(self):
        self.X, self.y, raw = D.load(self.cfg)
        self.site = raw["site"]
        n, pos = len(self.y), int(self.y.sum())
        rows = []
        for c in D.FEATURES:
            s = self.X[c]
            vals = sorted(s.dropna().unique())
            rows.append(dict(feature=c, type=TYPES[c], n_missing=int(s.isna().sum()), n_unique=len(vals),
                             min=s.min(), max=s.max(),
                             values=", ".join(f"{v:g}" for v in vals) if len(vals) <= 5 else ""))
        self.table("table1_data_dictionary", pd.DataFrame(rows))
        self.R["data"] = dict(
            n=n, n_features=self.X.shape[1], source=self.cfg["data"]["page"],
            sha256={k: self.cfg["data"]["sha256"][k] for k in self.cfg["data"]["sites"]},
            sites={s: dict(n=int((raw.site == s).sum()), disease=int(self.y[raw.site == s].sum()))
                   for s in self.cfg["data"]["sites"]},
            zero_as_missing=self.cfg["data"].get("zero_as_missing", []),
            n_disease=pos, n_no_disease=n - pos, pct_disease=pos / n, pct_no_disease=(n - pos) / n,
            num_distribution={int(k): int(v) for k, v in raw["num"].value_counts().sort_index().items()},
            missing={c: int(v) for c, v in self.X.isna().sum().items() if v},
            ranges={r["feature"]: [float(r["min"]), float(r["max"])] for r in rows})
        self.log(f"01 data: n={n}, disease={pos} ({pos / n:.1%}), missing={self.R['data']['missing']}")

    # ------------------------------------------------------------------ 2  exploratory analysis
    def step_02_eda(self):
        rows = []
        for c in D.NUMERIC:
            s = self.X[c].dropna()
            rows.append(dict(variable=c, n=s.size, mean=s.mean(), sd=s.std(ddof=1), min=s.min(),
                             q1=s.quantile(0.25), median=s.median(), q3=s.quantile(0.75), max=s.max(),
                             skewness=s.skew()))
        self.table("table4_descriptive", pd.DataFrame(rows))
        corr = []
        for c in D.FEATURES:
            ok = self.X[c].notna()
            r, p = pearsonr(self.X.loc[ok, c], self.y[ok])
            corr.append(dict(feature=c, n=int(ok.sum()), r_with_target=r, p=p))
        corr = self.table("pearson_feature_target", pd.DataFrame(corr).sort_values(
            "r_with_target", key=np.abs, ascending=False))
        med = []
        for c in D.NUMERIC:
            for cls, name in [(0, "no_disease"), (1, "disease")]:
                s = self.X.loc[self.y == cls, c].dropna()
                med.append(dict(variable=c, cls=name, n=s.size, mean=s.mean(), median=s.median(),
                                q1=s.quantile(.25), q3=s.quantile(.75)))
        med = self.table("class_medians", pd.DataFrame(med))
        ok = self.X[["oldpeak", "exang"]].notna().all(axis=1)
        r, p = pearsonr(self.X.loc[ok, "oldpeak"], self.X.loc[ok, "exang"])
        m = med.set_index(["variable", "cls"])
        self.R["eda"] = dict(pearson_ca_target=corr.set_index("feature").loc["ca"].to_dict(),
                             pearson_oldpeak_exang=dict(r=r, p=p), strongest=corr.iloc[0]["feature"],
                             medians={f"{v}_{c}": float(m.loc[(v, c), "median"]) for v in ("ca", "oldpeak")
                                      for c in ("no_disease", "disease")})
        self.log(f"02 eda: r(ca,target)={self.R['eda']['pearson_ca_target']['r_with_target']:.3f}, "
                 f"r(oldpeak,exang)={r:.3f}, medians={self.R['eda']['medians']}")

    # ------------------------------------------------------------------ 3  stratified split
    def step_03_split(self):
        c, n = self.cfg["split"], len(self.y)
        test_n = c.get("test_n") or int(round(c["test_frac"] * n))
        val_n = c.get("val_n") or int(round(c["val_frac"] * n))
        X_dev, self.X_te, y_dev, self.y_te = train_test_split(
            self.X, self.y, test_size=test_n, stratify=self.y, random_state=self.seed)
        self.X_tr, self.X_va, self.y_tr, self.y_va = train_test_split(
            X_dev, y_dev, test_size=val_n, stratify=y_dev, random_state=self.seed)
        self.X_dev, self.y_dev = X_dev, y_dev
        parts = {"train": self.y_tr, "validation": self.y_va, "test": self.y_te, "train+validation": y_dev}
        self.R["split"] = {k: dict(n=len(v), disease=int(v.sum()), no_disease=int(len(v) - v.sum()),
                                   pct_disease=float(v.mean())) for k, v in parts.items()}
        assert not set(self.X_te.index) & set(X_dev.index)
        pd.DataFrame({"row": list(self.X.index),
                      "partition": ["test" if i in self.X_te.index else "validation" if i in self.X_va.index
                                    else "train" for i in self.X.index]}).to_csv(
            self.out / "tables" / "split_assignment.csv", index=False)
        self.log("03 split: " + ", ".join(f"{k}={v['n']}" for k, v in self.R["split"].items()))

    # ------------------------------------------------------------------ 4  preprocessing
    def step_04_preprocessing(self):
        m = self.model("logreg", self.seed).fit(self.X_tr, self.y_tr)
        prep = m.named_steps["prep"]
        ca_med = prep.named_transformers_["ca"].named_steps["impute"].statistics_[0]
        thal_mode = prep.named_transformers_["thal"].named_steps["impute"].statistics_[0]
        sc = rest_scaler(prep)
        ca_sc = prep.named_transformers_["ca"].named_steps["scale"]
        self.table("preprocessing_scaler_train", pd.DataFrame(
            dict(feature=["ca"] + SCALED, mean_train=[ca_sc.mean_[0]] + list(sc.mean_),
                 sd_train=[np.sqrt(ca_sc.var_[0])] + list(np.sqrt(sc.var_)))))
        Z = prep.transform(self.X_tr)
        self.R["preprocessing"] = dict(
            ca_median_train=float(ca_med), thal_mode_train=float(thal_mode),
            thal_categories=[float(v) for v in prep.named_transformers_["thal"].named_steps["onehot"].categories_[0]],
            n_model_inputs=int(len(prep.get_feature_names_out())),
            model_inputs=list(prep.get_feature_names_out()),
            check_train_mean_after_scaling=float(np.abs(Z[:, [0] + list(range(4, Z.shape[1]))].mean(0)).max()),
            mode=self.cfg.get("preprocessing", "manuscript"),
            missing_by_partition={p: {c: int(Xp[c].isna().sum()) for c in Xp.columns if Xp[c].isna().any()}
                                  for p, Xp in [("train", self.X_tr), ("validation", self.X_va), ("test", self.X_te)]})
        self.log(f"04 preprocessing: ca median={ca_med}, thal mode={thal_mode}, "
                 f"{self.R['preprocessing']['n_model_inputs']} model inputs")

    # ------------------------------------------------------------------ 5  model comparison
    def step_05_model_comparison(self):
        rows, folds, val_rows = [], [], []
        self.val_scores, self.oof_scores = {}, {}
        for key in ORDER:
            for s in self.cfg["cv"]["repeat_seeds"]:
                cv = cross_validate(self.model(key, s), self.X_tr, self.y_tr, cv=self._cv(s), scoring=SCORING)
                for f in range(self.cfg["cv"]["n_splits"]):
                    folds.append(dict(model=key, seed=s, fold=f, fit_time_s=cv["fit_time"][f],
                                      **{m: cv[f"test_{m}"][f] for m in SCORING}))
            model = self.model(key, self.seed).fit(self.X_tr, self.y_tr)
            p = model.predict_proba(self.X_va)[:, 1]
            self.val_scores[key] = p
            val_rows.append(dict(model=key, label=LABELS[key], auc=roc_auc_score(self.y_va, p),
                                 **threshold_metrics(self.y_va, (p >= 0.5).astype(int))))
            self.oof_scores[key] = cross_val_predict(self.model(key, self.seed), self.X_tr, self.y_tr,
                                                     cv=self._cv(self.seed), method="predict_proba")[:, 1]
        folds = self.table("cv_folds_all_seeds", pd.DataFrame(folds))
        for key in ORDER:
            f42 = folds[(folds.model == key) & (folds.seed == self.seed)]
            fall = folds[folds.model == key]
            row = dict(model=key, label=LABELS[key])
            for m in SCORING:
                row[f"{m}_mean"], row[f"{m}_sd"] = f42[m].mean(), f42[m].std(ddof=1)
                row[f"{m}_mean_10seeds"], row[f"{m}_sd_10seeds"] = fall[m].mean(), fall[m].std(ddof=1)
            row["fit_time_s_mean"] = fall.fit_time_s.mean()
            rows.append(row)
        t3 = self.table("table3_model_comparison_cv", pd.DataFrame(rows))
        self.table("validation_set_metrics", pd.DataFrame(val_rows))
        best = t3.sort_values("accuracy_mean", ascending=False)
        self.R["comparison"] = dict(
            ranking_by_cv_accuracy=list(best.model),
            ranking_by_cv_auc=list(t3.sort_values("roc_auc_mean", ascending=False).model),
            top4_by_cv_accuracy=list(best.model[:4]))
        self.log("05 comparison (CV accuracy, seed 42): " + ", ".join(
            f"{r.label}={r.accuracy_mean:.3f}" for r in best.itertuples()))

    # ------------------------------------------------------------------ statistical analysis
    def step_06_delong(self):
        res = {}
        for setname, y, scores in [("oof_train", self.y_tr, self.oof_scores),
                                   ("validation", self.y_va, self.val_scores)]:
            rows = []
            for a, b in itertools.combinations(ORDER, 2):
                t = delong_test(y.values, scores[a], scores[b])
                rows.append(dict(model_a=a, model_b=b, comparison=f"{LABELS[a]} vs {LABELS[b]}", **t))
            df = pd.DataFrame(rows)
            df["p_holm"] = holm(df.p.values)
            df["holm_rank"] = df.p.rank(method="first").astype(int)
            df["significant_holm"] = df.p_holm < self.cfg["alpha"]
            self.table(f"table5_delong_{setname}", df.sort_values("p"))
            res[setname] = df
        self.delong = res
        self.R["delong"] = {k: dict(n_comparisons=len(v), n_significant_holm=int(v.significant_holm.sum()))
                            for k, v in res.items()}
        self.log(f"06 DeLong: {self.R['delong']}")

    # ------------------------------------------------------------------ 5  hyperparameter tuning
    def step_07_tuning(self):
        rows = []
        self.best_params, self.tuned = {}, {}
        for key in self.cfg["tuning"]["models"]:
            gs = GridSearchCV(self.model(key, self.seed), GRIDS[key], scoring=self.cfg["tuning"]["scoring"],
                              cv=self._cv(self.seed), refit=True, n_jobs=1)
            t0 = time.perf_counter()
            gs.fit(self.X_tr, self.y_tr)
            grid_time = time.perf_counter() - t0
            default_cv = cross_validate(self.model(key, self.seed), self.X_tr, self.y_tr, cv=self._cv(self.seed),
                                        scoring="roc_auc")["test_score"].mean()
            val_tuned = roc_auc_score(self.y_va, gs.predict_proba(self.X_va)[:, 1])
            val_default = roc_auc_score(self.y_va, self.val_scores[key])
            params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
            self.best_params[key], self.tuned[key] = gs.best_params_, gs.best_estimator_
            # alternative reading of the abstract ("Grid Search on the validation set"): every grid point is
            # fitted on the 182 training rows and scored by AUC on the 61 validation rows (PredefinedSplit)
            vs = GridSearchCV(self.model(key, self.seed), GRIDS[key], scoring=self.cfg["tuning"]["scoring"],
                              cv=PredefinedSplit(np.r_[np.full(len(self.y_tr), -1), np.zeros(len(self.y_va))]),
                              refit=False, n_jobs=1).fit(pd.concat([self.X_tr, self.X_va]),
                                                         pd.concat([self.y_tr, self.y_va]))
            vparams = {k.replace("clf__", ""): v for k, v in vs.best_params_.items()}
            vgrid = pd.DataFrame(dict(params=[json.dumps({k.replace("clf__", ""): v for k, v in d.items()})
                                              for d in vs.cv_results_["params"]],
                                      val_auc=vs.cv_results_["mean_test_score"],
                                      rank=vs.cv_results_["rank_test_score"])).sort_values("rank")
            self.table(f"grid_valselect_{key}", vgrid)
            rows.append(dict(model=key, label=LABELS[key], n_combinations=len(gs.cv_results_["params"]),
                             n_fits=5 * len(gs.cv_results_["params"]) + 1, grid_time_s=grid_time,
                             best_params=json.dumps(params), cv_auc_default=default_cv, cv_auc_tuned=gs.best_score_,
                             cv_auc_gain=gs.best_score_ - default_cv, val_auc_default=val_default,
                             val_auc_tuned=val_tuned, val_auc_gain=val_tuned - val_default,
                             best_params_valselect=json.dumps(vparams), val_auc_valselect=vs.best_score_,
                             n_ties_valselect=int((vgrid["rank"] == 1).sum())))
            cvr = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score",
                                                "mean_fit_time"]]
            cvr["params"] = cvr["params"].map(lambda d: json.dumps({k.replace("clf__", ""): v for k, v in d.items()}))
            self.table(f"grid_{key}", cvr.sort_values("rank_test_score"))
        t6 = self.table("table6_hyperparameters", pd.DataFrame(rows))
        self.R["tuning"] = t6.set_index("model").to_dict(orient="index")
        self.log("07 tuning: " + "; ".join(f"{r.label} {r.best_params}" for r in t6.itertuples()))

    # ------------------------------------------------------------------ 6  final model
    def step_08_final_model(self):
        """Validation-set comparison of the four tuned models, selection, refit on train+validation."""
        rows = []
        for key, est in self.tuned.items():
            p = est.predict_proba(self.X_va)[:, 1]
            rows.append(dict(model=key, label=LABELS[key], val_auc=roc_auc_score(self.y_va, p),
                             cv_auc_tuned=self.R["tuning"][key]["cv_auc_tuned"],
                             **threshold_metrics(self.y_va, (p >= 0.5).astype(int))))
        sel = self.table("final_model_selection", pd.DataFrame(rows))
        key = self.cfg["final"]["model"]
        t0 = time.perf_counter()
        self.final = self.model(key, self.seed, **self.best_params[key]).fit(self.X_dev, self.y_dev)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.final.predict_proba(self.X_te)
        pred_time = time.perf_counter() - t0
        self.R["final_model"] = dict(
            model=key, label=LABELS[key], params={k.replace("clf__", ""): v for k, v in self.best_params[key].items()},
            selection_rule="as in the manuscript (config final.model)",
            best_by_val_auc=sel.sort_values("val_auc", ascending=False).model.iloc[0],
            best_by_val_accuracy=sel.sort_values("accuracy", ascending=False).model.iloc[0],
            best_by_cv_auc=sel.sort_values("cv_auc_tuned", ascending=False).model.iloc[0],
            n_fit=len(self.y_dev), fit_time_s=fit_time, predict_time_s_60=pred_time,
            n_support_vectors=int(getattr(self.final.named_steps["clf"], "n_support_", [0]).sum()))
        self.log(f"08 final model: {LABELS[key]} {self.R['final_model']['params']} refit on {len(self.y_dev)} rows "
                 f"in {fit_time:.3f} s")

    # ------------------------------------------------------------------ 7  final evaluation
    def step_09_test_evaluation(self):
        key, fc = self.cfg["final"]["model"], self.cfg["final"]
        p = self.final.predict_proba(self.X_te)[:, 1]
        yhat = (p >= fc["threshold"]).astype(int)
        cm = confusion(self.y_te, yhat)
        rows = []
        for name, (k, n) in proportions(cm).items():
            lo, hi = clopper_pearson(k, n) if name != "f1" else (np.nan, np.nan)
            rows.append(dict(metric=name, numerator=k, denominator=n, value=k / n, ci_low=lo, ci_high=hi,
                             ci_method="Clopper-Pearson exact" if name != "f1" else "stratified bootstrap percentile"))
        auc, se, lo, hi = delong_ci(self.y_te.values, p)
        boot = stratified_bootstrap_auc(self.y_te.values, p, fc["bootstrap_B"], self.seed)
        rng = np.random.default_rng(self.seed)
        yt = self.y_te.values
        pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
        f1b = []
        for _ in range(fc["bootstrap_B"]):
            idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
            f1b.append(f1_score(yt[idx], yhat[idx], zero_division=0))
        for r in rows:
            if r["metric"] == "f1":
                r["ci_low"], r["ci_high"] = np.percentile(f1b, [2.5, 97.5])
        rows.append(dict(metric="auc_roc", numerator=np.nan, denominator=np.nan, value=auc, ci_low=lo, ci_high=hi,
                         ci_method=f"DeLong (SE={se:.4f})"))
        b_lo, b_hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(metric="auc_roc", numerator=np.nan, denominator=np.nan, value=auc, ci_low=b_lo,
                         ci_high=b_hi, ci_method=f"stratified bootstrap B={fc['bootstrap_B']}"))
        self.table("table7_final_test", pd.DataFrame(rows))
        fpr, tpr, thr = roc_curve(self.y_te, p)
        self.table("roc_curve_test", pd.DataFrame(dict(threshold=thr, fpr=fpr, tpr=tpr, specificity=1 - fpr,
                                                        youden_J=tpr - fpr)))
        oof = cross_val_predict(self.model(key, self.seed, **self.best_params[key]), self.X_dev, self.y_dev,
                                cv=self._cv(self.seed), method="predict_proba")[:, 1]
        yj_dev = youden(self.y_dev, oof)
        yj_test = youden(self.y_te, p)
        at_j = threshold_metrics(self.y_te, (p >= yj_dev["threshold"]).astype(int))
        self.test_scores, self.test_pred = p, yhat
        pd.DataFrame(dict(row=self.X_te.index, y_true=self.y_te.values, score=p, y_pred=yhat)).to_csv(
            self.out / "tables" / "test_predictions.csv", index=False)
        self.R["final"] = dict(model=key, params=self.R["final_model"]["params"],
                               n_fit=len(self.y_dev), n_test=len(self.y_te), threshold=fc["threshold"],
                               confusion=cm, metrics=threshold_metrics(self.y_te, yhat), auc=auc, auc_se_delong=se,
                               auc_ci_delong=[lo, hi], auc_ci_bootstrap=[b_lo, b_hi],
                               youden_dev_oof=yj_dev, youden_on_test=yj_test, metrics_at_youden_dev=at_j)
        self.log(f"09 test evaluation: CM={cm}, acc={self.R['final']['metrics']['accuracy']:.3f}, AUC={auc:.3f}")

    # ------------------------------------------------------------------ 8  interpretability
    def step_10_importance(self):
        ic = self.cfg["importance"]
        base = roc_auc_score(self.y_te, self.final.predict_proba(self.X_te)[:, 1])
        pi = permutation_importance(self.final, self.X_te, self.y_te, scoring=ic["scoring"],
                                    n_repeats=ic["n_repeats"], random_state=self.seed, n_jobs=1)
        df = pd.DataFrame(dict(feature=D.FEATURES, importance_mean=pi.importances_mean,
                               importance_sd=pi.importances_std)).sort_values("importance_mean", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        pos = df.importance_mean.clip(lower=0)
        df["share_of_positive"] = pos / pos.sum()
        df["cumulative_share"] = df.share_of_positive.cumsum()
        self.table("table8_permutation_importance", df)
        self.importances = pd.DataFrame(pi.importances.T, columns=D.FEATURES)
        self.importances.to_csv(self.out / "tables" / "permutation_importance_all_repeats.csv", index=False)
        self.R["importance"] = dict(baseline_test_auc=base, top3=list(df.feature[:3]),
                                    ranks={r.feature: int(r.rank) for r in df.itertuples()},
                                    n_features_80pct=int((df.cumulative_share < 0.8).sum() + 1))
        self.log(f"10 importance: top3={self.R['importance']['top3']}")

    # ------------------------------------------------------------------ driver
    def run_steps(self, steps):
        for name in steps:
            if name in self.done:
                continue
            t0 = time.perf_counter()
            getattr(self, name)()
            self.R["timing_s"][name] = round(time.perf_counter() - t0, 2)
            self.done.append(name)
        return self

    def save(self):
        with open(self.out / "results.json", "w", encoding="utf-8") as fh:
            json.dump(self.R, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    def run(self):
        t0 = time.time()
        self.run_steps(STEPS)
        self.R["runtime_s"] = round(time.time() - t0, 1)
        self.save()
        return self
