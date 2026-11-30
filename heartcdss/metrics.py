"""Threshold metrics (accuracy ... NPV) from the confusion matrix, exact
Clopper-Pearson 95% intervals, Youden's index and a stratified AUC bootstrap."""
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, roc_curve


def confusion(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return dict(TP=int(((y == 1) & (yhat == 1)).sum()), TN=int(((y == 0) & (yhat == 0)).sum()),
                FP=int(((y == 0) & (yhat == 1)).sum()), FN=int(((y == 1) & (yhat == 0)).sum()))


def clopper_pearson(k, n, alpha=0.05):
    """Exact binomial interval: [Beta(a/2; k, n-k+1), Beta(1-a/2; k+1, n-k)]."""
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def proportions(cm):
    """Each metric as (numerator, denominator); F1 = 2TP / (2TP + FP + FN)."""
    TP, TN, FP, FN = cm["TP"], cm["TN"], cm["FP"], cm["FN"]
    return {
        "accuracy": (TP + TN, TP + TN + FP + FN),
        "precision": (TP, TP + FP),
        "recall": (TP, TP + FN),
        "specificity": (TN, TN + FP),
        "f1": (2 * TP, 2 * TP + FP + FN),
        "ppv": (TP, TP + FP),
        "npv": (TN, TN + FN),
    }


def threshold_metrics(y, yhat):
    return {k: (a / b if b else float("nan")) for k, (a, b) in proportions(confusion(y, yhat)).items()}


def youden(y, score):
    """Cut-off maximising J = sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y, score)
    j = tpr - fpr
    i = int(np.argmax(j))
    return dict(threshold=float(thr[i]), J=float(j[i]), sensitivity=float(tpr[i]),
                specificity=float(1 - fpr[i]))


def stratified_bootstrap_auc(y, score, B, seed):
    """Resample positives and negatives separately (keeps the prevalence fixed)."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        out[b] = roc_auc_score(y[idx], score[idx])
    return out
