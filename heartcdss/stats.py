"""DeLong's test for correlated ROC curves (DeLong et al., 1988; fast
mid-rank algorithm of Sun and Xu, 2014) and the Holm-Bonferroni step-down
adjustment (Holm, 1979)."""
import numpy as np
from scipy.stats import norm


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1     # average 1-based rank of the tie block
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_components(y, scores):
    """scores: (k, n) array. Returns the AUCs (k,) and their covariance (k, k).

    AUC_r  = 1/(m n) sum_i sum_j psi(X_i, Y_j),  psi = 1[X > Y] + 0.5 1[X = Y]
    V10_r(i) = 1/n sum_j psi(X_i, Y_j)   (structural component of positive i)
    V01_r(j) = 1/m sum_i psi(X_i, Y_j)   (structural component of negative j)
    S = S10 / m + S01 / n,  S10 = cov(V10), S01 = cov(V01)
    """
    y = np.asarray(y)
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r], ty[r] = _midrank(pos[r]), _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    auc = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2.0 * n)
    v10 = (tz[:, :m] - tx) / n
    v01 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v10)) / m + np.atleast_2d(np.cov(v01)) / n
    return auc, cov


def delong_test(y, score_a, score_b):
    """Two-sided test of H0: AUC_a = AUC_b for paired predictions.
    z = (AUC_a - AUC_b) / sqrt(S_aa + S_bb - 2 S_ab)."""
    auc, s = delong_components(y, np.vstack([score_a, score_b]))
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = auc[0] - auc[1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    return dict(auc_a=float(auc[0]), auc_b=float(auc[1]), delta=float(diff),
                se=float(np.sqrt(max(var, 0.0))), z=float(z), p=float(2 * norm.sf(abs(z))))


def delong_ci(y, score, alpha=0.05):
    """AUC +/- z_{1-a/2} * SE_DeLong, clipped to [0, 1]."""
    auc, s = delong_components(y, score)
    se = float(np.sqrt(s[0, 0]))
    z = norm.ppf(1 - alpha / 2)
    return float(auc[0]), se, float(max(0.0, auc[0] - z * se)), float(min(1.0, auc[0] + z * se))


def holm(pvals):
    """Holm step-down: sort p ascending; p_adj(i) = max_{j<=i} min(1, (m - j + 1) p_(j))."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj
