"""Binomial-logit fractional GLM by IRLS with frequency weights (own numpy code).

The response y lies in [0, 1] (here White's score 0, 0.5 or 1); the model is
logit E[y] = X b, estimated by quasi-likelihood. Frequency weights mean "this
row stands for w identical rows".

Counting under frequency weights (shared choices ``n_count`` and
``cluster_robust``): two counts are reported, ``n_rows`` (rows with positive
weight) and ``n_weight`` (sum of the frequency weights). The dispersion
Pearson chi2 / (N - K) uses N = ``n_weight`` (the expanded-rows reading, as
statsmodels' df_resid with freq_weights). The small-sample factor of the
cluster-robust covariance, G/(G-1) (N-1)/(N-K), uses N = ``n_rows`` by default
(as statsmodels' cov_type="cluster"), or ``n_weight`` with
``cluster_n="weight"``. With unit weights all coincide. K is the number of
estimated coefficients (after all-zero columns are removed).

Separation flag: ``separation`` is True if any |b_j| > 15 or any fitted mu on a
positive-weight row is within 1e-10 of 0 or 1. It is descriptive and does not
change ``converged``.

mu is clipped to [eps, 1 - eps] (eps = machine epsilon) in the IRLS weights,
the working response, the deviance and the Pearson statistic. Each IRLS step
solves the normal equations X'WX s = r with numpy.linalg.solve.

Stopping modes:

- ``"tight"``: stop when max_j |b_j(new) - b_j(old)| / max(|b_j(old)|, 1) < 1e-12,
  at most 200 iterations.
- ``"pipeline"``: stop when |deviance(new) - deviance(old)| <= 1e-8, at most 100
  iterations, where the first comparison is against the deviance at the start
  values (the convergence rule recorded in report.json settings.glm).

Default start: mu = (y + 0.5) / 2, eta = logit(mu); the first iteration is then
a weighted least squares solve on the working response. With start_params the
start is eta = X start_params.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FLOAT_EPS = np.finfo(float).eps

SEPARATION_COEF = 15.0
SEPARATION_MU = 1e-10
CLUSTER_N = ("rows", "weight")

MODES = {
    "tight": {"criterion": "params_rel", "tol": 1e-12, "maxiter": 200},
    "pipeline": {"criterion": "deviance_abs", "tol": 1e-8, "maxiter": 100},
}


def expit(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _clip_mu(mu: np.ndarray) -> np.ndarray:
    return np.clip(mu, FLOAT_EPS, 1.0 - FLOAT_EPS)


def binomial_deviance(y: np.ndarray, mu: np.ndarray, w: np.ndarray) -> float:
    """2 * sum w * (y log(y/mu) + (1-y) log((1-y)/(1-mu))), with 0 log 0 = 0."""
    mu = _clip_mu(mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
        b = np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1.0) / (1 - mu)), 0.0)
    return float(2.0 * np.sum(w * (a + b)))


@dataclass
class GLMResult:
    names: list[str]
    params: np.ndarray                 # NaN for removed (all-zero) columns or when not fitted
    converged: bool
    iterations: int
    deviance: float = float("nan")
    dispersion: float = float("nan")   # Pearson chi2 / (N - K)
    cov_model: np.ndarray | None = None      # dispersion * (X'WX)^-1
    cov_sandwich: np.ndarray | None = None   # bread B bread, no small-sample factor
    cov_cluster: np.ndarray | None = None    # sandwich * G/(G-1) * (N-1)/(N-K)
    n_rows: int = 0                    # rows with positive weight
    n_weight: float = 0.0              # sum of frequency weights (the N used)
    n_clusters: int = 0
    k: int = 0
    zero_columns: list[str] = field(default_factory=list)
    error: str | None = None
    mode: str = "tight"
    separation: bool = False
    cluster_n: str = "rows"            # N in the cluster factor: "rows" or "weight"

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.params.tolist()))

    def se(self, which: str = "cluster") -> np.ndarray:
        cov = {"cluster": self.cov_cluster, "sandwich": self.cov_sandwich,
               "model": self.cov_model}[which]
        if cov is None:
            return np.full(len(self.names), np.nan)
        return np.sqrt(np.diag(cov))


def _full(k_all: int, keep: np.ndarray, small: np.ndarray) -> np.ndarray:
    out = np.full((k_all, k_all), np.nan)
    idx = np.flatnonzero(keep)
    out[np.ix_(idx, idx)] = small
    return out


def _cluster_score_sums(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, inv = np.unique(groups, return_inverse=True)
    g = int(inv.max()) + 1 if inv.size else 0
    out = np.empty((g, scores.shape[1]))
    for j in range(scores.shape[1]):
        out[:, j] = np.bincount(inv, weights=scores[:, j], minlength=g)
    return out


def fit_glm(X: np.ndarray, y: np.ndarray, names: list[str], weights: np.ndarray | None = None,
            groups: np.ndarray | None = None, mode: str = "tight",
            start_params: np.ndarray | None = None, cluster_n: str = "rows") -> GLMResult:
    """Fit the fractional logit. ``groups`` (one id per row, e.g. the game) gives
    the cluster-robust covariance; without it only the model-based covariance
    and the plain (row-level) sandwich are returned. ``cluster_n`` chooses N in
    the cluster small-sample factor: "rows" (positive-weight rows, default) or
    "weight" (sum of frequency weights)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if cluster_n not in CLUSTER_N:
        raise ValueError(f"cluster_n must be one of {CLUSTER_N}")
    cfg = MODES[mode]
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n_all, k_all = X.shape
    if len(names) != k_all:
        raise ValueError("names do not match the columns of X")
    w = np.ones(n_all) if weights is None else np.asarray(weights, dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    if np.any((y < 0) | (y > 1)) or not np.all(np.isfinite(y)):
        raise ValueError("y must lie in [0, 1]")
    if not np.all(np.isfinite(X)):
        raise ValueError("X has non-finite values")

    pos = w > 0
    X, y, w = X[pos], y[pos], w[pos]
    g = None if groups is None else np.asarray(groups)[pos]
    keep = np.any(X != 0, axis=0)
    zero_cols = [n for n, kp in zip(names, keep) if not kp]
    Xk = X[:, keep]
    n_rows, k = Xk.shape
    n_weight = float(w.sum())
    nan_params = np.full(k_all, np.nan)
    base = dict(names=list(names), n_rows=n_rows, n_weight=n_weight, k=k,
                zero_columns=zero_cols, mode=mode, cluster_n=cluster_n)

    if n_rows == 0 or k == 0:
        return GLMResult(params=nan_params, converged=False, iterations=0,
                         error="no rows or no columns", **base)
    if np.linalg.matrix_rank(Xk) < k:
        return GLMResult(params=nan_params, converged=False, iterations=0,
                         error="rank deficient", **base)

    if start_params is None:
        mu = (y + 0.5) / 2.0
        eta = np.log(mu / (1 - mu))
        beta = None
    else:
        sp = np.asarray(start_params, dtype=float)
        if sp.shape[0] == k_all:
            sp = sp[keep]
        beta = np.where(np.isfinite(sp), sp, 0.0)
        eta = Xk @ beta
        mu = expit(eta)
    dev = binomial_deviance(y, mu, w)

    converged = False
    error = None
    it = 0
    for it in range(1, cfg["maxiter"] + 1):
        mc = _clip_mu(mu)
        iw = w * mc * (1 - mc)
        xtwx = (Xk * iw[:, None]).T @ Xk
        try:
            if beta is None:
                z = eta + (y - mu) / (mc * (1 - mc))
                new_beta = np.linalg.solve(xtwx, Xk.T @ (iw * z))
            else:
                step = np.linalg.solve(xtwx, Xk.T @ (w * (y - mu)))
                new_beta = beta + step
        except np.linalg.LinAlgError:
            error = "singular weighted cross-product"
            break
        eta = Xk @ new_beta
        mu = expit(eta)
        new_dev = binomial_deviance(y, mu, w)
        if cfg["criterion"] == "deviance_abs":
            done = abs(new_dev - dev) <= cfg["tol"]
        else:
            done = beta is not None and np.max(
                np.abs(new_beta - beta) / np.maximum(np.abs(beta), 1.0)) < cfg["tol"]
        beta, dev = new_beta, new_dev
        if not np.all(np.isfinite(beta)):
            break
        if done:
            converged = True
            break

    params = nan_params.copy()
    if beta is None:  # failed in the first iteration
        return GLMResult(params=params, converged=False, iterations=it, error=error, **base)
    params[keep] = beta
    res = GLMResult(params=params, converged=converged, iterations=it, deviance=dev,
                    error=error, **base)
    res.separation = bool(np.any(~np.isfinite(beta)) or np.any(np.abs(beta) > SEPARATION_COEF)
                          or np.any((mu < SEPARATION_MU) | (mu > 1 - SEPARATION_MU)))
    if not np.all(np.isfinite(beta)):
        res.converged = False
        res.error = "non-finite coefficients"
        return res

    # Covariances at the final coefficients.
    mc = _clip_mu(mu)
    v = mc * (1 - mc)
    xtwx = (Xk * (w * v)[:, None]).T @ Xk
    try:
        bread = np.linalg.inv(xtwx)
    except np.linalg.LinAlgError:
        res.error = res.error or "singular weighted cross-product at the estimate"
        return res
    df = n_weight - k
    chi2 = float(np.sum(w * (y - mu) ** 2 / v))
    res.dispersion = chi2 / df if df > 0 else float("nan")
    res.cov_model = _full(k_all, keep, res.dispersion * bread)
    scores = Xk * (w * (y - mu))[:, None]
    meat_rows = scores.T @ scores
    if g is None:
        res.cov_sandwich = _full(k_all, keep, bread @ meat_rows @ bread)
    else:
        s = _cluster_score_sums(scores, g)
        G = s.shape[0]
        res.n_clusters = G
        sand = bread @ (s.T @ s) @ bread
        res.cov_sandwich = _full(k_all, keep, sand)
        n_c = n_rows if cluster_n == "rows" else n_weight
        if G > 1 and n_c - k > 0:
            factor = G / (G - 1) * (n_c - 1) / (n_c - k)
            res.cov_cluster = _full(k_all, keep, factor * sand)
    return res
