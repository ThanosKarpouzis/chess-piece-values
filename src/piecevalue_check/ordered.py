"""Weighted cumulative-logit (ordered logit) model, loss < draw < win.

P(y <= j) = F(cut_j - x'b) for j = 0 (loss), 1 (draw), F the logistic cdf. No
constant column: the two cuts play its role. Parameters are ordered as the
slopes, then ``cut_0_draw`` and ``cut_draw_1`` (the names used in the S1
replicate files). The cuts are estimated directly (not as increments); a
Newton step that would make them non-increasing is halved like one that lowers
the likelihood.

Newton-Raphson with the analytic gradient and Hessian of the weighted
log-likelihood, and step halving. Start: slopes 0, cuts at the logits of the
weighted cumulative shares of loss and of loss-or-draw, or ``start_params``.

Stopping modes:

- ``"tight"``: Newton decrement |g' H^-1 g| < 1e-12 (g, H at the iteration's start
  values) or max_j |change_j| / max(|theta_j|, 1) < 1e-10, at most 200 iterations.
  (A relative-step rule alone at 1e-12 can stall at rounding level.)
- ``"pipeline"``: |change in 2 x weighted log-likelihood| < 1e-8, at most 100.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CUT_NAMES = ["cut_0_draw", "cut_draw_1"]

MODES = {
    "tight": {"criterion": "decrement_or_rel", "tol": 1e-12, "tol_rel": 1e-10,
              "maxiter": 200},
    "pipeline": {"criterion": "loglike_abs", "tol": 1e-8, "maxiter": 100},
}

MAX_HALVINGS = 50


@dataclass
class OrderedResult:
    names: list[str]                 # slope names then CUT_NAMES
    params: np.ndarray
    converged: bool
    iterations: int
    loglike: float = float("nan")
    n_rows: int = 0
    n_weight: float = 0.0
    zero_columns: list[str] = field(default_factory=list)
    error: str | None = None
    mode: str = "tight"

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.params.tolist()))


def outcome_codes(y: np.ndarray) -> np.ndarray:
    """White's score 0, 0.5, 1 -> categories 0 (loss), 1 (draw), 2 (win)."""
    y = np.asarray(y, dtype=float)
    cat = np.full(y.shape, -1, dtype=np.int8)
    cat[y == 0.0] = 0
    cat[y == 0.5] = 1
    cat[y == 1.0] = 2
    if np.any(cat < 0):
        raise ValueError("y must be 0, 0.5 or 1")
    return cat


def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _terms(beta, cuts, X, cat):
    """Per-row log-probability and the derivatives with respect to a (upper
    argument cut_j - eta) and b (lower argument cut_{j-1} - eta)."""
    eta = X @ beta
    n = X.shape[0]
    upper = np.where(cat == 2, np.inf, cuts[np.minimum(cat, 1)] - eta)
    lower = np.where(cat == 0, -np.inf, cuts[np.maximum(cat - 1, 0)] - eta)
    Fa = np.where(cat == 2, 1.0, _sig(np.where(cat == 2, 0.0, upper)))
    Fb = np.where(cat == 0, 0.0, _sig(np.where(cat == 0, 0.0, lower)))
    fa = np.where(cat == 2, 0.0, Fa * (1 - Fa))
    fb = np.where(cat == 0, 0.0, Fb * (1 - Fb))
    # p = Fa - Fb computed stably: for cat 0 p = Fa, for cat 2 p = 1 - Fb = sig(-lower)
    p = np.empty(n)
    m0, m1, m2 = cat == 0, cat == 1, cat == 2
    p[m0] = Fa[m0]
    p[m2] = _sig(-lower[m2])
    if np.any(m1):
        # sig(a) - sig(b) = (exp(-b) - exp(-a)) / ((1+exp(-a))(1+exp(-b))), use tanh form
        a, b = upper[m1], lower[m1]
        p[m1] = 0.5 * (np.tanh(0.5 * a) - np.tanh(0.5 * b))
    p = np.maximum(p, 1e-300)
    la = fa / p
    lb = -fb / p
    dfa = fa * (1 - 2 * Fa)
    dfb = fb * (1 - 2 * Fb)
    laa = dfa / p - la * la
    lbb = -dfb / p - lb * lb
    lab = fa * fb / (p * p)
    return np.log(p), la, lb, laa, lbb, lab


def _loglike(beta, cuts, X, cat, w):
    return float(np.sum(w * _terms(beta, cuts, X, cat)[0]))


def _grad_hess(beta, cuts, X, cat, w):
    ll, la, lb, laa, lbb, lab = _terms(beta, cuts, X, cat)
    k = X.shape[1]
    ind_a = [(cat == j) for j in range(2)]        # cut_j is the upper argument
    ind_b = [(cat == j + 1) for j in range(2)]    # cut_j is the lower argument
    g = np.empty(k + 2)
    g[:k] = -X.T @ (w * (la + lb))
    for j in range(2):
        g[k + j] = np.sum(w * (la * ind_a[j] + lb * ind_b[j]))
    H = np.empty((k + 2, k + 2))
    H[:k, :k] = (X * (w * (laa + 2 * lab + lbb))[:, None]).T @ X
    for j in range(2):
        d = laa * ind_a[j] + lab * ind_b[j] + lab * ind_a[j] + lbb * ind_b[j]
        col = -X.T @ (w * d)
        H[:k, k + j] = col
        H[k + j, :k] = col
    for j in range(2):
        for m in range(2):
            v = (laa * (ind_a[j] & ind_a[m]) + lbb * (ind_b[j] & ind_b[m])
                 + lab * ((ind_a[j] & ind_b[m]) | (ind_b[j] & ind_a[m])))
            H[k + j, k + m] = np.sum(w * v)
    return float(np.sum(w * ll)), g, H


def fit_ordered(X: np.ndarray, y: np.ndarray, names: list[str],
                weights: np.ndarray | None = None, mode: str = "tight",
                start_params: np.ndarray | None = None) -> OrderedResult:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    cfg = MODES[mode]
    X = np.asarray(X, dtype=float)
    n_all, k_all = X.shape
    if len(names) != k_all:
        raise ValueError("names do not match the columns of X")
    if "const" in names:
        raise ValueError("the ordered model has no constant column")
    cat = outcome_codes(y)
    w = np.ones(n_all) if weights is None else np.asarray(weights, dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    pos = w > 0
    X, cat, w = X[pos], cat[pos], w[pos]
    keep = np.any(X != 0, axis=0)
    zero_cols = [n for n, kp in zip(names, keep) if not kp]
    Xk = X[:, keep]
    k = Xk.shape[1]
    all_names = list(names) + CUT_NAMES
    nan_params = np.full(k_all + 2, np.nan)
    base = dict(names=all_names, n_rows=int(Xk.shape[0]), n_weight=float(w.sum()),
                zero_columns=zero_cols, mode=mode)

    shares = np.array([w[cat == j].sum() for j in range(3)])
    if np.any(shares <= 0):
        return OrderedResult(params=nan_params, converged=False, iterations=0,
                             error="an outcome has no positive-weight row", **base)
    if np.linalg.matrix_rank(np.column_stack([np.ones(len(w)), Xk])) < k + 1:
        return OrderedResult(params=nan_params, converged=False, iterations=0,
                             error="rank deficient", **base)

    if start_params is None:
        cum = np.cumsum(shares)[:2] / shares.sum()
        theta = np.concatenate([np.zeros(k), np.log(cum / (1 - cum))])
    else:
        sp = np.asarray(start_params, dtype=float)
        if sp.shape[0] == k_all + 2:
            sp = np.concatenate([sp[:k_all][keep], sp[k_all:]])
        theta = np.where(np.isfinite(sp), sp, 0.0)

    ll = _loglike(theta[:k], theta[k:], Xk, cat, w)
    converged = False
    error = None
    it = 0
    for it in range(1, cfg["maxiter"] + 1):
        _, g, H = _grad_hess(theta[:k], theta[k:], Xk, cat, w)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            error = "singular Hessian"
            break
        t = 1.0
        for _ in range(MAX_HALVINGS):
            cand = theta + t * step
            if cand[k] < cand[k + 1]:
                ll_c = _loglike(cand[:k], cand[k:], Xk, cat, w)
                if np.isfinite(ll_c) and ll_c >= ll - 1e-12 * max(1.0, abs(ll)):
                    break
            t *= 0.5
        else:
            error = "step halving failed"
            break
        rel = np.max(np.abs(cand - theta) / np.maximum(np.abs(theta), 1.0))
        if cfg["criterion"] == "loglike_abs":
            done = abs(2 * (ll_c - ll)) < cfg["tol"]
        elif cfg["criterion"] == "decrement_or_rel":
            done = abs(float(g @ step)) < cfg["tol"] or rel < cfg["tol_rel"]
        else:
            done = rel < cfg["tol"]
        theta, ll = cand, ll_c
        if done:
            converged = True
            break

    params = nan_params.copy()
    params[np.flatnonzero(keep)] = theta[:k]
    params[k_all:] = theta[k:]
    return OrderedResult(params=params, converged=converged, iterations=it, loglike=ll,
                         error=error, **base)
