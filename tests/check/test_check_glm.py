"""IRLS fractional logit: recovery, agreement with statsmodels, covariances."""

import warnings

import numpy as np
import pytest

from piecevalue_check.design import build_design
from piecevalue_check.glm import expit, fit_glm


def _synthetic_problem(make_rows, outcome, n_games=6000, seed=1):
    rows = make_rows(n_games, seed=seed)
    d = build_design(rows)
    rng = np.random.default_rng(seed + 100)
    beta = rng.normal(0, 0.15, d.X.shape[1])
    beta[0] = 0.05
    y = outcome(expit(d.X @ beta), rng)
    return d, y, beta


def test_recovers_known_coefficients(outcome):
    rng = np.random.default_rng(3)
    n = 200_000
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(-2, 3, n),
                         rng.random(n) < 0.3])
    beta = np.array([0.1, 0.6, -0.4, 0.25])
    y = outcome(expit(X @ beta), rng)
    groups = np.arange(n) // 2
    res = fit_glm(X, y, ["c", "a", "b", "d"], groups=groups, mode="tight")
    assert res.converged
    se = res.se("cluster")
    assert np.all(np.abs(res.params - beta) < 4 * se)
    assert np.all(se < 0.02)
    # Fractional outcomes with draws: dispersion below 1
    assert 0.5 < res.dispersion < 1.0


@pytest.mark.parametrize("mode", ["pipeline", "tight"])
def test_agrees_with_statsmodels(make_rows, outcome, mode):
    sm = pytest.importorskip("statsmodels.api")
    d, y, _ = _synthetic_problem(make_rows, outcome)
    rng = np.random.default_rng(7)
    # Game-level frequency weights as in a cluster bootstrap.
    ug, inv = np.unique(d.game, return_inverse=True)
    gw = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)))
    w = gw[inv].astype(float)
    res = fit_glm(d.X, y, d.names, weights=w, mode=mode)
    keep = w > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tol = 1e-8 if mode == "pipeline" else 1e-14
        ref = sm.GLM(y[keep], d.X[keep], family=sm.families.Binomial(),
                     freq_weights=w[keep]).fit(tol=tol, maxiter=100 if mode == "pipeline" else 200)
    assert res.converged
    np.testing.assert_allclose(res.params, ref.params, rtol=0, atol=1e-6)
    np.testing.assert_allclose(res.deviance, ref.deviance, rtol=1e-9)
    if mode == "pipeline":
        assert res.iterations == ref.fit_history["iteration"]
    # statsmodels keeps the binomial scale at 1; the quasi-likelihood dispersion is
    # Pearson chi2 / df_resid (df_resid = sum of freq weights - rank).
    disp = ref.pearson_chi2 / ref.df_resid
    np.testing.assert_allclose(res.dispersion, disp, rtol=1e-6)
    np.testing.assert_allclose(res.cov_model, disp * ref.cov_params(), rtol=1e-4, atol=1e-10)
    assert res.n_weight == pytest.approx(w.sum())
    assert res.n_rows == int(keep.sum())


def test_pipeline_start_params(make_rows, outcome):
    sm = pytest.importorskip("statsmodels.api")
    d, y, beta = _synthetic_problem(make_rows, outcome, n_games=3000, seed=5)
    start = beta + 0.05
    res = fit_glm(d.X, y, d.names, mode="pipeline", start_params=start)
    ref = sm.GLM(y, d.X, family=sm.families.Binomial()).fit(start_params=start, tol=1e-8,
                                                              maxiter=100)
    np.testing.assert_allclose(res.params, ref.params, atol=1e-6, rtol=0)
    assert res.iterations == ref.fit_history["iteration"]


def test_cluster_robust_hand_case():
    X = np.array([[1, 0.5], [1, -1.0], [1, 2.0], [1, 0.0], [1, 1.5], [1, -0.5], [1, 1.0],
                  [1, -2.0]])
    y = np.array([1, 0.5, 1, 0, 0.5, 0, 1, 0.5])
    w = np.array([1, 2, 1, 1, 3, 1, 2, 1], dtype=float)
    g = np.array([0, 0, 1, 1, 1, 2, 2, 3])
    res = fit_glm(X, y, ["c", "x"], weights=w, groups=g, mode="tight")
    assert res.converged
    b = res.params
    mu = 1 / (1 + np.exp(-(X @ b)))
    # Score equations hold at the optimum.
    np.testing.assert_allclose(X.T @ (w * (y - mu)), 0, atol=1e-10)
    bread = np.zeros((2, 2))
    for i in range(8):
        bread += w[i] * mu[i] * (1 - mu[i]) * np.outer(X[i], X[i])
    bread = np.linalg.inv(bread)
    meat = np.zeros((2, 2))
    for c in range(4):
        s = np.zeros(2)
        for i in range(8):
            if g[i] == c:
                s += w[i] * (y[i] - mu[i]) * X[i]
        meat += np.outer(s, s)
    sand = bread @ meat @ bread
    K, G = 2, 4
    np.testing.assert_allclose(res.cov_sandwich, sand, rtol=1e-10)
    # Default: N in the cluster factor is the number of positive-weight rows (8)
    n_rows = 8
    np.testing.assert_allclose(res.cov_cluster,
                               sand * G / (G - 1) * (n_rows - 1) / (n_rows - K), rtol=1e-10)
    res_w = fit_glm(X, y, ["c", "x"], weights=w, groups=g, mode="tight", cluster_n="weight")
    N = w.sum()
    np.testing.assert_allclose(res_w.cov_cluster, sand * G / (G - 1) * (N - 1) / (N - K),
                               rtol=1e-10)
    chi2 = np.sum(w * (y - mu) ** 2 / (mu * (1 - mu)))
    assert res.dispersion == pytest.approx(chi2 / (N - K), rel=1e-10)
    np.testing.assert_allclose(res.cov_model, chi2 / (N - K) * bread, rtol=1e-10)
    assert res.n_clusters == 4


def test_cluster_robust_matches_statsmodels_unit_weights(make_rows, outcome):
    sm = pytest.importorskip("statsmodels.api")
    d, y, _ = _synthetic_problem(make_rows, outcome, n_games=2000, seed=11)
    res = fit_glm(d.X, y, d.names, groups=d.game, mode="tight")
    ref = sm.GLM(y, d.X, family=sm.families.Binomial()).fit(
        tol=1e-14, maxiter=200, cov_type="cluster", cov_kwds={"groups": d.game})
    np.testing.assert_allclose(res.cov_cluster, ref.cov_params(), rtol=1e-6, atol=1e-12)


def test_cluster_robust_matches_statsmodels_freq_weights(make_rows, outcome):
    sm = pytest.importorskip("statsmodels.api")
    d, y, _ = _synthetic_problem(make_rows, outcome, n_games=2000, seed=12)
    w = np.random.default_rng(3).integers(1, 4, len(y)).astype(float)
    res = fit_glm(d.X, y, d.names, weights=w, groups=d.game, mode="tight")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sm.GLM(y, d.X, family=sm.families.Binomial(), freq_weights=w).fit(
            tol=1e-14, maxiter=200, cov_type="cluster", cov_kwds={"groups": d.game})
    np.testing.assert_allclose(res.cov_cluster, ref.cov_params(), rtol=1e-6, atol=1e-12)


def test_separation_flag():
    rng = np.random.default_rng(8)
    n = 400
    x = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    y = (x > 0).astype(float)                      # perfectly separated
    res = fit_glm(X, y, ["c", "x"], mode="pipeline")
    assert res.separation
    ok = fit_glm(X, (rng.random(n) < expit(0.5 * x)).astype(float), ["c", "x"])
    assert ok.converged and not ok.separation


def test_zero_weight_and_zero_columns():
    rng = np.random.default_rng(2)
    n = 2000
    X = np.column_stack([np.ones(n), rng.normal(size=n), np.zeros(n), rng.normal(size=n)])
    y = (rng.random(n) < expit(0.3 * X[:, 1])).astype(float)
    w = np.ones(n)
    w[:5] = 0
    # Column "zz" is non-zero only on the zero-weight rows, so it is all-zero in the fit.
    X2 = X.copy()
    X2[5:, 3] = 0
    res = fit_glm(X2, y, ["c", "a", "z", "zz"], weights=w)
    assert res.converged
    assert res.zero_columns == ["z", "zz"]
    assert np.isnan(res.params[2]) and np.isnan(res.params[3])
    assert np.all(np.isnan(res.cov_model[2])) and np.isfinite(res.cov_model[1, 1])
    ref = fit_glm(X[5:, :2], y[5:], ["c", "a"])
    np.testing.assert_allclose(res.params[:2], ref.params, atol=1e-12)
    assert res.n_rows == n - 5


def test_rank_deficient_not_fitted():
    rng = np.random.default_rng(4)
    n = 500
    a = rng.normal(size=n)
    X = np.column_stack([np.ones(n), a, 2 * a])
    y = (rng.random(n) < 0.5).astype(float)
    res = fit_glm(X, y, ["c", "a", "b"])
    assert not res.converged
    assert res.error == "rank deficient"
    assert np.all(np.isnan(res.params))


def test_iteration_limit_reports_not_converged(make_rows, outcome):
    d, y, _ = _synthetic_problem(make_rows, outcome, n_games=1000, seed=9)
    from piecevalue_check import glm
    old = glm.MODES["pipeline"]["maxiter"]
    glm.MODES["pipeline"]["maxiter"] = 1
    try:
        res = fit_glm(d.X, y, d.names, mode="pipeline")
    finally:
        glm.MODES["pipeline"]["maxiter"] = old
    assert not res.converged and res.iterations == 1
