"""Ordered logit: agreement with statsmodels OrderedModel on expanded rows."""

import warnings

import numpy as np
import pytest

from piecevalue_check.design import build_design
from piecevalue_check.ordered import CUT_NAMES, _grad_hess, _loglike, fit_ordered


SUBSET = ["dP", "dN", "dR", "BP", "EXCH", "dRating", "STM", "Mid", "Clock"]


def _ordered_problem(make_rows, n_games=2500, seed=21):
    """A subset of the design columns, to keep statsmodels' numerical Newton fast."""
    rows = make_rows(n_games, seed=seed)
    d = build_design(rows, const=False)
    idx = [d.names.index(c) for c in SUBSET]
    d.X, d.names = d.X[:, idx], SUBSET
    rng = np.random.default_rng(seed)
    beta = rng.normal(0, 0.15, d.X.shape[1])
    eta = d.X @ beta
    cuts = np.array([-0.6, 0.5])
    u = rng.random(len(eta))
    p0 = 1 / (1 + np.exp(-(cuts[0] - eta)))
    p1 = 1 / (1 + np.exp(-(cuts[1] - eta)))
    y = np.where(u < p0, 0.0, np.where(u < p1, 0.5, 1.0))
    return d, y


@pytest.fixture(scope="module")
def expanded_reference():
    """One statsmodels fit on the weighted rows expanded into copies, from its own
    default start (not from the checker's estimate)."""
    pytest.importorskip("statsmodels")
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    from conftest import simulate_rows

    d, y = _ordered_problem(simulate_rows, n_games=1500)
    w = np.random.default_rng(5).integers(0, 4, len(y))
    Xe = np.repeat(d.X, w, axis=0)
    ye = np.repeat((y * 2).astype(int), w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = OrderedModel(ye, Xe, distr="logit").fit(method="newton", maxiter=50, tol=1e-10,
                                                      disp=False)
    return d, y, w, ref


@pytest.mark.parametrize("mode", ["tight", "pipeline"])
def test_agrees_with_statsmodels_expanded(expanded_reference, mode):
    d, y, w, ref = expanded_reference
    res = fit_ordered(d.X, y, d.names, weights=w, mode=mode)
    assert res.converged
    assert res.names[-2:] == CUT_NAMES
    assert res.n_weight == w.sum() and res.n_rows == int((w > 0).sum())
    k = d.X.shape[1]
    rp = ref.params
    np.testing.assert_allclose(res.params[:k], rp[:k], atol=1e-6, rtol=0)
    np.testing.assert_allclose(res.params[k], rp[k], atol=1e-6)
    np.testing.assert_allclose(res.params[k + 1], rp[k] + np.exp(rp[k + 1]), atol=1e-6)
    np.testing.assert_allclose(res.loglike, ref.llf, rtol=1e-10)


def test_full_design_converges_both_modes(make_rows):
    rows = make_rows(3000, seed=4)
    d = build_design(rows, const=False)
    rng = np.random.default_rng(4)
    y = rng.choice([0.0, 0.5, 1.0], len(rows), p=[0.45, 0.1, 0.45])
    tight = fit_ordered(d.X, y, d.names, mode="tight")
    pipe = fit_ordered(d.X, y, d.names, mode="pipeline")
    assert tight.converged and pipe.converged
    assert len(tight.params) == len(d.names) + 2
    np.testing.assert_allclose(pipe.params, tight.params, atol=1e-5)
    again = fit_ordered(d.X, y, d.names, mode="tight", start_params=tight.params)
    assert again.converged and again.iterations <= 2


def test_gradient_and_hessian_numerical():
    rng = np.random.default_rng(1)
    n = 300
    X = rng.normal(size=(n, 3))
    cat = rng.integers(0, 3, n).astype(np.int8)
    w = rng.integers(1, 4, n).astype(float)
    theta = np.array([0.2, -0.3, 0.1, -0.4, 0.7])

    def ll(t):
        return _loglike(t[:3], t[3:], X, cat, w)

    _, g, H = _grad_hess(theta[:3], theta[3:], X, cat, w)
    h = 1e-5
    gn = np.array([(ll(theta + h * e) - ll(theta - h * e)) / (2 * h) for e in np.eye(5)])
    np.testing.assert_allclose(g, gn, rtol=1e-6, atol=1e-6)
    Hn = np.empty((5, 5))
    for i, e in enumerate(np.eye(5)):
        Hn[:, i] = (_grad_hess(*np.split(theta + h * e, [3]), X, cat, w)[1]
                    - _grad_hess(*np.split(theta - h * e, [3]), X, cat, w)[1]) / (2 * h)
    np.testing.assert_allclose(H, Hn, rtol=1e-5, atol=1e-5)


def test_missing_category_not_fitted():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    y = rng.choice([0.0, 1.0], 100)
    res = fit_ordered(X, y, ["a", "b"])
    assert not res.converged and "no positive-weight" in res.error
    # A category present only on zero-weight rows also counts as missing.
    y2 = y.copy()
    y2[:3] = 0.5
    w = np.ones(100)
    w[:3] = 0
    res2 = fit_ordered(X, y2, ["a", "b"], weights=w)
    assert not res2.converged


def test_rank_deficient_with_constant_not_fitted():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = rng.choice([0.0, 0.5, 1.0], 200)
    res = fit_ordered(X, y, ["one", "a"])
    assert not res.converged and res.error == "rank deficient"


def test_const_refused():
    with pytest.raises(ValueError):
        fit_ordered(np.ones((5, 1)), np.zeros(5), ["const"])
