"""Derived quantities, delta-method errors and the sparse rule."""

import numpy as np
import pandas as pd
import pytest

from piecevalue_check.design import column_names
from piecevalue_check.quantities import (QUANTITY_NAMES, delta_se, jacobian, quantities,
                                         quantities_matrix, sparse_status)

REPORT_QUANTITY_KEYS = [  # key names of report.json primary[month].bands[b].quantities
    "B_B", "B_N", "B_P", "B_Q", "B_R", "dep_bishop_pair", "dep_exchange",
    "dep_minors_vs_rook", "dep_queen_vs_rooks", "imb_bishop_pair", "imb_exchange",
    "imb_minors_vs_rook", "imb_queen_vs_rooks", "ratio_B_N", "ratio_Q_N", "ratio_R_N",
    "v_B", "v_N", "v_Q", "v_R"]

W = (0.3, 0.25, 0.2)


def _coefs():
    names = column_names()
    c = dict.fromkeys(names, 0.0)
    c.update({"const": 0.1, "dP": 1.0, "dN": 3.0, "dB": 3.2, "dR": 5.0, "dQ": 9.0,
              "dP_R": 0.2, "dN_R": 0.4, "dB_R": -0.2, "dR_R": 1.0, "dQ_R": 0.5,
              "dP_M": -0.1, "dN_M": 0.3, "dB_M": 0.1, "dR_M": -0.5, "dQ_M": 1.0,
              "dP_L": 0.4, "dN_L": -0.6, "dB_L": 0.2, "dR_L": 1.5, "dQ_L": -2.0,
              "BP": 0.5, "EXCH": -0.3, "MvR": 0.25, "QvRR": 0.8, "dRating": 0.07})
    return c


def _hand(c, wR, wM, wL, class_terms=True):
    B = {}
    for p in "PNBRQ":
        B[p] = c[f"d{p}"] + wM * c[f"d{p}_M"] + wL * c[f"d{p}_L"]
        if class_terms:
            B[p] += wR * c[f"d{p}_R"]
    out = {f"B_{p}": B[p] for p in "PNBRQ"}
    for p in "NBRQ":
        out[f"v_{p}"] = B[p] / B["P"]
    out["imb_bishop_pair"] = c["BP"] / B["P"]
    out["imb_exchange"] = (B["R"] - (B["N"] + B["B"]) / 2 + c["EXCH"]) / B["P"]
    out["imb_minors_vs_rook"] = (B["N"] + B["B"] - B["R"] + c["MvR"]) / B["P"]
    out["imb_queen_vs_rooks"] = (B["Q"] - 2 * B["R"] + c["QvRR"]) / B["P"]
    for k, col in (("bishop_pair", "BP"), ("exchange", "EXCH"), ("minors_vs_rook", "MvR"),
                   ("queen_vs_rooks", "QvRR")):
        out[f"dep_{k}"] = c[col] / B["P"]
    out["ratio_B_N"] = B["B"] / B["N"]
    out["ratio_R_N"] = B["R"] / B["N"]
    out["ratio_Q_N"] = B["Q"] / B["N"]
    return out


def test_names_cover_report_keys():
    assert sorted(QUANTITY_NAMES) == sorted(REPORT_QUANTITY_KEYS)


def test_quantities_against_hand_values():
    c = _coefs()
    q = quantities(c, *W)
    h = _hand(c, *W)
    assert set(q) == set(h)
    for k in h:
        assert q[k] == pytest.approx(h[k], rel=1e-12), k
    # Hand check of two numbers: B_P = 1 + 0.3*0.2 + 0.25*(-0.1) + 0.2*0.4 = 1.115
    assert q["B_P"] == pytest.approx(1.115)
    assert q["imb_bishop_pair"] == pytest.approx(0.5 / 1.115)


def test_quantities_without_class_terms():
    c = {k: v for k, v in _coefs().items() if not k.endswith("_R") and k != "Class"}
    q = quantities(c, *W, class_terms=False)
    h = _hand(_coefs(), *W, class_terms=False)
    for k in h:
        assert q[k] == pytest.approx(h[k], rel=1e-12)
    # wR has no effect without class terms
    q2 = quantities(c, 0.9, W[1], W[2], class_terms=False)
    assert q2 == q
    # NaN _R columns (as in a no-class replicate file) are allowed; finite ones are not.
    cn = dict(_coefs())
    for p in "PNBRQ":
        cn[f"d{p}_R"] = float("nan")
    assert quantities(cn, *W, class_terms=False)["B_P"] == pytest.approx(q["B_P"])
    with pytest.raises(ValueError):
        quantities(_coefs(), *W, class_terms=False)
    with pytest.raises(ValueError):
        quantities(c, *W, class_terms=True)


def test_vectorised_matches_single():
    rng = np.random.default_rng(0)
    base = pd.Series(_coefs())
    M = pd.DataFrame([base + rng.normal(0, 0.05, len(base)) for _ in range(20)])
    M["replicate"] = np.arange(20)
    M["converged"] = True
    M["error"] = None
    out = quantities_matrix(M, *W)
    assert list(out.columns) == QUANTITY_NAMES and len(out) == 20
    for i in (0, 7, 19):
        row = {k: M.loc[i, k] for k in column_names()}
        single = quantities(row, *W)
        for k in QUANTITY_NAMES:
            assert out.loc[i, k] == pytest.approx(single[k], rel=1e-12)


def test_nan_coefficient_spreads_only_where_used():
    c = _coefs()
    c["QvRR"] = float("nan")
    c["Clock"] = float("nan")
    q = quantities(c, *W)
    assert np.isnan(q["imb_queen_vs_rooks"]) and np.isnan(q["dep_queen_vs_rooks"])
    assert np.isfinite(q["v_N"]) and np.isfinite(q["imb_exchange"])


def test_jacobian_and_delta_se_numerical():
    names = column_names()
    c = _coefs()
    b = np.array([c[n] for n in names])
    rng = np.random.default_rng(1)
    A = rng.normal(0, 0.05, (len(b), len(b)))
    cov = A @ A.T + np.eye(len(b)) * 1e-4
    J = jacobian(b, names, *W)
    se = delta_se(b, cov, names, *W)
    h = 1e-6
    for k in QUANTITY_NAMES:
        gnum = np.array([(quantities(b + h * e, *W, names=names)[k]
                          - quantities(b - h * e, *W, names=names)[k]) / (2 * h)
                         for e in np.eye(len(b))])
        np.testing.assert_allclose(J[k], gnum, rtol=1e-6, atol=1e-8, err_msg=k)
        assert se[k] == pytest.approx(np.sqrt(gnum @ cov @ gnum), rel=1e-5), k
    # NaN covariance in an unused coefficient leaves the others alone
    cov2 = cov.copy()
    i = names.index("Clock")
    cov2[i, :] = cov2[:, i] = np.nan
    se2 = delta_se(b, cov2, names, *W)
    assert se2["v_R"] == pytest.approx(se["v_R"])
    b2 = b.copy()
    b2[i] = np.nan                                     # removed column: NaN coefficient
    assert delta_se(b2, cov2, names, *W)["v_R"] == pytest.approx(se["v_R"])
    j = names.index("BP")
    cov2[j, :] = cov2[:, j] = np.nan
    assert np.isnan(delta_se(b, cov2, names, *W)["imb_bishop_pair"])


def _sparse_rows(n_games, results, col="EXCH"):
    rows = []
    for g in range(n_games):
        rows.append({"game": g, "result": results[g % len(results)], "dP": 0, "dN": -1,
                     "dB": 0, "dR": 1, "dQ": 0, "BP": 0})
        rows.append({"game": g, "result": results[g % len(results)], "dP": 0, "dN": 0,
                     "dB": 0, "dR": 0, "dQ": 0, "BP": 0})
    return pd.DataFrame(rows)


def test_sparse_rule_cases():
    ok = sparse_status(_sparse_rows(300, [1.0, 0.0, 0.5]))["exchange"]
    assert ok == {"n_games": 300, "white_win": True, "black_win": True, "sufficient": True}
    few = sparse_status(_sparse_rows(299, [1.0, 0.0, 0.5]))["exchange"]
    assert few["n_games"] == 299 and not few["sufficient"]
    no_black = sparse_status(_sparse_rows(400, [1.0, 0.5]))["exchange"]
    assert no_black["white_win"] and not no_black["black_win"] and not no_black["sufficient"]
    no_white = sparse_status(_sparse_rows(400, [0.0, 0.5]))["exchange"]
    assert not no_white["sufficient"]
    # Other patterns absent
    s = sparse_status(_sparse_rows(300, [1.0, 0.0]))
    assert s["bishop_pair"]["n_games"] == 0 and not s["bishop_pair"]["sufficient"]
    assert s["minors_vs_rook"]["n_games"] == 0


def test_sparse_counts_distinct_games_and_weights():
    df = _sparse_rows(300, [1.0, 0.0])
    df2 = pd.concat([df, df], ignore_index=True)       # each game shows it twice
    assert sparse_status(df2)["exchange"]["n_games"] == 300
    # Mirror pattern counts too (indicator non-zero)
    m = df.copy()
    m.loc[m.dR == 1, ["dN", "dR"]] = [1, -1]
    assert sparse_status(m)["exchange"]["n_games"] == 300
    w = np.ones(len(df))
    w[:2] = 0                                          # game 0 leaves the fit
    assert sparse_status(df, weights=w)["exchange"]["n_games"] == 299
    bp = df.copy()
    bp["BP"] = -1
    assert sparse_status(bp)["bishop_pair"]["n_games"] == 300
