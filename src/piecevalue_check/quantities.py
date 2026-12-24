"""Derived quantities of spec 6.1, their delta-method errors, and the sparse rule.

Every quantity is written as (a . u) / u_d, or as a . u for the reference
slopes, where u = (B_P, B_N, B_B, B_R, B_Q, g_BP, g_EX, g_MR, g_QR) and
B_k = b_k + wR b_k^R + wM b_k^M + wL b_k^L (no wR term without class terms,
spec Changes item 9). u is linear in the coefficients, so the Jacobian is
analytic.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .design import PATTERN_COLS, PATTERNS, PIECE_COLS, PIECES, add_patterns, column_names

U_NAMES = ["B_P", "B_N", "B_B", "B_R", "B_Q", "g_BP", "g_EX", "g_MR", "g_QR"]
_U = {n: i for i, n in enumerate(U_NAMES)}
GAMMA_COLS = {"g_BP": "BP", "g_EX": "EXCH", "g_MR": "MvR", "g_QR": "QvRR"}


def _vec(**coefs) -> np.ndarray:
    v = np.zeros(len(U_NAMES))
    for k, c in coefs.items():
        v[_U[k]] = c
    return v


# name -> (numerator over u, index of the denominator in u or None)
QUANTITY_DEFS: dict[str, tuple[np.ndarray, int | None]] = {}
for _p in PIECES:
    QUANTITY_DEFS[f"B_{_p}"] = (_vec(**{f"B_{_p}": 1.0}), None)
for _p in ("N", "B", "R", "Q"):
    QUANTITY_DEFS[f"v_{_p}"] = (_vec(**{f"B_{_p}": 1.0}), _U["B_P"])
QUANTITY_DEFS["imb_bishop_pair"] = (_vec(g_BP=1.0), _U["B_P"])
QUANTITY_DEFS["imb_exchange"] = (_vec(B_R=1.0, B_N=-0.5, B_B=-0.5, g_EX=1.0), _U["B_P"])
QUANTITY_DEFS["imb_minors_vs_rook"] = (_vec(B_N=1.0, B_B=1.0, B_R=-1.0, g_MR=1.0), _U["B_P"])
QUANTITY_DEFS["imb_queen_vs_rooks"] = (_vec(B_Q=1.0, B_R=-2.0, g_QR=1.0), _U["B_P"])
QUANTITY_DEFS["dep_bishop_pair"] = (_vec(g_BP=1.0), _U["B_P"])
QUANTITY_DEFS["dep_exchange"] = (_vec(g_EX=1.0), _U["B_P"])
QUANTITY_DEFS["dep_minors_vs_rook"] = (_vec(g_MR=1.0), _U["B_P"])
QUANTITY_DEFS["dep_queen_vs_rooks"] = (_vec(g_QR=1.0), _U["B_P"])
QUANTITY_DEFS["ratio_B_N"] = (_vec(B_B=1.0), _U["B_N"])
QUANTITY_DEFS["ratio_R_N"] = (_vec(B_R=1.0), _U["B_N"])
QUANTITY_DEFS["ratio_Q_N"] = (_vec(B_Q=1.0), _U["B_N"])

QUANTITY_NAMES = sorted(QUANTITY_DEFS)


def linear_map(names: list[str], wR: float, wM: float, wL: float,
               class_terms: bool = True) -> np.ndarray:
    """L (9 x K) with u = L b for coefficients b in the order ``names``."""
    idx = {n: i for i, n in enumerate(names)}
    L = np.zeros((len(U_NAMES), len(names)))
    for p, c in zip(PIECES, PIECE_COLS):
        row = _U[f"B_{p}"]
        L[row, idx[c]] = 1.0
        if class_terms:
            L[row, idx[f"{c}_R"]] = wR
        L[row, idx[f"{c}_M"]] = wM
        L[row, idx[f"{c}_L"]] = wL
    for u, c in GAMMA_COLS.items():
        L[_U[u], idx[c]] = 1.0
    return L


def _check_class(names: list[str], values: np.ndarray, class_terms: bool) -> None:
    r_cols = [i for i, n in enumerate(names) if n.endswith("_R")]
    if class_terms and len(r_cols) != len(PIECES):
        raise ValueError("class terms requested but the _R coefficients are missing")
    if not class_terms and r_cols and np.any(np.isfinite(values[..., r_cols])):
        raise ValueError("a fit without class terms has finite _R coefficients")


def _apply(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    """U = B L' summing only the non-zero entries of each row of L, so a NaN
    coefficient spreads only to the elements of u that use it."""
    U = np.zeros((B.shape[0], L.shape[0]))
    for i in range(L.shape[0]):
        nz = np.flatnonzero(L[i])
        U[:, i] = B[:, nz] @ L[i, nz]
    return U


def _u_matrix(B: np.ndarray, names: list[str], wR, wM, wL, class_terms) -> np.ndarray:
    _check_class(names, B, class_terms)
    return _apply(linear_map(names, wR, wM, wL, class_terms), B)


def _from_u(U: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, (a, d) in QUANTITY_DEFS.items():
            nz = np.flatnonzero(a)
            num = U[:, nz] @ a[nz]
            out[name] = num if d is None else num / U[:, d]
    return out


def quantities_matrix(coefs: pd.DataFrame | np.ndarray, wR: float, wM: float, wL: float,
                      class_terms: bool = True, names: list[str] | None = None) -> pd.DataFrame:
    """Quantities for each row of a coefficient matrix (e.g. replicates)."""
    if isinstance(coefs, pd.DataFrame):
        known = set(column_names())
        names = [c for c in coefs.columns if c in known]
        B = coefs[names].to_numpy(np.float64)
    else:
        if names is None:
            raise ValueError("names are needed with an array")
        B = np.atleast_2d(np.asarray(coefs, dtype=np.float64))
    U = _u_matrix(B, list(names), wR, wM, wL, class_terms)
    q = _from_u(U)
    return pd.DataFrame({k: q[k] for k in QUANTITY_NAMES})


def quantities(coefs: Mapping[str, float] | np.ndarray, wR: float, wM: float, wL: float,
               class_terms: bool = True, names: list[str] | None = None) -> dict[str, float]:
    """Quantities from one coefficient vector (a dict by name, or an array with names)."""
    if isinstance(coefs, Mapping):
        names = list(coefs)
        B = np.array([[float(coefs[n]) for n in names]])
    else:
        B = np.atleast_2d(np.asarray(coefs, dtype=np.float64))
    df = quantities_matrix(B, wR, wM, wL, class_terms, names=names)
    return {k: float(df[k].iloc[0]) for k in QUANTITY_NAMES}


def jacobian(params: np.ndarray, names: list[str], wR, wM, wL,
             class_terms: bool = True) -> dict[str, np.ndarray]:
    """Analytic gradient of each quantity with respect to the coefficients."""
    params = np.asarray(params, dtype=float)
    L = linear_map(names, wR, wM, wL, class_terms)
    u = _apply(L, params[None, :])[0]
    out = {}
    for name, (a, d) in QUANTITY_DEFS.items():
        if d is None:
            gu = a
        else:
            den = u[d]
            e = np.zeros(len(U_NAMES))
            e[d] = 1.0
            nz = np.flatnonzero(a)
            gu = a / den - (a[nz] @ u[nz]) / den ** 2 * e
        out[name] = gu @ L
    return out


def delta_se(params: np.ndarray, cov: np.ndarray, names: list[str], wR, wM, wL,
             class_terms: bool = True) -> dict[str, float]:
    """Delta-method standard error of each quantity. Coefficients outside a
    quantity's gradient do not enter it, so NaN rows of removed columns only
    matter where they are needed."""
    params = np.asarray(params, dtype=float)
    cov = np.asarray(cov, dtype=float)
    _check_class(names, params, class_terms)
    J = jacobian(params, names, wR, wM, wL, class_terms)
    out = {}
    for name in QUANTITY_NAMES:
        g = J[name]
        nz = np.flatnonzero(g != 0)
        sub = cov[np.ix_(nz, nz)]
        out[name] = float(np.sqrt(g[nz] @ sub @ g[nz])) if np.all(np.isfinite(sub)) \
            and np.all(np.isfinite(g[nz])) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Sparse rule (spec 6.1; Changes items 7 and 10)

MIN_GAMES = 300


def sparse_status(rows: pd.DataFrame, weights: np.ndarray | None = None) -> dict[str, dict]:
    """For each pattern: distinct games with at least one position showing it
    (BP, EXCH, MvR or QvRR non-zero), and whether those games include a White
    win (result 1) and a Black win (result 0). Sufficient if at least 300 games
    and both results occur. ``rows`` are the rows that enter the fit; with
    ``weights``, only rows with positive weight count."""
    r = rows if {"EXCH", "MvR", "QvRR"} <= set(rows.columns) else add_patterns(rows)
    if weights is not None:
        r = r.loc[np.asarray(weights) > 0]
    out = {}
    for pat in PATTERNS:
        sel = r[PATTERN_COLS[pat]].to_numpy() != 0
        g = r.loc[sel, ["game", "result"]].drop_duplicates("game")
        n = int(len(g))
        white = bool((g["result"] == 1.0).any())
        black = bool((g["result"] == 0.0).any())
        out[pat] = {"n_games": n, "white_win": white, "black_win": black,
                    "sufficient": bool(n >= MIN_GAMES and white and black)}
    return out
