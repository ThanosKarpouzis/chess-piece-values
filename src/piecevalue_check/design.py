"""Design matrix of spec 6.1 from position rows joined to their games.

Input rows need the stored columns dP, dN, dB, dR, dQ, BP, phase, stm, clock
(positions) and cls, rating_diff, result, game (games). Storage encodings
(read from src/piecevalue/features.py and extract.py): phase 0 heavy, 1 middle,
2 light; stm 1 when White is to move; cls 0 blitz, 1 rapid; result White's
score as float 1.0, 0.5, 0.0; clock already ln((tW+1)/(tB+1)) clipped to
[-3, 3] and rounded to 0.025, null when missing; rating_diff the integer
WhiteElo - BlackElo.

Column names and order follow the replicate parquet files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PIECES = ("P", "N", "B", "R", "Q")
PIECE_COLS = tuple(f"d{p}" for p in PIECES)
PATTERNS = ("bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks")
PATTERN_COLS = {"bishop_pair": "BP", "exchange": "EXCH", "minors_vs_rook": "MvR",
                "queen_vs_rooks": "QvRR"}
PHASE_MID, PHASE_LIGHT = 1, 2


def column_names(const: bool = True, class_terms: bool = True, clock: bool = True) -> list[str]:
    names = ["const"] if const else []
    names += list(PIECE_COLS)
    if class_terms:
        names += [f"{c}_R" for c in PIECE_COLS]
    names += [f"{c}_M" for c in PIECE_COLS]
    names += [f"{c}_L" for c in PIECE_COLS]
    names += ["BP", "EXCH", "MvR", "QvRR", "dRating", "STM", "Mid", "Light"]
    if class_terms:
        names.append("Class")
    if clock:
        names.append("Clock")
    return names


def _pattern(dQ, dR, minors, q, r, m):
    dQ, dR, minors = (np.asarray(a, dtype=np.int64) for a in (dQ, dR, minors))
    plus = (dQ == q) & (dR == r) & (minors == m)
    minus = (dQ == -q) & (dR == -r) & (minors == -m)
    return plus.astype(np.int8) - minus.astype(np.int8)


def exch(dQ, dR, minors):
    """+1 if dQ = 0, dR = +1, dN + dB = -1; -1 for the mirror; else 0 (spec 5.4)."""
    return _pattern(dQ, dR, minors, 0, 1, -1)


def mvr(dQ, dR, minors):
    """+1 if dQ = 0, dR = -1, dN + dB = +2; -1 for the mirror; else 0."""
    return _pattern(dQ, dR, minors, 0, -1, 2)


def qvrr(dQ, dR, minors):
    """+1 if dQ = +1, dR = -2, dN + dB = 0; -1 for the mirror; else 0."""
    return _pattern(dQ, dR, minors, 1, -2, 0)


def add_patterns(rows: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with EXCH, MvR and QvRR columns."""
    out = rows.copy()
    minors = rows["dN"].to_numpy(np.int64) + rows["dB"].to_numpy(np.int64)
    out["EXCH"] = exch(rows["dQ"], rows["dR"], minors)
    out["MvR"] = mvr(rows["dQ"], rows["dR"], minors)
    out["QvRR"] = qvrr(rows["dQ"], rows["dR"], minors)
    return out


def net(rows: pd.DataFrame) -> np.ndarray:
    """Net = dP + 3 dN + 3 dB + 5 dR + 9 dQ."""
    return (rows["dP"].to_numpy(np.int64) + 3 * rows["dN"].to_numpy(np.int64)
            + 3 * rows["dB"].to_numpy(np.int64) + 5 * rows["dR"].to_numpy(np.int64)
            + 9 * rows["dQ"].to_numpy(np.int64))


def phase_bin_from_nonpawn(npm) -> np.ndarray:
    """Spec 5.4 phase from non-pawn material of both sides: 0 heavy (> 40),
    1 middle (21-40), 2 light (<= 20)."""
    npm = np.asarray(npm)
    return np.where(npm > 40, 0, np.where(npm > 20, 1, 2)).astype(np.int8)


def score(rows: pd.DataFrame) -> np.ndarray:
    """White's score y in {0, 0.5, 1}."""
    y = rows["result"].to_numpy(np.float64)
    if not np.all(np.isin(y, (0.0, 0.5, 1.0))):
        raise ValueError("result must be 0, 0.5 or 1")
    return y


@dataclass
class Design:
    X: np.ndarray
    names: list[str]
    y: np.ndarray | None      # None when the rows carry no result
    game: np.ndarray
    row_mask: np.ndarray       # boolean over the input rows: True for rows kept
    n_dropped_clock: int

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.X, columns=self.names)


def build_design(rows: pd.DataFrame, class_terms: bool = True, clock: bool = True,
                 const: bool = True) -> Design:
    """Design matrix of spec 6.1. With ``clock`` rows whose Clock is missing are
    dropped (and counted); without it they are kept. ``const=False`` gives the
    ordered-model terms."""
    phase = rows["phase"].to_numpy()
    if not np.all(np.isin(phase, (0, 1, 2))):
        raise ValueError("phase codes outside 0, 1, 2")
    cls = rows["cls"].to_numpy()
    if not np.all(np.isin(cls, (0, 1))):
        raise ValueError("cls codes outside 0, 1")
    stm = rows["stm"].to_numpy()
    if not np.all(np.isin(stm, (0, 1))):
        raise ValueError("stm codes outside 0, 1")

    clk = rows["clock"].to_numpy(np.float64, na_value=np.nan) if "clock" in rows else None
    mask = np.ones(len(rows), dtype=bool)
    if clock:
        if clk is None:
            raise ValueError("Clock requested but no clock column")
        mask = np.isfinite(clk)
    r = rows.loc[mask] if not mask.all() else rows

    d = {c: r[c].to_numpy(np.float64) for c in PIECE_COLS}
    minors = r["dN"].to_numpy(np.int64) + r["dB"].to_numpy(np.int64)
    rapid = (r["cls"].to_numpy() == 1).astype(np.float64)
    mid = (r["phase"].to_numpy() == PHASE_MID).astype(np.float64)
    light = (r["phase"].to_numpy() == PHASE_LIGHT).astype(np.float64)
    cols: dict[str, np.ndarray] = {}
    n = len(r)
    if const:
        cols["const"] = np.ones(n)
    for c in PIECE_COLS:
        cols[c] = d[c]
    if class_terms:
        for c in PIECE_COLS:
            cols[f"{c}_R"] = d[c] * rapid
    for c in PIECE_COLS:
        cols[f"{c}_M"] = d[c] * mid
    for c in PIECE_COLS:
        cols[f"{c}_L"] = d[c] * light
    cols["BP"] = r["BP"].to_numpy(np.float64)
    cols["EXCH"] = exch(r["dQ"], r["dR"], minors).astype(np.float64)
    cols["MvR"] = mvr(r["dQ"], r["dR"], minors).astype(np.float64)
    cols["QvRR"] = qvrr(r["dQ"], r["dR"], minors).astype(np.float64)
    cols["dRating"] = r["rating_diff"].to_numpy(np.float64) / 100.0
    cols["STM"] = r["stm"].to_numpy(np.float64)
    cols["Mid"] = mid
    cols["Light"] = light
    if class_terms:
        cols["Class"] = rapid
    if clock:
        cols["Clock"] = clk[mask]
    names = column_names(const=const, class_terms=class_terms, clock=clock)
    assert list(cols) == names
    X = np.column_stack([cols[k] for k in names])
    return Design(X=X, names=names, y=score(r) if "result" in r else None, game=r["game"].to_numpy(),
                  row_mask=mask, n_dropped_clock=int((~mask).sum()))
