"""Descriptive counts per month and band, recomputed from the committed games and
positions files (main sample only, S5 excluded) and the manifests.

Key names follow the key structure of report.json ``descriptives``,
``band_ratings`` and ``games_per_band`` (names, nesting and types only were read).
A field that cannot be derived from the inputs is returned as ``missing(reason)``
(``{"missing": True, "reason": ...}``) so a later comparison can say so.

Definitions (shared choices ``desc_*``):

- ``games``: selected games of the band in the games files; ``games_with_positions``:
  distinct games with at least one position row; ``positions``: all position rows
  of the band's games, ``positions_excluded_null_clock`` of them have a missing
  Clock (and are dropped by the fit).
- ``*_by_class``: blitz = cls 0, rapid = cls 1. ``positions_by_phase``: heavy = 0,
  mid = 1, light = 2.
- ``*_by_pattern``: bishop_pair (BP != 0), exchange (EXCH != 0), minors_vs_rook,
  queen_vs_rooks; games count distinct games with at least one such position,
  positions count position rows.
- Draw rate: share of games with result 0.5, over all selected games and over
  games with at least one position (spec Changes item 9).
- Band rating: sum of both players' ratings over the selected games, divided by
  the number of ratings (two per game), from the manifest lines' per band x class
  ``rating_sum`` and ``rating_n`` (``rating_n`` counts games), summed over classes
  and shards. ``m = (band_rating - 1500) / 1000``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .design import PATTERN_COLS, PATTERNS, add_patterns
from .load import N_BANDS, load_games, load_manifest, load_positions

BAND_LABELS = ["800-999", "1000-1199", "1200-1399", "1400-1599", "1600-1799",
               "1800-1999", "2000-2199", "2200+"]
QUOTA = 250_000      # selected games per band (spec section 3)
CLASS_NAMES = {0: "blitz", 1: "rapid"}
PHASE_NAMES = {0: "heavy", 1: "mid", 2: "light"}


def missing(reason: str) -> dict:
    return {"missing": True, "reason": reason}


def is_missing(v) -> bool:
    return isinstance(v, dict) and v.get("missing") is True


def _by(series_keys: pd.Series, names: dict[int, str]) -> dict[str, int]:
    vc = series_keys.value_counts()
    return {n: int(vc.get(k, 0)) for k, n in names.items()}


def band_descriptives(games: pd.DataFrame, positions: pd.DataFrame) -> dict:
    """Descriptives of one band. ``games``: game, cls, result (this band's games);
    ``positions``: the position rows of those games, with the stored columns."""
    gpos = set(positions["game"].unique())
    has_pos = games["game"].isin(gpos)
    pos = positions.merge(games[["game", "cls"]], on="game", how="left", validate="many_to_one")
    pos = add_patterns(pos)
    out = {
        "games": int(len(games)),
        "games_with_positions": int(has_pos.sum()),
        "positions": int(len(positions)),
        "games_by_class": _by(games["cls"], CLASS_NAMES),
        "positions_by_class": _by(pos["cls"], CLASS_NAMES),
        "positions_by_phase": _by(positions["phase"], PHASE_NAMES),
        "positions_excluded_null_clock": int(positions["clock"].isna().sum()),
    }
    gp, pp = {}, {}
    for pat in PATTERNS:
        sel = pos[PATTERN_COLS[pat]].to_numpy() != 0
        pp[pat] = int(sel.sum())
        gp[pat] = int(pos.loc[sel, "game"].nunique())
    out["games_by_pattern"] = gp
    out["positions_by_pattern"] = pp
    draw = games["result"].to_numpy(np.float64) == 0.5
    out["draw_rate_all_selected_games"] = float(draw.mean()) if len(games) else float("nan")
    hp = has_pos.to_numpy()
    out["draw_rate_games_with_positions"] = float(draw[hp].mean()) if hp.any() else float("nan")
    return out


def band_ratings_from_manifest(lines: list[dict]) -> dict[int, dict]:
    """{band: rating_sum, rating_n, rating, m} summed over the manifest lines'
    ``filters_band_class`` entries (selected main-sample games, both classes)."""
    s: dict[int, int] = {}
    n: dict[int, int] = {}
    for line in lines:
        for e in line["filters_band_class"]:
            b = int(e["band"])
            s[b] = s.get(b, 0) + int(e["rating_sum"])
            n[b] = n.get(b, 0) + int(e["rating_n"])
    out = {}
    for b in sorted(s):
        rating = s[b] / (2 * n[b]) if n[b] else float("nan")
        out[b] = {"rating_sum": s[b], "rating_n": n[b], "rating": rating,
                  "m": (rating - 1500.0) / 1000.0}
    return out


def manifest_games_per_band(lines: list[dict]) -> dict[int, int]:
    out: dict[int, int] = {}
    for line in lines:
        for b, v in line["games_per_band"].items():
            out[int(b)] = out.get(int(b), 0) + int(v)
    return dict(sorted(out.items()))


def compute_month(month: str, root=None, games: pd.DataFrame | None = None,
                  positions: pd.DataFrame | None = None, lines: list[dict] | None = None) -> dict:
    """{"descriptives": {band: {...}}, "band_ratings": {band: {...}},
    "games_per_band": {band: n}, "manifest_games_per_band": {...}} for a month."""
    games = load_games(month, root) if games is None else games
    positions = load_positions(month, root) if positions is None else positions
    lines = load_manifest(month, root) if lines is None else lines
    desc, gpb = {}, {}
    gby = {b: g for b, g in games.groupby("band")}
    pos = positions.merge(games[["game", "band"]], on="game", how="left", validate="many_to_one")
    if pos["band"].isna().any():
        raise ValueError(f"{month}: positions without a game")
    pby = {b: p.drop(columns="band") for b, p in pos.groupby("band")}
    empty_pos = positions.iloc[0:0]
    for b in sorted(gby):
        b = int(b)
        d = band_descriptives(gby[b], pby.get(b, empty_pos))
        d["label"] = BAND_LABELS[b] if 0 <= b < N_BANDS else missing("unknown band")
        d["status_basis"] = {
            "games": d["games"], "quota": QUOTA, "reached_quota": d["games"] >= QUOTA,
            "below_half_quota": d["games"] < QUOTA / 2,
            "note": "booleans from games vs the quota of spec section 3 and the half-quota "
                    "of section 7.5; the report's status strings are not derived"}
        d["draw_rate_labels"] = missing(
            "the report's label strings are free text of the pipeline; not derivable")
        desc[b] = d
        gpb[b] = d["games"]
    return {"descriptives": desc, "band_ratings": band_ratings_from_manifest(lines),
            "games_per_band": gpb, "manifest_games_per_band": manifest_games_per_band(lines)}
