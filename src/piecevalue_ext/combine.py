"""Wide rating categories as averages of the main study's bands (docs/spec-low-ratings.md section 2).

A category's coefficients are the average of its bands' fitted coefficients (log-odds), weighted
by the bands' shares of eligible games. The same is done in every bootstrap replicate, matched by
replicate number, with the shares held fixed. Values in pawns are then derived from the averaged
coefficients by the main study's functions; derived values are never averaged.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from piecevalue import bootstrap as BS
from piecevalue import model as M
from piecevalue import report as R
from piecevalue_ext import common

WIDE_CATEGORIES = {"1000-1399": (1, 2), "1400-1799": (3, 4), "1800+": (5, 6, 7)}
N_MAIN_SHARDS = 16
CLASSES = (0, 1)  # blitz, rapid


def main_manifest_path(root) -> Path:
    return Path(root) / "manifests" / f"{common.MONTH}.jsonl"


def eligible_games(root) -> dict[int, int]:
    """Eligible games per main band, both classes, summed over the main study's 16 shards.

    Raises ``ValueError`` unless the manifest has one line for each of 16 shards and every line
    lists each band and class once.
    """
    lines = [json.loads(x) for x in main_manifest_path(root).read_text().splitlines() if x.strip()]
    if len(lines) != N_MAIN_SHARDS or len({ln["shard"] for ln in lines}) != N_MAIN_SHARDS:
        raise ValueError(f"the main manifest does not list {N_MAIN_SHARDS} different shards")
    want = sorted((b, c) for b in common.MAIN_BAND_IDS for c in CLASSES)
    out = Counter()
    for line in lines:
        entries = line["filters_band_class"]
        if sorted((e["band"], e["cls"]) for e in entries) != want:
            raise ValueError(f"shard {line['shard']}: bands and classes are not listed once each")
        for e in entries:
            out[e["band"]] += int(e["eligible"])
    return dict(out)


def shares(eligible: dict[int, int], bands) -> dict[int, float]:
    """Each band's share of the eligible games of ``bands``."""
    total = sum(eligible[b] for b in bands)
    return {b: eligible[b] / total for b in bands}


def _check_shares(weights: dict[int, float]) -> None:
    if not weights or min(weights.values()) <= 0 or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("shares must be positive and sum to 1")


def _average(arrays: dict[int, np.ndarray], weights: dict[int, float]) -> np.ndarray:
    return sum(weights[b] * arrays[b] for b in weights)  # a NaN in any band gives NaN


def combine_points(points: dict[int, dict], weights: dict[int, float]) -> dict:
    """Averaged point fit, in the layout ``report.band_quantities`` reads.

    It counts as converged if every band's fit did, and a pattern as sufficient if it is so in
    every band.
    """
    _check_shares(weights)
    used = [points[b] for b in weights]
    if any(p["names"] != used[0]["names"] for p in used):
        raise ValueError("coefficient names differ between bands")
    params = {b: np.array([math.nan if v is None else v for v in points[b]["params"]], dtype=float)
              for b in weights}
    sparse = {}
    for pattern in M.PATTERNS:
        checks = [p["sparse"][pattern] for p in used]
        sparse[pattern] = {
            "n_games": sum(c["n_games"] for c in checks),
            "n_games_weighted": sum(c["n_games_weighted"] for c in checks),
            **{k: all(c[k] for c in checks) for k in ("white_win", "black_win", "sufficient")}}
    return {"names": used[0]["names"], "params": _average(params, weights).tolist(),
            "converged": all(p["converged"] is True for p in used), "sparse": sparse}


def combine_replicates(reps: dict[int, BS.Replicates], weights: dict[int, float],
                       n: int) -> BS.Replicates:
    """Averaged coefficients of replicates 0..n-1, matched by number; converged if all bands are."""
    _check_shares(weights)
    used = {b: reps[b] for b in weights}
    names = {r.names for r in used.values()}
    if len(names) != 1:
        raise ValueError("coefficient names differ between bands")
    params, converged = {}, np.ones(n, dtype=bool)
    for b, r in used.items():
        order = np.argsort(r.replicate, kind="stable")
        if not np.array_equal(r.replicate[order], np.arange(n)):
            raise ValueError(f"band {b}: replicates are not 0 to {n - 1}, once each")
        params[b] = r.params[order]
        converged &= np.asarray(r.converged, dtype=bool)[order]
    return BS.Replicates(month=common.MONTH, fit_id="primary", band=-1, names=names.pop(),
                         replicate=np.arange(n), params=_average(params, weights),
                         status={"converged": converged}, files=[], n_expected=n, missing=[],
                         duplicates=[])


def combine_bands(points: dict[int, dict], reps: dict[int, BS.Replicates],
                  weights: dict[int, float], mix: dict, n: int) -> R.BandSet:
    """All derived quantities of one category; ``weights`` maps its bands to their shares.

    A replicate counts as failed for a quantity if it did so in any band.
    """
    out = R.band_quantities(combine_points(points, weights), combine_replicates(reps, weights, n),
                            mix, n)
    for b in weights:
        band = R.band_quantities(points[b], reps[b], mix, n)
        for q, v in out.q.items():
            v.failed |= band.q[q].failed | ~np.isfinite(band.q[q].reps)
    return out
