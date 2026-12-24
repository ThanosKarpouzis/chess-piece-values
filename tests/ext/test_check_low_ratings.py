"""Tests for scripts/check_low_ratings.py on a small synthetic tree.

The expected report is written here from hand-chosen numbers, with plain Python arithmetic and none of the script's
functions. With 41 replicates numbered 0 to 40 the 2.5th and 97.5th percentiles fall exactly on the second smallest
and second largest value, so the intervals here are read off a sorted list. Every coefficient is linear in
t = replicate - 20.
"""

import ast
import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_low_ratings.py"
_spec = importlib.util.spec_from_file_location("check_low_ratings", SCRIPT)
chk = importlib.util.module_from_spec(_spec)
sys.modules["check_low_ratings"] = chk
_spec.loader.exec_module(chk)

N = 41
SMALL = chk.Settings(game_replicates=N, player_replicates=N, main_shards=2, ext_shards=2)
EXT = "extension/low-ratings"
REPS = "replicates/2025-09"
STUDY_PACKAGES = ("piecevalue", "piecevalue_ext", "piecevalue_check")

BANDS = (100, 101, 0, 1, 2, 3, 4, 5, 6, 7)
LABELS = ("400-599", "600-799", "800-999", "1000-1199", "1200-1399", "1400-1599", "1600-1799", "1800-1999",
          "2000-2199", "2200+")  # fmt: skip
ELIGIBLE = {0: 500, 1: 100, 2: 300, 3: 400, 4: 400, 5: 200, 6: 100, 7: 100}
CLASSED = [f"d{k}" for k in "PNBRQ"]
FULL = ["const", *CLASSED, *(f"{d}_{x}" for x in "RML" for d in CLASSED), "BP", "EXCH", "MvR", "QvRR", "dRating",
        "STM", "Mid", "Light", "Class", "Clock"]  # fmt: skip
BLITZ = [n for n in FULL if not n.endswith("_R") and n != "Class"]
PATTERNS = ["bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks"]
GAMES = 640  # per band; 320 per shard


# ------------------------------------------------------------ hand-chosen coefficients


def coefs(band, t=0.0, fit="primary"):
    """All numbers are exact in float32. The mix is wR = wM = wL = 1/4."""
    b = BANDS.index(band)
    c = dict.fromkeys(FULL, 0.0)
    wide = 2.0 if fit == "S7" else 1.0  # by player, everything varies twice as much
    c["dP"] = 0.25 if fit != "S3" else 0.5
    c["dP_L"] = -0.25  # reference pawn slope 0.1875 (S3: 0.4375)
    if band == 100:
        c["dP"] += 5 * t * wide / 256  # the interval includes zero; no replicate is exactly zero
    c["dN"] = 0.75 + b / 64 + t * wide * (1 + b % 3) / 1024
    c["dN_R"], c["dN_M"] = 0.25, -0.125
    c["dB"] = 0.8125 - t * wide / 1024
    c["dR"] = 1.25 + t * wide / (32 if band == 101 else 512)
    c["dQ"] = 2.5 + b / 32 + t * wide / 256
    c["BP"], c["EXCH"], c["MvR"], c["QvRR"] = 0.0625, 0.25, -0.25, 0.125 + b / 128
    c["dRating"], c["const"] = 0.3125, t / 1024
    return c


def mean_coefs(bands, shares, t):
    parts = [coefs(b, t) for b in bands]
    return {n: sum(s * p[n] for s, p in zip(shares, parts, strict=True)) for n in FULL}


def values(c, blitz=False):
    """Spec 6.1 written out once more, term by term."""
    r = 0.0 if blitz else 0.25
    p, n, b, rk, q = (c[d] + r * c[d + "_R"] + 0.25 * c[d + "_M"] + 0.25 * c[d + "_L"] for d in CLASSED)
    return {
        "B_P": p, "B_N": n, "B_B": b, "B_R": rk, "B_Q": q,
        "v_N": n / p, "v_B": b / p, "v_R": rk / p, "v_Q": q / p,
        "imb_bishop_pair": c["BP"] / p,
        "imb_exchange": (rk - 0.5 * n - 0.5 * b + c["EXCH"]) / p,
        "imb_minors_vs_rook": (n + b - rk + c["MvR"]) / p,
        "imb_queen_vs_rooks": (q - rk - rk + c["QvRR"]) / p,
        "dep_bishop_pair": c["BP"] / p, "dep_exchange": c["EXCH"] / p,
        "dep_minors_vs_rook": c["MvR"] / p, "dep_queen_vs_rooks": c["QvRR"] / p,
        "ratio_B_N": b / n, "ratio_R_N": rk / n, "ratio_Q_N": q / n,
    }  # fmt: skip


def rec(point, lo, hi, insufficient=False):
    if insufficient:
        point = lo = hi = None
    interval = {"lo": lo, "hi": hi, "available": not insufficient, "replicates": N, "failed": N if insufficient else 0,
                "share_failed": 1.0 if insufficient else 0.0,
                "unavailable_reason": "insufficient data" if insufficient else None}  # fmt: skip
    return {"point": point, "insufficient_data": insufficient, "interval": interval}


def recs(at, short=()):
    """Records from at(t) -> {name: value}."""
    draws = [at(r - 20) for r in range(N)]
    out = {}
    for q, point in at(0).items():
        ordered = sorted(d[q] for d in draws)
        out[q] = rec(point, ordered[1], ordered[39], any(q in (f"imb_{p}", f"dep_{p}") for p in short))
    return out


# ------------------------------------------------------------ hand-chosen rows

SHAPES = {  # dP, dN, dB, dR, dQ, BP
    "bishop_pair": (0, 0, 0, 0, 0, 1),
    "exchange": (0, -1, 0, 1, 0, 0),
    "minors_vs_rook": (0, 1, 1, -1, 0, 0),
    "queen_vs_rooks": (0, 0, 0, -2, 1, 0),
    None: (4, 0, 0, 0, 0, 0),  # Net 4: outside the near-balanced sample
}


def pattern_games(band):
    """Games showing each pattern: 300 is enough, 299 is not."""
    return {"bishop_pair": 600, "exchange": 300, "minors_vs_rook": 299 if band == 100 else 480,
            "queen_vs_rooks": 299 if band == 4 else 320}  # fmt: skip


def make_rows(band):
    """Dictionaries for games and positions. In band 101 no queen-v-rooks game is a Black win."""
    games, positions = [], []
    counts = pattern_games(band)
    for i in range(GAMES):
        gid = (1 + i % 2) * 10**8 + BANDS.index(band) * 1000 + i
        result = (1.0, 0.0, 0.5)[i % 3]
        if band == 101 and i < counts["queen_vs_rooks"] and result == 0.0:
            result = 0.5
        # Players 0 to 11 each play 12 games against fresh opponents, except that game 0 pairs players 0 and 1.
        white, black = (i % 12 if i < 144 else 1000 + i), (1 if i == 0 else 5000 + i)
        games.append(dict(game=gid, band=band, cls=int(i % 4 == 0), rating_diff=0, result=result, n_plies=60,
                          white_player=white, black_player=black, i=i))  # fmt: skip
        shapes = [p for p in PATTERNS if i < counts[p]] + ([None] if i % 5 == 0 and i < 600 else [])
        for k, shape in enumerate(shapes):
            row = dict(zip(("dP", "dN", "dB", "dR", "dQ", "BP"), SHAPES[shape], strict=True))
            if i % 7 == 0:  # the mirror image counts too
                row = {n: -v for n, v in row.items()}
            positions.append(dict(game=gid, ply=20 + k, plies_to_end=9, **row, phase=(i + k) % 3, stm=k % 2,
                                  clock=0.0, promoted=shape == "exchange" and i % 10 == 0, anchor=i % 11 == 0,
                                  shape=shape, i=i))  # fmt: skip
    return games, positions


def tally(games, positions):
    """Counts and sparse patterns by plain loops."""
    result = {g["game"]: g["result"] for g in games}
    out = {"games": len(games), "games_with_position": len({p["game"] for p in positions}),
           "positions": len(positions), "sparse": {}}  # fmt: skip
    for name in PATTERNS:
        ids = {p["game"] for p in positions if p["shape"] == name}
        white, black = any(result[g] == 1 for g in ids), any(result[g] == 0 for g in ids)
        out["sparse"][name] = {"n_games": len(ids), "white_win": white, "black_win": black,
                               "sufficient": len(ids) >= 300 and white and black}  # fmt: skip
    return out


def short_of(counts):
    return [p for p in PATTERNS if not counts["sparse"][p]["sufficient"]]


def describe(band, games, positions):
    cls = {g["game"]: g["cls"] for g in games}
    seen = {p["game"] for p in positions}
    draws = [g["game"] for g in games if g["result"] == 0.5]
    n_shown = {name: [p["game"] for p in positions if p["shape"] == name] for name in PATTERNS}
    return {
        "month": "2025-09", "band": band, "sample": "main", "fit_id": "primary", "shards": [4, 9],
        "games": len(games), "games_with_positions": len(seen), "positions": len(positions),
        "positions_null_clock": 0, "positions_excluded_null_clock": 0,
        "positions_anchor": sum(p["anchor"] for p in positions),
        "draw_rate": len(draws) / len(games),
        "draw_rate_games_with_positions": sum(g in seen for g in draws) / len(seen),
        "white_score": sum(g["result"] for g in games) / len(games),
        "games_by_class": {"blitz": 480, "rapid": 160},
        "positions_by_class": {"blitz": sum(cls[p["game"]] == 0 for p in positions),
                               "rapid": sum(cls[p["game"]] == 1 for p in positions)},
        "positions_by_phase": {n: sum(p["phase"] == i for p in positions) for i, n in enumerate(["heavy", "mid", "light"])},
        "positions_by_pattern": {k: len(v) for k, v in n_shown.items()},
        "games_by_pattern": {k: len(set(v)) for k, v in n_shown.items()},
    }  # fmt: skip


# ------------------------------------------------------------ writing the tree

GAME_TYPES = {"game": "int64", "band": "int8", "cls": "int8", "rating_diff": "int32", "result": "float32",
              "n_plies": "int16", "white_player": "int32", "black_player": "int32"}  # fmt: skip
POSITION_TYPES = {"game": "int64", "ply": "int16", "plies_to_end": "int16", "dP": "int8", "dN": "int8", "dB": "int8",
                  "dR": "int8", "dQ": "int8", "BP": "int8", "phase": "int8", "stm": "int8", "clock": "float32",
                  "promoted": "bool", "anchor": "bool"}  # fmt: skip


def put_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def put_table(path, rows, types):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({c: np.array([r[c] for r in rows], dtype=t) for c, t in types.items()}), path)


def put_fit(folder, fit, band, draws):
    names = BLITZ if fit == "S2" else FULL
    c = coefs(band, fit=fit)
    put_json(folder / f"point-band{band}.json", {"month": "2025-09", "fit_id": fit, "band": band, "names": names,
                                                 "params": [c[n] for n in names], "converged": True})  # fmt: skip
    if not draws:
        return
    for start, end in ((0, 19), (20, 40)):
        rows = [coefs(band, r - 20, fit) for r in range(start, end + 1)]
        table = {"replicate": np.arange(start, end + 1, dtype="int32")}
        table |= {n: np.array([x[n] for x in rows], dtype="float32") for n in FULL}
        table["converged"] = np.ones(len(rows), dtype=bool)
        pq.write_table(pa.table(table), folder / f"band{band}-r{start:04d}-{end:04d}.parquet")


def eligible_cell(band, half, cls):
    total = ELIGIBLE.get(band, 1000)
    return ((7, total // 4), (11, total - total // 4 - 18))[half][cls]


def write_tree(root):
    rows = {b: make_rows(b) for b in BANDS}
    for bands, shards, base, manifest in (
        ((100, 101), (4, 9), f"{EXT}/{{}}", f"{EXT}/manifest.jsonl"),
        (tuple(range(8)), (4, 9), "data/{}/2025-09", "manifests/2025-09.jsonl"),
    ):
        lines = []
        for half, shard in enumerate(shards):
            g = [x for b in bands for x in rows[b][0] if x["i"] % 2 == half]
            p = [x for b in bands for x in rows[b][1] if x["i"] % 2 == half]
            put_table(root / base.format("games") / f"shard-{shard:05d}.parquet", g, GAME_TYPES)
            put_table(root / base.format("positions") / f"shard-{shard:05d}.parquet", p, POSITION_TYPES)
            band_of = {x["game"]: x["band"] for x in g}
            lines.append({
                "month": "2025-09", "shard": shard,
                "games_per_band": {str(b): sum(x["band"] == b for x in g) for b in bands},
                "positions_per_band": {str(b): sum(band_of[x["game"]] == b for x in p) for b in bands},
                # Unequal cells: only the sum over both shards and both classes gives ELIGIBLE.
                "filters_band_class": [{"band": b, "cls": c, "eligible": eligible_cell(b, half, c)}
                                       for b in bands for c in (0, 1)],
            })  # fmt: skip
        (root / manifest).parent.mkdir(parents=True, exist_ok=True)
        (root / manifest).write_text("".join(json.dumps(x) + "\n" for x in lines))
    put_json(root / "manifests/2025-09-reference-mix.json", {"month": "2025-09", "role": "main", "wR": 0.25, "wM": 0.25, "wL": 0.25})
    for band in BANDS:
        base = root / (EXT if band >= 100 else "data") / REPS
        put_fit(base / "primary", "primary", band, True)
    for band in (100, 101):
        put_fit(root / EXT / REPS / "S3", "S3", band, False)
        put_fit(root / EXT / REPS / "S7", "S7", band, True)
    put_fit(root / EXT / REPS / "S2", "S2", 101, False)
    seeds = {"scheme_version": 1, "bit_generator": "g", "seed_sequence": {"entropy": 1}, "month_int": 202509}
    for where, fit, index in (("data", "primary", 0), (EXT, "primary", 0), (EXT, "S7", 8)):
        put_json(root / where / REPS / fit / "seeds.json", seeds | {"fit_id": fit, "fit_index": index})
    return rows


# ------------------------------------------------------------ the expected report


def display_of(quantities, labels):
    out = {}
    for q, label in zip(("v_N", "v_B", "v_R", "v_Q"), labels, strict=True):
        i = quantities[q]["interval"]
        out[q] = {"relative_half_width": (i["hi"] - i["lo"]) / 2 / quantities[q]["point"], "label": label}
    return out


def expected(root, rows):
    count = {b: tally(*rows[b]) for b in BANDS}
    quantities = {b: recs(lambda t, b=b: values(coefs(b, t)), short_of(count[b])) for b in BANDS}
    fine = ("value and interval",) * 4
    empty = {"id": "under-400", "label": "Under 400", "kind": "empty", "bands": [], "shares": {}, "eligible_games": {},
             "games": 0, "games_with_position": 0, "positions": 0, "estimable": None, "quantities": None,
             "display": None}  # fmt: skip
    cats = [empty]
    for ident, kind, bands, shares, labels, estimable in (
        ("400-599", "new", [100], {"100": 1.0}, None, False),
        ("600-799", "new", [101], {"101": 1.0}, ("value and interval",) * 2 + ("too uncertain",) + fine[:1], True),
        ("800-999", "main", [0], {"0": 1.0}, fine, True),
        ("1000-1399", "combined", [1, 2], {"1": 0.25, "2": 0.75}, fine, True),
        ("1400-1799", "combined", [3, 4], {"3": 0.5, "4": 0.5}, fine, True),
        ("1800+", "combined", [5, 6, 7], {"5": 0.5, "6": 0.25, "7": 0.25}, fine, True),
    ):
        if kind == "combined":
            short = sorted({p for b in bands for p in short_of(count[b])})
            q = recs(lambda t, b=bands, s=shares: values(mean_coefs(b, s.values(), t)), short)
        else:
            q = copy.deepcopy(quantities[bands[0]])
        cats.append({
            "id": ident, "label": ident, "kind": kind, "bands": bands, "shares": shares,
            "eligible_games": {str(b): ELIGIBLE[b] for b in bands} if kind == "combined" else {},
            "games": GAMES * len(bands),
            "games_with_position": sum(count[b]["games_with_position"] for b in bands),
            "positions": sum(count[b]["positions"] for b in bands),
            "estimable": estimable, "quantities": q, "display": display_of(q, labels or ("not estimable",) * 4),
        })  # fmt: skip

    def sensitivity(band, fit, keep):
        games, positions = rows[band]
        cls = {g["game"]: g["cls"] for g in games}
        if fit == "S3":
            positions = [p for p in positions if p["shape"] is not None and not p["promoted"]]
            ids = {p["game"] for p in positions}
            games = [g for g in games if g["game"] in ids]
        else:
            positions = [p for p in positions if cls[p["game"]] == 0]
            games = [g for g in games if g["cls"] == 0]
        c = tally(games, positions)
        v = values(coefs(band, fit=fit), blitz=fit == "S2")
        gone = [f"{k}_{p}" for p in short_of(c) for k in ("imb", "dep")]
        assert short_of(c) == keep
        return c | {"quantities": {q: None if q in gone else x for q, x in v.items()}}

    def by_player(band):
        q = recs(lambda t: values(coefs(band, t, "S7")), short_of(count[band]))
        ratio = {}
        for name in q:
            a, b = q[name]["interval"], quantities[band][name]["interval"]
            flat = a["lo"] is None or b["hi"] == b["lo"]
            ratio[name] = None if flat else (a["hi"] - a["lo"]) / (b["hi"] - b["lo"])
        return {"replicates": N, "failed": 0, "quantities": q, "width_ratio_to_game_bootstrap": ratio}

    def difference(t):
        low, main = values(coefs(101, t)), values(coefs(0, t))
        return {q: low[q] - main[q] for q in ("v_N", "v_B", "v_R", "v_Q")}

    # Players 0-11 have 12 games as White, player 1 one more as Black: the ten most active are 1, then 0 and 2-9 by
    # number. They have 120 games as White; game 0, between players 0 and 1, counts once.
    players = {"players": 12 + (GAMES - 144) + (GAMES - 1), "games": GAMES, "top10_games": 120, "top10_share": 120 / 640}
    mix = root / "manifests/2025-09-reference-mix.json"
    files = [p for d in ("data", "manifests", "extension") for p in sorted((root / d).rglob("*")) if p.is_file()]
    return {
        "schema_version": 1, "standing": "exploratory, one month, not replicated", "month": "2025-09",
        "term": "x", "units": "x", "licence": "x", "limits": ["x", "y"], "code_commit": {"commit": "x", "dirty": False},
        "created_utc": "x", "library_versions": {"numpy": "x"}, "allow_dirty": False,
        "inputs": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "reference_mix": {"wR": 0.25, "wM": 0.25, "wL": 0.25, "sha256": hashlib.sha256(mix.read_bytes()).hexdigest()},
        "categories": cats,
        "bands_200": [{"band": b, "label": label, **count[b], "quantities": quantities[b],
                       "coefficients": recs(lambda t, b=b: coefs(b, t))} for b, label in zip(BANDS, LABELS, strict=True)],
        "difference_600_799_minus_800_999": recs(difference),
        "sensitivities": {
            "L1": {"what": "x", "bands": {"100": sensitivity(100, "S3", ["exchange", "minors_vs_rook"]),
                                           "101": sensitivity(101, "S3", ["exchange", "queen_vs_rooks"])}},
            "L2": {"what": "x", "bands": {"101": sensitivity(101, "S2", ["exchange", "queen_vs_rooks"])}},
            "L3": {"what": "x", "bands": {"100": by_player(100), "101": by_player(101)}},
        },
        "players": {"100": players, "101": dict(players)},
        "descriptives": {str(b): describe(b, *rows[b]) for b in (100, 101)},
    }  # fmt: skip


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("low")
    rows = write_tree(root)
    report = expected(root, rows)
    put_json(root / EXT / "report.json", report)
    main = {str(b["band"]): {k: b[k] for k in ("quantities", "coefficients")} for b in report["bands_200"][2:]}
    put_json(root / "reports/report.json", {"primary": {"2025-09": {"bands": main}}})
    return root, report


def run(root, report):
    path = root / "mutated.json"
    path.write_text(json.dumps(report))
    return chk.check(root, SMALL, report_path=path)


# ------------------------------------------------------------ tests


def test_hand_written_report_passes(tree):
    root, _ = tree
    result = chk.check(root, SMALL)
    assert result["ok"], {k: result[k][:10] for k in ("mismatches", "unmapped", "missing", "integrity")}
    assert result["compared"] > 5000
    assert result["inputs_read_but_not_listed"] == []


def put_at(report, path, value):
    *steps, last = path.split("/")
    for s in steps:
        report = report[int(s) if isinstance(report, list) else s]
    report[int(last) if isinstance(report, list) else last] = value


def get_at(report, path):
    for s in path.split("/"):
        report = report[int(s) if isinstance(report, list) else s]
    return report


CHANGED = {  # path -> new value from the old one
    "categories/4/quantities/v_N/point": lambda x: x * (1 + 1e-8),
    "categories/6/quantities/v_Q/interval/lo": lambda x: x * (1 + 1e-8),
    "categories/1/quantities/v_R/interval/hi": lambda x: x * (1 + 1e-8),
    "categories/2/display/v_R/label": lambda _: "indicative",
    "categories/2/display/v_R/relative_half_width": lambda x: x + 1e-6,
    "categories/1/estimable": lambda _: True,
    "categories/4/shares/1": lambda x: x + 1e-6,
    "categories/4/eligible_games/2": lambda x: x + 1,
    "categories/3/games": lambda x: x + 1,
    "categories/3/positions": lambda x: float(x),
    "categories/5/quantities/imb_queen_vs_rooks/insufficient_data": lambda _: False,
    "categories/5/quantities/imb_queen_vs_rooks/point": lambda _: 1.0,
    "categories/5/quantities/imb_queen_vs_rooks/interval/unavailable_reason": lambda _: None,
    "bands_200/9/coefficients/QvRR/point": lambda x: -x,
    "bands_200/0/sparse/minors_vs_rook/n_games": lambda x: x + 1,
    "difference_600_799_minus_800_999/v_N/point": lambda x: -x,
    "sensitivities/L1/bands/100/quantities/v_N": lambda x: x * (1 + 1e-8),
    "sensitivities/L2/bands/101/games": lambda x: x - 1,
    "sensitivities/L3/bands/101/width_ratio_to_game_bootstrap/v_N": lambda x: x + 1e-6,
    "sensitivities/L3/bands/101/failed": lambda _: 1,
    "players/100/players": lambda x: x + 1,
    "players/101/top10_games": lambda x: x + 1,
    "players/101/top10_share": lambda x: x + 1e-6,
    "descriptives/100/draw_rate": lambda x: x + 1e-6,
    "descriptives/101/games_by_pattern/exchange": lambda x: x + 1,
    "reference_mix/wR": lambda x: x + 1e-6,
    "standing": lambda x: x + ".",
    "inputs/manifests/2025-09.jsonl": lambda _: "0" * 64,
}


@pytest.mark.parametrize("path", CHANGED)
def test_a_changed_leaf_is_the_only_mismatch(tree, path):
    root, report = tree
    report = copy.deepcopy(report)
    if path.startswith("inputs/"):
        report["inputs"]["manifests/2025-09.jsonl"] = CHANGED[path](None)
    else:
        put_at(report, path, CHANGED[path](get_at(report, path)))
    result = run(root, report)
    assert not result["ok"]
    assert result["mismatches"] == [path]
    assert result["missing"] == result["unmapped"] == []


@pytest.mark.parametrize("where", ["categories/2/quantities/v_N", "descriptives/100", "players", ""])
def test_an_extra_leaf_is_unmapped(tree, where):
    root, report = tree
    report = copy.deepcopy(report)
    (get_at(report, where) if where else report)["note"] = 1
    result = run(root, report)
    assert not result["ok"]
    assert result["unmapped"] == [f"{where}/note" if where else "note"]


@pytest.mark.parametrize(
    "path",
    ["categories/2/quantities/v_N/interval/failed", "bands_200/3/label", "units", "library_versions",
     "inputs/manifests/2025-09.jsonl", "sensitivities/L3/bands/100/replicates"],
)  # fmt: skip
def test_a_missing_leaf_is_reported(tree, path):
    root, report = tree
    report = copy.deepcopy(report)
    if path.startswith("inputs/"):
        del report["inputs"]["manifests/2025-09.jsonl"]
    else:
        parent, _, last = path.rpartition("/")
        del (get_at(report, parent) if parent else report)[last]
    result = run(root, report)
    assert not result["ok"]
    assert len(result["missing"]) == 1 and result["missing"][0].startswith(path)


def test_categories_in_another_order_are_detected(tree):
    root, report = tree
    report = copy.deepcopy(report)
    c = report["categories"]
    c[2], c[3] = c[3], c[2]
    assert {"categories/2/id", "categories/3/id"} <= set(run(root, report)["mismatches"])


def edit_batch(root, folder, band, change):
    path = root / folder / f"band{band}-r0000-0019.parquet"
    pq.write_table(change(pq.read_table(path)), path)


def copied(tree, tmp_path):
    root = tmp_path / "tree"
    shutil.copytree(tree[0], root)
    return root


def test_replicates_are_matched_by_number(tree, tmp_path):
    root = copied(tree, tmp_path)
    folder = f"data/{REPS}/primary"

    # The same rows in another order, each keeping its number: nothing changes but the file's digest.
    edit_batch(root, folder, 2, lambda t: t.take(list(range(19, -1, -1))))
    assert {m.split("/")[0] for m in chk.check(root, SMALL)["mismatches"]} == {"inputs"}

    # The numbers of replicates 1 and 10 exchanged: the band alone is unchanged, its wide category is not.
    def swap(t):
        r = t["replicate"].to_numpy().copy()
        a, b = np.flatnonzero(r == 1)[0], np.flatnonzero(r == 10)[0]
        r[[a, b]] = r[[b, a]]
        return t.set_column(0, "replicate", pa.array(r))

    edit_batch(root, folder, 2, swap)
    result = chk.check(root, SMALL)
    wrong = {m for m in result["mismatches"] if not m.startswith("inputs/")}
    assert wrong and all(m.startswith("categories/4/") for m in wrong)
    assert result["integrity"] == []


def test_a_failed_replicate_fails_the_wide_row_and_the_difference(tree, tmp_path):
    root = copied(tree, tmp_path)

    def fail(t):
        ok = t["converged"].to_numpy(zero_copy_only=False).copy()
        ok[5] = False
        return t.set_column(t.column_names.index("converged"), "converged", pa.array(ok))

    for folder, band in ((f"{EXT}/{REPS}/primary", 101), (f"data/{REPS}/primary", 6)):
        edit_batch(root, folder, band, fail)
    wrong = set(chk.check(root, SMALL)["mismatches"])
    # One of 41 is more than 1%.
    for rows in ("categories/6/quantities", "categories/2/quantities", "difference_600_799_minus_800_999"):
        assert {f"{rows}/v_N/interval/failed", f"{rows}/v_N/interval/available", f"{rows}/v_N/interval/lo"} <= wrong
    assert "categories/2/display/v_N/label" in wrong
    assert not any(m.startswith(("categories/3/", "categories/5/")) for m in wrong)


def test_an_incomplete_or_repeated_set_of_replicates_is_a_problem(tree, tmp_path):
    root = copied(tree, tmp_path)
    folder = root / EXT / REPS / "S7"
    (folder / "band100-r0020-0040.parquet").unlink()
    shutil.copy(folder / "band101-r0000-0019.parquet", folder / "band101-r0000-0019x.parquet")
    result = chk.check(root, SMALL)
    assert not result["ok"]
    assert any("band 100 does not hold" in p for p in result["integrity"])
    assert any("band 101 does not hold" in p for p in result["integrity"])


def test_a_disagreement_with_the_main_report_is_found(tree, tmp_path):
    root = copied(tree, tmp_path)
    path = root / "reports/report.json"
    main = json.loads(path.read_text())
    main["primary"]["2025-09"]["bands"]["3"]["quantities"]["v_B"]["point"] *= 1 + 1e-8
    path.write_text(json.dumps(main))
    assert chk.check(root, SMALL)["mismatches"] == [
        "reports/report.json:primary/2025-09/bands/3/quantities/v_B/point"
    ]


def quantities_with(point, lo, hi, pawn=(0.1, 0.2)):
    q = {"B_P": rec(0.15, *pawn)}
    return q | {v: rec(point, lo, hi) for v in ("v_N", "v_B", "v_R", "v_Q")}


@pytest.mark.parametrize(
    ("half", "label"),
    [(0.5, "value and interval"), (0.51, "indicative"), (1.25, "indicative"), (1.26, "too uncertain")],
)
def test_label_limits(half, label):
    assert chk.display(quantities_with(5.0, 5 - half, 5 + half))["v_N"]["label"] == label


def test_pawn_slope_that_includes_zero_makes_the_row_not_estimable():
    for pawn in ((-0.1, 0.2), (0.0, 0.2)):
        q = quantities_with(4.0, 3.9, 4.1, pawn)
        assert not chk.estimable(q)
        assert {d["label"] for d in chk.display(q).values()} == {"not estimable"}


@pytest.mark.parametrize("point", [0.0, -1.0])
def test_no_label_is_accepted_for_a_value_not_above_zero(point):
    want = {"display": chk.display(quantities_with(point, point - 0.1, point + 0.1))}
    for label in ("value and interval", "indicative", "too uncertain", "not estimable", None):
        got = {"display": {q: d | {"label": label} for q, d in want["display"].items()}}
        assert "display/v_N/label" in chk.compare(want, got)["mismatches"]


def test_no_label_is_accepted_when_the_pawn_slope_is_not_above_zero():
    q = quantities_with(4.0, 3.9, 4.1, (-0.2, -0.1))
    q["B_P"]["point"] = -0.15
    assert chk.estimable(q)
    want = {"display": chk.display(q)}
    got = {"display": {v: d | {"label": "value and interval"} for v, d in want["display"].items()}}
    assert len(chk.compare(want, got)["mismatches"]) == 4


def test_unavailable_pawn_interval_leaves_the_row_estimable_but_too_uncertain():
    q = quantities_with(4.0, 3.9, 4.1)
    for r in q.values():
        r["interval"] |= {"available": False, "lo": None, "hi": None}
    assert chk.estimable(q)
    assert {d["label"] for d in chk.display(q).values()} == {"too uncertain"}


def test_not_estimable_row_keeps_the_literal_ratio():
    q = quantities_with(-4.0, -5.0, -3.0, (-0.1, 0.2))
    assert chk.display(q)["v_N"] == {"relative_half_width": -0.25, "label": "not estimable"}
    q["v_N"]["point"] = 0.0
    assert chk.display(q)["v_N"]["relative_half_width"] is None


def test_a_missing_coefficient_fails_only_the_quantities_that_use_it():
    draws = {b: {n: np.full(5, x) for n, x in coefs(b).items()} for b in (1, 2)}
    draws[2]["QvRR"][3] = np.nan
    q = chk.wide_draws(draws, {1: 0.25, 2: 0.75}, {"wR": 0.25, "wM": 0.25, "wL": 0.25})
    failed = {k: np.flatnonzero(~np.isfinite(v)).tolist() for k, v in q.items() if not np.isfinite(v).all()}
    assert failed == {"imb_queen_vs_rooks": [3], "dep_queen_vs_rooks": [3]}


def test_a_value_not_finite_in_one_band_fails_in_the_wide_row():
    mix = {"wR": 0.25, "wM": 0.25, "wL": 0.25}
    draws = {b: {n: np.full(5, x) for n, x in coefs(b).items()} for b in (1, 2)}
    draws[2]["dP"][3] = 0.0625  # reference pawn slope exactly zero in band 2, but not in the average
    assert np.isfinite(chk.derive(chk.average(draws, {1: 0.25, 2: 0.75}), mix)["v_N"]).all()
    q = chk.wide_draws(draws, {1: 0.25, 2: 0.75}, mix)
    assert np.flatnonzero(np.isnan(q["v_N"])).tolist() == [3]
    assert np.isfinite(q["B_P"]).all() and np.isfinite(q["ratio_B_N"]).all()


def test_a_point_fit_that_did_not_converge_has_no_interval(tree, tmp_path):
    root = copied(tree, tmp_path)
    path = root / EXT / REPS / "primary/point-band101.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"converged": False}))
    src = chk.Source(root, SMALL)
    report, _ = chk.expected_report(src)
    assert any("point fit not converged" in p for p in src.problems)
    assert report["bands_200"][2]["quantities"]["v_N"]["interval"]["available"]
    records = (report["categories"][2]["quantities"]["v_N"], report["bands_200"][1]["coefficients"]["dP"],
               report["difference_600_799_minus_800_999"]["v_N"],
               report["sensitivities"]["L3"]["bands"]["101"]["quantities"]["v_N"])  # fmt: skip
    for r in records:
        assert r["point"] is r["interval"]["lo"] is r["interval"]["hi"] is None
        assert not r["interval"]["available"] and r["interval"]["failed"] == 0


def test_a_missing_full_data_coefficient_affects_only_its_quantities(tree, tmp_path):
    root = copied(tree, tmp_path)
    path = root / EXT / REPS / "primary/point-band101.json"
    point = json.loads(path.read_text())
    point["params"][point["names"].index("MvR")] = None
    path.write_text(json.dumps(point))
    q = chk.expected_report(chk.Source(root, SMALL))[0]["categories"][2]["quantities"]
    gone = {k for k, r in q.items() if not r["interval"]["available"] and not r["insufficient_data"]}
    assert gone == {"imb_minors_vs_rook", "dep_minors_vs_rook"}
    assert all(q[k]["point"] is None for k in gone)


def test_unavailable_interval_has_no_width_and_is_too_uncertain():
    q = quantities_with(4.0, 3.9, 4.1)
    q["v_N"]["interval"] |= {"available": False, "lo": None, "hi": None}
    assert chk.display(q)["v_N"] == {"relative_half_width": None, "label": "too uncertain"}


def test_one_percent_of_failures_is_allowed():
    draws = np.arange(1000, dtype=float)
    draws[:10] = np.nan
    r = chk.record(1.0, draws)["interval"]
    # 990 values 10..999: the percentiles are 2.5% and 97.5% of the way from 10 to 999.
    assert r["available"] and r["failed"] == 10
    assert (r["lo"], r["hi"]) == pytest.approx((10 + 0.025 * 989, 10 + 0.975 * 989))
    draws[10] = np.inf
    assert not chk.record(1.0, draws)["interval"]["available"]


def test_top_ten_ties_go_to_the_lower_number():
    # Accounts 0-11 play one game each against account 99, so nine places are left for accounts 0 to 8.
    white, black = np.arange(12), np.full(12, 99)
    ids, n = np.unique(np.concatenate([white, black]), return_counts=True)
    assert chk.top_ten_games(white, black, ids, n) == 12
    black = np.arange(100, 112)
    ids, n = np.unique(np.concatenate([white, black]), return_counts=True)
    assert chk.top_ten_games(white, black, ids, n) == 10


def test_command_line_prints_paths_but_no_values(tree, tmp_path, monkeypatch, capsys):
    root = copied(tree, tmp_path)
    monkeypatch.setattr(chk.check, "__defaults__", (SMALL, None))
    out = tmp_path / "out.json"
    assert chk.main(["--root", str(root), "--out", str(out)]) == 0
    path = root / EXT / "report.json"
    report = json.loads(path.read_text())
    report["categories"][3]["quantities"]["v_N"]["point"] = 7.654321
    path.write_text(json.dumps(report))
    assert chk.main(["--root", str(root), "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "categories/3/quantities/v_N/point" in printed and "7.654" not in printed + out.read_text()
    assert json.loads(out.read_text())["report_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text('{"a": NaN}')
    assert chk.main(["--root", str(root), "--out", str(out)]) == 2
    path.unlink()
    assert chk.main(["--root", str(root), "--out", str(out)]) == 2


def test_script_imports_only_numpy_pyarrow_and_the_standard_library():
    names = set()
    for node in ast.walk(ast.parse(SCRIPT.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names.add(node.module.split(".")[0])
    assert names - set(sys.stdlib_module_names) == {"numpy", "pyarrow"}
    assert "importlib" not in names and "__import__" not in SCRIPT.read_text()


def test_script_runs_with_the_study_packages_unimportable(tree):
    code = f"""
import runpy, sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {STUDY_PACKAGES!r}:
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
try:
    import piecevalue
except ImportError:
    pass
else:
    sys.exit("the block does not work")
m = runpy.run_path({str(SCRIPT)!r}, run_name="checker")
r = m["check"]({str(tree[0])!r}, m["Settings"]({N}, {N}, 2, 2))
sys.exit(0 if r["ok"] else "not ok")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_formulas_reproduce_the_main_report_on_single_bands():
    """Real data, bands of the main study one at a time: band 0 as in the main table, band 7 also by player."""
    src = chk.Source(REPO, chk.Settings())
    mix_file = json.loads((REPO / "manifests/2025-09-reference-mix.json").read_text())
    mix = {k: mix_file[k] for k in ("wR", "wM", "wL")}
    main = json.loads((REPO / "reports/report.json").read_text())
    est = {}
    for band in (0, 7):
        sparse = main["primary"]["2025-09"]["bands"][str(band)]["sparse"]
        est[band] = chk.band_estimates(src, band, mix, sparse)
    result = chk.compare_main_report(src, est, bands=(0, 7))
    assert result["compared"] > 900 and result["mismatches"] == result["missing"] == []
    ratios = chk.by_player(src, 7, est[7], sparse, mix)["width_ratio_to_game_bootstrap"]
    want = main["s7"]["2025-09"]["width_ratio_to_primary"]
    assert all(chk.same(ratios[q], want[q]) for q in chk.QUANTITIES)
    assert src.problems == []
