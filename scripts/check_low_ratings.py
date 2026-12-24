"""Independent recomputation of extension/low-ratings/report.json (docs/spec-low-ratings.md, check 5).

    uv run python scripts/check_low_ratings.py [--root .] [--out extension/low-ratings/report-check.json]

Everything is derived from the manifests, the committed point coefficients and bootstrap replicates, and the games
and positions rows. Nothing is imported from the study's own packages, so an error there cannot hide here. No model
is refitted: the coefficients are taken as given.

Every leaf of the report is compared, or named in NOT_COMPARED with a reason; any other leaf, and any expected leaf
that is absent, is a failure. Only counts and paths are printed or written, never values.

Exit code: 0 if everything agrees, 1 if anything differs, 2 if there is no readable report.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

MONTH = "2025-09"
STANDING = "exploratory, one month, not replicated"
EXT = "extension/low-ratings"
MIX_PATH = f"manifests/{MONTH}-reference-mix.json"
MAIN_REPORT = "reports/report.json"

# One tolerance for every float. The report is built from the same committed coefficients in double precision and
# JSON keeps doubles exactly, so only the order of operations can differ (about 1e-15). Nothing depends on a rounded
# or refitted number, so the looser 1e-6 of spec checks 2 and 3 is not needed. The absolute floor covers cancellation
# in a difference that is almost zero.
REL_TOL = 1e-9
ABS_TOL = 1e-13

MAIN_BANDS = tuple(range(8))
NEW_BANDS = (100, 101)
BAND_LABELS = {
    100: "400-599", 101: "600-799", 0: "800-999", 1: "1000-1199", 2: "1200-1399", 3: "1400-1599",
    4: "1600-1799", 5: "1800-1999", 6: "2000-2199", 7: "2200+",
}  # fmt: skip
# id, label, kind, bands: spec section 2, in table order.
CATEGORIES = (
    ("under-400", "Under 400", "empty", ()),
    ("400-599", "400-599", "new", (100,)),
    ("600-799", "600-799", "new", (101,)),
    ("800-999", "800-999", "main", (0,)),
    ("1000-1399", "1000-1399", "combined", (1, 2)),
    ("1400-1799", "1400-1799", "combined", (3, 4)),
    ("1800+", "1800+", "combined", (5, 6, 7)),
)

PIECES = ("P", "N", "B", "R", "Q")
VALUES = ("v_N", "v_B", "v_R", "v_Q")
PATTERNS = ("bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks")
QUANTITIES = (
    *(f"B_{k}" for k in PIECES),
    *VALUES,
    *(f"imb_{p}" for p in PATTERNS),
    *(f"dep_{p}" for p in PATTERNS),
    "ratio_B_N", "ratio_R_N", "ratio_Q_N",
)  # fmt: skip

_SLOPES = tuple(f"d{k}" for k in PIECES)
_TAIL = ("BP", "EXCH", "MvR", "QvRR", "dRating", "STM", "Mid", "Light")
FULL_TERMS = ("const", *_SLOPES, *(f"{s}_{x}" for x in "RML" for s in _SLOPES), *_TAIL, "Class", "Clock")
BLITZ_TERMS = ("const", *_SLOPES, *(f"{s}_{x}" for x in "ML" for s in _SLOPES), *_TAIL, "Clock")

MIN_PATTERN_GAMES = 300
MAX_FAILED_SHARE = 0.01
FIT_INDEX = {"primary": 0, "S7": 8}

# Report leaves that are not recomputed: pattern -> reason. "*" is one path step, a final "**" any depth.
NOT_COMPARED = {
    "allow_dirty": "build metadata",
    "code_commit/**": "build metadata",
    "created_utc": "build metadata",
    "library_versions/**": "build metadata",
    "licence": "free text",
    "limits/**": "free text",
    "term": "free text",
    "units": "free text",
    "sensitivities/*/what": "free text",
    "descriptives/*/sample": "internal name of the loaded sample; the games and positions counts are compared",
    "descriptives/*/fit_id": "internal name of the fit",
}
PARTLY_COMPARED = {"**/unavailable_reason": "free text: only whether a reason is given is compared"}


@dataclass(frozen=True)
class Settings:
    """Sizes fixed by the specification; tests use smaller ones."""

    game_replicates: int = 1000
    player_replicates: int = 200
    main_shards: int = 16
    ext_shards: int = 62


class SomeText:
    """Expected leaf: any non-empty string."""


class NoLabelAllowed:
    """Expected leaf that nothing satisfies: an estimable row with a pawn slope or value <= 0 must not be reported."""


# ---------------------------------------------------------------- files


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _no_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_no_constant)


class Source:
    """Reads the committed files, remembering each path read and every integrity problem found."""

    def __init__(self, root, settings):
        self.root = Path(root)
        self.settings = settings
        self.problems = []
        self.files = set()

    def path(self, rel):
        self.files.add(rel)
        return self.root / rel

    def require(self, ok, problem):
        if not ok:
            self.problems.append(problem)

    def manifest(self, rel, n_shards):
        lines = [json.loads(x) for x in self.path(rel).read_text(encoding="utf-8").splitlines() if x.strip()]
        shards = [x["shard"] for x in lines]
        self.require(len(shards) == n_shards and len(set(shards)) == n_shards, f"{rel}: shard lines")
        self.require(all(x["month"] == MONTH for x in lines), f"{rel}: month")
        return lines

    def fit_dir(self, fit, band):
        return f"{EXT}/replicates/{MONTH}/{fit}" if band in NEW_BANDS else f"data/replicates/{MONTH}/{fit}"

    def point(self, fit, band):
        """Coefficients {name: float} of the full-data fit; NaN where missing or not converged."""
        rel = f"{self.fit_dir(fit, band)}/point-band{band}.json"
        d = json.loads(self.path(rel).read_text(encoding="utf-8"))
        terms = BLITZ_TERMS if fit == "S2" else FULL_TERMS
        self.require((d["fit_id"], d["band"], d["month"]) == (fit, band, MONTH), f"{rel}: identity")
        self.require(sorted(d["names"]) == sorted(terms), f"{rel}: coefficient names")
        ok = d["converged"] is True
        self.require(ok, f"{rel}: point fit not converged")
        given = dict(zip(d["names"], d["params"], strict=True))
        return {t: np.float64(given[t]) if ok and given.get(t) is not None else np.float64("nan") for t in terms}

    def replicates(self, fit, band, n):
        """({name: float64 array indexed by replicate number}, fit-failed mask). Missing replicates are failures."""
        folder = self.fit_dir(fit, band)
        coef = {t: np.full(n, np.nan) for t in FULL_TERMS}
        seen = np.zeros(n, dtype=np.int64)
        converged = np.zeros(n, dtype=bool)
        for path in sorted((self.root / folder).glob(f"band{band}-r*.parquet")):
            rel = f"{folder}/{path.name}"
            table = pq.read_table(self.path(rel))
            r = table["replicate"].to_numpy()
            span = re.fullmatch(rf"band{band}-r(\d+)-(\d+)\.parquet", path.name)
            named = span and np.array_equal(np.sort(r), np.arange(int(span[1]), int(span[2]) + 1))
            self.require(bool(named), f"{rel}: replicate numbers differ from the file name")
            if r.size == 0 or r.min() < 0 or r.max() >= n:
                self.problems.append(f"{rel}: replicate numbers out of range")
                continue
            np.add.at(seen, r, 1)
            converged[r] = table["converged"].to_numpy(zero_copy_only=False)
            for t in FULL_TERMS:
                coef[t][r] = table[t].to_numpy(zero_copy_only=False).astype(np.float64)
        self.require(bool((seen == 1).all()), f"{folder}: band {band} does not hold each replicate exactly once")
        failed = ~(converged & (seen == 1))
        for t in FULL_TERMS:
            coef[t][failed] = np.nan
        return coef, failed

    def seeds(self, fit):
        """The new fits' seed records name the main study's scheme and fit index."""
        rel = f"{EXT}/replicates/{MONTH}/{fit}/seeds.json"
        new = read_json(self.path(rel))
        main = read_json(self.path(f"data/replicates/{MONTH}/primary/seeds.json"))
        same = all(new.get(k) == main.get(k) for k in ("scheme_version", "bit_generator", "seed_sequence", "month_int"))
        self.require(same and new.get("fit_index") == FIT_INDEX[fit] and new.get("fit_id") == fit, f"{rel}: scheme")

    def rows(self, folder, manifest, bands):
        """{band: Rows} for the bands, joined across the shards of the manifest, checked against its counts."""
        parts = {b: [] for b in bands}
        for line in manifest:
            name = f"shard-{line['shard']:05d}.parquet"
            games = _columns(self.path(folder.format("games") + "/" + name))
            pos = _columns(self.path(folder.format("positions") + "/" + name))
            order = np.argsort(games["game"], kind="stable")
            games = {k: v[order] for k, v in games.items()}
            ids = games["game"]
            self.require(bool((np.diff(ids) > 0).all()), f"{name}: duplicate game in {folder}")
            at = np.minimum(np.searchsorted(ids, pos["game"]), len(ids) - 1)
            self.require(bool((ids[at] == pos["game"]).all()), f"{name}: position without a game in {folder}")
            for b in bands:
                g = games["band"] == b
                p = g[at]
                parts[b].append(({k: v[g] for k, v in games.items()}, {k: v[p] for k, v in pos.items()}))
                counted = (int(g.sum()), int(p.sum()))
                stated = (line["games_per_band"][str(b)], line["positions_per_band"][str(b)])
                self.require(counted == stated, f"{name}: rows differ from the manifest of {folder}, band {b}")
        out = {}
        for b in bands:
            out[b] = Rows(*({k: np.concatenate([part[i][k] for part in parts[b]]) for k in parts[b][0][i]} for i in (0, 1)))
            self.require(not np.isnan(out[b].positions["clock"]).any(), f"band {b}: position without a clock")
        return out


def _columns(path):
    table = pq.read_table(path)
    # Main-study player columns are null outside the top band and are not used here.
    keep = [c for c in table.column_names if not (c.endswith("_player") and table[c].null_count)]
    return {c: table[c].to_numpy(zero_copy_only=False) for c in keep}


# ---------------------------------------------------------------- rows


class Rows:
    """One sample: its games, and its positions with the game's result, class and the imbalance patterns."""

    def __init__(self, games, positions):
        order = np.argsort(games["game"], kind="stable")
        self.games = {k: v[order] for k, v in games.items()}
        self.positions = positions
        self.at = np.searchsorted(self.games["game"], positions["game"])  # row of each position's game
        d = {k: positions[f"d{k}"].astype(np.int64) for k in PIECES}
        minors = d["N"] + d["B"]
        self.net = d["P"] + 3 * minors + 5 * d["R"] + 9 * d["Q"]

        def either(test):
            return test(1) | test(-1)

        self.shows = {
            "bishop_pair": positions["BP"] != 0,
            "exchange": either(lambda s: (d["Q"] == 0) & (d["R"] == s) & (minors == -s)),
            "minors_vs_rook": either(lambda s: (d["Q"] == 0) & (d["R"] == -s) & (minors == 2 * s)),
            "queen_vs_rooks": either(lambda s: (d["Q"] == s) & (d["R"] == -2 * s) & (minors == 0)),
        }

    def subset(self, games_mask, positions_mask):
        return Rows(
            {k: v[games_mask] for k, v in self.games.items()},
            {k: v[positions_mask] for k, v in self.positions.items()},
        )

    def blitz(self):
        """S2: blitz games, those without a position included."""
        g = self.games["cls"] == 0
        return self.subset(g, g[self.at])

    def near_balanced(self):
        """S3: positions with |Net| <= 3 and no promoted piece, and the games that have one."""
        p = (np.abs(self.net) <= 3) & ~self.positions["promoted"].astype(bool)
        g = np.zeros(len(self.games["game"]), dtype=bool)
        g[self.at[p]] = True
        return self.subset(g, p)

    def counts(self):
        return {
            "games": len(self.games["game"]),
            "games_with_position": len(np.unique(self.at)),
            "positions": len(self.at),
        }

    def sparse(self):
        """Spec 6.1: at least 300 games show the pattern, a White win and a Black win among them."""
        out = {}
        for name, shown in self.shows.items():
            results = self.games["result"][np.unique(self.at[shown])]
            white, black = bool((results == 1).any()), bool((results == 0).any())
            n = len(results)
            out[name] = {
                "n_games": n,
                "white_win": white,
                "black_win": black,
                "sufficient": n >= MIN_PATTERN_GAMES and white and black,
            }
        return out

    def players(self):
        white, black = self.games["white_player"], self.games["black_player"]
        ids, games_played = np.unique(np.concatenate([white, black]), return_counts=True)
        top = top_ten_games(white, black, ids, games_played)
        n = len(white)
        return {"players": len(ids), "games": n, "top10_games": top, "top10_share": top / n}

    def describe(self, band, shards):
        result = self.games["result"].astype(np.float64)
        seen = np.unique(self.at)
        cls = self.games["cls"]
        phase = self.positions["phase"]
        by_class = ("blitz", "rapid")
        return {
            "month": MONTH,
            "band": band,
            "shards": sorted(shards),
            "games": len(result),
            "games_with_positions": len(seen),
            "positions": len(self.at),
            "positions_null_clock": 0,  # Source.rows reports any null clock as a problem
            "positions_excluded_null_clock": 0,
            "positions_anchor": int(self.positions["anchor"].sum()),
            "draw_rate": float((result == 0.5).mean()),
            "draw_rate_games_with_positions": float((result[seen] == 0.5).mean()),
            "white_score": float(result.mean()),
            "games_by_class": {n: int((cls == i).sum()) for i, n in enumerate(by_class)},
            "positions_by_class": {n: int((cls[self.at] == i).sum()) for i, n in enumerate(by_class)},
            "positions_by_phase": {n: int((phase == i).sum()) for i, n in enumerate(("heavy", "mid", "light"))},
            "positions_by_pattern": {n: int(s.sum()) for n, s in self.shows.items()},
            "games_by_pattern": {n: len(np.unique(self.at[s])) for n, s in self.shows.items()},
        }


def top_ten_games(white, black, ids, games_played):
    """Games in which at least one of the ten accounts with the most selected games played (Changes item 1).

    A game between two of them counts once; ties go to the lower player number.
    """
    top = ids[np.lexsort((ids, -games_played))[:10]]
    return int((np.isin(white, top) | np.isin(black, top)).sum())


# ---------------------------------------------------------------- estimates


def derive(c, mix):
    """The 20 reported quantities of spec 6.1 from coefficients (scalars or arrays) at the reference mix."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        b = {}
        for k in PIECES:
            b[k] = c[f"d{k}"] + mix["wM"] * c[f"d{k}_M"] + mix["wL"] * c[f"d{k}_L"]
            if f"d{k}_R" in c:  # absent from the blitz-only fit
                b[k] = b[k] + mix["wR"] * c[f"d{k}_R"]
        pawn = b["P"]
        gamma = dict(zip(PATTERNS, (c["BP"], c["EXCH"], c["MvR"], c["QvRR"]), strict=True))
        additive = {
            "bishop_pair": 0.0,
            "exchange": b["R"] - (b["N"] + b["B"]) / 2,
            "minors_vs_rook": b["N"] + b["B"] - b["R"],
            "queen_vs_rooks": b["Q"] - 2 * b["R"],
        }
        q = {f"B_{k}": b[k] for k in PIECES}
        q |= {f"v_{k}": b[k] / pawn for k in PIECES[1:]}
        q |= {f"imb_{p}": (additive[p] + gamma[p]) / pawn for p in PATTERNS}
        q |= {f"dep_{p}": gamma[p] / pawn for p in PATTERNS}
        q |= {f"ratio_{k}_N": b[k] / b["N"] for k in ("B", "R", "Q")}
    return q


def average(coefs, shares):
    """Coefficients averaged with the shares; a NaN in any band is a NaN in the average."""
    return {t: sum(shares[b] * coefs[b][t] for b in shares) for t in FULL_TERMS}


def wide_draws(coefs, shares, mix):
    """Replicate quantities of a wide category; NaN where the quantity is not finite in any one band (section 2)."""
    out = derive(average(coefs, shares), mix)
    for c in coefs.values():
        for q, x in derive(c, mix).items():
            out[q] = np.where(np.isfinite(x), out[q], np.nan)
    return out


def finite(x):
    return float(x) if np.isfinite(x) else None


def record(point, draws, insufficient=False):
    """Point and percentile 95% interval over the replicates that did not fail (spec 6.4).

    Without a finite point, because the full-data fit failed or lacks a coefficient, there is no interval either.
    The failure counts still describe the replicates.
    """
    n = len(draws)
    good = draws[np.isfinite(draws)]
    failed = n if insufficient else n - len(good)
    available = bool(np.isfinite(point)) and failed / n <= MAX_FAILED_SHARE
    lo, hi = np.percentile(good, [2.5, 97.5], method="linear") if available else (np.nan, np.nan)
    return {
        "point": None if insufficient else finite(point),
        "insufficient_data": insufficient,
        "interval": {
            "lo": finite(lo),
            "hi": finite(hi),
            "available": available,
            "replicates": n,
            "failed": failed,
            "share_failed": failed / n,
            "unavailable_reason": None if available else SomeText,
        },
    }


def lacking(sparse):
    """Quantities that are insufficient data given a sample's sparse patterns."""
    return {f"{kind}_{p}" for p in PATTERNS if not sparse[p]["sufficient"] for kind in ("imb", "dep")}


def records(point, draws, insufficient):
    return {q: record(point[q], draws[q], q in insufficient) for q in QUANTITIES}


def width(rec):
    i = rec["interval"]
    return i["hi"] - i["lo"] if i["available"] else None


def estimable(quantities):
    i = quantities["B_P"]["interval"]
    return not (i["available"] and i["lo"] <= 0 <= i["hi"])


def display(quantities):
    """Relative half-width and label of the four piece values (spec section 5 and Changes item 1).

    With a pawn slope <= 0 a positive ratio would mean a negative piece slope, so no label is accepted there either.
    """
    out = {}
    row_ok = estimable(quantities)
    pawn = quantities["B_P"]["point"]
    for q in VALUES:
        point, w = quantities[q]["point"], width(quantities[q])
        half = None if w is None or not point else w / 2 / point
        if not row_ok:
            label = "not estimable"
        elif any(x is not None and x <= 0 for x in (pawn, point)):
            label = NoLabelAllowed
        elif half is None or half > 0.25:
            label = "too uncertain"
        else:
            label = "value and interval" if half <= 0.10 else "indicative"
        out[q] = {"relative_half_width": half, "label": label}
    return out


# ---------------------------------------------------------------- the expected report


def band_estimates(src, band, mix, sparse):
    """Point and replicate coefficients of a 200-point band's primary fit, and the records made from them."""
    n = src.settings.game_replicates
    point = src.point("primary", band)
    draws, _ = src.replicates("primary", band, n)
    return {
        "point": point,
        "draws": draws,
        "quantities": records(derive(point, mix), derive(draws, mix), lacking(sparse)),
        "coefficients": {t: record(point[t], draws[t]) for t in FULL_TERMS},
    }


def eligible_games(manifest, bands):
    """Eligible games per band over the manifest's shards, both classes together."""
    out = dict.fromkeys(bands, 0)
    for line in manifest:
        for cell in line["filters_band_class"]:
            if cell["band"] in out:
                out[cell["band"]] += cell["eligible"]
    return out


def category(spec, est, rows, eligible, mix):
    ident, label, kind, bands = spec
    counts = [rows[b].counts() for b in bands]
    out = {"id": ident, "label": label, "kind": kind, "bands": list(bands), "shares": {}, "eligible_games": {}}
    out |= {k: sum(c[k] for c in counts) for k in ("games", "games_with_position", "positions")}
    if kind == "empty":
        return out | {"estimable": None, "quantities": None, "display": None}
    if kind == "combined":
        total = sum(eligible[b] for b in bands)
        shares = {b: eligible[b] / total for b in bands}
        out["eligible_games"] = {str(b): eligible[b] for b in bands}
        insufficient = set().union(*(lacking(rows[b].sparse()) for b in bands))
        point = derive(average({b: est[b]["point"] for b in bands}, shares), mix)
        draws = wide_draws({b: est[b]["draws"] for b in bands}, shares, mix)
        quantities = records(point, draws, insufficient)
    else:
        shares = {bands[0]: 1.0}
        quantities = est[bands[0]]["quantities"]
    out["shares"] = {str(b): s for b, s in shares.items()}
    return out | {"estimable": estimable(quantities), "quantities": quantities, "display": display(quantities)}


def point_only(src, fit, band, sample, mix):
    sparse = sample.sparse()
    q = derive(src.point(fit, band), mix)
    gone = lacking(sparse)
    return sample.counts() | {
        "sparse": sparse,
        "quantities": {k: None if k in gone else finite(q[k]) for k in QUANTITIES},
    }


def by_player(src, band, est, sparse, mix):
    n = src.settings.player_replicates
    draws, failed = src.replicates("S7", band, n)
    recs = records(derive(est["point"], mix), derive(draws, mix), lacking(sparse))
    ratios = {}
    for q in QUANTITIES:
        own, game = width(recs[q]), width(est["quantities"][q])
        ratios[q] = own / game if own is not None and game else None
    return {
        "replicates": n,
        "failed": int(failed.sum()),
        "quantities": recs,
        "width_ratio_to_game_bootstrap": ratios,
    }


def expected_report(src):
    """(expected report without its metadata, estimates per 200-point band)."""
    main_manifest = src.manifest(f"manifests/{MONTH}.jsonl", src.settings.main_shards)
    ext_manifest = src.manifest(f"{EXT}/manifest.jsonl", src.settings.ext_shards)
    mix_file = read_json(src.path(MIX_PATH))
    src.require(mix_file["month"] == MONTH and mix_file["role"] == "main", f"{MIX_PATH}: identity")
    mix = {k: mix_file[k] for k in ("wR", "wM", "wL")}
    rows = src.rows(EXT + "/{}", ext_manifest, NEW_BANDS)
    rows |= src.rows("data/{}/" + MONTH, main_manifest, MAIN_BANDS)
    for fit in FIT_INDEX:
        src.seeds(fit)

    bands = (*NEW_BANDS, *MAIN_BANDS)
    sparse = {b: rows[b].sparse() for b in bands}
    est = {b: band_estimates(src, b, mix, sparse[b]) for b in bands}
    eligible = eligible_games(main_manifest, MAIN_BANDS)

    low, main = (derive(est[b]["draws"], mix) for b in (101, 0))
    low_point, main_point = (derive(est[b]["point"], mix) for b in (101, 0))
    shards = [line["shard"] for line in ext_manifest]
    return {
        "schema_version": 1,
        "standing": STANDING,
        "month": MONTH,
        "reference_mix": mix | {"sha256": sha256(src.path(MIX_PATH))},
        "categories": [category(spec, est, rows, eligible, mix) for spec in CATEGORIES],
        "bands_200": [
            {"band": b, "label": BAND_LABELS[b], "sparse": sparse[b]}
            | rows[b].counts()
            | {k: est[b][k] for k in ("quantities", "coefficients")}
            for b in bands
        ],
        "difference_600_799_minus_800_999": {
            q: record(low_point[q] - main_point[q], low[q] - main[q]) for q in VALUES
        },
        "sensitivities": {
            "L1": {"bands": {str(b): point_only(src, "S3", b, rows[b].near_balanced(), mix) for b in NEW_BANDS}},
            "L2": {"bands": {"101": point_only(src, "S2", 101, rows[101].blitz(), mix)}},
            "L3": {"bands": {str(b): by_player(src, b, est[b], sparse[b], mix) for b in NEW_BANDS}},
        },
        "players": {str(b): rows[b].players() for b in NEW_BANDS},
        "descriptives": {str(b): rows[b].describe(b, shards) for b in NEW_BANDS},
    }, est


# ---------------------------------------------------------------- comparison


def leaves(node, prefix=""):
    """{path: leaf}; an empty container is a leaf."""
    if isinstance(node, dict) and node:
        items = node.items()
    elif isinstance(node, list) and node:
        items = enumerate(node)
    else:
        return {prefix: node}
    out = {}
    for key, value in items:
        out |= leaves(value, f"{prefix}/{key}" if prefix else str(key))
    return out


def same(want, got):
    if want is NoLabelAllowed:
        return False
    if want is SomeText:
        return isinstance(got, str) and bool(got.strip())
    if isinstance(want, float):
        number = isinstance(got, (int, float)) and not isinstance(got, bool)
        return number and math.isclose(want, got, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return type(want) is type(got) and want == got


def matches(pattern, path):
    steps, parts = pattern.split("/"), path.split("/")
    if steps[-1] == "**":
        steps.pop()
        parts = parts[: len(steps)]
    return len(steps) == len(parts) and all(s in ("*", p) for s, p in zip(steps, parts, strict=True))


def compare(expected, report):
    """Paths that differ, that nothing accounts for, and that are absent; inputs are checked separately."""
    want = leaves(expected)
    got = {p: v for p, v in leaves(report).items() if p.split("/")[0] != "inputs"}
    metadata = {p for p in got if p not in want and any(matches(n, p) for n in NOT_COMPARED)}
    absent = [n for n in NOT_COMPARED if not n.startswith("descriptives/") and not any(matches(n, p) for p in metadata)]
    return {
        "compared": len(want.keys() & got.keys()),
        "mismatches": [p for p in want if p in got and not same(want[p], got[p])],
        "unmapped": sorted(got.keys() - want.keys() - metadata),
        "missing": [p for p in want if p not in got] + absent,
    }


def compare_inputs(src, inputs):
    """Every listed digest must be that of the file; files read here but not listed are returned for information."""
    if not isinstance(inputs, dict) or not inputs:
        return {"compared": 0, "mismatches": [], "missing": ["inputs"]}, []
    bad = [p for p, digest in inputs.items() if not (src.root / p).is_file() or sha256(src.root / p) != digest]
    needed = (f"manifests/{MONTH}.jsonl", MIX_PATH, f"{EXT}/manifest.jsonl")
    result = {
        "compared": len(inputs),
        "mismatches": [f"inputs/{p}" for p in bad],
        "missing": [f"inputs/{p}" for p in needed if p not in inputs],
    }
    return result, sorted(src.files - inputs.keys())


def compare_main_report(src, est, bands=MAIN_BANDS):
    """The recomputed main bands against the main study's own report, which carries extra leaves."""
    main = read_json(src.path(MAIN_REPORT))["primary"][MONTH]["bands"]
    want = {str(b): {k: est[b][k] for k in ("quantities", "coefficients")} for b in bands}
    want, got = leaves(want), leaves(main)
    name = f"{MAIN_REPORT}:primary/{MONTH}/bands/"
    return {
        "compared": len(want.keys() & got.keys()),
        "mismatches": [name + p for p in want if p in got and not same(want[p], got[p])],
        "missing": [name + p for p in want if p not in got],
    }


def check(root, settings=Settings(), report_path=None):
    report_path = Path(report_path or Path(root) / EXT / "report.json")
    report = read_json(report_path)
    src = Source(root, settings)
    expected, est = expected_report(src)
    inputs, unlisted = compare_inputs(src, report.get("inputs"))
    parts = [compare(expected, report), inputs, compare_main_report(src, est)]
    result = {
        "compared": sum(p["compared"] for p in parts),
        "mismatches": sorted(x for p in parts for x in p["mismatches"]),
        "unmapped": parts[0]["unmapped"],
        "missing": sorted(x for p in parts for x in p["missing"]),
        "integrity": src.problems,
        "inputs_read_but_not_listed": [p for p in unlisted if p != MAIN_REPORT],
        "not_compared": [{"pattern": k, "reason": v} for k, v in (NOT_COMPARED | PARTLY_COMPARED).items()],
        "report_sha256": sha256(report_path),
    }
    result["ok"] = not any(result[k] for k in ("mismatches", "unmapped", "missing", "integrity"))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default=None, help=f"default: <root>/{EXT}/report-check.json")
    args = parser.parse_args(argv)
    if not (Path(args.root) / EXT / "report.json").is_file():
        print(f"no {EXT}/report.json under the root", file=sys.stderr)
        return 2
    try:
        result = check(args.root)
    except (ValueError, KeyError, OSError):
        # The message could hold a value, so only the kind of error is printed.
        kind = sys.exc_info()[0].__name__
        print(f"cannot recompute: {kind} while reading the committed files or the report", file=sys.stderr)
        return 2
    out = Path(args.out or Path(args.root) / EXT / "report-check.json")
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ok: {result['ok']}; leaves compared: {result['compared']}")
    for key in ("mismatches", "unmapped", "missing", "integrity"):
        print(f"{key}: {len(result[key])}")
        for path in result[key][:50]:
            print(f"  {path}")
    print(f"inputs read but not listed in the report: {len(result['inputs_read_but_not_listed'])}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
