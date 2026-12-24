"""Report of the extension: every number of ``extension/low-ratings/report.json``.

``build`` refuses unless spec checks 1 to 4 passed for the current code
(``modelcheck.require_passed``), the working tree is clean, every point fit converged and every
replicate set is complete.
It reads committed files only and fits nothing: the new bands' fits and replicates from
``extension/low-ratings/replicates/``, the main bands' replicates from ``data/replicates/``, and
the main bands' own results from ``reports/report.json``, which are copied, not recomputed.

Rules (docs/spec-low-ratings.md): wide categories in section 2 (``combine``), intervals and the
display rule in section 5, sensitivities and the 600-799 minus 800-999 difference in section 6.
Intervals, failures and "insufficient data" follow the main study's report functions.

Usage: uv run python -m piecevalue_ext.report build [--allow-dirty --out PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from piecevalue import bootstrap as BS
from piecevalue import model as M
from piecevalue import report as R
from piecevalue import sensitivity as SN
from piecevalue.extract import code_commit
from piecevalue_ext import combine, common, load, modelcheck

SCHEMA_VERSION = 1
STANDING = "exploratory, one month, not replicated"
LICENCE = "Reports and figures CC BY 4.0; code GPL-3.0-only; derived data CC0."
LIMITS = (
    "All limits of docs/spec.md section 10 apply.",
    "Exploratory, one month, no replication.",
    "400-599 has about a fifth of the games of the other bands. It includes players held at "
    "Lichess's lowest rating, whose real strength may be lower.",
    "Lichess ratings are not FIDE or Chess.com ratings. A 600 on one site is not a 600 on "
    "another.",
    "A value in pawns is a ratio to the pawn's own effect, which was smallest in the main "
    "study's lowest band. A high queen value at low ratings means that a pawn decides little, "
    "not that a queen is stronger.",
)
PIECE_VALUES = ("v_N", "v_B", "v_R", "v_Q")
BAND_LABELS = {**{b.id: b.label for b in common.LOW_BANDS}, **R.BAND_LABELS}
# (id, kind, bands) in table order; the label is the id except for the first row.
CATEGORIES = (
    ("under-400", "empty", ()),
    ("400-599", "new", (100,)),
    ("600-799", "new", (101,)),
    ("800-999", "main", (0,)),
    *((name, "combined", bands) for name, bands in combine.WIDE_CATEGORIES.items()),
)
SENSITIVITY_POINTS = {
    "L1": ("S3", (100, 101), "near-balanced positions only: abs(Net) <= 3 and no promoted pieces"),
    "L2": ("S2", (101,), "blitz games only, no class terms; values at Class = blitz, reference "
                         "phase mix"),
}
L3_WHAT = ("bootstrap by player; ratio of its interval width to the width of the game "
           "bootstrap's interval")
VALUE_AND_INTERVAL, INDICATIVE = "value and interval", "indicative"
TOO_UNCERTAIN, NOT_ESTIMABLE = "too uncertain", "not estimable"
HALF_WIDTH_VALUE, HALF_WIDTH_INDICATIVE = 0.10, 0.25
TOP_PLAYERS = 10
MAIN_STUDY_OUTPUTS = ("data", "manifests", "reports")  # never written to


# --------------------------------------------------------------------------- records and rules


def public_record(rec: dict) -> dict:
    """The fields of a main-study value record that this report keeps."""
    iv = rec["interval"]
    return {"point": rec["point"], "insufficient_data": rec["insufficient_data"],
            "interval": {k: iv[k] for k in ("lo", "hi", "available", "replicates", "failed",
                                            "share_failed", "unavailable_reason")}}


def _public(records: dict) -> dict:
    return {name: public_record(rec) for name, rec in records.items()}


def quantity_records(bs: R.BandSet) -> dict:
    return _public(R._band_record(bs)["quantities"])


def estimable(quantities: dict) -> bool:
    """False if the pawn slope's interval includes zero (bounds inclusive)."""
    iv = quantities["B_P"]["interval"]
    return not (iv["available"] and iv["lo"] <= 0 <= iv["hi"])


def display(row: str, quantities: dict) -> dict:
    """Display label of each piece value (spec section 5), judged on unrounded numbers.

    Raises ``RuntimeError`` for a piece value of zero or less in an estimable row, which gets no
    label (spec Changes after approval, item 1), and likewise for a pawn slope of zero or less,
    whose ratios would have no meaning.
    """
    row_ok = estimable(quantities)
    pawn = quantities["B_P"]["point"]
    if row_ok and pawn is not None and pawn <= 0:
        raise RuntimeError(f"{row}: the pawn slope is zero or negative in an estimable row, so the "
                           "report is not written")
    out = {}
    for q in PIECE_VALUES:
        point, iv = quantities[q]["point"], quantities[q]["interval"]
        usable = point is not None and math.isfinite(point)
        if row_ok and usable and point <= 0:
            raise RuntimeError(f"{row}: {q} is zero or negative in an estimable row; the display "
                               "rule gives it no label, so the report is not written")
        rel = None
        if usable and point != 0 and iv["available"]:
            rel = (iv["hi"] - iv["lo"]) / 2 / point
        if not row_ok:
            label = NOT_ESTIMABLE
        elif rel is None or rel > HALF_WIDTH_INDICATIVE:
            label = TOO_UNCERTAIN
        else:
            label = VALUE_AND_INTERVAL if rel <= HALF_WIDTH_VALUE else INDICATIVE
        out[q] = {"relative_half_width": rel, "label": label}
    return out


def difference_record(hi: R.BandQ, lo: R.BandQ) -> dict:
    """hi - lo with replicates matched by number; a replicate fails if it did so in either."""
    d = R.band_difference(hi, lo)
    if not d["run"]:
        n = int(hi.reps.size)
        iv = {"lo": None, "hi": None, "available": False, "replicates": n, "failed": n,
              "share_failed": 1.0, "unavailable_reason": d["reason"]}
        return {"point": None, "insufficient_data": hi.insufficient or lo.insufficient,
                "interval": iv}
    reason = None if d["interval"]["available"] else "more than 1% of replicates failed"
    return public_record({"point": d["point"], "insufficient_data": False,
                          "interval": {**d["interval"], "unavailable_reason": reason}})


def width_ratio(player: dict, game: dict) -> float | None:
    """Width of the by-player interval over the by-game interval's, as the main study's S7."""
    a, b = player["interval"], game["interval"]
    if not (a["available"] and b["available"] and b["hi"] > b["lo"]):
        return None
    return (a["hi"] - a["lo"]) / (b["hi"] - b["lo"])


def top10_games(white: np.ndarray, black: np.ndarray) -> int:
    """Games in which at least one of the ten players with the most games played.

    A game between two of them counts once; ties go to the lower player number (spec Changes
    after approval, item 1).
    """
    players, games = np.unique(np.concatenate([white, black]), return_counts=True)
    top = players[np.lexsort((players, -games))[:TOP_PLAYERS]]
    return int((np.isin(white, top) | np.isin(black, top)).sum())


# --------------------------------------------------------------------------- inputs


class Inputs:
    """Reads fits and replicates, refuses unusable ones and records each file's SHA-256."""

    def __init__(self, root: Path, allow_dirty: bool):
        self.root = root
        self.allow_dirty = allow_dirty
        self.sha256: dict[str, str] = {}
        self.mix = M.load_reference_mix(root)
        self.add(root / M.REFERENCE_MIX_PATH)

    def add(self, path: Path) -> Path:
        self.sha256[path.relative_to(self.root).as_posix()] = common.sha256_file(path)
        return path

    def _dir(self, band: int) -> Path:
        if band in common.LOW_BAND_IDS:
            return common.ext_dir(self.root) / "replicates"
        return self.root / "data" / "replicates"

    def point(self, fit_id: str, band: int) -> dict:
        rep_dir = self._dir(band)
        point = R.load_point(rep_dir, common.MONTH, fit_id, band)
        if point is None:
            raise RuntimeError(f"{fit_id} band {band}: point file missing")
        if (point.get("code") or {}).get("dirty") is not False and not self.allow_dirty:
            raise RuntimeError(f"{fit_id} band {band}: fitted from a dirty or unknown tree")
        if point.get("converged") is not True:
            raise RuntimeError(f"{fit_id} band {band}: the point fit did not converge")
        self.add(BS.fit_dir(rep_dir, common.MONTH, fit_id) / BS.point_name(band))
        return point

    def replicates(self, fit_id: str, band: int) -> BS.Replicates:
        rep_dir, n = self._dir(band), SN.get_spec(fit_id).n_resamples
        reps = R.load_reps(rep_dir, common.MONTH, fit_id, band, n)
        if reps is None or not reps.complete:
            raise RuntimeError(f"{fit_id} band {band}: replicate set missing or incomplete")
        for f in reps.files:
            self.add(Path(f))
        return reps


def player_counts(inputs: Inputs, band: int) -> dict:
    """Distinct players and the ten most active accounts' games; identifies no one."""
    white, black = [], []
    for games_file, _ in load.shard_files(inputs.root, band).values():
        with pq.ParquetFile(inputs.add(games_file)) as f:
            t: pa.Table = f.read(columns=["band", "white_player", "black_player"])
        keep = t["band"].to_numpy() == band
        white.append(t["white_player"].to_numpy()[keep])
        black.append(t["black_player"].to_numpy()[keep])
    white, black = np.concatenate(white), np.concatenate(black)
    top = top10_games(white, black)
    return {"players": int(np.unique(np.concatenate([white, black])).size),
            "games": int(white.size), "top10_games": top, "top10_share": top / white.size}


def _sizes(describe: dict) -> dict:
    return {"games": describe["games"], "games_with_position": describe["games_with_positions"],
            "positions": describe["positions"]}


# --------------------------------------------------------------------------- assembly


def _band_entry(band: int, sizes: dict, record: dict) -> dict:
    """One 200-point band, from a main-study band record or one built in the same way."""
    return {"band": band, "label": BAND_LABELS[band], **sizes,
            "quantities": _public(record["quantities"]),
            "coefficients": _public(record["coefficients"]), "sparse": record["sparse"]}


def _category(name: str, kind: str, bands: tuple, sizes: list[dict], quantities: dict | None,
              weights: dict, eligible: dict) -> dict:
    empty = kind == "empty"
    return {
        "id": name, "label": "Under 400" if empty else name, "kind": kind, "bands": list(bands),
        "shares": weights, "eligible_games": eligible,
        **{k: sum(s[k] for s in sizes) for k in ("games", "games_with_position", "positions")},
        "estimable": None if empty else estimable(quantities), "quantities": quantities,
        "display": None if empty else display(name, quantities),
    }


def _point_sensitivity(inputs: Inputs, fit_id: str, band: int) -> dict:
    point = inputs.point(fit_id, band)
    rec = R._band_record(R.band_quantities(point, None, inputs.mix, 0))
    return {**_sizes(point["counts"]["describe_band"]), "sparse": rec["sparse"],
            "quantities": {q: v["point"] for q, v in rec["quantities"].items()}}


def _player_sensitivity(inputs: Inputs, band: int, primary_point: dict, primary: dict) -> dict:
    point, reps = inputs.point("S7", band), inputs.replicates("S7", band)
    if point["fingerprint"] != primary_point["fingerprint"]:
        raise RuntimeError(f"S7 band {band}: not the data of the primary fit")
    bs = R.band_quantities(point, reps, inputs.mix, reps.n_expected)
    quantities = quantity_records(bs)
    return {"replicates": bs.n_expected, "failed": int((~bs.conv).sum()),
            "quantities": quantities,
            "width_ratio_to_game_bootstrap": {q: width_ratio(rec, primary[q])
                                              for q, rec in quantities.items()}}


def build_report(root, allow_dirty: bool = False) -> dict:
    """Assemble the report. Raises ``RuntimeError`` where the module docstring says it refuses."""
    root = common.plain_path(root)
    modelcheck.require_passed(root)
    commit = code_commit()
    if commit["dirty"] is not False and not allow_dirty:
        raise RuntimeError("working tree is dirty or its state is unknown; commit first or pass "
                           "--allow-dirty")
    inputs = Inputs(root, allow_dirty)
    inputs.add(modelcheck.path(root))
    main = json.loads(inputs.add(root / "reports" / "report.json").read_text())
    main_records = main["primary"][common.MONTH]["bands"]
    if main["reference_mix"]["sha256"] != inputs.mix["sha256"]:
        raise RuntimeError("reports/report.json used another reference mix")

    low, main_bands = common.LOW_BAND_IDS, common.MAIN_BAND_IDS
    points = {b: inputs.point("primary", b) for b in (*low, *main_bands)}
    reps = {b: inputs.replicates("primary", b) for b in points}
    n = SN.get_spec("primary").n_resamples

    sets = {b: R.band_quantities(points[b], reps[b], inputs.mix, n) for b in (*low, 0)}
    describe = {b: points[b]["counts"]["describe_band"] for b in low}
    sizes = {b: _sizes(describe[b]) for b in low}
    sizes |= {b: _sizes(main["descriptives"][common.MONTH][str(b)]) for b in main_bands}
    bands_200 = [_band_entry(b, sizes[b], R._band_record(sets[b])) for b in low]
    bands_200 += [_band_entry(b, sizes[b], main_records[str(b)]) for b in main_bands]
    single = {e["band"]: e["quantities"] for e in bands_200}

    eligible = combine.eligible_games(root)
    inputs.add(combine.main_manifest_path(root))
    categories = []
    for name, kind, bands in CATEGORIES:
        weights, counted, quantities = {b: 1.0 for b in bands}, {}, None
        if kind == "combined":
            weights, counted = combine.shares(eligible, bands), {b: eligible[b] for b in bands}
            quantities = quantity_records(combine.combine_bands(points, reps, weights,
                                                                inputs.mix, n))
        elif bands:
            quantities = single[bands[0]]
        categories.append(_category(name, kind, bands, [sizes[b] for b in bands], quantities,
                                    weights, counted))

    sensitivities = {
        name: {"what": what, "bands": {b: _point_sensitivity(inputs, fit_id, b) for b in bands}}
        for name, (fit_id, bands, what) in SENSITIVITY_POINTS.items()}
    sensitivities["L3"] = {"what": L3_WHAT, "bands": {
        b: _player_sensitivity(inputs, b, points[b], single[b]) for b in low}}

    inputs.add(common.manifest_path(root))
    players = {b: player_counts(inputs, b) for b in low}
    for b in low:
        if players[b]["games"] != sizes[b]["games"]:
            raise RuntimeError(f"band {b}: the games files and the fit hold different games")

    return {
        "schema_version": SCHEMA_VERSION, "standing": STANDING, "month": common.MONTH,
        "term": R.TERM, "units": R.UNITS, "licence": LICENCE, "limits": list(LIMITS),
        "code_commit": commit, "created_utc": R.resolve_created_utc(),
        "library_versions": R._versions(), "allow_dirty": bool(allow_dirty),
        "inputs": inputs.sha256,
        "reference_mix": {k: inputs.mix[k] for k in ("wR", "wM", "wL", "sha256")},
        "categories": categories,
        "bands_200": bands_200,
        "difference_600_799_minus_800_999": {
            q: difference_record(sets[101].q[q], sets[0].q[q]) for q in PIECE_VALUES},
        "sensitivities": sensitivities,
        "players": players,
        "descriptives": describe,
    }


def check_out(root, out: Path) -> None:
    """Refuse an output path inside the main study's directories."""
    for name in MAIN_STUDY_OUTPUTS:
        if out.resolve().is_relative_to((Path(root) / name).resolve()):
            raise RuntimeError(f"the output path is under {name}/, which belongs to the main study")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue_ext.report")
    b = ap.add_subparsers(dest="cmd", required=True).add_parser("build", help="write report.json")
    b.add_argument("--allow-dirty", action="store_true",
                   help="trial build from a dirty tree; needs --out")
    b.add_argument("--out", type=Path, default=None,
                   help="output file (default: extension/low-ratings/report.json)")
    b.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.allow_dirty and args.out is None:
        ap.error("--allow-dirty needs --out")
    out = args.out or common.ext_dir(args.root) / "report.json"
    try:
        check_out(args.root, out)
        data = R.dumps_report(build_report(args.root, args.allow_dirty))
        out.write_bytes(data)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(f"{out} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
