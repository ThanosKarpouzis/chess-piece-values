"""Tests for piecevalue_ext.report: the rules, and a report built from a synthetic tree."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from piecevalue import bootstrap as BS
from piecevalue import model as M
from piecevalue import report as R
from piecevalue_ext import check, common, modelcheck, report
from test_ext_combine import NAMES, N, coefficients, point, spread, write_manifest
from test_ext_load import games_table, positions_table, write

REPO = Path(__file__).resolve().parents[2]
MONTH = common.MONTH
HALF = 0.475 * 999  # half the distance between percentiles 2.5 and 97.5 of 0..999, in steps
PAWN = 0.2
KNIGHT = {100: 0.8, 101: 0.7, **{b: 0.5 + 0.02 * b for b in range(8)}}
STEP = 0.0001


# ------------------------------------------------------------------------------- display rule


def rec(value, lo=None, hi=None) -> dict:
    return {"point": value, "insufficient_data": False,
            "interval": {"lo": lo, "hi": hi, "available": lo is not None}}


def quantities(value=1000.0, lo=None, hi=None, pawn=(0.1, 0.3)) -> dict:
    return {"B_P": rec(0.2, *pawn), **{q: rec(value, lo, hi) for q in report.PIECE_VALUES}}


@pytest.mark.parametrize("half, label", [
    (50, "value and interval"), (100, "value and interval"), (100.001, "indicative"),
    (250, "indicative"), (250.001, "too uncertain"), (2000, "too uncertain")])
def test_display_boundaries(half, label):
    got = report.display("row", quantities(1000.0, 1000.0 - half, 1000.0 + half))
    assert set(got) == set(report.PIECE_VALUES)
    for v in got.values():
        assert v["label"] == label and v["relative_half_width"] == pytest.approx(half / 1000)


def test_half_width_is_half_the_width_of_an_asymmetric_interval():
    got = report.display("row", quantities(1000.0, 990.0, 1210.0))["v_N"]
    assert got == {"relative_half_width": 0.11, "label": "indicative"}


def test_no_interval_is_too_uncertain():
    got = report.display("row", quantities())["v_N"]
    assert got == {"relative_half_width": None, "label": "too uncertain"}


@pytest.mark.parametrize("pawn, ok", [((-0.1, 0.1), False), ((0.0, 0.1), False), ((-0.1, 0.0), False),
                                      ((1e-9, 0.1), True), ((None, None), True)])
def test_pawn_interval_with_zero_makes_the_row_not_estimable(pawn, ok):
    q = quantities(1000.0, 999.0, 1001.0, pawn)
    assert report.estimable(q) is ok
    labels = {v["label"] for v in report.display("row", q).values()}
    assert labels == {"value and interval" if ok else "not estimable"}


@pytest.mark.parametrize("value", [0.0, -3.0])
def test_zero_or_negative_value_in_an_estimable_row_is_an_error(value):
    q = quantities() | {"v_Q": rec(value, -4.0, 1.0)}
    with pytest.raises(RuntimeError, match="400-599: v_Q is zero or negative") as exc:
        report.display("400-599", q)
    assert "3" not in str(exc.value)  # the value itself is not shown
    q["B_P"] = rec(0.2, -0.1, 0.3)
    assert report.display("400-599", q)["v_Q"]["label"] == "not estimable"


@pytest.mark.parametrize("pawn", [0.0, -0.7])
def test_zero_or_negative_pawn_slope_in_an_estimable_row_is_an_error(pawn):
    q = quantities(1000.0, 999.0, 1001.0) | {"B_P": rec(pawn, -0.9, -0.5)}
    with pytest.raises(RuntimeError, match="600-799: the pawn slope is zero or negative") as exc:
        report.display("600-799", q)
    assert "0.7" not in str(exc.value)
    q["B_P"] = rec(pawn, -0.9, 0.1)
    assert report.display("600-799", q)["v_N"]["label"] == "not estimable"


# ------------------------------------------------------------------------------- other rules


def bandq(values, failed=(), at=None, insufficient=False) -> R.BandQ:
    values = np.asarray(values, dtype=float)
    mask = np.zeros(values.size, bool)
    mask[list(failed)] = True
    return R.BandQ(at if at is not None else float(values.mean()), values, mask, True, insufficient)


def test_difference_is_matched_by_replicate_number():
    noise = np.random.default_rng(1).normal(size=N)
    got = report.difference_record(bandq(5 + noise, at=5.0), bandq(3 + noise, at=3.0))
    assert got["point"] == 2.0
    assert (got["interval"]["lo"], got["interval"]["hi"]) == pytest.approx((2.0, 2.0))


@pytest.mark.parametrize("last, available", [(10, True), (11, False)])
def test_difference_fails_where_either_band_failed(last, available):
    got = report.difference_record(bandq(np.full(N, 5.0), range(5)),
                                   bandq(np.full(N, 6.0), range(5, last)))
    assert got["point"] == -1.0
    iv = got["interval"]
    assert (iv["failed"], iv["available"]) == (last, available)
    assert iv["unavailable_reason"] == (None if available else "more than 1% of replicates failed")


def test_difference_without_a_point():
    got = report.difference_record(bandq(np.full(N, 5.0), at=np.nan), bandq(np.full(N, 5.0)))
    assert got["point"] is None and not got["interval"]["available"]
    assert "not finite" in got["interval"]["unavailable_reason"]


def test_width_ratio():
    assert report.width_ratio(rec(1.0, 1.0, 4.0), rec(1.0, 0.0, 2.0)) == 1.5
    assert report.width_ratio(rec(1.0), rec(1.0, 0.0, 2.0)) is None
    assert report.width_ratio(rec(1.0, 1.0, 4.0), rec(1.0)) is None
    assert report.width_ratio(rec(1.0, 1.0, 4.0), rec(1.0, 2.0, 2.0)) is None


def test_top_ten_games():
    # players 0..9 play each other (45 games), 20 plays player 0 once, 30 and 31 play twice
    pairs = [(a, b) for a in range(10) for b in range(a)] + [(20, 0), (30, 31), (31, 30)]
    white, black = (np.array(x) for x in zip(*pairs))
    assert report.top10_games(white, black) == 46  # a game between two of them counts once


def test_top_ten_ties_go_to_the_lower_number():
    # 24 players with one game each: 0-10, 1-11, ..., 9-19, 20-21, 22-23. Players 0 to 9 are in
    # ten games; the ten highest numbers would be in eight.
    white, black = np.array([*range(10), 20, 22]), np.array([*range(10, 20), 21, 23])
    assert report.top10_games(white, black) == 10
    assert report.top10_games(black[::-1], white[::-1]) == 10


# ------------------------------------------------------------------------------- whole report


def params(band) -> np.ndarray:
    return coefficients(dP=PAWN, dN=KNIGHT[band], dB=0.6, dR=1.0, dQ=1.8, BP=0.1)


def write_fit(root, fit_id, band, values, n=None, insufficient=(), sizes=(4, 4, 8), names=NAMES,
              step=STEP):
    base = common.ext_dir(root) / "replicates" if band >= 100 else root / "data" / "replicates"
    d = BS.fit_dir(base, MONTH, fit_id)
    d.mkdir(parents=True, exist_ok=True)
    keep = [NAMES.index(c) for c in names]
    doc = point(values, insufficient) | {
        "names": list(names), "params": [float(values[j]) for j in keep],
        "code": {"commit": "abc", "dirty": False}, "fingerprint": {"X": band},
        "counts": {"describe_band": dict(zip(("games", "games_with_positions", "positions"), sizes))}}
    (d / BS.point_name(band)).write_text(json.dumps(doc))
    if n:
        rows = spread(values, "dN", step, n)
        fits = [SimpleNamespace(params=r, converged=True, iterations=5, error=None, zero_columns=(),
                                separation=False, sparse={}) for r in rows]
        for start in range(0, n, 200):
            ids = range(start, start + 200)
            (d / BS.batch_name(band, start, ids[-1])).write_bytes(
                BS.table_bytes(BS.batch_table(names, ids, fits[start:start + 200])))


@pytest.fixture(scope="module")
def built_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("report")
    (root / "manifests").mkdir()
    shutil.copy(REPO / M.REFERENCE_MIX_PATH, root / M.REFERENCE_MIX_PATH)
    write_manifest(root)
    mix = M.load_reference_mix(root)
    main = {"reference_mix": mix, "primary": {MONTH: {"bands": {}}}, "descriptives": {MONTH: {}}}
    for b in common.MAIN_BAND_IDS:
        few = ("queen_vs_rooks",) if b == 6 else ()
        write_fit(root, "primary", b, params(b), 1000, few)
        rep_dir = root / "data" / "replicates"
        bs = R.band_quantities(R.load_point(rep_dir, MONTH, "primary", b),
                               R.load_reps(rep_dir, MONTH, "primary", b, 1000), mix, 1000)
        main["primary"][MONTH]["bands"][str(b)] = R._band_record(bs)
        main["descriptives"][MONTH][str(b)] = {
            "games": 100 + b, "games_with_positions": 60 + b, "positions": 200 + b}
    # a mark that shows the band's numbers are copied from this file, not recomputed
    main["primary"][MONTH]["bands"]["0"]["quantities"]["v_R"]["point"] = 5.125
    (root / "reports").mkdir()
    (root / "reports" / "report.json").write_bytes(R.dumps_report(main))

    g = games_table(3, [100, 101, 101, 100, 101, 100, 100],
                    white=[7001, 0, 1, 7001, 2, 7002, 7001], black=[7002, 1, 2, 7003, 0, 7003, 7002])
    write(common.games_path(root, 3), g)
    write(common.positions_path(root, 3), positions_table(g["game"].to_pylist()))
    common.manifest_path(root).write_text(json.dumps({"shard": 3}) + "\n")
    for b, sizes in ((100, (4, 3, 8)), (101, (3, 3, 6))):
        few = ("queen_vs_rooks",) if b == 100 else ()
        write_fit(root, "primary", b, params(b), 1000, few, sizes)
        write_fit(root, "S7", b, params(b), 200, few, sizes, step=10 * STEP)
        write_fit(root, "S3", b, params(b) * 2, sizes=(2, 2, 3), insufficient=("exchange",))
    write_fit(root, "S2", 101, params(101), sizes=(1, 1, 2), names=M.design_columns(class_terms=False))

    for f in ("src/piecevalue/a.py", "src/piecevalue_ext/b.py", "uv.lock"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(f)
    modelcheck.path(root).write_text(json.dumps({
        "ok": True, "checks": {n: {"ok": True} for n in modelcheck.CHECK_NAMES},
        "code_commit": {"commit": "abc", "dirty": False},
        "source_sha256": modelcheck.source_digests(root)}))
    return root


@pytest.fixture
def clean(monkeypatch):
    """A clean tree; the gate's repeated file checks are tested with modelcheck."""
    monkeypatch.setattr(modelcheck, "check_extraction", lambda root: {"ok": True})
    monkeypatch.setattr(check, "check_main_study_untouched", lambda root: {"ok": True})
    monkeypatch.setattr(report, "code_commit", lambda: {"commit": "abc", "dirty": False})


@pytest.fixture
def root(built_tree, tmp_path, clean):
    return Path(shutil.copytree(built_tree, tmp_path / "tree"))


def cli(root, *args) -> int:
    return report.main(["build", "--root", str(root), *args])


def built(root) -> dict:
    assert cli(root) == 0
    return json.loads((common.ext_dir(root) / "report.json").read_text())


def test_report(root, capsys):
    doc = built(root)
    assert capsys.readouterr().out == f"{common.ext_dir(root) / 'report.json'} written\n"
    assert set(doc) == {
        "schema_version", "standing", "month", "term", "units", "licence", "limits", "code_commit",
        "created_utc", "library_versions", "allow_dirty", "inputs", "reference_mix", "categories",
        "bands_200", "difference_600_799_minus_800_999", "sensitivities", "players", "descriptives"}
    assert doc["standing"] == "exploratory, one month, not replicated" and len(doc["limits"]) == 5

    rows = {c["id"]: c for c in doc["categories"]}
    assert [c["label"] for c in doc["categories"]] == [
        "Under 400", "400-599", "600-799", "800-999", "1000-1399", "1400-1799", "1800+"]
    assert [c["kind"] for c in doc["categories"]] == ["empty", "new", "new", "main"] + ["combined"] * 3
    empty = rows["under-400"]
    assert (empty["games"], empty["shares"], empty["bands"]) == (0, {}, [])
    assert empty["quantities"] is empty["display"] is empty["estimable"] is None

    low = rows["400-599"]
    assert (low["games"], low["games_with_position"], low["positions"]) == (4, 3, 8)
    assert (low["shares"], low["eligible_games"]) == ({"100": 1.0}, {})
    v = low["quantities"]["v_N"]
    half = STEP * HALF / PAWN
    assert v["point"] == pytest.approx(0.8 / PAWN)
    assert (v["interval"]["lo"], v["interval"]["hi"]) == pytest.approx((4 - half, 4 + half), rel=1e-5)
    assert low["display"]["v_N"]["relative_half_width"] == pytest.approx(half / 4, rel=1e-4)
    assert low["display"]["v_N"]["label"] == "value and interval"
    assert low["quantities"]["imb_queen_vs_rooks"]["insufficient_data"] is True
    assert low["quantities"]["imb_queen_vs_rooks"]["point"] is None
    assert set(low["quantities"]) == set(M.DERIVED_NAMES)
    assert set(v) == {"point", "insufficient_data", "interval"}
    assert set(v["interval"]) == {"lo", "hi", "available", "replicates", "failed", "share_failed",
                                  "unavailable_reason"}

    assert rows["800-999"]["quantities"]["v_R"]["point"] == 5.125  # copied
    wide = rows["1000-1399"]
    assert wide["shares"] == {"1": 0.4, "2": 0.6}
    assert wide["eligible_games"] == {"1": 352, "2": 528}
    assert (wide["games"], wide["games_with_position"], wide["positions"]) == (203, 123, 403)
    # dN = .4 x .52 + .6 x .54 = .532
    assert wide["quantities"]["v_N"]["point"] == pytest.approx(0.532 / PAWN)
    assert rows["1800+"]["shares"] == pytest.approx({"5": 6 / 21, "6": 7 / 21, "7": 8 / 21})
    assert rows["1800+"]["quantities"]["dep_queen_vs_rooks"]["insufficient_data"] is True
    assert rows["1400-1799"]["quantities"]["dep_queen_vs_rooks"]["insufficient_data"] is False


def test_report_bands_differences_and_sensitivities(root):
    doc = built(root)
    assert [b["band"] for b in doc["bands_200"]] == [100, 101, *range(8)]
    assert [b["label"] for b in doc["bands_200"]][:4] == ["400-599", "600-799", "800-999", "1000-1199"]
    for b in doc["bands_200"]:
        assert set(b) == {"band", "label", "games", "games_with_position", "positions", "quantities",
                          "sparse", "coefficients"}
        assert set(b["coefficients"]) == set(NAMES)
        assert set(b["sparse"]["exchange"]) == {"n_games", "white_win", "black_win", "sufficient"}

    d = doc["difference_600_799_minus_800_999"]
    assert set(d) == {"v_N", "v_B", "v_R", "v_Q"}
    assert d["v_N"]["point"] == pytest.approx(1.0)  # (.7 - .5) / .2; the spreads cancel
    assert (d["v_N"]["interval"]["lo"], d["v_N"]["interval"]["hi"]) == pytest.approx((1, 1), abs=1e-5)

    s = doc["sensitivities"]
    assert {k: sorted(v["bands"]) for k, v in s.items()} == {
        "L1": ["100", "101"], "L2": ["101"], "L3": ["100", "101"]}
    l1 = s["L1"]["bands"]["100"]
    assert (l1["games"], l1["games_with_position"], l1["positions"]) == (2, 2, 3)
    assert l1["quantities"]["B_N"] == pytest.approx(1.6)
    assert l1["quantities"]["imb_exchange"] is None and not l1["sparse"]["exchange"]["sufficient"]
    assert s["L2"]["bands"]["101"]["quantities"]["v_N"] == pytest.approx(3.5)
    l3 = s["L3"]["bands"]["101"]
    assert (l3["replicates"], l3["failed"]) == (200, 0)
    # widths: 10 steps x .95 x 199 against 1 step x .95 x 999
    assert l3["width_ratio_to_game_bootstrap"]["v_N"] == pytest.approx(10 * 199 / 999, rel=1e-4)
    assert s["L3"]["bands"]["100"]["width_ratio_to_game_bootstrap"]["imb_queen_vs_rooks"] is None

    assert doc["players"] == {
        "100": {"players": 3, "games": 4, "top10_games": 4, "top10_share": 1.0},
        "101": {"players": 3, "games": 3, "top10_games": 3, "top10_share": 1.0}}
    assert doc["descriptives"]["100"]["games"] == 4


def test_no_player_number_and_every_input_recorded(root):
    path = common.ext_dir(root) / "report.json"
    doc = built(root)
    without_digests = json.dumps({k: v for k, v in doc.items() if k != "inputs"})
    assert not any(str(n) in without_digests for n in (7001, 7002, 7003))
    for rel, digest in doc["inputs"].items():
        assert common.sha256_file(root / rel) == digest
    # 6 single files, 8 main and 7 new point files, 50 primary and 2 S7 batches
    assert len(doc["inputs"]) == 6 + 8 + 7 + 50 + 2
    first = path.read_bytes()
    built(root)
    assert path.read_bytes() == first and first.endswith(b"}\n")


# ------------------------------------------------------------------------------- refusals


def refused(root, capsys, message, *args):
    assert cli(root, *args) == 2
    got = capsys.readouterr()
    assert message in got.err and got.out == ""
    assert not (common.ext_dir(root) / "report.json").exists()


def test_model_checks_come_first(root, capsys):
    (root / "src/piecevalue_ext/b.py").write_text("changed")
    shutil.rmtree(common.ext_dir(root) / "replicates")
    refused(root, capsys, "source files changed")
    modelcheck.path(root).unlink()
    refused(root, capsys, "model-check.json is missing")


@pytest.mark.parametrize("dirty", [True, None])
def test_dirty_tree_is_refused_unless_a_trial(root, capsys, monkeypatch, dirty, tmp_path):
    monkeypatch.setattr(report, "code_commit", lambda: {"commit": "abc", "dirty": dirty})
    refused(root, capsys, "dirty")
    with pytest.raises(SystemExit):
        cli(root, "--allow-dirty")  # never the committed file
    assert cli(root, "--allow-dirty", "--out", str(tmp_path / "trial.json")) == 0
    assert json.loads((tmp_path / "trial.json").read_text())["allow_dirty"] is True


@pytest.mark.parametrize("path", [
    "extension/low-ratings/replicates/2025-09/primary/band100-r0400-0599.parquet",
    "extension/low-ratings/replicates/2025-09/S7/band101-r0000-0199.parquet",
    "data/replicates/2025-09/primary/band7-r0800-0999.parquet"])
def test_incomplete_replicates_are_refused(root, capsys, path):
    (root / path).unlink()
    refused(root, capsys, "replicate set missing or incomplete")


@pytest.mark.parametrize("fit_id, band", [("primary", 101), ("S2", 101), ("S3", 100), ("S7", 100)])
def test_missing_point_file_is_refused(root, capsys, fit_id, band):
    (BS.fit_dir(common.ext_dir(root) / "replicates", MONTH, fit_id) / BS.point_name(band)).unlink()
    refused(root, capsys, f"{fit_id} band {band}: point file missing")


def edit_point(root, fit_id, band, **change):
    path = BS.fit_dir(common.ext_dir(root) / "replicates", MONTH, fit_id) / BS.point_name(band)
    path.write_text(json.dumps(json.loads(path.read_text()) | change))


def test_point_from_a_dirty_tree_is_refused(root, capsys):
    edit_point(root, "S3", 101, code={"commit": "abc", "dirty": True})
    refused(root, capsys, "dirty or unknown tree")


@pytest.mark.parametrize("fit_id, band", [("primary", 100), ("S7", 101), ("S2", 101), ("S3", 100)])
def test_point_fit_that_did_not_converge_is_refused(root, capsys, fit_id, band):
    edit_point(root, fit_id, band, converged=False)
    refused(root, capsys, f"{fit_id} band {band}: the point fit did not converge")


def test_main_report_with_another_reference_mix_is_refused(root, capsys):
    path = root / "reports" / "report.json"
    doc = json.loads(path.read_text())
    doc["reference_mix"]["sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    refused(root, capsys, "another reference mix")


@pytest.mark.parametrize("out", ["data/x.json", "manifests/x.json", "reports/report.json",
                                 "extension/../reports/x.json"])
def test_output_in_the_main_study_is_refused(root, capsys, out):
    before = (root / "reports" / "report.json").read_bytes()
    refused(root, capsys, "belongs to the main study", "--out", str(root / out))
    assert (root / "reports" / "report.json").read_bytes() == before
    assert not (root / "data" / "x.json").exists()


def test_player_bootstrap_of_other_data_is_refused(root, capsys):
    edit_point(root, "S7", 101, fingerprint={"X": "other"})
    refused(root, capsys, "not the data of the primary fit")


def test_negative_piece_value_writes_no_report(root, capsys):
    values = params(101)
    values[NAMES.index("dQ")] = -0.1
    edit_point(root, "primary", 101, params=values.tolist())
    refused(root, capsys, "600-799: v_Q is zero or negative")


def test_negative_pawn_and_piece_slopes_write_no_report(root, capsys):
    """Both signs flipped give positive values, which must not be labelled as usual."""
    negative = -params(101)
    fit = BS.fit_dir(common.ext_dir(root) / "replicates", MONTH, "primary")
    for f in fit.glob("*band101*"):
        f.unlink()
    write_fit(root, "primary", 101, negative, 1000, sizes=(3, 3, 6))
    refused(root, capsys, "600-799: the pawn slope is zero or negative")


def test_games_files_of_other_games_are_refused(root, capsys):
    write(common.games_path(root, 3), games_table(3, [100, 101]))
    refused(root, capsys, "hold different games")
