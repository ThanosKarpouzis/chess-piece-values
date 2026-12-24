"""Tests for piecevalue_ext.check: a synthetic complete tree passes, each tamper fails."""

from __future__ import annotations

import json
import sys
import types

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue_ext import check, common
from test_ext_load import edit, games_table, positions_table, write
from test_ext_size import commit, git, put

PERM = [2, 0, 1]
CAP = 3
# Bands of the games per shard: shard 2 reaches the cap of band 101, the others do not.
BANDS = {2: [100, 101, 101, 101], 0: [100, 100, 101, 101], 1: [101, 100]}
CLASSES = {2: [0, 0, 1, 1], 0: [1, 0, 0, 1], 1: [0, 1]}


def _line(root, shard: int) -> dict:
    bands, classes = BANDS[shard], CLASSES[shard]
    g = games_table(shard, bands, classes, white=list(range(len(bands))),
                    black=[(i + 1) % len(bands) for i in range(len(bands))])
    p = positions_table(g.column("game").to_pylist())
    write(common.games_path(root, shard), g)
    write(common.positions_path(root, shard), p)
    rows = []
    for b in common.LOW_BAND_IDS:
        for c in check.CLASSES:
            n = sum(x == (b, c) for x in zip(bands, classes))
            left = 5 if (shard, b) == (2, 101) else 0  # not examined once the cap was reached
            rows.append({"band": b, "cls": c, "eligible": n + 2 + left, "examined": n + 2,
                         "clock": 1, "replay": 1, "selected": n})
    per_band = {str(b): bands.count(b) for b in common.LOW_BAND_IDS}
    return {
        "month": common.MONTH, "shard": shard, "revision": common.REVISION,
        "input_sha256": f"sha{shard}", "input_bytes": 1000 + shard, "below_400": 0,
        "filters_band_class": [{"band": 0, "cls": 0, "eligible": 9}, *rows],
        "cap_per_band": {"100": None, "101": CAP}, "games_per_band": per_band,
        "positions_per_band": {b: 2 * n for b, n in per_band.items()},
        "rows_written": {"games": g.num_rows, "positions": p.num_rows},
        "rows_path": {"games": common.games_path(root, shard).relative_to(root).as_posix(),
                      "positions": common.positions_path(root, shard).relative_to(root).as_posix()},
        "file_bytes": {"positions": common.positions_path(root, shard).stat().st_size},
        "positions_sha256": common.sha256_file(common.positions_path(root, shard)),
        "games_digest": common.games_digest(g),
        "code_commit": {"commit": "abc", "dirty": False}, "allow_dirty": False,
        "study_settings": True,
    }


def write_lines(root, lines) -> None:
    common.manifest_path(root).write_text("".join(json.dumps(x) + "\n" for x in lines))


def edit_line(root, change, i: int = 0) -> None:
    lines = common.read_manifest(root)
    change(lines[i])
    write_lines(root, lines)


@pytest.fixture
def ext(monkeypatch):
    """Stand-ins for the extractor's two checks (spec check 1)."""
    mod = types.ModuleType("piecevalue_ext.extract")
    mod.calls = []
    mod.same_rows_check = lambda root, f, workers=4: mod.calls.append((f, workers)) or {
        "ok": True, "problems": [], "games": 1, "positions": 1, "shard": 44}
    mod.eligible_counts_match = lambda root: {"ok": True, "shards_checked": 16, "problems": []}
    monkeypatch.setitem(sys.modules, "piecevalue_ext.extract", mod)
    monkeypatch.setattr("piecevalue_ext.extract", mod, raising=False)
    return mod


@pytest.fixture
def root(tmp_path, monkeypatch, ext):
    r = tmp_path / "repo"
    r.mkdir()
    b100, b101 = common.LOW_BANDS
    monkeypatch.setattr(common, "N_SHARDS", len(PERM))
    monkeypatch.setattr(common, "LOW_BANDS",
                        (b100, common.Band(b101.id, b101.label, b101.low, b101.high, CAP)))
    git(r, "init", "-q", "-b", "main")
    for d in common.MAIN_STUDY_PATHS:
        put(r, f"{d}/file", d)
    put(r, "uv.lock", "lock")
    put(r, "scripts/check_month.py", "code")
    put(r, f"manifests/{common.MONTH}-plan.json", json.dumps({
        "revision": common.REVISION, "permutation": PERM,
        "shard_sha256": {str(s): f"sha{s}" for s in PERM},
        "shard_bytes": {str(s): 1000 + s for s in PERM}}))
    commit(r)
    git(r, "tag", "approved")
    monkeypatch.setattr(common, "MAIN_STUDY_COMMIT", "approved")
    write_lines(r, [_line(r, s) for s in PERM])
    commit(r)
    return r


def failed(report: dict) -> set[str]:
    return {k for k, c in report["checks"].items() if not c["ok"]}


def test_complete_tree_passes(root, ext, capsys):
    assert check.main(["run", "--root", str(root), "--shard-file", "x.parquet"]) == 0
    rep = json.loads(common.check_path(root).read_text())
    assert rep["ok"] and rep["checks_ok"] and not failed(rep)
    assert set(rep["checks"]) == {"files", "provenance", "players", "below_400", "size", "git_files",
                                  "main_study_untouched", "eligible_counts", "same_rows"}
    assert rep["totals"] == {
        "games_per_band": {"100": 4, "101": 6}, "positions_per_band": {"100": 8, "101": 12},
        "selected_per_band_class": {"100": {"0": 2, "1": 2}, "101": {"0": 3, "1": 3}},
        "eligible_per_band_class": {"100": {"0": 8, "1": 8}, "101": {"0": 14, "1": 14}}}
    assert rep["checks"]["players"]["players_per_band"] == {"100": 3, "101": 4}
    assert "test suite" in rep["note"]
    assert [(str(f), w) for f, w in ext.calls] == [("x.parquet", 4)]
    assert "FAIL" not in capsys.readouterr().out
    assert check.run(root)["ok"]  # its own output is an expected file
    assert ext.calls[-1] == (None, 4)


def test_replicates_and_report_are_allowed_later(root):
    put(root, "extension/low-ratings/replicates/100/a.npz", "r")
    for name in ("model-check.json", "report.json", "report-check.json"):
        put(root, f"extension/low-ratings/{name}", "{}")
    assert check.run(root)["ok"]


def test_real_settings():
    assert check._caps() == {"100": None, "101": 4033}
    assert common.N_SHARDS == 62
    assert common.BUDGET_BYTES == 150_000_000
    assert common.MAIN_STUDY_COMMIT == "57334dfec4dd32926881b81040c38a81a5eae43a"


def _set(**kw):
    return lambda r: edit_line(r, lambda x: x.update(kw))


def _entry(i, **kw):
    """Add to the counts of new-band entry i (100/0, 100/1, 101/0, 101/1) of the first line."""
    def change(line):
        for k, d in kw.items():
            line["filters_band_class"][1 + i][k] += d
    return change


def _games(shard, change):
    return lambda r: edit(common.games_path(r, shard), change)


def _positions(shard, change):
    """Edit a positions file and keep the manifest's size and row count in step."""
    def tamper(r):
        path = common.positions_path(r, shard)
        edit(path, change)

        def fix(line):
            line["file_bytes"]["positions"] = path.stat().st_size
            line["positions_sha256"] = common.sha256_file(path)
            line["rows_written"]["positions"] = check._read(path).num_rows
        edit_line(r, fix, PERM.index(shard))
    return tamper


def _column(name, values):
    def change(t):
        i = t.column_names.index(name)
        return t.set_column(i, t.schema.field(name), pa.array(values, t.schema.field(name).type))
    return change


def _reverse(t):
    return t.take(list(range(t.num_rows))[::-1])


def _nullable_ply(t):
    return t.set_column(1, "ply", pa.array([None] + [11] * (t.num_rows - 1), pa.int16()))


def _cap_exceeded(r):
    """Shard 2 of band 101 consistently has one game more than the cap."""
    BANDS[2].append(101), CLASSES[2].append(0)
    try:
        line = _line(r, 2)
    finally:
        BANDS[2].pop(), CLASSES[2].pop()
    write_lines(r, [line, *common.read_manifest(r)[1:]])


FILE_TAMPERS = {
    "missing line": (lambda r: write_lines(r, common.read_manifest(r)[:-1]), "without a manifest line"),
    "duplicate line": (lambda r: write_lines(r, common.read_manifest(r) + common.read_manifest(r)[:1]),
                       "one per shard"),
    "order": (lambda r: write_lines(r, common.read_manifest(r)[::-1]), "permutation order"),
    "games missing": (lambda r: common.games_path(r, 0).unlink(), "games file missing"),
    "positions missing": (lambda r: common.positions_path(r, 0).unlink(), "positions file missing"),
    "unreadable": (lambda r: common.games_path(r, 0).write_bytes(b"x"), "shard 0: Arrow"),
    "unexpected file": (lambda r: put(r, "extension/low-ratings/games/x.tmp", ""), "unexpected file"),
    "unexpected shard": (lambda r: put(r, "extension/low-ratings/games/shard-00009.parquet", ""),
                         "unexpected file"),
    "games schema": (_games(0, lambda t: t.append_column("white_sha", pa.array(["d"] * t.num_rows))),
                     "games: schema differs"),
    "positions schema": (_positions(0, lambda t: t.drop_columns(["anchor"])),
                         "positions: schema differs"),
    "null": (_positions(0, _nullable_ply), "1 nulls in ply"),
    "month": (_set(month="2024-09"), "month is"),
    "rows path": (_set(rows_path={}), "rows_path"),
    "file size": (_set(file_bytes={"positions": 1}), "file size"),
    "row count": (_set(rows_written={"games": 4, "positions": 9}), "row counts differ"),
    "games per band": (_set(games_per_band={"100": 2, "101": 2}), "games per band differ"),
    "positions per band": (_set(positions_per_band={"100": 4, "101": 4}), "positions per band differ"),
    "games unsorted": (_games(0, _reverse), "games: not sorted"),
    "positions unsorted": (_positions(0, _reverse), "positions: not sorted"),
    "duplicate game": (_games(0, lambda t: pa.concat_tables([t.slice(0, 1), t])),
                       "games: 1 duplicate keys"),
    "duplicate position": (_positions(0, lambda t: pa.concat_tables([t.slice(0, 1), t])),
                           "positions: 1 duplicate keys"),
    "other shard": (_games(0, _column("game", [0, 1, 2, 10_000_000])), "games of another shard"),
    "orphan": (_games(0, lambda t: t.slice(1)), "2 positions without a game"),
    "other band": (_games(0, _column("band", [100, 100, 101, 0])), "games of another band"),
    "other class": (_games(0, _column("cls", [0, 0, 0, 1])), "band 100 class 0: 2 games in the file"),
    "entry missing": (lambda r: edit_line(r, lambda x: x["filters_band_class"].pop()),
                      "each new band and class once"),
    "replay count": (lambda r: edit_line(r, _entry(0, replay=1)), "band 100 class 0: selected is not"),
    "band 100 not all examined": (lambda r: edit_line(r, _entry(0, eligible=1)),
                                  "band 100 class 0: 3 of 4 eligible"),
    "band 101 stopped early": (lambda r: edit_line(r, _entry(2, eligible=1), 1),
                               "band 101 class 0: 3 of 4 eligible"),
    "more examined than eligible": (lambda r: edit_line(r, _entry(2, eligible=-6)),
                                    "band 101 class 0: 3 of 2 eligible"),
    "over the cap": (_cap_exceeded, "exceed the cap of 3"),
    "corrupt manifest": (lambda r: common.manifest_path(r).write_text("{"), "not completed"),
}


@pytest.mark.parametrize("name", FILE_TAMPERS)
def test_files_fails(root, name):
    tamper, message = FILE_TAMPERS[name]
    tamper(root)
    rep = check.run(root)
    assert not rep["ok"] and "files" in failed(rep)
    assert any(message in p for p in rep["checks"]["files"]["problems"]), rep["checks"]["files"]


@pytest.mark.parametrize("fields", [
    {"input_sha256": "other"}, {"input_bytes": 1}, {"revision": "other"}, {"study_settings": 1},
    {"allow_dirty": True}, {"code_commit": {"commit": "abc", "dirty": True}}, {"code_commit": None},
    {"cap_per_band": {"100": None, "101": None}},
])
def test_provenance_fails(root, fields):
    _set(**fields)(root)
    rep = check.run(root)
    assert failed(rep) == {"provenance"}
    assert rep["checks"]["provenance"]["problems"] == [f"shard 2: {next(iter(fields))} is not as required"]


def _plain(path, table):
    """Write so that the file size depends only on the row count and the types."""
    pq.write_table(table, path, compression="none", use_dictionary=False, write_statistics=False)


def _swap_players(t):
    """Exchange the numbers 0 and 1 of band 100 only."""
    band = t["band"].to_pylist()
    for c in ("white_player", "black_player"):
        t = _column(c, [{0: 1, 1: 0}.get(v, v) if b == 100 else v
                        for b, v in zip(band, t[c].to_pylist())])(t)
    return t


@pytest.mark.parametrize("kind, change, message", [
    ("positions", lambda t: _column("dP", [-v for v in t["dP"].to_pylist()])(t), "positions file digest"),
    ("games", lambda t: _column("result", [1 - v for v in t["result"].to_pylist()])(t), "games content"),
    ("games", lambda t: _column("rating_diff", t["rating_diff"].to_pylist()[::-1])(t), "games content"),
])
def test_altered_values_of_unchanged_size_fail(root, kind, change, message):
    path = getattr(common, f"{kind}_path")(root, 0)
    _plain(path, check._read(path))
    if kind == "positions":
        _positions(0, lambda t: t)(root)
        _plain(path, check._read(path))
        edit_line(root, lambda x: x.update(positions_sha256=common.sha256_file(path),
                                           file_bytes={"positions": path.stat().st_size}), PERM.index(0))
    assert check.run(root, allow_incomplete=True)["checks_ok"]  # another encoding of the same rows
    size = path.stat().st_size
    before = check._read(path)
    _plain(path, change(before))
    assert path.stat().st_size == size and not check._read(path).equals(before)
    rep = check.run(root)
    assert failed(rep) == {"files"}
    [problem] = rep["checks"]["files"]["problems"]
    assert problem.startswith("shard 0: ") and message in problem


def test_player_numbers_are_pinned_by_the_first_complete_check(root, capsys):
    path = common.games_path(root, 2)
    assert check.run(root, allow_incomplete=True)["pinned_games_sha256"] is None
    rep = check.run(root)
    pin = rep["pinned_games_sha256"]
    assert rep["ok"] and pin == rep["checks"]["files"]["games_sha256"] == {
        str(s): common.sha256_file(common.games_path(root, s)) for s in PERM}
    good = path.read_bytes()
    edit(path, _swap_players)
    for _ in range(2):  # a failing run does not replace the pinned digests
        rep = check.run(root)
        assert failed(rep) == {"files"} and rep["pinned_games_sha256"] == pin
        assert rep["checks"]["files"]["problems"] == [
            "shard 2: games file differs from the one of the earlier complete check"]
    path.write_bytes(good)
    assert check.run(root)["ok"]
    common.check_path(root).write_text("{}")
    assert check.main(["run", "--root", str(root)]) == 1
    assert "not a valid report" in capsys.readouterr().err
    assert common.check_path(root).read_text() == "{}"


def test_git_files(root):
    put(root, "scratch/low-ratings/x.parquet", "")
    put(root, ".gitignore", "*.log\n")
    put(root, "extension/ignored.log", "")
    assert check.run(root)["ok"]  # untracked scratch and ignored files are no problem
    put(root, "extension/other/x", "")
    commit(root)
    assert check.run(root)["checks"]["git_files"]["problems"] == [
        "tracked scratch file scratch/low-ratings/x.parquet",
        "file outside extension/low-ratings: extension/other/x"]


def test_plan_of_another_revision_fails(root, monkeypatch):
    monkeypatch.setattr(common, "REVISION", "pinned elsewhere")
    assert failed(check.run(root)) == {"provenance"}


def test_players_gap_and_offset_fail(root):
    _games(2, _column("white_player", [0, 1, 2, 9]))(root)
    rep = check.run(root)
    assert failed(rep) == {"players"}
    assert rep["checks"]["players"]["problems"] == ["band 101: player numbers are not 0 to N-1 (N = 5)"]


def test_players_schema_fails(root):
    _games(2, lambda t: t.append_column("sha", pa.array(["d"] * t.num_rows)))(root)
    assert not check.run(root)["checks"]["players"]["ok"]


@pytest.mark.parametrize("path", [f"{d}/file" for d in common.MAIN_STUDY_PATHS] + list(check.UNCHANGED_FILES))
def test_changed_main_study_file_fails(root, path):
    put(root, path, "changed")
    assert failed(check.run(root)) == {"main_study_untouched"}
    commit(root)  # committing the change does not hide it
    rep = check.run(root)
    assert rep["checks"]["main_study_untouched"]["problems"] == [f"changed: {path}"]


def test_added_or_removed_main_study_file_fails(root):
    put(root, "src/piecevalue/new file.py", "")
    assert check.run(root)["checks"]["main_study_untouched"]["problems"] == [
        "untracked: src/piecevalue/new file.py"]
    commit(root)
    assert failed(check.run(root)) == {"main_study_untouched"}
    (root / "src/piecevalue/new file.py").unlink()
    (root / "reports/file").unlink()
    assert failed(check.run(root)) == {"main_study_untouched"}


def test_git_failure_fails(root, monkeypatch):
    monkeypatch.setattr(common, "MAIN_STUDY_COMMIT", "no-such-commit")
    assert failed(check.run(root)) == {"main_study_untouched"}


def test_size_below_400_and_extractor_checks_fail(root, ext, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(common, "BUDGET_BYTES", 10)
        assert failed(check.run(root)) == {"size"}
    ext.eligible_counts_match = lambda root: {"ok": False, "shards_checked": 16, "problems": ["x"]}
    assert failed(check.run(root)) == {"eligible_counts"}
    ext.eligible_counts_match = lambda root: {"ok": True}

    def boom(*a, **k):
        raise RuntimeError("download failed")
    ext.same_rows_check = boom
    rep = check.run(root)
    assert failed(rep) == {"same_rows"} and "download failed" in rep["checks"]["same_rows"]["problems"][0]
    ext.same_rows_check = lambda *a, **k: {"ok": True}
    _set(below_400=2)(root)
    rep = check.run(root)
    assert failed(rep) == {"below_400"} and rep["checks"]["below_400"]["total"] == 2


def test_allow_incomplete_warns_and_is_never_ok(root):
    for f in (common.games_path, common.positions_path):
        f(root, PERM[-1]).unlink()
    write_lines(root, common.read_manifest(root)[:-1])
    assert "files" in failed(check.run(root))
    assert check.main(["run", "--root", str(root), "--allow-incomplete"]) == 1
    rep = json.loads(common.check_path(root).read_text())
    assert rep["checks_ok"] and rep["allow_incomplete"] and not rep["ok"]
    assert rep["checks"]["files"]["warnings"] == ["shards without a manifest line: [1]"]
    put(root, "extension/low-ratings/stray", "")
    assert "files" in failed(check.run(root, allow_incomplete=True))  # nothing is skipped


def test_failed_write_leaves_no_temporary_file(root, monkeypatch):
    def fail(*a):
        raise OSError("no")
    monkeypatch.setattr(check.os, "replace", fail)
    with pytest.raises(OSError):
        check.run(root)
    assert not list(common.ext_dir(root).glob(".*")) and not common.check_path(root).exists()
