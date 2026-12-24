"""Tests for piecevalue_ext.extract on synthetic shards (no network, no real games)."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import random
import shutil
import signal
import struct
import subprocess
import threading
import urllib.request
from pathlib import Path

import chess
import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from piecevalue import extract as main_study
from piecevalue.features import game_hash
from piecevalue_ext import common, extract

PERM = main_study.permutation(common.MONTH, common.N_SHARDS)
FIRST = PERM[0]  # 44, the shard of check 1
STRIDE = main_study.GAME_INDEX_STRIDE
MAIN_CAP, MAIN_QUOTA = 5, 100
SMALL = {100: None, 101: 3}  # caps small enough to bind on the synthetic shard

EXT_INPUT_SCHEMA = pa.schema(
    [(c, pa.string()) for c in ("Site", "White", "Black", "Result", "WhiteTitle", "BlackTitle")]
    + [(c, pa.int16()) for c in ("WhiteElo", "BlackElo", "WhiteRatingDiff")]
    + [("UTCDate", pa.date32()), ("UTCTime", pa.time32("ms"))]
    + [(c, pa.string()) for c in ("Termination", "TimeControl", "movetext")]
)


def _ext_movetext(seed: int, plies: int = 70) -> str:
    rng, board, parts = random.Random(seed), chess.Board(), []
    for i in range(plies):
        moves = list(board.legal_moves)
        if not moves:
            break
        captures = [m for m in moves if board.is_capture(m)]
        move = rng.choice(captures if captures and rng.random() < 0.5 else moves)
        num = f"{i // 2 + 1}{'.' if i % 2 == 0 else '...'}"
        parts.append(f"{num} {board.san(move)} {{ [%clk 0:02:{59 - i // 2:02d}] }}")
        board.push(move)
    return " ".join(parts) + " 1-0"


EXT_TEXTS = [_ext_movetext(s) for s in range(12)]
NO_CLOCK = "1. e4 e5 2. Nf3 1-0"
ILLEGAL = "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Ke3 { [%clk 0:02:59] } 1-0"


def _ext_row(i, we, be, *, result="1-0", tc="180+0", term="Normal", rated=True, wt=None, bt=None,
             site=None, movetext=None, white=None, black=None):
    return {
        "Site": site or f"https://lichess.org/x{i:07d}",
        "White": f"Ext{i}W" if white is None else white,
        "Black": f"Ext{i}B" if black is None else black,
        "Result": result, "WhiteTitle": wt, "BlackTitle": bt, "WhiteElo": we, "BlackElo": be,
        "WhiteRatingDiff": 5 if rated else None,
        "UTCDate": dt.date(2025, 9, 1 + i % 3), "UTCTime": dt.time(i % 24),
        "Termination": term, "TimeControl": tc,
        "movetext": EXT_TEXTS[i % len(EXT_TEXTS)] if movetext is None else movetext,
    }


def _write_ext_shard(rows, path):
    con = duckdb.connect()
    con.register("t", pa.Table.from_pylist(rows, schema=EXT_INPUT_SCHEMA))
    con.execute("COPY (SELECT * REPLACE (CAST(UTCTime AS TIMETZ) AS UTCTime) FROM t) TO $p (FORMAT parquet)",
                {"p": str(path)})
    con.close()


def _full_rows():
    """Shard 44: every filter in bands 100, 101 and 0, and clock and replay failures."""
    rows = []

    def add(*a, **k):
        rows.append(_ext_row(len(rows), *a, **k))

    for we, be in ((450, 520), (650, 790), (900, 950)):
        for k in range(8):
            add(we, be, tc="600+0" if k % 3 == 1 else "180+2",
                result=("1-0", "0-1", "1/2-1/2")[k % 3])
        add(we, be, movetext=NO_CLOCK)
        add(we, be, movetext=ILLEGAL)
        add(we, be, wt="GM")                           # titled, not a bot: eligible
        add(we, be, rated=False)
        add(we, be, result="*")
        for tc in ("60+0", "-", "1800+0", "1+1; DROP TABLE"):
            add(we, be, tc=tc)
        add(we, be, term="Time forfeit")
        add(we, be, term="Abandoned", tc="600+0")
        add(we, be, term=None)
        add(we, be, wt="BOT")
        add(we, be, bt="BOT", term="Time forfeit")
        add(we, be, site="https://lichess.org/bad'; --")
        add(we, be, site="http://example.com/abcdefgh", tc="600+0")
    for b in range(1, 8):
        add(800 + 200 * b, 999 + 200 * b)
        add(810 + 200 * b, 820 + 200 * b, term="Time forfeit", tc="900+10")
    add(599, 600)
    add(799, 800)
    add(399, 450)
    add(None, 450)
    return rows


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def ext_inputs(tmp_path_factory):
    """62 synthetic shards, and the plan with their digests."""
    d = tmp_path_factory.mktemp("ext-input")
    sha, size = {}, {}
    for s in range(common.N_SHARDS):
        path = d / main_study.shard_file_name(s, common.N_SHARDS)
        if s == FIRST:
            rows = _full_rows()
        else:
            # Players recur across shards and bands, in varying letter case.
            rows = [
                _ext_row(s * 10, 450, 460, white=["Anna", "ANNA", "anna"][s % 3], black=f"p{s % 7}"),
                _ext_row(s * 10 + 1, 650, 660, white="anna", black=f"q{s % 5}", tc="600+0"),
                _ext_row(s * 10 + 2, 650, 660, white=f"P{s % 7}", black="Zoë"),
            ]
        _write_ext_shard(rows, path)
        sha[str(s)], size[str(s)] = _sha(path), path.stat().st_size
    plan = {"month": common.MONTH, "revision": common.REVISION, "n_shards": common.N_SHARDS,
            "seed": 202509, "permutation": PERM, "cap": MAIN_CAP, "quota": MAIN_QUOTA,
            "shard_sha256": sha, "shard_bytes": size}
    return d, plan


class FakeNet:
    """Stands in for main_study.download: copies the synthetic shard and records the calls."""

    def __init__(self, source):
        self.source, self.calls, self.fail, self.hook = source, [], set(), None

    def __call__(self, url, dest, *, expected_size=None, expected_sha256=None):
        shard = int(dest.name[6:11])
        assert url == main_study.shard_url(common.MONTH, shard, common.N_SHARDS)
        self.calls.append(shard)
        if self.hook:
            self.hook(shard, dest)
        if shard in self.fail:
            dest.with_name(dest.name + ".part").write_bytes(b"partial")
            raise RuntimeError("download failed")
        shutil.copy(self.source / dest.name, dest)
        assert (dest.stat().st_size, _sha(dest)) == (expected_size, expected_sha256)
        return expected_size, expected_sha256


@pytest.fixture(autouse=True)
def net(monkeypatch, ext_inputs):
    def boom(*a, **k):
        raise AssertionError("network access in tests")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", boom)
    monkeypatch.setattr(main_study, "code_commit", lambda: {"commit": "abc", "dirty": False})
    fake = FakeNet(ext_inputs[0])
    monkeypatch.setattr(main_study, "download", fake)
    return fake


def _make_root(path, plan):
    (path / "manifests").mkdir(parents=True)
    main_study.plan_path(path, common.MONTH).write_text(json.dumps(plan))
    return path


@pytest.fixture
def root(tmp_path, ext_inputs):
    return _make_root(tmp_path / "root", ext_inputs[1])


@pytest.fixture(scope="module")
def _extracted(tmp_path_factory, ext_inputs):
    """A root with all 62 shards extracted with the study's caps, not finalised."""
    path = _make_root(tmp_path_factory.mktemp("ext-full") / "root", ext_inputs[1])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(main_study, "download", FakeNet(ext_inputs[0]))
        mp.setattr(main_study, "code_commit", lambda: {"commit": "abc", "dirty": False})
        extract.run(common.N_SHARDS, root=path, workers=1)
    return path


@pytest.fixture
def full_root(_extracted, tmp_path):
    return shutil.copytree(_extracted, tmp_path / "full")


def _go(root, n=1, caps=SMALL, **kw):
    return extract.run(n, root=root, caps=caps, workers=1, **kw)


def _shard_file(ext_inputs, shard=FIRST):
    return ext_inputs[0] / main_study.shard_file_name(shard, common.N_SHARDS)


def _entry(rec, band, cls):
    return next(e for e in rec["filters_band_class"] if (e["band"], e["cls"]) == (band, cls))


def _tree(path):
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def _work_left(root):
    return list(common.scratch_dir(root).glob("work-*"))


# ---------------------------------------------------------------------------
# Query and selection


def test_band_edges(tmp_path):
    pairs = [(399, 399), (399, 400), (400, 400), (400, 599), (599, 599), (599, 600), (600, 599),
             (600, 600), (600, 799), (799, 799), (799, 800), (800, 799), (800, 800), (800, 999),
             (999, 1000), (2200, 32000), (None, 450), (450, None), (None, 399), (None, None), (300, 2000)]
    src = tmp_path / "in.parquet"
    _write_ext_shard([_ext_row(i, w, b) for i, (w, b) in enumerate(pairs)], src)
    out = extract.extract_bands(src, 3, extract.CAPS, tmp_path, 1)
    assert [(g["game"] - 3 * STRIDE, g["band"]) for g in out["pending"].to_pylist()] == [
        (2, 100), (3, 100), (4, 100), (7, 101), (8, 101), (9, 101)]
    passed = {e["band"]: e["passed_shard_filters"] for e in out["filters_band_class"] if e["cls"] == 0}
    assert passed == {100: 3, 101: 3, 0: 2, 7: 1, **{b: 0 for b in range(1, 7)}}
    assert out["below_400"] == 4  # rows 0, 1, 18 and 20
    assert out["filters_shard"] == {"total": 21, "rated": 0, "result": 0, "time_control": 0,
                                    "band": 12, "remaining": 9}


def test_time_control_edges(tmp_path):
    bases = [178, 179, 478, 479, 1498, 1499]
    src = tmp_path / "in.parquet"
    _write_ext_shard([_ext_row(i, 450, 450, tc=f"{s}+0") for i, s in enumerate(bases)]
                     + [_ext_row(6, 450, 450, tc="78+10"), _ext_row(7, 450, 450, tc="79+10")], src)
    out = extract.extract_bands(src, 0, extract.CAPS, tmp_path, 1)
    # 78+10 and 79+10 last 478 and 479 s.
    assert [(g["game"], g["cls"]) for g in out["pending"].to_pylist()] == [
        (1, 0), (2, 0), (3, 1), (4, 1), (6, 0), (7, 1)]
    assert out["filters_shard"]["time_control"] == 2


def test_games_digest():
    cols = {"game": [7, 3], "band": [100, 101], "cls": [0, 1], "rating_diff": [-5, 9],
            "result": [0.5, 1.0], "n_plies": [40, 41], "white_player": [0, 0], "black_player": [1, 1]}
    t = pa.table(cols, schema=common.GAMES_SCHEMA)
    # The documented serialisation, written out: rows sorted by game.
    raw = (b"piecevalue_ext games v1\n" + struct.pack("<q", 2) + struct.pack("<2q", 3, 7)
           + struct.pack("<2b", 101, 100) + struct.pack("<2b", 1, 0) + struct.pack("<2i", 9, -5)
           + struct.pack("<2f", 1.0, 0.5) + struct.pack("<2h", 41, 40))
    assert common.games_digest(t) == hashlib.sha256(raw).hexdigest()
    assert common.games_digest(t.slice(0, 1)) != common.games_digest(t)
    with pytest.raises(ValueError):
        common.games_digest(t.set_column(4, "result", pa.array([1.0, None], pa.float32())))


def test_real_plan_fits_in_scratch():
    plan = extract.read_plan(Path(__file__).resolve().parents[2])
    largest = sorted(plan["shard_bytes"].values())[-(1 + extract.MAX_PREFETCH):]
    assert len(largest) == 3 and sum(largest) + extract.DUCKDB_TEMP_BYTES < 5_000_000_000


def test_filters_and_manifest_line(root, ext_inputs, net):
    assert _go(root) == [{"shard": FIRST, "games": 9 + 3, "positions": pq.read_table(
        common.positions_path(root, FIRST)).num_rows, "restored": False}]
    [rec] = common.read_manifest(root)
    for b in (100, 101):
        e0, e1 = _entry(rec, b, 0), _entry(rec, b, 1)
        # Blitz: 5 plain, no-clock, illegal, GM; forfeit, bot forfeit, no termination; bot; bad site.
        want = {"passed_shard_filters": 13, "termination": 3, "time_forfeit": 2, "bot": 1,
                "invalid_site": 1, "eligible": 8}
        assert {k: e0[k] for k in want} == want
        want = {"passed_shard_filters": 5, "termination": 1, "time_forfeit": 0, "bot": 0,
                "invalid_site": 1, "eligible": 3}
        assert {k: e1[k] for k in want} == want
    # No cap at 400-599: every eligible game is examined; the two failures are removed.
    e0 = _entry(rec, 100, 0)
    assert (e0["examined"], e0["clock"], e0["replay"], e0["selected"]) == (8, 1, 1, 6)
    assert (e0["rating_sum"], e0["rating_n"]) == (6 * 970, 6)
    assert rec["filters_shard"]["rated"] == 3 and rec["filters_shard"]["result"] == 3
    assert rec["filters_shard"]["time_control"] == 12 and rec["filters_shard"]["band"] == 4
    assert rec["below_400"] == 1
    assert rec["games_per_band"] == {"100": 9, "101": 3}
    assert rec["cap_per_band"] == {"100": None, "101": 3} and rec["study_settings"] is False
    assert set(_entry(rec, 0, 0)) == {"band", "cls", *extract.COUNT_FIELDS}
    assert len(rec["filters_band_class"]) == 20
    assert set(rec) == {
        "month", "shard", "revision", "input_sha256", "input_bytes", "utc_first", "utc_last",
        "below_400", "filters_shard", "filters_band_class", "cap_per_band", "games_per_band",
        "positions_per_band", "rows_written", "rows_path", "file_bytes", "positions_sha256",
        "games_digest", "seconds", "code_commit",
        "allow_dirty", "study_settings", "seeds_note", "library_versions"}
    assert set(rec["seconds"]) == {"download", "filter", "replay", "write"}
    src = _shard_file(ext_inputs)
    assert rec["input_sha256"] == _sha(src) and rec["input_bytes"] == src.stat().st_size
    assert rec["rows_path"] == {k: f"extension/low-ratings/{k}/shard-00044.parquet"
                                for k in ("games", "positions")}
    assert rec["file_bytes"] == {"positions": common.positions_path(root, FIRST).stat().st_size}
    assert rec["positions_sha256"] == _sha(common.positions_path(root, FIRST))
    assert rec["games_digest"] == common.games_digest(pq.read_table(common.pending_path(root, FIRST)))
    # The manifest identifies nobody and holds no outcome.
    text = common.manifest_path(root).read_text().lower()
    for g in pq.read_table(common.pending_path(root, FIRST)).to_pylist():
        assert g["white_sha"].hex() not in text and g["black_sha"].hex() not in text
    assert "ext" not in text.replace("extension/", "") and "score" not in text and "1-0" not in text


def test_hash_order_cap_and_replacement(root):
    """101 takes the first games in hash order that pass clock and replay, whatever the cap."""
    rows = _full_rows()
    eligible = [24 + k for k in range(11)]  # rows 24..34 of the 650 v 790 block
    order = sorted(eligible, key=lambda i: game_hash(rows[i]["Site"][20:]))
    bad = {24 + 8, 24 + 9}
    good = [i for i in order if i not in bad]
    # Cap just past the first failing game, so that a replacement is needed.
    first_bad = min(order.index(i) for i in bad)
    cap = first_bad + 1
    _go(root, caps={100: None, 101: cap})
    pend = pq.read_table(common.pending_path(root, FIRST))
    assert pend.schema == common.PENDING_SCHEMA
    got = [g["game"] - FIRST * STRIDE for g in pend.to_pylist() if g["band"] == 101]
    assert got == sorted(good[:cap])
    [rec] = common.read_manifest(root)
    assert sum(_entry(rec, 101, c)["examined"] for c in (0, 1)) == order.index(good[cap - 1]) + 1 > cap
    for g in pend.to_pylist():
        r = rows[g["game"] - FIRST * STRIDE]
        assert g["rating_diff"] == r["WhiteElo"] - r["BlackElo"]
        assert g["result"] == {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[r["Result"]]
        assert g["white_sha"] == hashlib.sha256(r["White"].lower().encode()).digest()
        assert g["black_sha"] == hashlib.sha256(r["Black"].lower().encode()).digest()
    pos = pq.read_table(common.positions_path(root, FIRST))
    assert pos.schema == common.POSITIONS_SCHEMA
    keys = list(zip(pos["game"].to_pylist(), pos["ply"].to_pylist()))
    assert keys == sorted(set(keys)) and {k[0] for k in keys} <= set(pend["game"].to_pylist())
    assert pos.num_rows == sum(rec["positions_per_band"].values()) > 0


def test_workers_give_the_same_rows(tmp_path, ext_inputs):
    a, b = (extract.extract_bands(_shard_file(ext_inputs), FIRST, SMALL, tmp_path, w) for w in (1, 2))
    assert a["pending"].equals(b["pending"]) and a["positions"].equals(b["positions"])


def test_missing_username_fails_the_chunk(tmp_path):
    for k, name in enumerate(("", None)):
        src = tmp_path / f"{k}.parquet"
        row = _ext_row(1, 450, 450)
        row["Black"] = name
        _write_ext_shard([row], src)
        with pytest.raises(RuntimeError, match="username"):
            extract.extract_bands(src, 0, extract.CAPS, tmp_path, 1)


def test_main_band_counts_equal_main_sql(tmp_path, ext_inputs):
    src = str(_shard_file(ext_inputs))
    con = duckdb.connect()
    con.execute(main_study._HEADER_SQL, {"path": src})
    cur = con.execute(main_study._BAND_CLASS_COUNTS_SQL)
    names = ["passed_shard_filters" if d[0] == "passed" else d[0] for d in cur.description]
    want = [dict(zip(names, r)) for r in cur.fetchall()]
    con.close()
    out = extract.extract_bands(_shard_file(ext_inputs), FIRST, extract.CAPS, tmp_path, 1)
    got = [e for e in out["filters_band_class"] if e["band"] < 8]
    assert len(got) == 16 and len(want) == 16  # every band and class occurs
    for w in want:
        assert _entry(out, w["band"], w["cls"]) == {
            k: w[k] for k in ("band", "cls", *extract.COUNT_FIELDS)}


# ---------------------------------------------------------------------------
# Resume


def test_skip_and_redo(root, net):
    _go(root)
    before = _tree(common.ext_dir(root))
    [r] = _go(root)
    assert r["shard"] == PERM[1] and net.calls == PERM[:2]
    # No manifest line: done from scratch over partial leftovers.
    lines = common.manifest_path(root).read_text().splitlines(keepends=True)
    common.manifest_path(root).write_text(lines[1])
    common.positions_path(root, FIRST).write_bytes(b"stale")
    common.pending_path(root, FIRST).write_bytes(b"stale")
    assert _go(root)[0] == {**_go_result(before), "restored": False}
    assert _tree(common.ext_dir(root))["positions/shard-00044.parquet"] == before["positions/shard-00044.parquet"]
    assert [x["shard"] for x in common.read_manifest(root)] == [PERM[1], FIRST]
    # A final games file also counts as done.
    common.pending_path(root, FIRST).unlink()
    common.games_path(root, FIRST).parent.mkdir()
    common.games_path(root, FIRST).write_bytes(b"x")
    assert _go(root)[0]["shard"] == PERM[2]


def _go_result(tree):
    rec = json.loads(tree["manifest.jsonl"])
    return {"shard": rec["shard"], **rec["rows_written"]}


def test_lost_scratch_is_restored(root):
    _go(root, 2)
    before = _tree(common.ext_dir(root))
    pending = common.pending_path(root, FIRST).read_bytes()
    shutil.rmtree(common.scratch_dir(root))
    mtime = common.positions_path(root, FIRST).stat().st_mtime_ns
    assert [(r["shard"], r["restored"]) for r in _go(root, 2)] == [(PERM[0], True), (PERM[1], True)]
    assert _tree(common.ext_dir(root)) == before
    assert common.positions_path(root, FIRST).stat().st_mtime_ns == mtime
    assert common.pending_path(root, FIRST).read_bytes() == pending


@pytest.mark.parametrize("what", ["positions", "missing", "count", "sha", "digest", "encoding"])
def test_restore_refuses_a_mismatch(root, what):
    _go(root)
    shutil.rmtree(common.scratch_dir(root))
    pos = common.positions_path(root, FIRST)
    if what == "positions":
        t = pq.read_table(pos)
        pq.write_table(t.set_column(3, t.schema.field(3), pc.negate(t["dP"])), pos)
    elif what == "encoding":  # the same rows, but not the committed bytes
        pq.write_table(pq.read_table(pos), pos, compression="none")
    elif what == "missing":
        pos.unlink()
    else:
        rec = common.read_manifest(root)[0]
        if what == "count":
            rec["games_per_band"]["100"] += 1
        else:
            rec["input_sha256" if what == "sha" else "games_digest"] = "0" * 64
        common.manifest_path(root).write_text(json.dumps(rec) + "\n")
    before = _tree(common.ext_dir(root))
    with pytest.raises(RuntimeError, match="re-extraction differs"):
        _go(root)
    assert _tree(common.ext_dir(root)) == before
    assert not common.pending_path(root, FIRST).exists()


def test_other_caps_and_foreign_lines_refused(root):
    _go(root)
    with pytest.raises(RuntimeError, match="mix settings"):
        extract.run(1, root=root, workers=1)
    text = common.manifest_path(root).read_text()
    common.manifest_path(root).write_text(text * 2)
    with pytest.raises(RuntimeError, match="duplicate"):
        _go(root)


# ---------------------------------------------------------------------------
# Downloads, prefetch, cleanup


def test_prefetch_order_and_disk(root, net):
    """Following shards download during processing; at most 1 + prefetch files exist."""
    seen, ahead = [], threading.Event()

    def hook(shard, dest):
        seen.append(len(list(common.scratch_dir(root).glob("work-*/input-*"))))
        if shard == PERM[2]:
            ahead.set()
        elif shard == PERM[0]:
            assert ahead.wait(10)  # shard 3 of 5 starts before shard 1 has arrived

    net.hook = hook
    assert [r["shard"] for r in _go(root, 5)] == PERM[:5]
    assert [r["shard"] for r in common.read_manifest(root)] == PERM[:5]
    assert sorted(net.calls) == sorted(PERM[:5])  # nothing beyond --shards
    assert max(seen) <= 3 and _work_left(root) == []


def test_download_failure_stops_cleanly(root, net):
    net.fail = {PERM[2]}
    with pytest.raises(RuntimeError, match=f"shard {PERM[2]}"):
        _go(root, 5)
    assert [r["shard"] for r in common.read_manifest(root)] == PERM[:2]
    assert not common.pending_path(root, PERM[2]).exists()
    net.fail = set()
    assert [r["shard"] for r in _go(root, 2)] == PERM[2:4]
    assert _work_left(root) == []


def test_failure_between_files_leaves_no_line(root, monkeypatch):
    monkeypatch.setattr(extract, "_append_manifest", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        _go(root)
    assert common.read_manifest(root) == [] and _work_left(root) == []
    monkeypatch.undo()


def test_sigterm_cleans_up(root, net, monkeypatch, capsys):
    real = extract._process

    def killed(root, inp, *a):
        if inp.shard == PERM[1]:
            signal.raise_signal(signal.SIGTERM)
        return real(root, inp, *a)

    monkeypatch.setattr(extract, "_process", killed)
    assert extract.main(["run", "--shards", "2", "--prefetch", "1", "--root", str(root)]) == 130
    assert [r["shard"] for r in common.read_manifest(root)] == PERM[:1]
    assert _work_left(root) == [] and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_lock_and_leftovers(root):
    left = common.scratch_dir(root) / "work-killed"
    left.mkdir(parents=True)
    (left / "x.part").write_bytes(b"x")
    with extract._workspace(root):
        assert not left.exists()
        with pytest.raises(RuntimeError, match="another extension run"):
            _go(root)
    _go(root)


def test_scratch_ignores_itself(tmp_path, ext_inputs):
    """No scratch file can be added to git, even where the repository re-includes parquet."""
    root = _make_root(tmp_path / "repo", ext_inputs[1])

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    (root / ".gitignore").write_text("*.parquet\n!*.parquet\n!scratch/**\n")
    _go(root)
    assert common.pending_path(root, FIRST).exists()
    git("add", "-A")
    tracked = git("ls-files").splitlines()
    assert "extension/low-ratings/positions/shard-00044.parquet" in tracked
    assert not [f for f in tracked if f.startswith("scratch")]


def test_digest_mismatch_refused(root, ext_inputs, tmp_path, monkeypatch):
    good = _shard_file(ext_inputs)
    data = bytearray(good.read_bytes())
    data[len(data) // 3] ^= 1
    bad = tmp_path / good.name
    bad.write_bytes(data)
    with pytest.raises(RuntimeError, match="SHA-256"):
        _go(root, keep_download=bad)
    # The same bytes from the network, through the real download function.
    monkeypatch.undo()
    monkeypatch.setattr(main_study.time, "sleep", lambda s: None)

    class Resp(io.BytesIO):
        headers = {"Content-Length": str(len(data))}

    monkeypatch.setattr(main_study, "_open_url", lambda url, timeout: Resp(bytes(data)))
    with pytest.raises(RuntimeError, match="SHA-256"):
        _go(root)
    assert not common.ext_dir(root).exists() and _work_left(root) == []


def test_keep_download(root, ext_inputs, net):
    src = _shard_file(ext_inputs)
    _go(root, keep_download=src)
    assert src.exists() and net.calls == []
    with pytest.raises(RuntimeError, match="does not match the expected shard file"):
        _go(root, keep_download=src)  # the next shard is PERM[1]
    with pytest.raises(ValueError, match="--shards 1"):
        _go(root, 2, keep_download=src)


@pytest.mark.parametrize("name", ["a*b", "a?b", "a[1]", "a{1}"])
def test_glob_paths_refused(root, ext_inputs, tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    src = d / _shard_file(ext_inputs).name
    shutil.copy(_shard_file(ext_inputs), src)
    link = tmp_path / src.name  # the resolved path counts
    link.symlink_to(src)
    other = shutil.copytree(root, d / "root")
    for call in (lambda: _go(root, keep_download=src), lambda: _go(root, keep_download=link),
                 lambda: extract.same_rows_check(root, src, 1), lambda: _go(other),
                 lambda: extract.finalise(other), lambda: extract.same_rows_check(other, None, 1)):
        with pytest.raises(ValueError, match="path contains"):
            call()
    assert not common.manifest_path(root).exists()


def test_local_file_changed_after_verification(main_root, ext_inputs, tmp_path, monkeypatch):
    src = tmp_path / _shard_file(ext_inputs).name
    shutil.copy(_shard_file(ext_inputs), src)
    real = extract.extract_bands

    def swapped(*a):
        new = tmp_path / "new"
        shutil.copy(src, new)
        new.replace(src)  # same bytes, another file
        return real(*a)

    monkeypatch.setattr(extract, "extract_bands", swapped)
    with pytest.raises(RuntimeError, match="changed after it was verified"):
        _go(main_root, keep_download=src)
    assert common.read_manifest(main_root) == []
    with pytest.raises(RuntimeError, match="changed after it was verified"):
        extract.same_rows_check(main_root, src, 1, cap=MAIN_CAP)


def test_dirty_tree_and_argument_checks(root, monkeypatch, net):
    monkeypatch.setattr(main_study, "code_commit", lambda: {"commit": "abc", "dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        extract.run(1, root=root, workers=1)
    assert net.calls == [] and not common.ext_dir(root).exists()
    extract.run(1, root=root, workers=1, allow_dirty=True)
    [rec] = common.read_manifest(root)
    assert rec["allow_dirty"] is True and rec["code_commit"] == {"commit": "abc", "dirty": True}
    assert rec["study_settings"] is True and rec["cap_per_band"] == {"100": None, "101": 4033}
    # Its line is refused by a clean run and accepted by another trial run.
    monkeypatch.setattr(main_study, "code_commit", lambda: {"commit": "abc", "dirty": False})
    with pytest.raises(RuntimeError, match="dirty or unknown tree"):
        extract.run(1, root=root, workers=1)
    assert len(extract.run(1, root=root, workers=1, allow_dirty=True)) == 1
    for kw in ({"n": 0}, {"n": 1, "prefetch": 3}, {"n": 1, "prefetch": -1}):
        with pytest.raises(ValueError):
            extract.run(root=root, **kw)


def test_plan_must_match(root):
    path = main_study.plan_path(root, common.MONTH)
    plan = json.loads(path.read_text())
    for change in ({"month": "2024-09"}, {"revision": "x"}, {"n_shards": 61},
                   {"permutation": PERM[::-1]}, {"shard_sha256": {"0": "0" * 64}},
                   {"shard_bytes": {**plan["shard_bytes"], "3": -1}}):
        path.write_text(json.dumps({**plan, **change}))
        with pytest.raises(RuntimeError):
            _go(root)
    # Three files that would not fit in scratch together.
    path.write_text(json.dumps({**plan, "shard_bytes": {s: 2 * 10**9 for s in plan["shard_bytes"]}}))
    with pytest.raises(RuntimeError, match="5 GB"):
        _go(root)


# ---------------------------------------------------------------------------
# Finalise


def test_finalise(full_root, capsys):
    manifest = common.manifest_path(full_root).read_bytes()
    assert extract.main(["finalise", "--root", str(full_root)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "games_per_band": {"100": 61 + 9, "101": 2 * 61 + 9}, "files": 62}
    assert common.manifest_path(full_root).read_bytes() == manifest
    pend, final = [], []
    for s in range(common.N_SHARDS):
        t = pq.read_table(common.games_path(full_root, s))
        assert t.schema == common.GAMES_SCHEMA
        final += t.to_pylist()
        pend += pq.read_table(common.pending_path(full_root, s)).to_pylist()
    assert [g["game"] for g in final] == [g["game"] for g in pend]
    for b in (100, 101):
        # One number per digest, bytewise rank among this band's players only.
        want = sorted({g[c] for g in pend if g["band"] == b for c in ("white_sha", "black_sha")})
        for p, g in zip(pend, final):
            if g["band"] == b:
                assert want[g["white_player"]] == p["white_sha"]
                assert want[g["black_player"]] == p["black_sha"]
        used = {g[c] for g in final if g["band"] == b for c in ("white_player", "black_player")}
        assert used == set(range(len(want)))
        # "Anna", "ANNA" and "anna" are one player, numbered in both bands.
        anna = hashlib.sha256(b"anna").digest()
        assert {g["white_player"] for p, g in zip(pend, final)
                if g["band"] == b and p["white_sha"] == anna} == {want.index(anna)}
    # 400-599: anna, p0..p6 and shard 44's 18 names.
    assert len({g[c] for g in final if g["band"] == 100 for c in ("white_player", "black_player")}) == 26
    # A second run changes nothing; another content is refused.
    before = {p: p.stat().st_mtime_ns for p in common.ext_dir(full_root).rglob("*")}
    assert extract.finalise(full_root)["files"] == 62
    assert {p: p.stat().st_mtime_ns for p in common.ext_dir(full_root).rglob("*")} == before
    shutil.copy(common.games_path(full_root, 1), common.games_path(full_root, 2))
    with pytest.raises(RuntimeError, match="written once"):
        extract.finalise(full_root)


def test_finalise_restart_after_partial_rename(full_root, monkeypatch):
    real, done = extract.os.replace, []

    def flaky(a, b):
        if len(done) == 5:
            raise OSError("killed")
        done.append(b)
        real(a, b)

    monkeypatch.setattr(extract.os, "replace", flaky)
    with pytest.raises(OSError):
        extract.finalise(full_root)
    games = common.ext_dir(full_root) / "games"
    assert len(list(games.iterdir())) == 5  # five renamed, no temporary left
    monkeypatch.setattr(extract.os, "replace", real)
    (games / ".shard-00061.parquet.tmp").write_bytes(b"left by a kill")
    assert extract.finalise(full_root)["files"] == 62
    assert sorted(p.name for p in games.iterdir()) == [common.shard_name(s) for s in range(62)]


def test_finalise_refuses_incomplete_or_wrong_input(full_root):
    def refused(match):
        with pytest.raises(RuntimeError, match=match):
            extract.finalise(full_root)
        assert not (common.ext_dir(full_root) / "games").exists()

    pend = common.pending_path(full_root, 7)
    keep = pend.read_bytes()
    pend.unlink()
    refused("no pending games file")
    t = pq.read_table(common.pending_path(full_root, 8))
    pq.write_table(t, pend)
    refused("of this shard")
    pq.write_table(pq.read_table(io.BytesIO(keep)).slice(1), pend)
    refused("do not match the manifest")
    # Same rows and size of table, one result changed.
    t = pq.read_table(io.BytesIO(keep))
    r = t["result"].to_pylist()
    r[0] = 1.0 - r[0]
    pq.write_table(t.set_column(4, common.PENDING_SCHEMA.field(4), pa.array(r, pa.float32())), pend)
    refused("games_digest")
    pend.write_bytes(keep)
    pos = common.positions_path(full_root, 7)
    keep = pos.read_bytes()
    t = pq.read_table(pos)
    pq.write_table(t.set_column(3, common.POSITIONS_SCHEMA.field(3), pc.negate(t["dP"])), pos,
                   compression="zstd")
    refused(r"positions files .* \[7\]")
    pos.write_bytes(keep)
    path = common.manifest_path(full_root)
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]))
    refused("no manifest line")
    rec = json.loads(lines[-1])
    path.write_text("".join(lines[:-1]) + json.dumps({**rec, "study_settings": False}) + "\n")
    refused("study's caps")
    for bad in ({"allow_dirty": True}, {"code_commit": {"commit": "abc", "dirty": None}}):
        path.write_text("".join(lines[:-1]) + json.dumps({**rec, **bad}) + "\n")
        refused("dirty or unknown tree")


# ---------------------------------------------------------------------------
# Check 1


@pytest.fixture
def main_root(root, ext_inputs):
    """A root holding the main study's own output for shard 44."""
    main_study.run_chunk(common.MONTH, FIRST, root=root, keep_download=_shard_file(ext_inputs),
                         cap=MAIN_CAP, quota=MAIN_QUOTA, workers=1)
    return root


def test_check_same(main_root, ext_inputs, monkeypatch, tmp_path, capsys):
    src = _shard_file(ext_inputs)
    before = _tree(main_root)
    res = extract.same_rows_check(main_root, src, 1, cap=MAIN_CAP)
    assert res["ok"] and res["problems"] == [] and res["shard"] == 44 and res["games"] == MAIN_CAP
    assert res["positions"] > 0
    after = _tree(main_root)
    for name in ("lock", ".gitignore"):
        after.pop(f"scratch/low-ratings/{name}")
    assert after == before  # nothing written outside scratch, nothing left there
    # The selection matters: another cap does not pass.
    assert not extract.same_rows_check(main_root, src, 1, cap=MAIN_CAP + 1)["ok"]
    # Counts: failing while the shard is missing, passing after it is extracted.
    res = extract.eligible_counts_match(main_root)
    assert not res["ok"] and res["shards_checked"] == [] and "not checked" in res["problems"][0]
    _go(main_root)
    assert extract.eligible_counts_match(main_root) == {"ok": True, "shards_checked": [44], "problems": []}

    # CLI: both parts, exit code, --out outside the extension only; downloads when no file is given.
    real = extract.same_rows_check
    monkeypatch.setattr(extract, "same_rows_check", lambda r, f, w: real(r, f, 1, cap=MAIN_CAP))
    out = tmp_path / "check.json"
    capsys.readouterr()
    assert extract.main(["check-same", "--out", str(out), "--root", str(main_root)]) == 0
    assert json.loads(out.read_text())["ok"] is True
    inside = common.check_path(main_root)
    assert extract.main(["check-same", "--out", str(inside), "--root", str(main_root)]) == 1
    assert not inside.exists()

    path = common.manifest_path(main_root)
    rec = json.loads(path.read_text())
    _entry(rec, 3, 1)["time_forfeit"] += 1
    path.write_text(json.dumps(rec) + "\n")
    res = extract.eligible_counts_match(main_root)
    assert not res["ok"] and len(res["problems"]) == 1 and "band 3 class 1" in res["problems"][0]
    assert extract.main(["check-same", "--shard-file", str(src), "--root", str(main_root)]) == 1


@pytest.mark.parametrize("table,column", [("games", "result"), ("games", "rating_diff"),
                                          ("positions", "dQ"), ("positions", "clock")])
def test_check_same_catches_a_tampered_row(main_root, ext_inputs, table, column):
    path = main_study.output_paths(main_root, common.MONTH, FIRST)[table]
    t = pq.read_table(path)
    band0 = {g["game"] for g in pq.read_table(main_study.output_paths(
        main_root, common.MONTH, FIRST)["games"]).to_pylist() if g["band"] == 0}
    values = t[column].to_pylist()
    i = next(k for k, g in enumerate(t["game"].to_pylist()) if g in band0)
    values[i] = None if column == "clock" else (values[i] + 1)
    j = t.schema.get_field_index(column)
    pq.write_table(t.set_column(j, t.schema.field(j), pa.array(values, t.schema.field(j).type)), path)
    res = extract.same_rows_check(main_root, _shard_file(ext_inputs), 1, cap=MAIN_CAP)
    assert res["ok"] is False and res["problems"] == [f"{table}: column {column} differs"]
