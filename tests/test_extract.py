"""Tests for piecevalue.extract on a small synthetic shard (no network)."""

from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import io
import json
import random
import shutil
import urllib.error
import urllib.request

import chess
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from piecevalue import extract
from piecevalue.features import game_hash

MONTH = "2025-09"
REAL_FETCH_DIGESTS = extract.fetch_shard_digests
N_SHARDS = 62
PERM = extract.permutation(MONTH, N_SHARDS)
S5_SHARD, S5_SHARD_2, PLAIN_SHARD = PERM[0], PERM[1], PERM[3]
CAP = 5
QUOTA = 8

SCHEMA = pa.schema(
    [
        ("Event", pa.string()),
        ("Site", pa.string()),
        ("White", pa.string()),
        ("Black", pa.string()),
        ("Result", pa.string()),
        ("WhiteTitle", pa.string()),
        ("BlackTitle", pa.string()),
        ("WhiteElo", pa.int16()),
        ("BlackElo", pa.int16()),
        ("WhiteRatingDiff", pa.int16()),
        ("BlackRatingDiff", pa.int16()),
        ("UTCDate", pa.date32()),
        ("UTCTime", pa.time32("ms")),
        ("ECO", pa.string()),
        ("Opening", pa.string()),
        ("Termination", pa.string()),
        ("TimeControl", pa.string()),
        ("movetext", pa.string()),
    ]
)


def _random_movetext(seed: int, plies: int = 90, clocks: bool = True) -> str:
    rng = random.Random(seed)
    board = chess.Board()
    parts = []
    clk = [180, 180]
    for i in range(plies):
        moves = list(board.legal_moves)
        if not moves:
            break
        caps = [m for m in moves if board.is_capture(m)]
        move = rng.choice(caps) if caps and rng.random() < 0.5 else rng.choice(moves)
        san = board.san(move)
        board.push(move)
        side = i % 2
        clk[side] = max(0, clk[side] - rng.randint(0, 4))
        num = f"{i // 2 + 1}. " if side == 0 else f"{i // 2 + 1}... "
        c = f" {{ [%clk 0:{clk[side] // 60:02d}:{clk[side] % 60:02d}] }}" if clocks else ""
        parts.append(f"{num}{san}{c}")
    return " ".join(parts) + " 1-0"


def _gid(i: int) -> str:
    return f"g{i:07d}"


def _game(i, *, we=900, be=950, result="1-0", tc="180+0", term="Normal", rated=True,
          wt=None, bt=None, site=None, movetext=None, white=None, black=None):
    return {
        "Event": "Rated Blitz game",
        "Site": site if site is not None else f"https://lichess.org/{_gid(i)}",
        "White": white or f"Player{i}W",
        "Black": black or f"Player{i}B",
        "Result": result,
        "WhiteTitle": wt,
        "BlackTitle": bt,
        "WhiteElo": we,
        "BlackElo": be,
        "WhiteRatingDiff": 5 if rated else None,
        "BlackRatingDiff": -5 if rated else None,
        "UTCDate": dt.date(2025, 9, 1 + i % 3),
        "UTCTime": dt.time(i % 24, 0, 0),
        "ECO": "A00",
        "Opening": "Test",
        "Termination": term,
        "TimeControl": tc,
        "movetext": movetext if movetext is not None else _random_movetext(i),
    }


ILLEGAL = "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Ke3 { [%clk 0:02:59] } 1-0"


def _games():
    g = []
    # Band 0 eligible: 12 games, blitz and rapid (one 15+10).
    for i in range(12):
        g.append(_game(i, tc="900+10" if i == 3 else ("600+0" if i % 4 == 1 else "180+2")))
    # Band 7 eligible: 4 good games, then one without clocks and one with an illegal move.
    for i in range(12, 16):
        g.append(_game(i, we=2300, be=2250, tc="300+0", white="TopA", black=f"Top{i}"))
    g.append(_game(16, we=2300, be=2250, movetext=_random_movetext(16, clocks=False)))
    g.append(_game(17, we=2300, be=2250, movetext=ILLEGAL))
    # Shard-level filters.
    g.append(_game(18, rated=False))                  # rated
    g.append(_game(19, result="*"))                   # result
    g.append(_game(20, tc="60+0"))                    # time control: 1+0 bullet
    g.append(_game(21, tc="-"))                       # time control: correspondence
    g.append(_game(22, tc="1800+0"))                  # time control: classical
    g.append(_game(23, tc="garbage+1; DROP TABLE"))   # time control: unparsable
    g.append(_game(24, we=1150, be=1250))             # band: cross-band
    g.append(_game(25, we=750, be=790))               # band: sub-800
    g.append(_game(26, we=None, be=900))              # band: missing rating
    # Band x class filters (band 0 blitz unless noted).
    g.append(_game(27, term="Time forfeit"))          # S5
    g.append(_game(28, term="Time forfeit", tc="600+0"))  # S5 rapid
    g.append(_game(29, term="Time forfeit"))          # S5
    g.append(_game(30, term="Abandoned"))             # termination
    g.append(_game(31, term=None))                    # termination (missing)
    g.append(_game(32, wt="BOT"))                     # bot
    g.append(_game(33, bt="BOT", term="Time forfeit"))  # bot among forfeits
    g.append(_game(34, we=2300, be=2250, site="https://lichess.org/bad'; --"))  # invalid site
    g.append(_game(35, site="http://example.com/abcdefgh"))  # invalid site
    g.append(_game(36, wt="GM"))                      # titled, not a bot: eligible band 0
    g.append(_game(37, we=1010, be=1190))             # band 1 eligible
    g.append(_game(38, we=1010, be=1190, movetext=""))  # band 1, no clock (empty movetext)
    g.append(_game(39, we=2100, be=2000, movetext="1. e4 (1. d4) 1-0 [%clk 0:01:00]"))  # band 6 replay
    return g


def _write_shard(rows, path, time_tz=True):
    """Write rows with the dataset's column types; UTCTime as TIME WITH TIME ZONE like the real data."""
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    if not time_tz:
        pq.write_table(table, path, row_group_size=7)
        return
    con = duckdb.connect()
    con.register("t", table)
    con.execute(
        "COPY (SELECT * REPLACE (CAST(UTCTime AS TIMETZ) AS UTCTime) FROM t) TO $p (FORMAT parquet)",
        {"p": str(path)},
    )
    con.close()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digests(path):
    sha, n = _sha(path), path.stat().st_size
    return {"sha256": {str(s): sha for s in range(N_SHARDS)},
            "bytes": {str(s): n for s in range(N_SHARDS)}}


@pytest.fixture(scope="module")
def shard_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("input")
    rows = _games()
    first = d / extract.shard_file_name(S5_SHARD, N_SHARDS)
    _write_shard(rows, first)
    for s in (S5_SHARD_2, PERM[2], PLAIN_SHARD):
        shutil.copy(first, d / extract.shard_file_name(s, N_SHARDS))
    return d, rows


@pytest.fixture(autouse=True)
def no_network(monkeypatch, shard_dir):
    def boom(*a, **k):
        raise AssertionError("network access in tests")

    # Block the opener that extract actually uses, and the module-level helpers.
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(extract, "download", boom)
    first = shard_dir[0] / extract.shard_file_name(S5_SHARD, N_SHARDS)
    digests = _digests(first)
    monkeypatch.setattr(extract, "fetch_shard_digests", lambda month, n: digests)


def _run(root, shard_dir, shard=S5_SHARD, workers=1, **kw):
    d, _ = shard_dir
    return extract.run_chunk(MONTH, shard, root=root, keep_download=d / extract.shard_file_name(shard, N_SHARDS),
                             cap=CAP, quota=QUOTA, workers=workers, n_shards=N_SHARDS, **kw)


def _bc(rec, band, cls):
    return next(e for e in rec["filters_band_class"] if e["band"] == band and e["cls"] == cls)


def _read(path):
    return pq.read_table(path)


def _expected_order(rows, idx):
    return sorted(idx, key=lambda i: (game_hash(rows[i]["Site"][20:]), i))


def test_filter_counts(tmp_path, shard_dir):
    rec = _run(tmp_path, shard_dir)
    assert rec["filters_shard"] == {
        "total": 40, "rated": 1, "result": 1, "time_control": 4, "band": 3, "remaining": 31,
    }
    b0b, b0r = _bc(rec, 0, 0), _bc(rec, 0, 1)
    assert b0r["passed_shard_filters"] == 5  # 1, 3, 5, 9, 28
    assert b0r["time_forfeit"] == 1 and b0r["termination"] == 1 and b0r["eligible"] == 4
    assert b0b["termination"] == 5 and b0b["time_forfeit"] == 3  # 27, 29, 33 + 30, 31
    assert b0b["bot"] == 1 and b0b["invalid_site"] == 1
    assert b0b["eligible"] == 9  # 0,2,4,6,7,8,10,11,36
    b7 = _bc(rec, 7, 0)
    assert b7["invalid_site"] == 1 and b7["eligible"] == 6
    assert b7["examined"] == 6 and b7["clock"] == 1 and b7["replay"] == 1 and b7["selected"] == 4
    assert b7["replay_unexpected_error"] == 0
    b1 = _bc(rec, 1, 0)
    assert b1["eligible"] == 2 and b1["clock"] == 1 and b1["selected"] == 1
    b6 = _bc(rec, 6, 0)
    assert b6["eligible"] == 1 and b6["replay"] == 1 and b6["selected"] == 0
    # Every band x class adds up.
    for e in rec["filters_band_class"]:
        assert e["passed_shard_filters"] == e["termination"] + e["bot"] + e["invalid_site"] + e["eligible"]
        assert e["examined"] == e["clock"] + e["replay"] + e["selected"]
        assert e["replay_too_long"] == 0
        assert e["s5"]["eligible"] + e["s5"]["bot"] + e["s5"]["invalid_site"] == e["time_forfeit"]
    assert rec["games_per_band"] == {"0": 5, "1": 1, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 4}
    assert rec["utc_first"] == "2025-09-01T00:00:00+00:00" and rec["utc_last"].startswith("2025-09-03")
    assert rec["input_sha256"] == _sha(shard_dir[0] / extract.shard_file_name(S5_SHARD, N_SHARDS))
    assert rec["allow_dirty"] is False and rec["study_settings"] is False
    assert set(rec["seconds"]) == {"download", "filter", "replay", "write"}
    assert rec["file_bytes"]["games"] > 0 and rec["file_bytes"]["input"] > 0
    assert rec["revision"] == extract.REVISION
    assert set(rec["library_versions"]) == {"python", "chess", "duckdb", "pyarrow", "numpy"}


def test_hash_order_cap_and_tables(tmp_path, shard_dir):
    _, rows = shard_dir
    rec = _run(tmp_path, shard_dir)
    paths = extract.output_paths(tmp_path, MONTH, S5_SHARD)
    games = _read(paths["games"])
    assert games.schema == extract.GAMES_SCHEMA
    band0 = [i for i in list(range(12)) + [36]]
    want = [S5_SHARD * 10_000_000 + i for i in _expected_order(rows, band0)[:CAP]]
    got = [g for g, b in zip(games["game"].to_pylist(), games["band"].to_pylist()) if b == 0]
    # Selection: the first CAP eligible games in hash order (all replay cleanly).
    # File order: by game index.
    assert got == sorted(want)
    assert _bc(rec, 0, 0)["examined"] + _bc(rec, 0, 1)["examined"] == CAP
    band7 = _expected_order(rows, [12, 13, 14, 15])
    g7 = games.filter(pa.compute.equal(games["band"], 7))
    assert g7["game"].to_pylist() == sorted(S5_SHARD * 10_000_000 + i for i in band7)
    # Games sorted by game index; player index only in 2200+.
    assert games["game"].to_pylist() == sorted(games["game"].to_pylist())
    for row in games.to_pylist():
        i = row["game"] % 10_000_000
        assert row["rating_diff"] == rows[i]["WhiteElo"] - rows[i]["BlackElo"]
        assert row["result"] == 1.0
        if row["band"] == 7:
            assert row["white_player"] == extract._player_index("topa")
            assert row["black_player"] is not None
        else:
            assert row["white_player"] is None and row["black_player"] is None
    pos = _read(paths["positions"])
    assert pos.schema == extract.POSITIONS_SCHEMA
    assert pos.num_rows == sum(rec["positions_per_band"].values()) == rec["rows_written"]["positions"]
    assert set(pos["game"].to_pylist()) <= set(games["game"].to_pylist())
    assert min(pos["ply"].to_pylist()) >= 16
    assert paths["counts"].exists() and rec["rows_written"]["counts"] > 0


def test_s5_separation(tmp_path, shard_dir):
    _, rows = shard_dir
    rec = _run(tmp_path, shard_dir)
    paths = extract.output_paths(tmp_path, MONTH, S5_SHARD)
    s5 = _read(paths["s5_games"])
    main = _read(paths["games"])
    ids = sorted(g % 10_000_000 for g in s5["game"].to_pylist())
    assert ids == [27, 28, 29]  # forfeits; the bot forfeit (33) is excluded
    assert not set(s5["game"].to_pylist()) & set(main["game"].to_pylist())
    assert s5["game"].to_pylist() == [S5_SHARD * 10_000_000 + i for i in (27, 28, 29)]
    p5 = _read(paths["s5_positions"]).to_pylist()
    assert [(r["game"], r["ply"]) for r in p5] == sorted((r["game"], r["ply"]) for r in p5)
    assert rec["s5"] is True and rec["s5_games_per_band"]["0"] == 3
    assert _bc(rec, 0, 0)["s5"]["bot"] == 1
    assert paths["s5_positions"].exists()
    # A shard outside the first two of the permutation has no S5 output.
    rec2 = _run(tmp_path, shard_dir, shard=PLAIN_SHARD)
    p2 = extract.output_paths(tmp_path, MONTH, PLAIN_SHARD)
    assert rec2["s5"] is False and rec2["s5_games_per_band"] is None
    assert not p2["s5_games"].exists() and "s5" not in _bc(rec2, 0, 0)


def test_quota_from_earlier_lines(tmp_path, shard_dir):
    _run(tmp_path, shard_dir, shard=S5_SHARD)
    rec = _run(tmp_path, shard_dir, shard=S5_SHARD_2)
    assert rec["cap_per_band"]["0"] == QUOTA - CAP
    assert rec["games_per_band"]["0"] == QUOTA - CAP
    assert rec["s5_games_per_band"]["0"] == 3  # S5 has no quota
    rec3 = _run(tmp_path, shard_dir, shard=PLAIN_SHARD)
    assert rec3["cap_per_band"]["0"] == 0 and rec3["games_per_band"]["0"] == 0
    assert _bc(rec3, 0, 0)["examined"] == 0 and _bc(rec3, 0, 0)["eligible"] == 9


def test_plan_file(tmp_path, shard_dir):
    _run(tmp_path, shard_dir)
    plan = json.loads(extract.plan_path(tmp_path, MONTH).read_text())
    assert plan["permutation"][:5] == [44, 19, 41, 10, 4]
    assert plan["seed"] == 202509 and plan["n_shards"] == N_SHARDS
    assert plan["cap"] == CAP and plan["quota"] == QUOTA and plan["revision"] == extract.REVISION
    with pytest.raises(RuntimeError):
        extract.run_chunk(MONTH, PLAIN_SHARD, root=tmp_path, keep_download=shard_dir[0] / "x",
                          cap=CAP + 1, quota=QUOTA, workers=1, n_shards=N_SHARDS)


def test_idempotent_skip_and_redo(tmp_path, shard_dir):
    rec = _run(tmp_path, shard_dir)
    paths = extract.output_paths(tmp_path, MONTH, S5_SHARD)
    before = {k: p.read_bytes() for k, p in paths.items()}
    mtimes = {k: p.stat().st_mtime_ns for k, p in paths.items()}
    assert _run(tmp_path, shard_dir) is None
    assert {k: p.stat().st_mtime_ns for k, p in paths.items()} == mtimes
    assert len(extract.read_manifest(tmp_path, MONTH)) == 1
    # Delete the manifest line and damage an output: the chunk is redone from scratch.
    extract.manifest_path(tmp_path, MONTH).write_text("")
    paths["positions"].write_bytes(b"stale")
    rec2 = _run(tmp_path, shard_dir)
    assert rec2 is not None
    assert {k: p.read_bytes() for k, p in paths.items()} == before
    assert rec2["filters_band_class"] == rec["filters_band_class"]
    assert len(extract.read_manifest(tmp_path, MONTH)) == 1
    assert not list(paths["games"].parent.glob(".*tmp"))


def test_deterministic_across_roots_and_workers(tmp_path, shard_dir):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, shard_dir, workers=1)
    _run(b, shard_dir, workers=4)
    pa_, pb_ = extract.output_paths(a, MONTH, S5_SHARD), extract.output_paths(b, MONTH, S5_SHARD)
    for k in pa_:
        assert _read(pa_[k]).equals(_read(pb_[k])), k
        assert pa_[k].read_bytes() == pb_[k].read_bytes(), k


def test_small_batches_match_sequential(tmp_path, shard_dir, monkeypatch):
    """A cap of 1 forces stopping mid-batch; the result is the first passing game in hash order."""
    _, rows = shard_dir
    rec = extract.run_chunk(MONTH, S5_SHARD, root=tmp_path, cap=1, quota=QUOTA, workers=1,
                            n_shards=N_SHARDS,
                            keep_download=shard_dir[0] / extract.shard_file_name(S5_SHARD, N_SHARDS))
    games = _read(extract.output_paths(tmp_path, MONTH, S5_SHARD)["games"])
    order7 = _expected_order(rows, [12, 13, 14, 15, 16, 17])
    first_ok = next(i for i in order7 if i not in (16, 17))
    g7 = [g % 10_000_000 for g, b in zip(games["game"].to_pylist(), games["band"].to_pylist()) if b == 7]
    assert g7 == [first_ok]
    g0 = [g % 10_000_000 for g, b in zip(games["game"].to_pylist(), games["band"].to_pylist()) if b == 0]
    assert g0 == [_expected_order(rows, list(range(12)) + [36])[0]]
    examined = order7.index(first_ok) + 1
    assert _bc(rec, 7, 0)["examined"] == examined


def test_counts_failure_aborts(tmp_path, shard_dir, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("counts broke")

    monkeypatch.setattr(extract.counts_mod, "write_counts", fail)
    with pytest.raises(RuntimeError, match="counts broke"):
        _run(tmp_path, shard_dir)
    assert extract.read_manifest(tmp_path, MONTH) == []


def test_keep_download_not_deleted_and_name_checked(tmp_path, shard_dir):
    d, _ = shard_dir
    src = d / extract.shard_file_name(S5_SHARD, N_SHARDS)
    _run(tmp_path, shard_dir)
    assert src.exists()
    wrong = tmp_path / "other.parquet"
    shutil.copy(src, wrong)
    with pytest.raises(ValueError):
        extract.run_chunk(MONTH, PLAIN_SHARD, root=tmp_path, keep_download=wrong, cap=CAP,
                          quota=QUOTA, workers=1, n_shards=N_SHARDS)


def test_validation():
    for bad in ("2025-9", "2025-09/../x", "../2025-09", "2025-13", 202509, "2025-09\n"):
        with pytest.raises(ValueError):
            extract.validate_month(bad)
    for bad in (-1, 62, "3", 1.0, True):
        with pytest.raises(ValueError):
            extract.validate_shard(bad, 62)
    with pytest.raises(ValueError):
        extract.n_shards_of("2023-01")
    url = extract.shard_url(MONTH, 44, 62)
    assert url == ("https://huggingface.co/datasets/Lichess/standard-chess-games/resolve/"
                   f"{extract.REVISION}/data/year=2025/month=09/train-00044-of-00062.parquet")


def test_download_refuses_plain_http(tmp_path, monkeypatch):
    monkeypatch.undo()  # restore the real download; the URL check fails before any I/O
    with pytest.raises(ValueError):
        extract.download("http://example.com/x.parquet", tmp_path / "x")


def test_cli_run(tmp_path, shard_dir, monkeypatch):
    d, _ = shard_dir
    # main() runs with the study's cap and quota; inject the test values.
    real = extract.run

    def run(month, n, **kw):
        return real(month, n, cap=CAP, quota=QUOTA, workers=1, **kw)

    monkeypatch.setattr(extract, "run", run)
    src = d / extract.shard_file_name(S5_SHARD, N_SHARDS)
    assert extract.main(["run", "--month", MONTH, "--shards", "1", "--keep-download", str(src),
                         "--root", str(tmp_path)]) == 0
    assert [r["shard"] for r in extract.read_manifest(tmp_path, MONTH)] == [S5_SHARD]
    # The next pending shard is PERM[1]; a file named for PERM[0] is refused.
    assert extract.main(["run", "--month", MONTH, "--shards", "1", "--keep-download", str(src),
                         "--root", str(tmp_path)]) == 1
    assert extract.main(["run", "--month", "2025-9", "--root", str(tmp_path)]) == 1


# ---------------------------------------------------------------------------
# Review fixes: provenance, quota stop, manifest robustness, schema, edges, limits, network


def test_schema_nullability():
    nullable = {f.name for s in (extract.GAMES_SCHEMA, extract.POSITIONS_SCHEMA) for f in s if f.nullable}
    assert nullable == {"clock", "white_player", "black_player"}
    assert extract.GAMES_SCHEMA.field("rating_diff").type == pa.int32()


def test_real_run_refuses_dirty_tree(tmp_path, shard_dir, monkeypatch):
    d, _ = shard_dir
    src = d / extract.shard_file_name(S5_SHARD, N_SHARDS)
    monkeypatch.setattr(extract, "code_commit", lambda: {"commit": "abc", "dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        extract.run_chunk(MONTH, S5_SHARD, root=tmp_path, keep_download=src, workers=1,
                          n_shards=N_SHARDS)
    assert extract.read_manifest(tmp_path, MONTH) == []
    rec = extract.run_chunk(MONTH, S5_SHARD, root=tmp_path, keep_download=src, workers=1,
                            n_shards=N_SHARDS, allow_dirty=True)
    assert rec["allow_dirty"] is True and rec["study_settings"] is True
    assert rec["code_commit"] == {"commit": "abc", "dirty": True}
    assert rec["cap_per_band"]["0"] == extract.CAP


def test_code_commit_counts_untracked_source(monkeypatch):
    calls = []

    class R:
        returncode = 0
        stdout = "?? src/piecevalue/new.py\n"

    def fake_run(args, **kw):
        calls.append(args)
        return R()

    monkeypatch.setattr(extract.subprocess, "run", fake_run)
    assert extract.code_commit()["dirty"] is True
    status = calls[1]
    assert "--untracked-files=all" in status
    assert {"src", "scripts", "pyproject.toml", "uv.lock"} <= set(status)
    assert "--untracked-files=no" not in status


def test_run_stops_at_full_quota_except_s5(tmp_path, shard_dir):
    d, _ = shard_dir
    extract.ensure_plan(tmp_path, MONTH, N_SHARDS, CAP, QUOTA)
    full = {str(b): QUOTA for b in range(extract.N_BANDS)}
    extract.append_manifest(tmp_path, MONTH, {"shard": PERM[10], "games_per_band": full})

    def run1(shard):
        return extract.run(MONTH, 1, root=tmp_path, cap=CAP, quota=QUOTA, workers=1,
                           n_shards=N_SHARDS,
                           keep_download=d / extract.shard_file_name(shard, N_SHARDS))

    r1 = run1(S5_SHARD)
    assert [r["shard"] for r in r1] == [S5_SHARD]
    assert r1[0]["games_per_band"]["0"] == 0 and r1[0]["s5_games_per_band"]["0"] == 3
    r2 = run1(S5_SHARD_2)
    assert [r["shard"] for r in r2] == [S5_SHARD_2]
    assert run1(PERM[2]) == []  # month complete: no download, no line
    assert [r["shard"] for r in extract.read_manifest(tmp_path, MONTH)] == [PERM[10], S5_SHARD, S5_SHARD_2]
    # run_chunk on a non-S5 shard also does nothing.
    assert extract.run_chunk(MONTH, PERM[2], root=tmp_path, cap=CAP, quota=QUOTA, workers=1,
                             n_shards=N_SHARDS) is None


def test_torn_manifest_line(tmp_path, caplog):
    path = extract.manifest_path(tmp_path, MONTH)
    path.parent.mkdir(parents=True)
    path.write_text('{"shard": 1, "games_per_band": {}}\n{"shard": 2, "gam')
    with caplog.at_level("WARNING"):
        recs = extract.read_manifest(tmp_path, MONTH)
    assert [r["shard"] for r in recs] == [1]
    assert "torn" in caplog.text
    extract.append_manifest(tmp_path, MONTH, {"shard": 3})
    assert [r["shard"] for r in extract.read_manifest(tmp_path, MONTH)] == [1, 3]
    # A complete last line without a newline is kept and terminated.
    path.write_text('{"shard": 1}')
    extract.append_manifest(tmp_path, MONTH, {"shard": 4})
    assert [r["shard"] for r in extract.read_manifest(tmp_path, MONTH)] == [1, 4]
    assert path.read_text().endswith("\n")
    path.write_text('{"shard": 1}\n{bad}\n')
    with pytest.raises(RuntimeError):
        extract.read_manifest(tmp_path, MONTH)


def _edge_rows():
    long_mt = ("1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } "
               + "2. Nf3 { " + "x" * extract.MAX_MOVETEXT_CHARS + " } 1-0")
    huge = "9" * 400
    clk_mt = " ".join(
        f"{i // 2 + 1}{'.' if i % 2 == 0 else '...'} {m} {{ [%clk {huge if i % 2 == 0 else '0'}:00:00] }}"
        for i, m in enumerate(["Nf3", "Nf6", "Ng1", "Ng8"] * 12)
    ) + " 1/2-1/2"
    return [
        _game(0, tc="178+0"),                 # excluded (d 178)
        _game(1, tc="179+0"),                 # blitz
        _game(2, tc="478+0"),                 # blitz
        _game(3, tc="479+0"),                 # rapid
        _game(4, tc="1498+0"),                # rapid
        _game(5, tc="1499+0"),                # excluded (d 1499)
        _game(6, we=799, be=799),             # excluded (under 800)
        _game(7, we=800, be=999),             # band 0
        _game(8, we=2199, be=2000),           # band 6
        _game(9, we=2200, be=2199),           # cross-band: excluded
        _game(10, we=2200, be=2200),          # band 7
        _game(11, we=2200, be=32000),         # band 7, extreme rating difference
        _game(12, we=1000, be=1199),          # band 1
        _game(13, we=1400, be=1599, movetext=long_mt),  # band 3, movetext too long
        _game(14, we=1600, be=1799, movetext=clk_mt),   # band 4, absurd clock value
    ]


def test_band_class_edges_limits_and_time_types(tmp_path, monkeypatch):
    rows = _edge_rows()
    for time_tz in (True, False):
        d = tmp_path / f"in-{time_tz}"
        d.mkdir()
        src = d / extract.shard_file_name(S5_SHARD, N_SHARDS)
        _write_shard(rows, src, time_tz=time_tz)
        monkeypatch.setattr(extract, "fetch_shard_digests", lambda m, n, src=src: _digests(src))
        root = tmp_path / f"root-{time_tz}"
        rec = extract.run_chunk(MONTH, S5_SHARD, root=root, keep_download=src, cap=50, quota=100,
                                workers=1, n_shards=N_SHARDS)
        assert rec["filters_shard"] == {"total": 15, "rated": 0, "result": 0, "time_control": 2,
                                        "band": 2, "remaining": 11}
        passed = {(e["band"], e["cls"]): e["passed_shard_filters"]
                  for e in rec["filters_band_class"] if e["passed_shard_filters"]}
        assert passed == {(0, 0): 3, (0, 1): 2, (1, 0): 1, (3, 0): 1, (4, 0): 1, (6, 0): 1, (7, 0): 2}
        assert _bc(rec, 3, 0)["replay"] == 1 and _bc(rec, 3, 0)["replay_too_long"] == 1
        assert _bc(rec, 4, 0)["examined"] == 1 and _bc(rec, 4, 0)["selected"] + _bc(rec, 4, 0)["replay"] == 1
        games = pq.read_table(extract.output_paths(root, MONTH, S5_SHARD)["games"]).to_pylist()
        rd = {g["game"] % 10_000_000: g["rating_diff"] for g in games}
        assert rd[11] == 2200 - 32000 and rd[10] == 0
        suffix = "+00:00" if time_tz else ""
        assert rec["utc_first"] == "2025-09-01T00:00:00" + suffix
        # Mean-rating inputs: games 10 (2200 + 2200) and 11 (2200 + 32000); game 8 (2199 + 2000).
        assert (_bc(rec, 7, 0)["rating_sum"], _bc(rec, 7, 0)["rating_n"]) == (4400 + 34200, 2)
        assert (_bc(rec, 6, 0)["rating_sum"], _bc(rec, 6, 0)["rating_n"]) == (4199, 1)


def test_unexpected_errors_counted_then_abort(tmp_path, shard_dir, monkeypatch):
    real_sel = extract.features.select_positions
    bad_rows = {_gid(i) for i in (12, 13)}

    def flaky(r, h):
        if h in {game_hash(g) for g in bad_rows}:
            raise OverflowError("boom")
        return real_sel(r, h)

    monkeypatch.setattr(extract.features, "select_positions", flaky)
    rec = _run(tmp_path, shard_dir)
    assert _bc(rec, 7, 0)["replay_unexpected_error"] == 2 and _bc(rec, 7, 0)["selected"] == 2
    monkeypatch.setattr(extract.features, "select_positions",
                        lambda r, h: (_ for _ in ()).throw(OverflowError("always")))
    with pytest.raises(RuntimeError, match="unexpected replay errors"):
        _run(tmp_path / "b", shard_dir)


def test_keep_download_sha_mismatch(tmp_path, shard_dir, monkeypatch):
    bad = _digests(shard_dir[0] / extract.shard_file_name(S5_SHARD, N_SHARDS))
    bad["sha256"] = {k: "0" * 64 for k in bad["sha256"]}
    monkeypatch.setattr(extract, "fetch_shard_digests", lambda m, n: bad)
    with pytest.raises(RuntimeError, match="SHA-256"):
        _run(tmp_path, shard_dir)
    assert extract.read_manifest(tmp_path, MONTH) == []


def test_row_count_above_stride_refused(tmp_path, shard_dir, monkeypatch):
    monkeypatch.setattr(extract, "GAME_INDEX_STRIDE", 39)
    with pytest.raises(RuntimeError, match="stride"):
        _run(tmp_path, shard_dir)


def test_workdir_removed_on_failure(tmp_path, shard_dir, monkeypatch):
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(extract, "_process", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        _run(tmp_path / "root", shard_dir, scratch=scratch)
    assert list(scratch.iterdir()) == []


def test_host_allowlist():
    ok = ["https://huggingface.co/x", "https://cdn-lfs.huggingface.co/x", "https://us.aws.cdn.hf.co/x",
          "https://cas-bridge.xethub.hf.co/x"]
    bad = ["http://huggingface.co/x", "https://evilhf.co/x", "https://huggingface.co.evil.com/x",
           "https://hf.co.example/x", "ftp://huggingface.co/x", "https://evil.com/huggingface.co"]
    assert all(extract.host_allowed(u) for u in ok)
    assert not any(extract.host_allowed(u) for u in bad)
    h = extract._AllowedHostRedirect()
    req = urllib.request.Request("https://huggingface.co/x")
    with pytest.raises(urllib.error.HTTPError):
        h.redirect_request(req, None, 302, "Found", {}, "https://evil.com/x")


class FakeResp:
    def __init__(self, body: bytes, headers=None, url="https://huggingface.co/x", fail_after=None):
        self._b = io.BytesIO(body)
        self.headers = {"Content-Length": str(len(body))} if headers is None else headers
        self._url = url
        self._fail_after = fail_after

    def read(self, n=-1):
        if self._fail_after is not None and self._b.tell() >= self._fail_after:
            raise http.client.IncompleteRead(b"")
        return self._b.read(n)

    def geturl(self):
        return self._url

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def _real_download(monkeypatch):
    monkeypatch.undo()  # restore extract.download (the URL opener stays faked below)
    monkeypatch.setattr(extract.time, "sleep", lambda s: None)


def test_download_checks(tmp_path, monkeypatch):
    _real_download(monkeypatch)
    body = b"PAR1" + b"x" * 100 + b"PAR1"
    sha = hashlib.sha256(body).hexdigest()
    url = "https://huggingface.co/x.parquet"
    monkeypatch.setattr(extract, "_open_url", lambda u, timeout: FakeResp(body))
    assert extract.download(url, tmp_path / "a", expected_size=len(body), expected_sha256=sha) == (len(body), sha)
    assert (tmp_path / "a").read_bytes() == body
    with pytest.raises(RuntimeError, match="SHA-256"):
        extract.download(url, tmp_path / "b", expected_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="expected size"):
        extract.download(url, tmp_path / "c", expected_size=len(body) + 1)
    monkeypatch.setattr(extract, "_open_url", lambda u, timeout: FakeResp(body, headers={}))
    with pytest.raises(RuntimeError, match="Content-Length"):
        extract.download(url, tmp_path / "d")
    # IncompleteRead is retried, then succeeds.
    calls = []

    def flaky(u, timeout):
        calls.append(1)
        return FakeResp(body, fail_after=0 if len(calls) == 1 else None)

    monkeypatch.setattr(extract, "_open_url", flaky)
    assert extract.download(url, tmp_path / "e", expected_sha256=sha)[1] == sha and len(calls) == 2
    with pytest.raises(extract.DownloadDeadline):
        extract.download(url, tmp_path / "f", deadline_s=0)
    with pytest.raises(ValueError):
        extract.download("http://huggingface.co/x", tmp_path / "g")
    with pytest.raises(ValueError):
        extract.download("https://example.com/x", tmp_path / "g")
    assert not list(tmp_path.glob("*.part"))


def test_fetch_shard_digests(monkeypatch):
    n = 3
    base = "data/year=2025/month=09/"

    def entry(s, total=n):
        return {"type": "file", "path": f"{base}train-{s:05d}-of-{total:05d}.parquet", "size": 10,
                "lfs": {"oid": f"{s:064x}", "size": 1000 + s}}

    pages = {
        extract.tree_url(MONTH): ([entry(0), entry(1)],
                                  '<https://huggingface.co/api/next?cursor=abc>; rel="next"'),
        "https://huggingface.co/api/next?cursor=abc": ([entry(2)], ""),
    }

    def fake(url, timeout):
        body, link = pages[url]
        data = json.dumps(body).encode()
        return FakeResp(data, headers={"Link": link} if link else {})

    monkeypatch.setattr(extract, "_open_url", fake)
    got = REAL_FETCH_DIGESTS(MONTH, n)
    assert got["sha256"] == {str(s): f"{s:064x}" for s in range(n)}
    assert got["bytes"] == {"0": 1000, "1": 1001, "2": 1002}
    with pytest.raises(RuntimeError, match="entries"):
        REAL_FETCH_DIGESTS(MONTH, 4)
    pages["https://huggingface.co/api/next?cursor=abc"] = ([entry(2, total=9)], "")
    with pytest.raises(RuntimeError, match="unexpected tree entry"):
        REAL_FETCH_DIGESTS(MONTH, n)
    pages[extract.tree_url(MONTH)] = ([entry(0), entry(1)], '<https://evil.com/next>; rel="next"')
    with pytest.raises(RuntimeError, match="not an allowed"):
        REAL_FETCH_DIGESTS(MONTH, n)


def test_rating_sums_main_and_s5(tmp_path, shard_dir):
    rec = _run(tmp_path, shard_dir)
    for e in rec["filters_band_class"]:
        assert e["rating_n"] == e["selected"] and e["s5"]["rating_n"] == e["s5"]["selected"]
    # Band 0 games are 900 v 950 (1850 per game): 5 selected over both classes.
    assert sum(_bc(rec, 0, c)["rating_sum"] for c in (0, 1)) == 5 * 1850
    assert sum(_bc(rec, 0, c)["rating_n"] for c in (0, 1)) == 5
    for c in (0, 1):
        assert _bc(rec, 0, c)["rating_sum"] == 1850 * _bc(rec, 0, c)["rating_n"]
    # Band 7: four games of 2300 v 2250 (games 16 and 17 fail clock and replay).
    assert (_bc(rec, 7, 0)["rating_sum"], _bc(rec, 7, 0)["rating_n"]) == (4 * 4550, 4)
    # Band 1: game 37, 1010 v 1190 (game 38 has no clock).
    assert (_bc(rec, 1, 0)["rating_sum"], _bc(rec, 1, 0)["rating_n"]) == (2200, 1)
    # S5, band 0: forfeits 27 and 29 (blitz) and 28 (rapid), 900 v 950.
    assert (_bc(rec, 0, 0)["s5"]["rating_sum"], _bc(rec, 0, 0)["s5"]["rating_n"]) == (3700, 2)
    assert (_bc(rec, 0, 1)["s5"]["rating_sum"], _bc(rec, 0, 1)["s5"]["rating_n"]) == (1850, 1)


def test_positions_sorted_by_game_then_ply(tmp_path, shard_dir):
    _run(tmp_path, shard_dir)
    pos = _read(extract.output_paths(tmp_path, MONTH, S5_SHARD)["positions"])
    keys = list(zip(pos["game"].to_pylist(), pos["ply"].to_pylist()))
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert "anchor" in pos.column_names


def test_rows_not_committed_go_to_local(tmp_path, shard_dir, monkeypatch):
    monkeypatch.setattr(extract, "ROWS_COMMITTED", {MONTH: False})
    rec = _run(tmp_path, shard_dir)
    name = f"shard-{S5_SHARD:05d}.parquet"
    assert rec["rows_path"] == {
        "games": f"data/local/games/{MONTH}/{name}",
        "positions": f"data/local/positions/{MONTH}/{name}",
        "s5_games": f"data/local/games/{MONTH}/s5-{name}",
        "s5_positions": f"data/local/positions/{MONTH}/s5-{name}",
        "counts": f"data/counts/{MONTH}/{name}",
    }
    for rel in rec["rows_path"].values():
        assert (tmp_path / rel).exists()
    assert not (tmp_path / "data" / "games").exists()
    assert not (tmp_path / "data" / "positions").exists()
    assert extract.ROWS_COMMITTED.get("2099-01", False) is False


def test_rows_committed_flags():
    assert extract.ROWS_COMMITTED == {"2025-09": True, "2024-09": True}
    assert "local" not in extract.output_paths(extract.Path("."), "2024-09", 0)["games"].parts
    assert "local" in extract.output_paths(extract.Path("."), "2099-01", 0)["games"].parts
    assert "local" not in extract.output_paths(extract.Path("."), "2025-09", 0)["games"].parts
    assert "local" not in extract.output_paths(extract.Path("."), "2024-09", 0)["counts"].parts
