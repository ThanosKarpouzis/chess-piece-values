"""Cross-check of piecevalue.features against an independent reference.

tests/fixtures/games-200.pgn holds 200 games (real Lichess games from a CC0 shard plus a
few crafted ones). tests/fixtures/expected.json was written by tests/fixtures/build_expected.py,
which does not import piecevalue. The hand-checked tests at the bottom use literal values
worked out by hand from the moves, not produced by any code.

The real games come from the public Lichess database (CC0). Their game ids, player names, dates
and tournament links are replaced with made-up ones. The moves and ratings are unchanged.
"""
import json
import math
from pathlib import Path

import pytest

from piecevalue.features import (
    Signature,
    candidates,
    clock_seconds,
    game_hash,
    parse_movetext,
    phase_bin,
    position_row,
    replay,
    select_positions,
)

FIX = Path(__file__).parent / "fixtures"


def _load_games():
    games = {}
    blocks = []
    for line in (FIX / "games-200.pgn").read_text().splitlines():
        if line.startswith("[Event "):
            blocks.append([])
        if blocks:
            blocks[-1].append(line)
    for lines in blocks:
        headers = {}
        i = 0
        while i < len(lines) and lines[i].startswith("["):
            k, v = lines[i][1:-1].split(" ", 1)
            headers[k] = v.strip('"')
            i += 1
        movetext = " ".join(x.strip() for x in lines[i:] if x.strip())
        gid = headers["Site"].rsplit("/", 1)[-1]
        games[gid] = (headers, movetext)
    return games


GAMES = _load_games()
EXPECTED = json.loads((FIX / "expected.json").read_text())


def _movetext(gid):
    return GAMES[gid][1]


def test_fixture_is_complete():
    assert len(GAMES) == 200
    assert set(GAMES) == set(EXPECTED)
    for headers, mt in GAMES.values():
        for key in ("Site", "White", "Black", "Result", "WhiteElo", "BlackElo", "TimeControl", "Termination"):
            assert key in headers
        assert mt.endswith(headers["Result"])


def _same_row(got, exp):
    assert set(got) == set(exp)
    for k, v in exp.items():
        if k == "clock":
            if v is None:
                assert got[k] is None, k
            else:
                assert got[k] is not None and abs(got[k] - v) <= 1e-9, (k, got[k], v)
        elif isinstance(v, bool):
            assert got[k] is v, (k, got[k], v)
        else:
            assert got[k] == v, (k, got[k], v)


@pytest.mark.parametrize("gid", sorted(EXPECTED))
def test_game_against_reference(gid):
    exp = EXPECTED[gid]
    h = game_hash(gid)
    assert h == exp["game_hash"]
    r = replay(_movetext(gid))
    assert r.n_plies == exp["n_plies"]
    assert candidates(r) == exp["candidates"]
    sel = select_positions(r, h)
    assert [[t, bool(a)] for t, a in sel] == exp["selected"]
    assert len(sel) == len(exp["rows"])
    for (t, a), erow in zip(sel, exp["rows"]):
        _same_row(position_row(r, t, a), erow)


# ---------------------------------------------------------------------------
# Hand-checked tests. Every literal below was worked out by hand from the moves.
# Crafted game crft05aa (white a-pawn promotes to a bishop on b8, a dark square):
#  1. a4 b5 2. axb5 a6 3. bxa6 e6 4. a7 Nf6 5. axb8=B Bb7 6. e3 Bxg2 7. h3 Bxf1
#  8. Kxf1 Be7 9. Ke2 Bf8 10. Kf1 Be7 ... (32 plies; shuffles after move 8).
# Square colours: a1 is dark; c1 (file 2, rank 0) dark; f1 (5, 0) light; b8 (1, 7) dark;
# c8 (2, 7) light; f8 (5, 7) dark; g2 (6, 1) light.
# ---------------------------------------------------------------------------


def test_same_coloured_bishops_are_not_a_pair():
    r = replay(_movetext("crft05aa"))
    assert r.n_plies == 32
    # t=8, before the promotion: White has c1 (dark) and f1 (light), Black c8 (light) and f8 (dark).
    s = r.signatures[8]
    assert s == Signature((8, 2, 2, 2, 1), (6, 2, 2, 2, 1), True, True)
    # t=9: the new bishop on b8 gives White three bishops, still both shades, so a pair.
    assert r.signatures[9] == Signature((7, 2, 3, 2, 1), (6, 1, 2, 2, 1), True, True)
    # t=14 (after 7...Bxf1): White has c1 and b8, both dark: two bishops, no pair.
    assert r.signatures[14] == Signature((6, 2, 2, 2, 1), (6, 1, 2, 2, 1), False, True)
    # t=15 (after 8.Kxf1): Black is down to the f8 bishop.
    assert r.signatures[15] == Signature((6, 2, 2, 2, 1), (6, 1, 1, 2, 1), False, False)
    row = position_row(r, 20, False)
    assert row["dB"] == 1 and row["BP"] == 0


def test_promotion_flag_turns_true_at_the_promotion_ply():
    r = replay(_movetext("crft05aa"))
    assert all(p is False for p in r.promoted[:9])  # plies 0..8
    assert all(p is True for p in r.promoted[9:])  # promotion is ply 9 (5.axb8=B), sticky after
    q = replay(_movetext("crft11aa"))  # same line, promotes to a queen
    assert q.promoted[8] is False and q.promoted[9] is True
    assert q.signatures[9].white == (7, 2, 2, 2, 2)
    n = replay(_movetext("crft06aa"))  # promotes to a knight: three White knights
    assert n.signatures[9].white == (7, 3, 2, 2, 1)
    assert n.signatures[9].black == (6, 1, 2, 2, 1)
    assert n.promoted[8] is False and n.promoted[9] is True


def test_black_underpromotion_to_rook():
    # crft12aa: 1.Nf3 a5 2.Ng1 a4 3.Nf3 a3 4.Ng1 axb2 5.Nf3 bxa1=R ... (28 plies)
    r = replay(_movetext("crft12aa"))
    assert r.n_plies == 28
    assert r.signatures[8] == Signature((7, 2, 2, 2, 1), (8, 2, 2, 2, 1), True, True)
    assert r.promoted[9] is False and r.promoted[10] is True
    assert r.signatures[10] == Signature((7, 2, 2, 1, 1), (7, 2, 2, 3, 1), True, True)
    assert candidates(r) == list(range(16, 28))  # last signature change is ply 10, so t >= 16 binds
    # clocks (White 300-2k, Black 300-3k): t=16 gives 286 and 279; ln(287/280)=ln(1.025)=0.02469 -> 0.025
    assert position_row(r, 16, False) == {
        "ply": 16, "plies_to_end": 12, "dP": 0, "dN": 0, "dB": 0, "dR": -2, "dQ": 0, "BP": 0,
        "phase": 0, "stm": 1, "clock": pytest.approx(0.025, abs=1e-9), "promoted": True, "anchor": False,
    }


def test_berserk_clocks_before_black_moves():
    # crft02ab: White berserked in a 180+0 arena game: first White clock 1:30, Black 3:00.
    # White clock after its k-th move 90-2k, Black 180-3k.
    r = replay(_movetext("crft02ab"))
    assert r.clocks[0] == 90 and r.clocks[1] == 180
    assert clock_seconds(r, 0) == (90, 180)  # nobody has moved: first values are used
    assert clock_seconds(r, 1) == (90, 180)  # White moved once; Black still uses its first value
    assert clock_seconds(r, 2) == (90, 180)
    assert clock_seconds(r, 3) == (88, 180)
    assert clock_seconds(r, 4) == (88, 177)
    assert clock_seconds(r, 16) == (76, 159)
    # Black berserked instead (crft09aa): White 180-3k, Black 90-2k
    b = replay(_movetext("crft09aa"))
    assert clock_seconds(b, 1) == (180, 90)


def test_anchor_row_with_berserk_clock():
    # crft02ab has only shuffles (no captures): every candidate is balanced, hash % 4 == 0.
    r = replay(_movetext("crft02ab"))
    assert game_hash("crft02ab") % 4 == 0
    assert candidates(r) == list(range(16, 24))
    assert select_positions(r, game_hash("crft02ab")) == [(16, True)]
    # clock: ln(77/160) = -0.731368, /0.025 = -29.25 -> -29 -> -0.725
    row = position_row(r, 16, True)
    assert row == {
        "ply": 16, "plies_to_end": 8, "dP": 0, "dN": 0, "dB": 0, "dR": 0, "dQ": 0, "BP": 0,
        "phase": 0, "stm": 1, "clock": pytest.approx(-0.725, abs=1e-9), "promoted": False, "anchor": True,
    }


def test_no_anchor_when_hash_not_divisible_by_four():
    r = replay(_movetext("crft14aa"))  # shuffles only, 28 plies
    assert game_hash("crft14aa") % 4 != 0
    assert candidates(r) == list(range(16, 28))
    assert select_positions(r, game_hash("crft14aa")) == []
    r13 = replay(_movetext("crft13aa"))
    assert game_hash("crft13aa") % 4 == 0
    assert select_positions(r13, game_hash("crft13aa")) == [(16, True)]


def test_game_ending_in_check_has_no_final_candidate():
    # crft03aa: 1.e4 d6 then 20 plies of knight shuffles, 12.Bb5+ at ply 23 ends the game.
    r = replay(_movetext("crft03aa"))
    assert r.n_plies == 23
    assert r.in_check[23] is True and r.in_check[22] is False
    assert candidates(r) == [16, 17, 18, 19, 20, 21, 22]
    # Fool's mate: 4 plies, ends in checkmate, nothing can be a candidate.
    m = replay(_movetext("crft01aa"))
    assert m.n_plies == 4 and m.in_check[4] is True and candidates(m) == []
    assert select_positions(m, game_hash("crft01aa")) == []


def test_check_in_the_middle_removes_only_that_ply():
    # crft04aa: as crft03aa, then 12...c6 13.Be2 Nf6 14.Bd3 Ng8 15.Be2 Nf6 (30 plies).
    r = replay(_movetext("crft04aa"))
    assert r.n_plies == 30
    assert r.in_check[23] is True
    assert candidates(r) == [16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29]


def test_phase_bins_at_the_boundaries():
    full = (8, 2, 2, 2, 1)  # non-pawn material 3*4 + 10 + 9 = 31
    assert phase_bin(Signature(full, full, True, True)) == 0  # 62
    # 31 + Black N1 B2 (9) = 40 -> middle
    assert phase_bin(Signature(full, (8, 1, 2, 0, 0), True, True)) == 1
    # 31 + two rooks (10) = 41 -> heavy
    assert phase_bin(Signature(full, (8, 0, 0, 2, 0), False, False)) == 0
    # four rooks: 20 -> light
    assert phase_bin(Signature((8, 0, 0, 2, 0), (8, 0, 0, 2, 0), False, False)) == 2
    # 10 + (N2 6 + R1 5 = 11) = 21 -> middle
    assert phase_bin(Signature((8, 0, 0, 2, 0), (8, 2, 0, 1, 0), False, False)) == 1
    # crft05aa at ply 20: White 3*(2+2)+10+9 = 31, Black 3*(1+1)+10+9 = 25: total 56 -> heavy
    r = replay(_movetext("crft05aa"))
    assert phase_bin(r.signatures[20]) == 0


def test_position_row_in_the_promotion_game():
    r = replay(_movetext("crft05aa"))
    assert candidates(r) == list(range(19, 32))
    # ply 20: White P6 N2 B2 R2 Q1 vs Black P6 N1 B1 R2 Q1; White to move; clocks 282 and 273,
    # ln(283/274) = 0.03232, /0.025 = 1.29 -> 1 -> 0.025
    assert clock_seconds(r, 20) == (282, 273)
    assert position_row(r, 20, False) == {
        "ply": 20, "plies_to_end": 12, "dP": 0, "dN": 1, "dB": 1, "dR": 0, "dQ": 0, "BP": 0,
        "phase": 0, "stm": 1, "clock": pytest.approx(0.025, abs=1e-9), "promoted": True, "anchor": False,
    }


def test_annotations_and_evals_are_stripped():
    moves, clocks = parse_movetext(_movetext("crft08ab"))
    assert moves[:4] == ["Nf3", "Nf6", "Ng1", "Ng8"]
    assert len(moves) == 24 and all(m[-1] not in "!?" for m in moves)
    assert clocks[0] == 300 and clocks[1] == 300 and clocks[2] == 298


def test_fractional_clock_is_truncated_and_missing_clock_is_none():
    moves, clocks = parse_movetext(_movetext("crft10aa"))
    assert clocks[18] == 564  # "0:09:24.7" truncated
    r = replay(_movetext("crft07aa"))  # no comments at all
    assert r.clocks == [None] * 24
    assert clock_seconds(r, 16) is None
    row = position_row(r, 16, True)
    assert row["clock"] is None and row["anchor"] is True
    assert math.isfinite(row["ply"])


def test_bishop_pair_alone_makes_a_candidate_imbalanced():
    # crft16aa: 1.a4 b5 2.axb5 a6 3.bxa6 e6 4.a7 Nf6 5.axb8=B Bb7 6.Nf3 Bxf3 7.e3 Bxg2 8.h3 Bxf1
    # then 9.Rg1 Be7 10.Rh1 Bf8 ... (32 plies). White never recaptures on f1.
    # After ply 16: White P6 N1 B2 R2 Q1 (bishops c1 and b8, both dark squares: no pair);
    # Black P6 N1 B2 R2 Q1 (bishops f1 light and f8/e7 dark: a pair). All counts are equal.
    r = replay(_movetext("crft16aa"))
    assert r.n_plies == 32
    assert r.signatures[16] == Signature((6, 1, 2, 2, 1), (6, 1, 2, 2, 1), False, True)
    assert r.signatures[15].black_bp is True and r.signatures[15].white_bp is True  # still 3 White bishops
    assert candidates(r) == list(range(20, 32))  # last signature change is ply 16
    # Equal counts but different pair flags still counts as imbalanced, so the draw happens.
    # (If the flags were ignored there would be no imbalanced candidate and no selection.)
    sel = select_positions(r, game_hash("crft16aa"))
    assert game_hash("crft16aa") % 4 != 0
    assert len(sel) == 1 and 20 <= sel[0][0] <= 31 and sel[0][1] is False
    row = position_row(r, 20, False)
    assert row == {
        "ply": 20, "plies_to_end": 12, "dP": 0, "dN": 0, "dB": 0, "dR": 0, "dQ": 0, "BP": -1,
        # White 3*(1+2)+10+9 = 28, Black the same: 56 -> heavy. Clocks 282 and 273 as in crft05aa.
        "phase": 0, "stm": 1, "clock": pytest.approx(0.025, abs=1e-9), "promoted": True, "anchor": False,
    }
    assert position_row(r, sel[0][0], False)["BP"] == -1


def test_anchor_must_be_12_plies_from_both_imbalanced_picks():
    # Real game g183vwbu (84 plies), hash % 4 == 0. Material changes at plies 9, 10, 29, 30, 42, 43,
    # 62, 63, 67, 68, 74, 75, 80-84 (read from the moves). Counts are equal from ply 43 to 61
    # (then 63-66, 68-73, 75-79), and the persistence rule needs 4 quiet plies, so the balanced
    # candidates are 47..59 and 61 (ply 60 is in check after d4+), then 72, 73 and 79.
    # Imbalanced candidates exist at 16..28 and 34..41 (not 37, in check), among others.
    gid = "g183vwbu"
    r = replay(_movetext(gid))
    h = game_hash(gid)
    assert h % 4 == 0
    sel = select_positions(r, h)
    picks = [t for t, a in sel if not a]
    anchors = [t for t, a in sel if a]
    assert picks == [24, 39]  # drawn by the generator; taken as given here
    # First balanced candidate at least 12 plies from BOTH picks: 47 is only 8 from 39, ... 51 is 12 away.
    assert anchors == [51]
    # Using the first pick alone (24) would give 47: the second pick must matter.
    first_only = next(t for t in range(47, 60) if abs(t - picks[0]) >= 12)
    assert first_only == 47 and first_only != anchors[0]
    assert abs(anchors[0] - picks[1]) == 12
