"""Unit tests for piecevalue.features on small hand-made movetexts."""

import hashlib
import math

import numpy as np
import pytest

from piecevalue.features import (
    PIECES,
    Replay,
    Signature,
    candidates,
    clock_feature,
    clock_seconds,
    game_hash,
    is_imbalanced,
    parse_movetext,
    phase_bin,
    position_row,
    replay,
    select_positions,
)

START = (8, 2, 2, 2, 1)


def build(sans, clocks=None, result="*"):
    """Lichess-style movetext from SAN moves and optional per-move clocks (seconds)."""
    out = []
    for i, san in enumerate(sans):
        num = f"{i // 2 + 1}." if i % 2 == 0 else f"{i // 2 + 1}..."
        tok = f"{num} {san}"
        if clocks is not None and clocks[i] is not None:
            s = clocks[i]
            tok += f" {{ [%clk {s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}] }}"
        out.append(tok)
    out.append(result)
    return " ".join(out)


SHUFFLE_W = ["Nf3", "Nf6", "Ng1", "Ng8"]  # White starts the cycle
SHUFFLE_B = ["Nf6", "Nf3", "Ng8", "Ng1"]  # Black starts the cycle


# ---------------------------------------------------------------- game_hash


def test_game_hash_is_unsigned_first_8_bytes():
    gid = "abcdefgh"
    expected = int.from_bytes(hashlib.sha256(b"abcdefgh").digest()[:8], "big")
    assert game_hash(gid) == expected
    assert 0 <= game_hash(gid) < 2**64
    assert game_hash("abcdefgh") != game_hash("abcdefgi")


def test_pieces_constant():
    assert PIECES == ("P", "N", "B", "R", "Q")


# ----------------------------------------------------------- parse_movetext


def test_parse_lichess_clocks_and_eval():
    mt = (
        "1. e4 { [%eval 0.18] [%clk 0:03:00] } 1... e5 { [%eval 0.22] [%clk 0:02:58] } "
        "2. Nf3 { [%clk 1:02:03] } 1-0"
    )
    sans, clocks = parse_movetext(mt)
    assert sans == ["e4", "e5", "Nf3"]
    assert clocks == [180, 178, 3723]


def test_parse_fractional_clock_truncates():
    sans, clocks = parse_movetext("1. e4 { [%clk 0:00:09.9] } 1... e5 { [%clk 0:00:00.4] } 0-1")
    assert clocks == [9, 0]


def test_parse_missing_clock_is_none_and_second_comment_used():
    sans, clocks = parse_movetext("1. e4 { no clock } { [%clk 0:01:00] } 1... e5 2. Nf3 { [%clk 0:00:59] } *")
    assert sans == ["e4", "e5", "Nf3"]
    assert clocks == [60, None, 59]


def test_parse_first_clock_in_comment_wins():
    _, clocks = parse_movetext("1. e4 { [%clk 0:01:00] [%clk 0:02:00] } { [%clk 0:03:00] } *")
    assert clocks == [60]


def test_parse_nags_and_annotations():
    mt = (
        "1. e4! { [%clk 0:01:00] } 1... e5? $2 { [%clk 0:01:00] } 2. Nf3!! 2... Nc6?? "
        "3. Bb5!? 3... a6?! $6 $13 4. Ba4 1/2-1/2"
    )
    sans, clocks = parse_movetext(mt)
    assert sans == ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4"]
    assert clocks[:2] == [60, 60]
    assert clocks[2:] == [None] * 5


def test_parse_black_move_numbers_and_compact_form():
    assert parse_movetext("1. e4 1... e5 2. Nf3 2... Nc6 *")[0] == ["e4", "e5", "Nf3", "Nc6"]
    assert parse_movetext("1.e4 e5 2.Nf3 Nc6")[0] == ["e4", "e5", "Nf3", "Nc6"]


@pytest.mark.parametrize("result", ["1-0", "0-1", "1/2-1/2", "*"])
def test_parse_results_stripped(result):
    assert parse_movetext(f"1. e4 e5 {result}")[0] == ["e4", "e5"]


def test_parse_result_only_and_empty():
    assert parse_movetext("1-0") == ([], [])
    assert parse_movetext("") == ([], [])


def test_parse_castling_promotion_check_tokens():
    sans, _ = parse_movetext("1. O-O 1... O-O-O+ 2. exd8=Q# 2... Nbd7 3. R1e2 *")
    assert sans == ["O-O", "O-O-O+", "exd8=Q#", "Nbd7", "R1e2"]


@pytest.mark.parametrize(
    "bad",
    [
        "1. e4 (1. d4 d5) 1... e5 *",  # variation
        "1. e4 e5 1-0 2. Nf3",  # token after result
        "1. e4 e5 1-0 0-1",  # two results
        "2. e4 *",  # wrong move number
        "1. e4 1. e5 *",  # wrong colour of move number
        "1... e4 *",
        "1. e4 2... e5 *",
        "1. *",  # result after move number
        "1. e4 2.",  # ends with move number
        "1. 0-0 *",  # zeros for castling
        "1. -- *",  # null move
        "1. e4 { unclosed",
        "1. e4 } *",
        "1. e4 { [%clk 3:00] } *",  # malformed clock
        "1. e4 { [%clk 0:61:00] } *",  # minutes out of range
        "1. e4!!! *",  # bad annotation
        "1. e4!x *",
        "1. e9 *",
        "1. e4e5 *",
        "1. $1 e4 *",  # NAG before any move
        "1. e4 ; comment",
        "1. e4 e5 2.. Nf3 *",
        "1. e4 [%clk 0:01:00] *",  # clock outside a comment
        "1. e4 { [%clk 1000:00:00] } *",  # hours limited to 3 digits
        "1. e4 { [%clk " + "9" * 400 + ":00:00] } *",  # would overflow math.log
    ],
)
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_movetext(bad)


# ------------------------------------------------------------------- replay


def test_replay_lengths_and_start_signature():
    r = replay("1. e4 { [%clk 0:01:00] } 1... e5 { [%clk 0:01:00] } 2. Qh5 *")
    assert r.n_plies == 3
    assert len(r.signatures) == len(r.in_check) == len(r.promoted) == 4
    assert len(r.clocks) == 3
    s0 = r.signatures[0]
    assert s0 == Signature(START, START, True, True)
    assert r.clocks == [60, 60, None]


def test_replay_capture_updates_counts():
    r = replay("1. e4 d5 2. exd5 Qxd5 *")
    assert r.signatures[2] == r.signatures[0]
    assert r.signatures[3].black == (7, 2, 2, 2, 1)
    assert r.signatures[4].white == (7, 2, 2, 2, 1)
    assert not is_imbalanced(r.signatures[4])
    assert is_imbalanced(r.signatures[3])


def test_replay_check_flags():
    r = replay("1. e4 f5 2. Qh5+ g6 *")
    assert r.in_check == [False, False, False, True, False]


def test_replay_illegal_move_raises():
    with pytest.raises(ValueError):
        replay("1. e4 e5 2. Ke3 *")
    with pytest.raises(ValueError):
        replay("1. e5 *")
    with pytest.raises(ValueError):
        replay("1. Nd2 *")  # d2 is occupied by White's own pawn


def test_replay_ambiguous_move_raises():
    # White rooks on a3 and h3 can both reach e3.
    with pytest.raises(ValueError):
        replay("1. a4 h5 2. h4 a5 3. Ra3 Ra6 4. Rh3 Rh6 5. Re3 *")


def test_replay_moves_after_mate_raise():
    with pytest.raises(ValueError):
        replay("1. f3 e5 2. g4 Qh4# 3. a3 *")


def test_promotion_sets_promoted_flag_from_that_ply():
    mt = "1. h4 g5 2. hxg5 h6 3. gxh6 Nf6 4. h7 Ng8 5. hxg8=Q Rxg8 *"
    r = replay(mt)
    assert r.promoted == [False] * 9 + [True, True]
    # promoted queen counts as a queen: White had 1, still 1 after Rxg8 recaptured it
    assert r.signatures[9].white == (7, 2, 2, 2, 2)
    assert r.signatures[10].white == (7, 2, 2, 2, 1)
    assert r.signatures[10].black == (6, 1, 2, 2, 1)


def test_underpromotion_to_same_coloured_bishop_no_pair():
    # White's dark bishop is captured on g5; h-pawn promotes on g8 (a light square)
    # to a bishop, giving two light-squared bishops: count 2 but no bishop pair.
    mt = "1. d4 h5 2. Bg5 f6 3. g4 fxg5 4. gxh5 e6 5. h6 a6 6. h7 a5 7. hxg8=B *"
    r = replay(mt)
    s = r.signatures[-1]
    assert s.white == (7, 2, 2, 2, 1)
    assert s.white_bp is False
    assert s.black_bp is True
    assert r.promoted[-1] is True
    assert r.promoted[-2] is False
    # before the promotion White had a single (light) bishop
    assert r.signatures[-2].white[2] == 1 and r.signatures[-2].white_bp is False


# --------------------------------------------------------------- candidates


def test_candidates_bounds_and_check_excluded():
    # plies 1-2 e4 f5; 3-18 knight shuffles; 19 Qh5+ (check); 20 g6; 21 Nc3; 22 Nc6. N = 22.
    sans = ["e4", "f5"] + ["Nc3", "Nc6", "Nb1", "Nb8"] * 4 + ["Qh5+", "g6", "Nc3", "Nc6"]
    r = replay(build(sans))
    assert r.n_plies == 22
    assert r.in_check[19] is True
    assert sum(r.in_check) == 1
    # 16 <= t <= N-1 = 21, ply 19 excluded for check
    assert candidates(r) == [16, 17, 18, 20, 21]


def test_candidates_persistence_window():
    # captures at plies 15 (exd5) and 16 (Qxd5), so t-4 >= 16 is needed
    sans = SHUFFLE_W * 3 + ["e4", "d5", "exd5", "Qxd5", "Nc3", "Qd8", "Nb1", "Nc6", "Nf3", "Nb8", "Ng1"]
    r = replay(build(sans))
    assert r.n_plies == 23
    assert not any(r.in_check)
    assert candidates(r) == [20, 21, 22]


def test_candidates_none_for_short_game():
    r = replay(build(SHUFFLE_W * 4))  # N = 16: t <= 15 < 16
    assert candidates(r) == []


# --------------------------------------------------------- select_positions

# 1 e4, 2 d5, 3-30 shuffles (balanced, candidates 16..30), 31 exd5, 32-71 shuffles
# (White a pawn up; imbalanced candidates 35..70, plies 31-34 excluded). N = 71.
LONG = ["e4", "d5"] + SHUFFLE_W * 7 + ["exd5"] + SHUFFLE_B * 10


def _reference_select(r, h):
    """Literal transcription of the contract's draw sequence."""
    rng = np.random.default_rng(h)
    cands = candidates(r)
    imb = [t for t in cands if is_imbalanced(r.signatures[t])]
    chosen = []
    if imb:
        first = imb[int(rng.integers(0, len(imb)))]
        chosen.append(first)
        rest = [t for t in imb if abs(t - first) >= 12]
        if rest:
            chosen.append(rest[int(rng.integers(0, len(rest)))])
    out = [(t, False) for t in chosen]
    if h % 4 == 0:
        bal = [t for t in cands if not is_imbalanced(r.signatures[t]) and all(abs(t - p) >= 12 for p in chosen)]
        if bal:
            out.append((bal[0], True))
    return out


def test_select_long_game_known_values():
    r = replay(build(LONG))
    assert r.n_plies == 71
    c = candidates(r)
    assert c == list(range(16, 31)) + list(range(35, 71))  # 31-34 inside the window after exd5
    assert [t for t in c if is_imbalanced(r.signatures[t])] == list(range(35, 71))
    # pinned regression values for this contract and numpy's default_rng
    assert select_positions(r, 0) == [(65, False), (47, False), (16, True)]
    assert select_positions(r, 1) == [(52, False), (64, False)]
    assert select_positions(r, 3) == [(64, False), (36, False)]


@pytest.mark.parametrize("h", [0, 1, 2, 3, 4, 5, 8, 12, 2**63, 2**64 - 1, 2**64 - 4])
def test_select_matches_reference_and_rules(h):
    r = replay(build(LONG))
    got = select_positions(r, h)
    assert got == _reference_select(r, h)
    assert got == select_positions(r, h)  # deterministic
    imb = [t for t, a in got if not a]
    anc = [t for t, a in got if a]
    assert len(imb) == 2  # imbalanced span 35..70 always leaves a second
    assert abs(imb[0] - imb[1]) >= 12
    assert all(is_imbalanced(r.signatures[t]) for t in imb)
    if h % 4 == 0:
        assert anc == [16]
        assert got[-1] == (16, True)
    else:
        assert anc == []


def test_select_single_imbalanced_and_anchor_distance():
    # 3 exd5 (imbalanced from ply 3), 4-23 shuffles, 24 Qxd5 (balanced again), 25-48 shuffles.
    sans = ["e4", "d5", "exd5"] + SHUFFLE_B * 5 + ["Qxd5"] + SHUFFLE_W * 6
    r = replay(build(sans))
    assert r.n_plies == 48
    c = candidates(r)
    imb = [t for t in c if is_imbalanced(r.signatures[t])]
    assert imb == list(range(16, 24))
    assert [t for t in c if not is_imbalanced(r.signatures[t])] == list(range(28, 48))
    for h in range(0, 400, 4):
        got = select_positions(r, h)
        assert got == _reference_select(r, h)
        assert len(got) == 2
        p, anchor = got
        assert p[1] is False and p[0] in imb
        # only one draw: the first; anchor = first balanced candidate >= 12 plies away
        assert p[0] == imb[int(np.random.default_rng(h).integers(0, len(imb)))]
        assert anchor == (max(28, p[0] + 12), True)
    assert len(select_positions(r, 1)) == 1


def test_select_no_imbalanced_gives_only_anchor():
    r = replay(build(SHUFFLE_W * 6))  # N = 24, all balanced, candidates 16..23
    assert select_positions(r, 4) == [(16, True)]
    assert select_positions(r, 5) == []


def test_select_no_candidates():
    r = replay(build(["e4", "e5"]))
    assert select_positions(r, 0) == []


# ------------------------------------------------------------------- clocks


def _fake(clocks):
    n = len(clocks)
    s = Signature(START, START, True, True)
    return Replay(n, [s] * (n + 1), [False] * (n + 1), [False] * (n + 1), list(clocks))


def test_clock_seconds_berserk_before_first_move():
    # White berserked (half of 180), Black did not.
    r = replay(build(["e4", "e5", "Nf3", "Nc6"], clocks=[90, 180, 88, 175]))
    assert r.clocks == [90, 180, 88, 175]
    assert clock_seconds(r, 0) == (90, 180)
    assert clock_seconds(r, 1) == (90, 180)
    assert clock_seconds(r, 2) == (90, 180)
    assert clock_seconds(r, 3) == (88, 180)
    assert clock_seconds(r, 4) == (88, 175)


def test_clock_seconds_none_when_needed_value_missing():
    r = _fake([60, None, 58, 57])
    assert clock_seconds(r, 0) is None  # Black's first clock missing
    assert clock_seconds(r, 2) is None
    assert clock_seconds(r, 3) is None
    assert clock_seconds(r, 4) == (58, 57)
    assert clock_feature(r, 2) is None
    assert clock_seconds(_fake([60]), 1) is None  # Black never moved


def test_clock_feature_rounding_and_clipping():
    r = _fake([10, 9])
    # ln(11/10) = 0.0953 -> 3.81 steps -> 4 * 0.025
    assert clock_feature(r, 2) == pytest.approx(0.1)
    r = _fake([9, 10])
    assert clock_feature(r, 2) == pytest.approx(-0.1)
    r = _fake([0, 1000])
    assert clock_feature(r, 2) == pytest.approx(-3.0)
    r = _fake([5000, 3])
    assert clock_feature(r, 2) == pytest.approx(3.0)
    r = _fake([60, 60])
    assert clock_feature(r, 2) == 0.0
    # every value is a multiple of 0.025 within [-3, 3]
    for tw in (0, 1, 7, 33, 90, 400):
        for tb in (0, 2, 15, 61, 300):
            x = clock_feature(_fake([tw, tb]), 2)
            assert -3.0 <= x <= 3.0
            assert abs(x / 0.025 - round(x / 0.025)) < 1e-9
            raw = max(-3.0, min(3.0, math.log((tw + 1) / (tb + 1))))
            assert abs(x - raw) <= 0.0125 + 1e-9


# -------------------------------------------------------------------- phase


def _sig(w, b, wbp=False, bbp=False):
    return Signature(tuple(w), tuple(b), wbp, bbp)


@pytest.mark.parametrize(
    "w,b,npm,expected",
    [
        ((0, 0, 0, 2, 0), (0, 0, 0, 2, 0), 20, 2),
        ((0, 1, 0, 0, 1), (0, 0, 0, 0, 1), 21, 1),
        ((0, 1, 1, 2, 0), (0, 1, 1, 2, 0), 32, 1),
        ((0, 0, 1, 1, 1), (0, 1, 0, 1, 1), 34, 1),
        ((0, 1, 0, 1, 1), (0, 1, 0, 1, 1), 34, 1),
        ((5, 1, 1, 1, 1), (5, 0, 0, 1, 1), 34, 1),
        ((0, 1, 1, 0, 1), (0, 1, 1, 2, 1), 40, 1),
        ((0, 1, 0, 2, 1), (0, 0, 0, 2, 1), 41, 0),
        (START, START, 62, 0),
        ((3, 0, 0, 0, 0), (2, 0, 0, 0, 0), 0, 2),
    ],
)
def test_phase_bins(w, b, npm, expected):
    weights = (0, 3, 3, 5, 9)
    assert sum(x * (p + q) for x, p, q in zip(weights, w, b)) == npm
    assert phase_bin(_sig(w, b)) == expected


# ------------------------------------------------------------ imbalance, row


def test_is_imbalanced():
    assert not is_imbalanced(_sig(START, START, True, True))
    assert is_imbalanced(_sig(START, START, True, False))
    assert is_imbalanced(_sig((7, 2, 2, 2, 1), START, True, True))
    assert is_imbalanced(_sig((8, 2, 1, 2, 1), (8, 1, 2, 2, 1)))


def test_position_row():
    r = replay(build(LONG, clocks=[100 - i // 2 for i in range(len(LONG))]))
    row = position_row(r, 40, False)
    assert set(row) == {
        "ply", "plies_to_end", "dP", "dN", "dB", "dR", "dQ", "BP",
        "phase", "stm", "clock", "promoted", "anchor",
    }
    assert row["ply"] == 40
    assert row["plies_to_end"] == 31
    assert (row["dP"], row["dN"], row["dB"], row["dR"], row["dQ"], row["BP"]) == (1, 0, 0, 0, 0, 0)
    assert row["phase"] == 0
    assert row["stm"] == 1
    assert row["promoted"] is False
    assert row["anchor"] is False
    # after 40 plies: White's last clock is move i=38 (100-19), Black's i=39 (100-19)
    assert row["clock"] == 0.0
    row = position_row(r, 41, True)
    assert row["stm"] == 0 and row["anchor"] is True
    # White's clock is move i=40 (80), Black's i=39 (81): ln(81/82) rounds to 0
    assert row["clock"] == pytest.approx(round(math.log(81 / 82) / 0.025) * 0.025)


def test_position_row_bishop_pair_sign():
    mt = "1. d4 h5 2. Bg5 f6 3. g4 fxg5 4. gxh5 e6 5. h6 a6 6. h7 a5 7. hxg8=B *"
    r = replay(mt)
    row = position_row(r, r.n_plies, False)
    assert row["BP"] == -1  # only Black has the pair
    assert row["dB"] == 0 and row["dN"] == 1 and row["dP"] == 0
    assert row["promoted"] is True
    assert row["clock"] is None


def test_parse_three_digit_hours_allowed():
    assert parse_movetext("1. e4 { [%clk 999:59:59] } *")[1] == [999 * 3600 + 59 * 60 + 59]


def test_replay_ply_cap():
    # 32768 legal plies of knight shuffles exceed the cap of 32767.
    too_long = " ".join(SHUFFLE_W * (32768 // 4))
    with pytest.raises(ValueError, match="cap"):
        replay(too_long)
    ok = replay(" ".join(SHUFFLE_W * (32764 // 4)))
    assert ok.n_plies == 32764
