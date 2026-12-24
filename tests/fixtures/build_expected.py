"""Independent reference for piecevalue.features, used to cross-check it.

Deliberately does NOT import piecevalue. Different method on purpose: each game is
parsed with chess.pgn.read_game, the main line is walked node by node, material is
counted from board.piece_map(), bishop square colours come from file+rank parity,
and clocks come from node.clock().

Independence: this file shares no code with piecevalue.features, but it is NOT independent
of the contract's rules. The RNG draw sequence, the anchor rule, the clock lookup (None when a
side's latest clock is missing) and the rounding are transcribed from the contract, so an error
in the contract itself would appear on both sides and not be caught here. The hand-worked
literal tests in tests/test_fixture.py are the check on those rules.

Usage: uv run python tests/fixtures/build_expected.py
Reads tests/fixtures/games-200.pgn, writes tests/fixtures/expected.json.
"""
import hashlib
import io
import json
import math
import re
from pathlib import Path

import chess
import chess.pgn
import numpy as np

HERE = Path(__file__).parent
START = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
ORDER = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def game_hash(game_id):
    d = hashlib.sha256(game_id.encode("ascii")).digest()
    return int.from_bytes(d[:8], "big")


def material(board):
    """Return (counts[color][piece_type], light_dark_bishops[color]) from piece_map()."""
    counts = {True: dict.fromkeys(ORDER, 0), False: dict.fromkeys(ORDER, 0)}
    shades = {True: set(), False: set()}
    for sq, pc in board.piece_map().items():
        if pc.piece_type == chess.KING:
            continue
        counts[pc.color][pc.piece_type] += 1
        if pc.piece_type == chess.BISHOP:
            shades[pc.color].add((chess.square_file(sq) + chess.square_rank(sq)) % 2)
    return counts, shades


def signature(board):
    counts, shades = material(board)
    out = []
    for color in (True, False):
        out.append(tuple(counts[color][p] for p in ORDER))
    bp = tuple(len(shades[c]) == 2 for c in (True, False))  # both shades present implies >= 2 bishops
    return (out[0], out[1], bp[0], bp[1])


def exceeds_start(board):
    counts, _ = material(board)
    return any(counts[c][p] > START[p] for c in (True, False) for p in ORDER)


def analyse(game):
    board = game.board()
    sigs = [signature(board)]
    checks = [board.is_check()]
    ever = False
    prom = [exceeds_start(board)]
    clocks = []
    for node in game.mainline():
        board.push(node.move)
        if node.move.promotion:
            ever = True
        sigs.append(signature(board))
        checks.append(board.is_check())
        prom.append(ever or exceeds_start(board))
        c = node.clock()
        clocks.append(None if c is None else int(c))  # truncate
    return {"n": len(clocks), "sigs": sigs, "checks": checks, "prom": prom, "clocks": clocks}


def candidates(a):
    n = a["n"]
    res = []
    for t in range(16, n):  # 16 <= t <= n-1
        if a["checks"][t]:
            continue
        if all(a["sigs"][k] == a["sigs"][t] for k in range(t - 4, t + 1)):
            res.append(t)
    return res


def imbalanced(sig):
    return sig[0] != sig[1] or sig[2] != sig[3]


def select_positions(a, h):
    cand = candidates(a)
    rng = np.random.default_rng(h)
    imb = [t for t in cand if imbalanced(a["sigs"][t])]
    chosen = []
    if imb:
        first = imb[int(rng.integers(0, len(imb)))]
        chosen.append(first)
        rest = [t for t in imb if abs(t - first) >= 12]
        if rest:
            chosen.append(rest[int(rng.integers(0, len(rest)))])
    out = [(t, False) for t in chosen]
    if h % 4 == 0:
        for t in cand:
            if not imbalanced(a["sigs"][t]) and all(abs(t - p) >= 12 for p in chosen):
                out.append((t, True))
                break
    return out


def clock_seconds(a, t):
    cl = a["clocks"]

    def side(parity):
        idx = [i for i in range(parity, len(cl), 2) if i + 1 <= t]
        if idx:
            return cl[idx[-1]]
        return cl[parity] if parity < len(cl) else None

    tw, tb = side(0), side(1)
    if tw is None or tb is None:
        return None
    return tw, tb


def clock_feature(a, t):
    s = clock_seconds(a, t)
    if s is None:
        return None
    x = math.log((s[0] + 1) / (s[1] + 1))
    x = max(-3.0, min(3.0, x))
    return round(x / 0.025) * 0.025


def phase_bin(sig):
    npm = 0
    for side in (sig[0], sig[1]):
        npm += 3 * (side[1] + side[2]) + 5 * side[3] + 9 * side[4]
    return 0 if npm > 40 else (1 if npm >= 21 else 2)


def position_row(a, t, is_anchor):
    sig = a["sigs"][t]
    d = [sig[0][i] - sig[1][i] for i in range(5)]
    if sig[2] and not sig[3]:
        bp = 1
    elif sig[3] and not sig[2]:
        bp = -1
    else:
        bp = 0
    return {
        "ply": t, "plies_to_end": a["n"] - t,
        "dP": d[0], "dN": d[1], "dB": d[2], "dR": d[3], "dQ": d[4],
        "BP": bp, "phase": phase_bin(sig), "stm": 1 if t % 2 == 0 else 0,
        "clock": clock_feature(a, t), "promoted": a["prom"][t], "anchor": is_anchor,
    }


def split_games(text):
    parts = re.split(r"\n(?=\[Event )", text.strip() + "\n")
    return [p for p in parts if p.strip()]


def main():
    text = (HERE / "games-200.pgn").read_text()
    out = {}
    for block in split_games(text):
        game = chess.pgn.read_game(io.StringIO(block))
        assert not game.errors, (game.headers['Site'], game.errors)
        gid = game.headers["Site"].rsplit("/", 1)[-1]
        assert gid not in out, gid
        a = analyse(game)
        h = game_hash(gid)
        sel = select_positions(a, h)
        out[gid] = {
            "game_hash": h,
            "n_plies": a["n"],
            "candidates": candidates(a),
            "selected": [[t, bool(an)] for t, an in sel],
            "rows": [position_row(a, t, an) for t, an in sel],
        }
    (HERE / "expected.json").write_text(json.dumps(out, indent=1))
    print(len(out), "games;", sum(len(v["rows"]) for v in out.values()), "rows")


if __name__ == "__main__":
    main()
