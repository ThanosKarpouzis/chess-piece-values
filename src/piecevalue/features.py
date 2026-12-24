"""Replay of Lichess movetext and position features (pure, no I/O).

Implements docs/spec.md section 5: material signatures per ply, the persistence
rule for candidate positions, the per-game selection of imbalanced positions and
anchors, and the stored feature columns.

The movetext comes from a public dataset, so parsing is strict: any token that is
not a move number, a SAN move (with an optional annotation), a NAG, a comment or a
final result raises ValueError. Nothing in the input is ever evaluated as code.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

import chess
import numpy as np

PIECES = ("P", "N", "B", "R", "Q")

# Defensive cap: ply counts are stored as int16.
MAX_PLIES = 32767

_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
_START_COUNTS = (8, 2, 2, 2, 1)
_PHASE_WEIGHTS = (0, 3, 3, 5, 9)  # P N B R Q

_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
_ANNOTATIONS = frozenset({"!", "?", "!!", "??", "!?", "?!"})

# One token per match; "bad" catches anything else so that no character is skipped.
_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<comment>\{[^{}]*\})
  | (?P<result>1-0|0-1|1/2-1/2|\*)(?![^\s{])
  | (?P<number>[0-9]+)(?P<dots>\.(?:\.\.)?)(?![^\sA-Za-z{])
  | (?P<nag>\$[0-9]+)(?![^\s{])
  | (?P<san>
        (?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|(?:[a-h]x)?[a-h][1-8](?:=[QRBN])?)
        [+\#]?
    )
    (?P<ann>[!?]{1,2})?
    (?![^\s{$])
  | (?P<bad>.)
    """,
    re.VERBOSE | re.DOTALL,
)

# m.lastindex -> token kind (the last closed top-level group; "dots" and "ann" close
# after "number" and "san").
_KIND_BY_INDEX = {
    _TOKEN_RE.groupindex["ws"]: None,
    _TOKEN_RE.groupindex["comment"]: "comment",
    _TOKEN_RE.groupindex["result"]: "result",
    _TOKEN_RE.groupindex["dots"]: "number",
    _TOKEN_RE.groupindex["nag"]: "nag",
    _TOKEN_RE.groupindex["san"]: "san",
    _TOKEN_RE.groupindex["ann"]: "san",
    _TOKEN_RE.groupindex["bad"]: "bad",
}

# Hours limited to 1-3 digits so that a huge value cannot overflow math.log later.
_CLK_RE = re.compile(r"\[%clk\s+([0-9]{1,3}):([0-9]{1,2}):([0-9]{1,2})(?:\.[0-9]+)?\]")


def game_hash(game_id: str) -> int:
    """First 8 bytes of SHA-256 of the game id, as an unsigned big-endian integer."""
    return int.from_bytes(hashlib.sha256(game_id.encode("ascii")).digest()[:8], "big")


def _comment_clock(body: str) -> int | None:
    """Seconds from the first [%clk h:mm:ss(.f)] in a comment body; fractions truncated."""
    start = body.find("[%clk")
    if start < 0:
        return None
    m = _CLK_RE.match(body, start)
    if m is None:
        raise ValueError(f"malformed clock annotation in comment: {body[:80]!r}")
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if mi >= 60 or s >= 60:
        raise ValueError(f"clock out of range: {m.group(0)!r}")
    return h * 3600 + mi * 60 + s


def parse_movetext(movetext: str) -> tuple[list[str], list[int | None]]:
    """Split movetext into SAN moves and the mover's clock after each move.

    clocks[i] comes from the first [%clk] in the comment(s) directly after move i
    (after any NAGs), else None. Move numbers, when present, must match the move
    they precede ("n." before White's n-th move, "n..." before Black's). At most one
    result token, and only at the end. Variations or any other token raise ValueError.
    """
    if not isinstance(movetext, str):
        raise ValueError("movetext must be a string")
    sans: list[str] = []
    clocks: list[int | None] = []
    # True while comments still belong to the last move (no move number seen since).
    attach = False
    pending_number = False
    seen_result = False
    for m in _TOKEN_RE.finditer(movetext):
        kind = _KIND_BY_INDEX[m.lastindex]
        if kind is None:  # whitespace
            continue
        if seen_result:
            raise ValueError(f"token after result: {m.group(0)!r}")
        if kind == "comment":
            clk = _comment_clock(m.group("comment")[1:-1])  # validates clock syntax
            if attach and clocks[-1] is None:
                clocks[-1] = clk
            continue
        if kind == "nag":
            if not attach:
                raise ValueError(f"NAG not after a move: {m.group(0)!r}")
            continue
        if kind == "number":
            if pending_number:
                raise ValueError(f"two move numbers in a row: {m.group(0)!r}")
            ply = len(sans)
            expected = ply // 2 + 1
            white = ply % 2 == 0
            dots = m.group("dots")
            if int(m.group("number")) != expected or (dots == ".") != white:
                raise ValueError(
                    f"move number {m.group(0)!r} does not match ply {ply + 1}"
                )
            attach = False
            pending_number = True
            continue
        if kind == "san":
            ann = m.group("ann")
            if ann is not None and ann not in _ANNOTATIONS:
                raise ValueError(f"unknown annotation: {m.group(0)!r}")
            sans.append(m.group("san"))
            clocks.append(None)
            attach = True
            pending_number = False
            continue
        if kind == "result":
            if pending_number:
                raise ValueError("result after a move number")
            seen_result = True
            attach = False
            continue
        if m.group(0) == "(":
            raise ValueError("variations are not supported")
        raise ValueError(f"unexpected token at offset {m.start()}: {movetext[m.start():m.start() + 20]!r}")
    if pending_number:
        raise ValueError("movetext ends with a move number")
    return sans, clocks


@dataclass(frozen=True)
class Signature:
    white: tuple[int, int, int, int, int]  # counts P N B R Q
    black: tuple[int, int, int, int, int]
    white_bp: bool  # >=2 bishops, at least one on a light and one on a dark square
    black_bp: bool


@dataclass
class Replay:
    n_plies: int
    signatures: list[Signature]
    in_check: list[bool]
    promoted: list[bool]
    clocks: list[int | None]


def _signature(board: chess.Board) -> Signature:
    popcount = chess.popcount
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]
    masks = (board.pawns, board.knights, board.bishops, board.rooks, board.queens)
    white = tuple(popcount(mk & w_occ) for mk in masks)
    black = tuple(popcount(mk & b_occ) for mk in masks)
    wb = board.bishops & w_occ
    bb = board.bishops & b_occ
    light, dark = chess.BB_LIGHT_SQUARES, chess.BB_DARK_SQUARES
    return Signature(
        white=white,  # type: ignore[arg-type]
        black=black,  # type: ignore[arg-type]
        white_bp=bool(wb & light) and bool(wb & dark),
        black_bp=bool(bb & light) and bool(bb & dark),
    )


def _exceeds_start(sig: Signature) -> bool:
    for c, s in zip(sig.white, _START_COUNTS):
        if c > s:
            return True
    for c, s in zip(sig.black, _START_COUNTS):
        if c > s:
            return True
    return False


def replay(movetext: str) -> Replay:
    """Replay the movetext from the standard start; ValueError on any bad move."""
    sans, clocks = parse_movetext(movetext)
    if len(sans) > MAX_PLIES:
        raise ValueError(f"{len(sans)} moves exceed the cap of {MAX_PLIES}")
    board = chess.Board()
    sig = _signature(board)
    signatures = [sig]
    in_check = [board.is_check()]
    has_promoted = _exceeds_start(sig)
    promoted = [has_promoted]
    n_occ = chess.popcount(board.occupied)
    for i, san in enumerate(sans):
        try:
            move = board.push_san(san)
        except ValueError as exc:  # IllegalMoveError, InvalidMoveError, AmbiguousMoveError
            raise ValueError(f"ply {i + 1}: cannot play {san!r}: {exc}") from None
        if move.promotion is not None:
            has_promoted = True
        occ = chess.popcount(board.occupied)
        # Material and bishop squares change only on a capture or a promotion.
        if occ != n_occ or move.promotion is not None:
            sig = _signature(board)
            n_occ = occ
            if not has_promoted and _exceeds_start(sig):
                has_promoted = True
        signatures.append(sig)
        in_check.append(board.is_check())
        promoted.append(has_promoted)
    return Replay(
        n_plies=len(sans),
        signatures=signatures,
        in_check=in_check,
        promoted=promoted,
        clocks=clocks,
    )


def candidates(r: Replay) -> list[int]:
    """Plies t with 16 <= t <= N-1, signatures[t-4..t] identical, side to move not in check."""
    sigs = r.signatures
    out = []
    for t in range(16, r.n_plies):
        if r.in_check[t]:
            continue
        s = sigs[t]
        if sigs[t - 1] == s and sigs[t - 2] == s and sigs[t - 3] == s and sigs[t - 4] == s:
            out.append(t)
    return out


def is_imbalanced(sig: Signature) -> bool:
    return sig.white != sig.black or sig.white_bp != sig.black_bp


def select_positions(r: Replay, h: int) -> list[tuple[int, bool]]:
    """At most two imbalanced plies (draw order), then the anchor if h % 4 == 0 and one exists."""
    rng = np.random.default_rng(h)
    cands = candidates(r)
    imb = [t for t in cands if is_imbalanced(r.signatures[t])]
    chosen: list[int] = []
    if imb:
        first = imb[int(rng.integers(0, len(imb)))]
        chosen.append(first)
        rest = [t for t in imb if abs(t - first) >= 12]
        if rest:
            chosen.append(rest[int(rng.integers(0, len(rest)))])
    out = [(t, False) for t in chosen]
    if h % 4 == 0:
        for t in cands:
            if not is_imbalanced(r.signatures[t]) and all(abs(t - p) >= 12 for p in chosen):
                out.append((t, True))
                break
    return out


def clock_seconds(r: Replay, t: int) -> tuple[int, int] | None:
    """(tW, tB): each side's clock from its latest move at or before ply t, else its first clock."""
    n = r.n_plies
    clocks = r.clocks
    if t < 0 or t > n:
        raise ValueError(f"ply {t} outside 0..{n}")
    # Latest move index i <= t-1 of each colour (white even, black odd).
    last = t - 1
    if last >= 0 and last % 2 == 0:
        iw, ib = last, last - 1
    else:
        iw, ib = last - 1, last
    if iw < 0:
        iw = 0
    if ib < 0:
        ib = 1
    if iw >= n or ib >= n:
        return None
    tw, tb = clocks[iw], clocks[ib]
    if tw is None or tb is None:
        return None
    return tw, tb


def clock_feature(r: Replay, t: int) -> float | None:
    """ln((tW+1)/(tB+1)) clipped to [-3, 3], rounded to the nearest 0.025."""
    cs = clock_seconds(r, t)
    if cs is None:
        return None
    x = math.log((cs[0] + 1) / (cs[1] + 1))
    x = min(3.0, max(-3.0, x))
    return round(x / 0.025) * 0.025


def phase_bin(sig: Signature) -> int:
    """0 heavy (non-pawn material > 40), 1 middle (21..40), 2 light (<= 20)."""
    npm = 0
    for w, c_w, c_b in zip(_PHASE_WEIGHTS, sig.white, sig.black):
        npm += w * (c_w + c_b)
    if npm > 40:
        return 0
    if npm > 20:
        return 1
    return 2


def position_row(r: Replay, t: int, is_anchor: bool) -> dict:
    sig = r.signatures[t]
    w, b = sig.white, sig.black
    if sig.white_bp and not sig.black_bp:
        bp = 1
    elif sig.black_bp and not sig.white_bp:
        bp = -1
    else:
        bp = 0
    return {
        "ply": t,
        "plies_to_end": r.n_plies - t,
        "dP": w[0] - b[0],
        "dN": w[1] - b[1],
        "dB": w[2] - b[2],
        "dR": w[3] - b[3],
        "dQ": w[4] - b[4],
        "BP": bp,
        "phase": phase_bin(sig),
        "stm": 1 if t % 2 == 0 else 0,
        "clock": clock_feature(r, t),
        "promoted": r.promoted[t],
        "anchor": is_anchor,
    }
