"""Size check with ``extension/`` added (docs/spec-low-ratings.md section 3, "Storage").

Total = working-tree bytes under ``data/`` (not ``data/local/``) and ``extension/``, plus the
bytes of every blob that any reachable commit holds under those trees but HEAD does not, each
blob counted once. Without extension files this is the repository total of
``scripts/check_month.py``. Fails closed when git fails or the clone is shallow.

Usage: uv run python -m piecevalue_ext.size [--no-git]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from piecevalue_ext import common

TREES = ("data", "extension")


class GitError(RuntimeError):
    """Git failed, or cannot give the full history of this directory."""


def git(root, *args: str, stdin: bytes | None = None) -> bytes:
    """Output of one read-only git command run in ``root``."""
    try:
        return subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True,
                              check=True, timeout=600).stdout
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.decode(errors="replace").strip()
        raise GitError(f"git {args[0]} failed: {msg}") from None
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitError(f"git {args[0]} failed: {exc}") from None


def require_toplevel(root) -> None:
    """Refuse a directory that is not itself the top of a repository (paths would not match)."""
    top = git(root, "rev-parse", "--show-toplevel").decode(errors="surrogateescape").rstrip("\n")
    if Path(top).resolve() != Path(root).resolve():
        raise GitError(f"{root} is not the top of a git repository")


def _tree(path: bytes) -> str | None:
    """The counted tree a repository path is in, or None."""
    if path.startswith(b"data/local/"):
        return None
    return next((t for t in TREES if path.startswith(t.encode() + b"/")), None)


def history_only(root) -> dict[str, dict[str, int]]:
    """{tree: {blob: bytes}} for blobs in reachable commits that are not at HEAD."""
    require_toplevel(root)
    if git(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise GitError("shallow clone: the history is incomplete (git fetch --unshallow)")
    head = set()
    for entry in git(root, "ls-tree", "-r", "-z", "HEAD", "--", *TREES).split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            if _tree(path):
                head.add(meta.split()[2])
    # Every blob enters history as the new side of some commit's diff against a parent.
    raw = git(root, "log", "--all", "--full-history", "--diff-merges=separate", "--root", "--raw",
              "-z", "--no-abbrev", "--no-renames", "--no-ext-diff", "--no-show-signature",
              "--format=", "--", *TREES).split(b"\0")
    blobs: dict[bytes, str] = {}
    fields = iter(raw)
    for meta in fields:
        meta = meta.strip()
        if not meta:
            continue
        _, mode, _, sha, _ = meta.split()
        tree = _tree(next(fields))
        if tree and mode not in (b"000000", b"160000") and sha not in head:  # deleted, submodule
            blobs.setdefault(sha, tree)
    out: dict[str, dict[str, int]] = {t: {} for t in TREES}
    if blobs:
        listed = git(root, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                     stdin=b"\n".join(blobs) + b"\n").splitlines()
        for sha, line in zip(blobs, listed, strict=True):
            name, *rest = line.split()
            if name != sha or len(rest) != 2 or rest[0] != b"blob":
                raise GitError(f"cannot read blob {sha.decode()}")
            out[blobs[sha]][sha.decode()] = int(rest[1])
    return out


def working_tree_bytes(root, tree: str) -> int:
    base = Path(root) / tree
    return sum(f.stat().st_size for f in base.rglob("*") if f.is_file()
               and not (tree == "data" and f.relative_to(base).parts[0] == "local"))


def check_size(root, no_git: bool = False) -> dict:
    """The size report; ``ok`` only if the total is known and under the budget."""
    working = {t: working_tree_bytes(root, t) for t in TREES}
    hist, error = None, None
    if not no_git:
        try:
            hist = history_only(root)
        except (GitError, ValueError, StopIteration) as exc:
            error = str(exc) or type(exc).__name__
    hist_bytes = {t: None if hist is None else sum(hist[t].values()) for t in TREES}
    total = None if hist is None else sum(working.values()) + sum(hist_bytes.values())
    gate = sum(working.values()) if no_git else total
    return {
        "ok": gate is not None and gate < common.BUDGET_BYTES,
        "trees": {t: {"working_tree_bytes": working[t], "history_only_bytes": hist_bytes[t]}
                  for t in TREES},
        "working_tree_bytes": sum(working.values()),
        "history_only_bytes": None if hist is None else sum(hist_bytes.values()),
        "history_only_blobs": None if hist is None else sum(map(len, hist.values())),
        "total_bytes": total,
        "budget_bytes": common.BUDGET_BYTES,
        "gated_on": "working_tree" if no_git else "total",
        "git_error": error,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue_ext.size")
    ap.add_argument("--no-git", action="store_true",
                    help="gate on the working tree only; otherwise a git failure fails the check")
    ap.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    report = check_size(args.root, args.no_git)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
