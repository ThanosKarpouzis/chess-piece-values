"""Render docs/findings.md from docs/findings.template.md and the machine-generated reports.

Every number in the findings comes from ``reports/report.json`` (default source) or
``reports/check.json`` (prefix ``check:``) through a ``{{ EXPR }}`` placeholder; nothing is typed
by hand. EXPR is ``PATH | FMT``, ``ci: PATH | FMT`` (an object with ``lo`` and ``hi``), or one of
``@report_sha256``, ``@check_sha256``, ``@template``. PATH segments are separated by ``.``: a bare
key, a quoted key ``["a.b"]``, or a list index ``[3]``. FMT is a decimal count 0-6, ``int``,
``len`` (element count of a list or object), ``pct1``, ``pct0``, ``p:N`` (N bootstrap
replicates), ``str``, ``bool`` or ``sign``.
A path starting with ``holdout_comparison`` is refused (the spec forbids quoting it).

Numbers are rounded from the stored double (round-half-even, as ``format`` does). ``sign`` looks at
the raw value, not a rounded one. NaN and infinity are errors in every numeric format. ``p:N`` needs
a value in [0, 1] and an N for which 2/N is a terminating decimal; a value at or above 2/N that
would print as 0.000 gets enough digits to show a non-zero figure. ``[3]`` indexes lists only; a
digit key of an object is written bare (``2025-09.0``). Each file is read once and hashed from
the same bytes that are parsed.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INT_MAX = 2**53
BARE = re.compile(r'[^.\[\]|{}\s"]+')
INDEX = re.compile(r"\[(\d+)\]")
QUOTED = re.compile(r'\["([^"]*)"\]')
FORBIDDEN = "holdout_comparison"


class FindingsError(Exception):
    """Raised for any template or path error; the message lists every problem found."""


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise FindingsError(f"expected a number, got {type(v).__name__} {v!r}")
    if not math.isfinite(v):
        raise FindingsError(f"non-finite number {v!r}")
    return v


def _fixed(v: float, n: int) -> str:
    s = format(v, f".{n}f")
    if s.startswith("-") and not re.search(r"[1-9]", s):
        s = s[1:]
    return s


def fmt_value(v, fmt: str) -> str:
    """Format one resolved value; raises FindingsError on a type or format mismatch."""
    if v is None:
        raise FindingsError("value is null")
    if fmt == "str":
        if not isinstance(v, str):
            raise FindingsError(f"str needs a string, got {type(v).__name__}")
        return v
    if fmt == "bool":
        if not isinstance(v, bool):
            raise FindingsError(f"bool needs a boolean, got {type(v).__name__}")
        return "yes" if v else "no"
    if re.fullmatch(r"[0-6]", fmt):
        return _fixed(_num(v), int(fmt))
    if fmt == "int":
        n = _num(v)
        if n != int(n) or abs(n) > INT_MAX:
            raise FindingsError(f"int needs an integral value, got {v!r}")
        return format(int(n), ",")
    if fmt == "len":
        if not isinstance(v, (list, dict)):
            raise FindingsError(f"len needs a list or object, got {type(v).__name__}")
        return format(len(v), ",")
    if fmt in ("pct1", "pct0"):
        return _fixed(_num(v) * 100, int(fmt[-1])) + "%"
    if fmt == "sign":
        n = _num(v)
        return "positive" if n > 0 else "negative" if n < 0 else "zero"
    m = re.fullmatch(r"p:([1-9]\d*)", fmt)
    if m:
        n_rep, x = int(m.group(1)), _num(v)
        if not 0 <= x <= 1:
            raise FindingsError(f"p needs a value in [0, 1], got {v!r}")
        digits = _floor_digits(n_rep)
        if Decimal(repr(x)) * n_rep < 2:
            return "< " + _floor_text(n_rep, digits)
        out = format(x, ".3f")
        if not re.search(r"[1-9]", out):
            out = format(x, f".{-math.floor(math.log10(x))}f")
        return "= " + out
    raise FindingsError(f"unknown format {fmt!r}")


def _floor_digits(n: int) -> int:
    """Decimals of 2/N when it terminates; raise when it does not."""
    d = n // math.gcd(2, n)
    a = b = 0
    while d % 2 == 0:
        d, a = d // 2, a + 1
    while d % 5 == 0:
        d, b = d // 5, b + 1
    if d != 1:
        raise FindingsError(f"2/{n} is not a terminating decimal; choose another replicate count")
    return max(a, b)


def _floor_text(n: int, digits: int) -> str:
    s = str(2 * 10**digits // n).rjust(digits + 1, "0")
    return s[:-digits] + "." + s[-digits:] if digits else s


def parse_path(s: str, i: int = 0):
    """Parse ``[check:]SEG(.SEG|[..])*`` from s[i:]; return (source, segments, next index)."""
    source = "report"
    if s.startswith("check:", i):
        source, i = "check", i + 6
    segs: list = []
    dotted = False
    while True:
        if not dotted and (m := QUOTED.match(s, i)):
            segs.append(("key", m.group(1)))
        elif not dotted and (m := INDEX.match(s, i)):
            segs.append(("idx", int(m.group(1))))
        elif (m := BARE.match(s, i)):
            segs.append(("key", m.group(0)))
        else:
            raise FindingsError(f"bad path syntax at {s[i:]!r}")
        i = m.end()
        dotted = s.startswith(".", i)
        if dotted:
            i += 1
        elif not s.startswith("[", i):
            return source, segs, i


class Sources:
    """The two JSON reports, loaded lazily, with the SHA-256 of their raw bytes."""

    def __init__(self, report: Path, check: Path):
        self.paths = {"report": Path(report), "check": Path(check)}
        self._raw: dict = {}
        self._data: dict = {}

    def exists(self, name):
        return self.paths[name].is_file()

    def raw(self, name):
        if name not in self._raw:
            if not self.exists(name):
                raise FindingsError(f"{self.paths[name]} does not exist")
            self._raw[name] = self.paths[name].read_bytes()
        return self._raw[name]

    def sha(self, name, verify=True):
        if name == "check" and verify:
            self.verify_check()
        return hashlib.sha256(self.raw(name)).hexdigest()

    def verify_check(self):
        """check.json must have been computed for the report.json being quoted."""
        want = json.loads(self.raw("check").decode("utf-8")).get("report_sha256")
        have = hashlib.sha256(self.raw("report")).hexdigest()
        if want != have:
            raise FindingsError(
                f"check.json was computed for a different report.json: "
                f"check.json report_sha256 is {want!r}, report.json is {have!r}")

    def data(self, name):
        if name == "check":
            self.verify_check()
        if name not in self._data:
            self._data[name] = json.loads(self.raw(name).decode("utf-8"))
        return self._data[name]

    def resolve(self, source, segs):
        if segs[0] == ("key", FORBIDDEN):
            raise FindingsError(f"{FORBIDDEN} must not be quoted")
        cur = self.data(source)
        for kind, k in segs:
            if kind == "key" and isinstance(cur, dict) and k in cur:
                cur = cur[k]
            elif kind == "idx" and isinstance(cur, list) and k < len(cur):
                cur = cur[k]
            else:
                raise FindingsError(f"path segment {k!r} not found")
        return cur


def evaluate(expr: str, src: Sources, template_rel: str):
    """Return (raw value, rendered text) for one placeholder expression."""
    expr = expr.strip()
    if expr.startswith("@"):
        if expr == "@template":
            return template_rel, template_rel
        if expr in ("@report_sha256", "@check_sha256"):
            h = src.sha(expr[1:-7])
            return h, h
        raise FindingsError(f"unknown directive {expr!r}")
    ci = expr.startswith("ci:")
    if ci:
        expr = expr[3:].lstrip()
    source, segs, i = parse_path(expr)
    rest = expr[i:].strip()
    if not rest.startswith("|") or not rest[1:].strip():
        raise FindingsError("a format is required after '|'")
    fmt = rest[1:].strip()
    raw = src.resolve(source, segs)
    if raw is None:
        raise FindingsError("value is null")
    if not ci:
        return raw, fmt_value(raw, fmt)
    if not isinstance(raw, dict) or "lo" not in raw or "hi" not in raw:
        raise FindingsError("ci: needs an object with lo and hi")
    if raw.get("available") is False:
        raise FindingsError("interval is not available (available is false)")
    lo, hi = _num(raw["lo"]), _num(raw["hi"])
    if lo > hi:
        raise FindingsError(f"interval has lo {lo!r} above hi {hi!r}")
    return raw, f"[{fmt_value(lo, fmt)}, {fmt_value(hi, fmt)}]"


def placeholders(text: str):
    """Return ([(start, end, line, inner)], errors); unbalanced braces become errors."""
    errors, out, pos = [], [], 0
    while True:
        o, c = text.find("{{", pos), text.find("}}", pos)
        if o < 0 and c < 0:
            break
        if c >= 0 and (o < 0 or c < o):
            errors.append(f"line {text.count(chr(10), 0, c) + 1}: unbalanced '}}}}'")
            pos = c + 2
            continue
        line = text.count("\n", 0, o) + 1
        end = text.find("}}", o + 2)
        inner = text[o + 2 : end] if end >= 0 else ""
        if end < 0 or "{{" in inner:
            errors.append(f"line {line}: unbalanced '{{{{'")
            pos = o + 2
            continue
        out.append((o, end + 2, line, inner))
        pos = end + 2
    return out, errors


def render(text: str, src: Sources, template_rel: str):
    """Return (rendered body, errors, records) where records are (line, expr, raw)."""
    found, errors = placeholders(text)
    parts, last, records = [], 0, []
    for start, end, line, inner in found:
        try:
            raw, shown = evaluate(inner, src, template_rel)
        except Exception as e:  # noqa: BLE001 - every failure becomes a line-numbered error
            errors.append(f"line {line}: {{{{{inner}}}}}: {e}")
            shown, raw = "", None
        if text[end : end + 1] == "}":
            errors.append(f"line {line}: {{{{{inner}}}}}: stray '}}' after placeholder")
        records.append((line, inner.strip(), raw))
        parts.append(text[last:start] + shown)
        last = end
    parts.append(text[last:])
    result = "".join(parts)
    for n, row in enumerate(result.split("\n"), 1):
        if "{{" in row or "}}" in row:
            errors.append(f"line {n}: rendered text still contains '{{{{' or '}}}}'")
    return result, errors, records


def _setup(args):
    def rel(p: Path) -> str:
        return str(p.relative_to(ROOT)) if p.is_absolute() and ROOT in p.parents else str(p)

    tpl = Path(args.template or ROOT / "docs/findings.template.md")
    src = Sources(args.report or ROOT / "reports/report.json", args.check or ROOT / "reports/check.json")
    return tpl, src, Path(args.out or ROOT / "docs/findings.md"), rel


def _read_template(tpl: Path):
    """Return (text with LF endings, sha256 of the raw bytes); one read."""
    if not tpl.is_file():
        raise FindingsError(f"template {tpl} does not exist")
    raw = tpl.read_bytes()
    return raw.decode("utf-8").replace("\r\n", "\n"), hashlib.sha256(raw).hexdigest()


def build_text(tpl: Path, src: Sources, rel) -> str:
    text, tsha = _read_template(tpl)
    body, errors, _ = render(text, src, rel(tpl))
    if errors:
        raise FindingsError(f"{len(errors)} error(s) in {rel(tpl)}:\n" + "\n".join(errors))
    names = [f"{rel(src.paths[n])} (sha256 {src.sha(n, verify=False)})" for n in ("report", "check") if src.exists(n)]
    head = f"<!-- Generated by python -m piecevalue.findings build from {rel(tpl)} (sha256 {tsha}) and " + ", ".join(names)
    return head + ". Do not edit by hand. -->\n\n" + body.rstrip("\n") + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue.findings")
    ap.add_argument("cmd", choices=["build", "check", "paths"])
    for opt in ("template", "report", "check", "out"):
        ap.add_argument(f"--{opt}")
    args = ap.parse_args(argv)
    tpl, src, out, rel = _setup(args)
    try:
        if args.cmd == "paths":
            text, _ = _read_template(tpl)
            _, errors, records = render(text, src, rel(tpl))
            try:
                for line, expr, raw in records:
                    print(f"{line}\t{expr}\t{raw!r}")
                sys.stdout.flush()
            except BrokenPipeError:
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
                return 0
            if errors:
                raise FindingsError("\n".join(errors))
            return 0
        new = build_text(tpl, src, rel)
    except FindingsError as e:
        print(e, file=sys.stderr)
        return 1
    if args.cmd == "build":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(new.encode("utf-8"))
        return 0
    if not out.is_file():
        print(f"{out} is missing", file=sys.stderr)
        return 1
    old = out.read_bytes().decode("utf-8")
    if old == new:
        return 0
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), str(out), "rendered", lineterm="")
    print("\n".join(list(diff)[:40]), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
