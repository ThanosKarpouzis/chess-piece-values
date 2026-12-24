"""The descriptive holdout comparison of spec Changes item 13.

For each of the eight tested quantities: the main and holdout trend slopes
(the checker's own values) and whether test A, and test B, agree between the
months in pass and sign. Test B is marked "not run in the holdout" where 7.5
stops it. There are no intervals of differences and no overlap or
"excludes zero" flags, so the block adds no test and no label. It is check
output, not report output.
"""

from __future__ import annotations

from .rules import BAND_NAMES, HYPOTHESES

FORBIDDEN_KEYS = ("interval", "excludes_zero", "overlap", "difference_interval",
                  "ci", "lo", "hi")


def _agree(main: dict, hold: dict) -> dict:
    ap = bool(main["passed"]) == bool(hold["passed"])
    asg = int(main["sign"]) == int(hold["sign"])
    return {"main_passed": bool(main["passed"]), "holdout_passed": bool(hold["passed"]),
            "main_sign": int(main["sign"]), "holdout_sign": int(hold["sign"]),
            "agree_pass": ap, "agree_sign": asg, "agree": ap and asg}


def holdout_comparison(tests: dict, main: str, hold: str, n_shards: dict,
                       flagged_bands: dict) -> dict:
    """``tests`` is rules.run_all()['tests']; ``n_shards`` {month: shards read};
    ``flagged_bands`` {month: [band, ...]} from the checker's diagnostic."""
    qs = {}
    for h, names in HYPOTHESES.items():
        for q in names:
            m = tests[main][h]["quantities"][q]
            o = tests[hold][h]["quantities"][q]
            entry = {"hypothesis": h, "main_slope": m["A"]["slope"],
                     "holdout_slope": o["A"]["slope"], "test_a": _agree(m["A"], o["A"])}
            if not o["B"]["run"]:
                entry["test_b"] = {"run_in_holdout": False, "agree": None,
                                   "note": "test B not run in the holdout (spec 7.5)"}
            elif not m["B"]["run"]:
                entry["test_b"] = {"run_in_holdout": True, "run_in_main": False,
                                   "agree": None, "note": "test B not run in the main month"}
            else:
                entry["test_b"] = {"run_in_holdout": True, **_agree(m["B"], o["B"])}
            qs[q] = entry
    ctx = {"shards": {main: n_shards.get(main), hold: n_shards.get(hold)},
           "diagnostic_flagged_bands": {mm: [BAND_NAMES.get(int(b), str(b)) for b in v]
                                        for mm, v in flagged_bands.items()}}
    notes = [
        f"The holdout drew on {n_shards.get(hold)} shards against {n_shards.get(main)} in "
        "the main month, so its games come from more days.",
        "Bands flagged by the per-shard pawn-slope diagnostic (p < 0.01): " + "; ".join(
            f"{mm}: {', '.join(v) if v else 'none'}"
            for mm, v in ctx["diagnostic_flagged_bands"].items()) + ".",
        "Descriptive only (spec Changes item 13): no test, no label; written results do "
        "not quote this block.",
    ]
    return {"quantities": qs, "context": ctx, "notes": notes}


def forbidden_keys(block) -> list[str]:
    """Keys in the block that item 13 rules out (used by the tests)."""
    found = []

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in FORBIDDEN_KEYS:
                    found.append(f"{path}.{k}")
                walk(v, f"{path}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
    walk(block, "")
    return found
