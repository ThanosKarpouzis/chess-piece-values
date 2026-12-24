"""Comparison of report.json with the checker's tree, the holdout block, check.json
assembly and the command line, on synthetic data only."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from piecevalue_check import __main__ as CLI
from piecevalue_check import assemble as A
from piecevalue_check import compare as C
from piecevalue_check import fits as F
from piecevalue_check import rules as R
from piecevalue_check.assemble import Checked
from piecevalue_check.design import column_names
from piecevalue_check.holdout import forbidden_keys, holdout_comparison
from piecevalue_check.quantities import QUANTITY_NAMES, delta_se, quantities

MAIN, HOLD = "2025-09", "2024-09"
MIX = {"wR": 0.3, "wM": 0.4, "wL": 0.2}


# ---------------------------------------------------------------------------
# Small handmade pairs

def _checked(tree, se=None, alt_values=None, alt_prefixes=None):
    return Checked(tree=tree, se=se or {}, alt_values=alt_values or {},
                   alt_prefixes=alt_prefixes or [])


def _q(point, lo, hi, failed=0):
    return {"point": point, "insufficient_data": False, "fit_failed": False,
            "interval": {"available": True, "complete": True, "excludes_zero": lo > 0,
                         "failed": failed, "hi": hi, "lo": lo, "replicates": 1000,
                         "share_failed": failed / 1000, "unavailable_reason": None},
            "failures": {"failed": failed, "missing": 0, "nan": 0, "not_converged": failed,
                         "replicates_expected": 1000, "share_failed": failed / 1000}}


def _pair():
    chk = {"primary": {MAIN: {"bands": {"1": {"quantities": {"v_N": _q(3.2, 3.0, 3.4)},
                                              "point_converged": True}}}},
           "tests": {MAIN: {"H1b": {"status": "supported", "quantities": {
               "v_N": {"A": {"passed": True, "slope": 0.5, "sign": 1, "p": 0.002,
                             "note": None},
                       "label": "statistically supported", "effect": True}}}}},
           "months": {"main": MAIN, "holdout": HOLD}}
    rep = copy.deepcopy(chk)
    se = {("primary", MAIN, "bands", "1", "quantities", "v_N", "point"): 0.1,
          ("tests", MAIN, "H1b", "quantities", "v_N", "A", "slope"): 0.2}
    return rep, chk, se


def _by_path(res, key):
    return {e["path"]: e for e in res[key]}


def test_exact_match_everything():
    rep, chk, se = _pair()
    res = C.compare(rep, _checked(chk, se))
    assert res["mismatched"] == [] and res["unmapped"] == []
    assert res["coverage"]["mismatched"] == 0


def test_within_point_tolerance_and_beyond():
    rep, chk, se = _pair()
    p = ("primary", MAIN, "bands", "1", "quantities", "v_N", "point")
    tol = C.POINT_ABS + C.POINT_SE * 0.1
    rep["primary"][MAIN]["bands"]["1"]["quantities"]["v_N"]["point"] = 3.2 + 0.9 * tol
    res = C.compare(rep, _checked(chk, se))
    m = _by_path(res, "matched")[C.path_str(p)]
    assert m["kind"] == "point" and m["tol"] == pytest.approx(tol)
    rep["primary"][MAIN]["bands"]["1"]["quantities"]["v_N"]["point"] = 3.2 + 1.5 * tol
    res = C.compare(rep, _checked(chk, se))
    mm = _by_path(res, "mismatched")[C.path_str(p)]
    assert "above tolerance" in mm["reason"]


def test_replicate_float32_band():
    rep, chk, se = _pair()
    iv = rep["primary"][MAIN]["bands"]["1"]["quantities"]["v_N"]["interval"]
    path = "primary.2025-09.bands.1.quantities.v_N.interval.lo"
    iv["lo"] = 3.0 * (1 + 5e-8)                      # inside 1e-7 relative
    res = C.compare(rep, _checked(chk, se))
    assert _by_path(res, "matched")[path]["kind"] == "replicate"
    iv["lo"] = 3.0 * (1 + 3e-6)                      # float32 band: still a match
    res = C.compare(rep, _checked(chk, se))
    assert _by_path(res, "matched")[path]["kind"] == "replicate (float32 arithmetic)"
    assert res["coverage"]["float32"] == 1
    iv["lo"] = 3.0 * (1 + 3e-5)                      # beyond the band
    res = C.compare(rep, _checked(chk, se))
    assert path in _by_path(res, "mismatched")


def test_flipped_label_with_tiny_numeric_difference():
    rep, chk, se = _pair()
    t = rep["tests"][MAIN]["H1b"]["quantities"]["v_N"]
    t["A"]["slope"] = 0.5 + 1e-9
    t["A"]["passed"] = False
    t["label"] = "materially supported"
    res = C.compare(rep, _checked(chk, se))
    mm = _by_path(res, "mismatched")
    assert "tests.2025-09.H1b.quantities.v_N.A.passed" in mm
    assert "tests.2025-09.H1b.quantities.v_N.label" in mm
    assert "tests.2025-09.H1b.quantities.v_N.A.slope" in _by_path(res, "matched")


def test_missing_on_one_side():
    rep, chk, se = _pair()
    rep["primary"][MAIN]["bands"]["1"]["quantities"]["v_N"]["point"] = None
    res = C.compare(rep, _checked(chk, se))
    mm = _by_path(res, "mismatched")["primary.2025-09.bands.1.quantities.v_N.point"]
    assert mm["reason"] == "missing on one side"
    # None and NaN on both sides match.
    chk["primary"][MAIN]["bands"]["1"]["quantities"]["v_N"]["point"] = float("nan")
    res = C.compare(rep, _checked(chk, se))
    assert "primary.2025-09.bands.1.quantities.v_N.point" in _by_path(res, "matched")
    # A path the checker does not have.
    del chk["primary"][MAIN]["bands"]["1"]["point_converged"]
    res = C.compare(rep, _checked(chk, se))
    assert _by_path(res, "mismatched")["primary.2025-09.bands.1.point_converged"][
        "reason"] == "no checker value at this path"


def test_excluded_free_text_and_unmapped():
    rep, chk, se = _pair()
    rep["tests"][MAIN]["H1b"]["quantities"]["v_N"]["A"]["note"] = "some words"
    rep["tests"][MAIN]["H1b"]["quantities"]["v_N"]["A"]["brand_new_field"] = 1
    res = C.compare(rep, _checked(chk, se))
    ex = _by_path(res, "excluded")
    assert ex["tests.2025-09.H1b.quantities.v_N.A.note"]["reason"] == C.FREE
    assert [u["normalised"] for u in res["unmapped"]] == [
        "tests.<m>.<H>.quantities.<q>.<t>.brand_new_field"]
    cov = res["coverage"]
    assert cov["unmapped"] == 1
    assert cov["total_leaves"] == cov["compared"] + cov["excluded"] + cov["unmapped"]
    assert cov["compared"] == cov["matched"] + cov["mismatched"]
    assert CLI.exit_test(res)["passed"] is False


def test_matched_entries_carry_no_values():
    rep, chk, se = _pair()
    res = C.compare(rep, _checked(chk, se))
    assert res["matched"]
    for m in res["matched"]:
        assert set(m) == {"path", "kind", "diff", "tol"}
    for e in res["excluded"]:
        assert set(e) == {"path", "reason"}


def test_coverage_counts():
    rep, chk, se = _pair()
    n = sum(1 for _ in C.leaves(rep))
    res = C.compare(rep, _checked(chk, se))
    assert res["coverage"]["total_leaves"] == n


def test_pvalue_log10p_rel4_and_presence():
    assert C.classify("pvalue", 0.01, 0.01 + 5e-13)[0] == "match"
    assert C.classify("pvalue", 0.01, 0.01 + 5e-12)[0] == "mismatch"
    assert C.classify("log10p", 1e-3, 1.02e-3)[0] == "match"
    assert C.classify("log10p", 1e-3, 1.1e-3)[0] == "mismatch"
    assert C.classify("log10p", 1e-14, 1e-20)[0] == "match"
    assert C.classify("rel4", 10.0, 10.0009)[0] == "match"
    assert C.classify("rel4", 10.0, 10.002)[0] == "mismatch"
    assert C.classify("presence", None, None)[0] == "match"
    assert C.classify("presence", "text", None)[0] == "mismatch"
    assert C.classify("exact", True, 1)[0] == "mismatch"
    assert C.classify("exact", 1000, 1000.0)[0] == "match"
    assert C.classify("interval_none", None, {"available": False, "replicates": 0})[0] \
        == "match"


def test_alternative_readings_are_recorded():
    rep = {"robustness": {"v_N": {"label": "robust"}},
           "diagnostics": {HOLD: {"bands": {"2": {"holdout_split": {"z": 1.0}}}}}}
    chk = {"robustness": {"v_N": {"label": "robust", "label_strict": "robustness not "
                                  "assessable"}},
           "diagnostics": {HOLD: {"bands": {"2": {"holdout_split": {"z": 0.5},
                                                  "holdout_split_straddle_early": {
                                                      "z": 1.0}}}}}}
    c = _checked(chk, alt_values={("robustness", "v_N", "label"): {
        "strict": "robustness not assessable"}},
        alt_prefixes=[(("diagnostics", HOLD, "bands", "2", "holdout_split"), "straddle_early",
                       ("diagnostics", HOLD, "bands", "2", "holdout_split_straddle_early"))])
    res = C.compare(rep, c)
    alts = {(a["path"], a["alternative"]): a for a in res["alternative_readings"]}
    a = alts[("robustness.v_N.label", "strict")]
    assert a["default_matches"] and not a["alternative_matches"]
    z = alts[("diagnostics.2024-09.bands.2.holdout_split.z", "straddle_early")]
    assert not z["default_matches"] and z["alternative_matches"]


def test_key_set_of_result_dependent_containers():
    rep = {"robustness": {"v_N": {"label": "robust"}}}
    chk = {"robustness": {"v_N": {"label": "robust"}, "v_B": {"label": "robust"}}}
    res = C.compare(rep, _checked(chk))
    assert "robustness#keys" in _by_path(res, "mismatched")


def test_normalised_paths():
    assert C.norm_path(("sensitivities", "S5-with", MAIN, "bands", "3", "coefficients",
                        "dB_M", "point")) == "sensitivities.<S>.<m>.bands.<b>.coefficients.<c>.point"
    assert C.norm_path(("diagnostics", HOLD, "bands", "0", "groups", 4, "B_P")) == \
        "diagnostics.<m>.bands.<b>.groups[*].<q>"
    assert C.path_str(("inputs", "manifests", "2025-09.jsonl")) == \
        'inputs.manifests["2025-09.jsonl"]'


def test_structure_walk_counts_without_values():
    rep, _, _ = _pair()
    rep["tests"][MAIN]["H1b"]["quantities"]["v_N"]["A"]["mystery"] = 2
    s = C.structure_walk(rep)
    assert s["unmapped"] == 1 and s["excluded"] == 1
    assert s["total_leaves"] == s["mapped"] + s["excluded"] + s["unmapped"]
    assert "2" not in json.dumps(s["unmapped_paths"])


# ---------------------------------------------------------------------------
# Holdout comparison (spec Changes item 13)

def _tests_block(pass_a_main, pass_a_hold, sign_hold=1, b_run_hold=True):
    def month(pa, sh, brun):
        out = {}
        for h, names in R.HYPOTHESES.items():
            qs = {}
            for q in names:
                qs[q] = {"A": {"passed": pa, "sign": sh, "slope": 0.1 * sh},
                         "B": {"run": brun, "passed": False, "sign": sh if brun else 0,
                               "difference": 0.3}}
            out[h] = {"quantities": qs}
        return out
    return {MAIN: month(pass_a_main, 1, True), HOLD: month(pass_a_hold, sign_hold, b_run_hold)}


def test_holdout_comparison_contents():
    hc = holdout_comparison(_tests_block(True, True, sign_hold=-1, b_run_hold=False), MAIN,
                            HOLD, {MAIN: 16, HOLD: 74}, {MAIN: [], HOLD: [3]})
    assert set(hc["quantities"]) == {q for h in R.HYPOTHESES.values() for q in h}
    e = hc["quantities"]["v_N"]
    assert e["main_slope"] == pytest.approx(0.1) and e["holdout_slope"] == pytest.approx(-0.1)
    assert e["test_a"]["agree_pass"] and not e["test_a"]["agree_sign"]
    assert e["test_a"]["agree"] is False
    assert e["test_b"] == {"run_in_holdout": False, "agree": None,
                           "note": "test B not run in the holdout (spec 7.5)"}
    assert hc["context"]["shards"] == {MAIN: 16, HOLD: 74}
    assert hc["context"]["diagnostic_flagged_bands"] == {MAIN: [], HOLD: ["1400-1599"]}
    assert "74 shards against 16" in hc["notes"][0]
    assert forbidden_keys(hc) == []


def test_holdout_comparison_test_b_agreement():
    hc = holdout_comparison(_tests_block(False, True), MAIN, HOLD, {MAIN: 16, HOLD: 74},
                            {MAIN: [], HOLD: []})
    e = hc["quantities"]["imb_exchange"]
    assert e["test_a"]["agree_pass"] is False
    assert e["test_b"]["run_in_holdout"] and e["test_b"]["agree"] is True
    assert forbidden_keys(hc) == []
    assert forbidden_keys({"x": {"interval": 1, "y": [{"overlap": 0}]}}) == [
        ".x.interval", ".x.y[0].overlap"]


# ---------------------------------------------------------------------------
# Assembly on a synthetic raw dict

RATINGS = {b: 900 + 200 * b for b in range(7)} | {7: 2350}
FIT_SET = {"primary": (MAIN, HOLD), "S2": (MAIN, HOLD), "S3": (MAIN, HOLD), "S7": (MAIN, HOLD)}


def _point(fid, m, b, rng):
    fit = F.FITS[fid]
    names = column_names(class_terms=fit.class_terms, clock=fit.clock)
    params = {n: float(rng.normal(0, 0.1)) for n in names}
    params.update(dP=0.4 + 0.02 * b, dN=1.2, dB=1.3, dR=2.0, dQ=3.6)
    cov = np.diag(np.full(len(names), 0.01 ** 2))
    vec = np.array([params[n] for n in names])
    q = quantities(params, class_terms=fit.class_terms, **MIX)
    qse = delta_se(vec, cov, names, class_terms=fit.class_terms, **MIX)
    sparse = {p: {"n_games": 900, "white_win": True, "black_win": True, "sufficient": True}
              for p in ("bishop_pair", "exchange", "minors_vs_rook", "queen_vs_rooks")}
    return {"month": m, "fit": fid, "fitted_as": fid, "band": b, "names": names,
            "params": params, "se": {n: 0.01 for n in names}, "quantities": q,
            "quantities_se": qse, "sparse": sparse, "converged": True, "error": None,
            "counts": {"games": 1000, "games_with_positions": 900, "positions": 2000,
                       "n_excluded_null_clock": 0, "base_weight_sum": 1000.0}}


def _reps(point, n, rng):
    df = pd.DataFrame({c: point["params"][c] + rng.normal(0, 0.01, n) for c in point["names"]})
    df.insert(0, "replicate", np.arange(n))
    df["converged"] = True
    df["error"] = None
    return df


def synth_raw(seed=0):
    rng = np.random.default_rng(seed)
    points, reps = {}, {}
    for fid, months in FIT_SET.items():
        bands = F.FITS[fid].bands
        for m in months:
            for b in bands:
                p = _point(fid, m, b, rng)
                if (fid, m, b) == ("S2", MAIN, 0):
                    p["sparse"]["queen_vs_rooks"] = {"n_games": 120, "white_win": True,
                                                     "black_win": True, "sufficient": False}
                points[(m, fid, b)] = p
                reps[(m, fid, b)] = _reps(p, F.FITS[fid].n_replicates, rng)
    desc = {}
    for m in (MAIN, HOLD):
        d = {b: {"games": 250000, "games_with_positions": 200000, "positions": 400000,
                 "label": R.BAND_NAMES[b], "draw_rate_all_selected_games": 0.05,
                 "draw_rate_games_with_positions": 0.06} for b in range(8)}
        br = {b: {"rating_sum": 2 * RATINGS[b] * 250000, "rating_n": 250000,
                  "rating": float(RATINGS[b]), "m": (RATINGS[b] - 1500) / 1000}
              for b in range(8)}
        desc[m] = {"descriptives": d, "band_ratings": br,
                   "games_per_band": {b: 250000 for b in range(8)}}
    diag = {}
    for m in (MAIN, HOLD):
        bands = {}
        for b in range(8):
            groups = [{"shards": [s], "games": 15625, "games_in_files": 15625,
                       "positions": 25000, "B_P": 0.4, "se": 0.02, "converged": True,
                       "status": "ok", "error": None, "date_first": "a", "date_last": "b"}
                      for s in range(3)]
            e = {"groups": groups, "groups_used": 3, "groups_failed": 0, "Q": 1.0, "df": 2,
                 "p": 0.6, "I2": 0.0, "pooled_B_P": 0.4, "pooled_se": 0.0115, "flag": False}
            if m == HOLD:
                hs = {"first_shards": 16, "rule": "x", "early": {"B_P": 0.4, "groups": 2,
                                                              "se": 0.014},
                      "later": {"B_P": 0.41, "groups": 1, "se": 0.02}, "difference": -0.01,
                      "se": 0.0244, "z": -0.41}
                e["holdout_split"] = hs
                e["holdout_split_straddle_early"] = copy.deepcopy(hs)
            bands[b] = e
        diag[m] = {"bands": bands, "flagged_bands": [], "p_flag": 0.01}
    return {"points": points, "replicates": reps, "desc": desc, "diagnostic": diag,
            "white": {m: {b: {"all_selected_games": 0.5, "games_with_positions": 0.51}
                          for b in range(8)} for m in (MAIN, HOLD)},
            "mix_file": dict(MIX), "mix_recomputed": dict(MIX), "mix_sha256": "ab" * 32,
            "manifest_hashes": {"2025-09.jsonl": "cd" * 32},
            "inputs": {"replicates": {"x": "y"}, "manifests": {}},
            "uv_lock": {"numpy": "2.5.5"}, "git": {"commit": "f" * 40, "dirty": False},
            "point_files": {}, "seeds": {}, "figures": ["a.png"], "diag_files": {},
            "s8_counts": {m: {b: {0: 200000, 1: 50000} for b in range(8)}
                          for m in (MAIN, HOLD)},
            "n_shards": {MAIN: 16, HOLD: 74}, "spot": None, "distributional": []}


def _set(d, path, v):
    cur = d
    for k, nxt in zip(path[:-1], path[1:]):
        if isinstance(cur, list):
            while len(cur) <= k:
                cur.append(None)
            if cur[k] is None:
                cur[k] = [] if isinstance(nxt, int) else {}
            cur = cur[k]
        else:
            cur = cur.setdefault(k, [] if isinstance(nxt, int) else {})
    last = path[-1]
    if isinstance(cur, list):
        while len(cur) <= last:
            cur.append(None)
    cur[last] = v


def report_from(tree):
    """A report holding only the leaves of the checker's tree that have a rule."""
    rep = {}
    for path, v in C.leaves(C._jsonable(tree)):
        if path and C.rule_for(C.norm_path(path)) is not None:
            _set(rep, path, v)
    # The report's convention: a test that did not pass carries sign 0 (spec 7.3).
    for m in rep.get("tests", {}).values():
        for h in m.values():
            if isinstance(h, dict):
                for q in h.get("quantities", {}).values():
                    for t in ("A", "B"):
                        if not q[t]["passed"]:
                            q[t]["sign"] = 0
    return rep


@pytest.fixture(scope="module")
def built():
    raw = synth_raw()
    return raw, A.build(raw)


def test_build_shape_and_se(built):
    raw, ch = built
    t = ch.tree
    assert set(t["primary"]) == {MAIN, HOLD}
    b3 = t["primary"][MAIN]["bands"]["3"]
    assert set(b3) >= {"coefficient_names", "coefficients", "quantities", "failures_overall",
                       "point_converged", "replicates_found", "sparse"}
    assert b3["replicates_found"] is True and b3["replicates_found_count"] == 1000
    assert b3["replicates_complete"] is True
    assert b3["quantities"]["v_N"]["failures"]["not_converged"] == 0
    assert t["sensitivities"]["S7"][MAIN]["trends"] is None          # fewer than 8 bands
    s8 = t["sensitivities"]["S8-blitz"][MAIN]["s8_bands"]
    assert s8["eligible"] == list(range(8))
    assert s8["present"] == [] and s8["missing"] == list(range(8))   # no S8-blitz files
    assert t["s7"][MAIN]["band"] == 7
    se = ch.se
    assert se[("primary", MAIN, "bands", "3", "quantities", "v_N", "point")] > 0
    assert se[("primary", MAIN, "trends", "v_N", "point")] > 0
    assert se[("tests", MAIN, "H1b", "quantities", "v_N", "A", "slope")] == \
        se[("primary", MAIN, "trends", "v_N", "point")]
    assert se[("s7", MAIN, "swapped_trends", "v_N", "point")] > 0
    assert ("descriptives", MAIN, "3", "white_score") in ch.alt_values


def test_slope_sd_matches_direct_computation(built):
    raw, ch = built
    # SD of the slope replicates equals the SD of sum_b c_b y_b over replicates.
    tr = ch.rules_out["primary"][MAIN]["trends"]["v_R"]
    qin = {}
    for b in range(8):
        qin[b], _ = A.band_inputs(raw["points"][(MAIN, "primary", b)],
                                  raw["replicates"][(MAIN, "primary", b)], F.FITS["primary"],
                                  MIX, RATINGS[b])
    w = np.array([tr["weights"][str(b)] for b in tr["bands_used"]])
    x = np.array([R.m_of(RATINGS[b]) for b in tr["bands_used"]])
    c = w * (x - np.sum(w * x) / w.sum())
    c = c / np.sum(c * (x - np.sum(w * x) / w.sum()))
    Y = np.column_stack([qin[b]["replicates"]["v_R"].to_numpy() for b in tr["bands_used"]])
    assert A.slope_sd(qin, tr, "v_R") == pytest.approx(np.std(Y @ c, ddof=1), rel=1e-12)


def test_end_to_end_self_comparison_and_perturbation(built):
    raw, ch = built
    rep = report_from(ch.tree)
    res = C.compare(rep, ch, {"is_ancestor": lambda c: c == "f" * 40})
    assert res["unmapped"] == []
    assert res["mismatched"] == [], res["mismatched"][:3]
    rep2 = copy.deepcopy(rep)
    rep2["primary"][MAIN]["bands"]["2"]["coefficients"]["dN"]["point"] += 1e-3
    rep2["tests"][MAIN]["H1b"]["status"] = "made up"
    res = C.compare(rep2, ch, {"is_ancestor": lambda c: True})
    paths = {m["path"] for m in res["mismatched"]}
    assert paths == {"primary.2025-09.bands.2.coefficients.dN.point",
                     "tests.2025-09.H1b.status"}


def test_make_check_document(built, tmp_path):
    raw, ch = built
    rep = report_from(ch.tree)
    rep["created_utc"] = "2026-12-21T00:00:00+00:00"
    check = CLI.make_check(rep, raw, ch, "0" * 64, False, {"is_ancestor": lambda c: True})
    for k in ("matched", "mismatched", "excluded", "warnings", "coverage", "exit_test",
              "shared_choices", "shared_inputs", "checker_changes", "spot_refits",
              "point_files", "holdout_comparison", "settings_comparison", "inputs",
              "report_sha256", "code_commit", "library_versions", "created_utc", "licence"):
        assert k in check
    assert check["licence"] == "CC BY 4.0"
    ids = [c["id"] for c in check["checker_changes"]]
    assert ids == [c["id"] for c in C.CHECKER_CHANGES] and len(ids) == 13
    for c in check["checker_changes"]:
        assert c["date"] == "2026-12-21"
        assert c["decision"].startswith(("decided before", "made after the fifth real run"))
    assert check["exit_test"]["passed"] is True
    assert forbidden_keys(check["holdout_comparison"]) == []
    assert any(c["id"] == "sensitivity_band_ratings" for c in check["shared_choices"])
    json.dumps(check, allow_nan=False)


def test_point_file_comparison(built):
    raw, ch = built
    key = (MAIN, "primary", 0)
    p = raw["points"][key]
    files = {key: {"path": "data/replicates/2025-09/primary/point-band0.json", "data": {
        "names": p["names"], "params": [p["params"][n] for n in p["names"]],
        "derived": dict(p["quantities"]), "sparse": p["sparse"], "counts": dict(p["counts"]),
        "converged": True, "code": {"commit": "9632575abc", "dirty": False}}}}
    res = C.compare_point_files(raw["points"], files, "9632575")
    assert res["summary"]["n_files_matching"] == 1 and res["mismatches"] == []
    files[key]["data"]["params"][1] += 1.0
    files[key]["data"]["code"]["commit"] = "deadbeef"
    res = C.compare_point_files(raw["points"], files, "9632575")
    fields = {m["path"].split(":")[1] for m in res["mismatches"]}
    assert fields == {"code", f"params.{p['names'][1]}"}


# ---------------------------------------------------------------------------
# Command line

def test_cli_refuses_dirty_tree(tmp_path, capsys):
    called = []
    args = SimpleNamespace(allow_dirty=False, processes=1, out=str(tmp_path / "c.json"))
    rc = CLI.cmd_run(args, root=tmp_path, git_state=lambda r: {"commit": "x", "dirty": True},
                     compute=lambda *a, **k: called.append(1))
    assert rc == 2 and called == []
    assert "dirty" in capsys.readouterr().err


def test_cli_allow_dirty_proceeds(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "report.json").write_text("{}")

    class Stop(Exception):
        pass

    def compute(*a, **k):
        raise Stop
    args = SimpleNamespace(allow_dirty=True, processes=1, out=str(tmp_path / "c.json"))
    with pytest.raises(Stop):
        CLI.cmd_run(args, root=tmp_path, git_state=lambda r: {"commit": "x", "dirty": True},
                    compute=compute)


def test_compare_rebuild():
    before = {"report.json": "a", "figures/x.png": "b", "figures/y.png": "c"}
    after = {"report.json": "z", "figures/x.png": "b", "figures/w.png": "d"}
    res = CLI.compare_rebuild(before, after, {"created_utc": 1, "k": 2},
                              {"created_utc": 3, "k": 2, "code_commit": {"commit": "c2"}})
    assert res["files"] == {"report.json": "differs", "figures/x.png": "identical",
                            "figures/y.png": "missing after rebuild",
                            "figures/w.png": "new in rebuild"}
    assert res["report_json_differing_paths"] == []      # only ignored paths differ
    assert res["report_json_equal_except_build_metadata"] is True
    assert res["rebuilt_commit"] == "c2"
    assert not res["all_identical"]                       # figures differ


def test_cli_figures_with_fake_runner(tmp_path):
    root = tmp_path / "repo"
    (root / "reports" / "figures").mkdir(parents=True)
    (root / "reports" / "report.json").write_text('{"created_utc": "t0", "k": 1}')
    (root / "reports" / "figures" / "a.png").write_bytes(b"png")
    (root / "reports" / "check.json").write_text("{}")
    calls = []

    def runner(cmd, cwd=None, **kw):
        calls.append(cmd)
        if cmd[:3] == ["git", "worktree", "add"]:
            import shutil
            shutil.copytree(root, cmd[4])
        elif cmd[:2] == ["uv", "run"]:
            (cwd / "reports" / "report.json").write_text('{"created_utc": "t1", "k": 1}')
        elif cmd[:3] == ["git", "worktree", "remove"]:
            import shutil
            shutil.rmtree(cmd[-1], ignore_errors=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    args = SimpleNamespace(scratch=str(tmp_path / "scratch"), check="reports/check.json")
    rc = CLI.cmd_figures(args, root=root, runner=runner)
    assert rc == 0
    fr = json.loads((root / "reports" / "check.json").read_text())["figures_rebuild"]
    assert fr["files"]["figures/a.png"] == "identical"
    assert fr["files"]["report.json"] == "differs"
    assert fr["report_json_equal_except_build_metadata"] is True
    assert fr["all_identical"] is True
    assert "check.json" not in fr["files"]
    assert any(c[:2] == ["uv", "run"] and "piecevalue.report" in c for c in calls)
    assert not (tmp_path / "scratch" / "head").exists()


# ---------------------------------------------------------------------------
# Reverse walk (missing in report), status consistency, review notes

PLANTED = [
    ("descriptives", MAIN, "3"),
    ("band_ratings", HOLD, "5"),
    ("games_per_band", MAIN, "0"),
    ("primary", MAIN, "trends", "v_B"),
    ("primary", MAIN, "bands", "2", "quantities", "imb_exchange"),
    ("primary", MAIN, "bands", "2", "coefficients", "dQ_L"),
    ("primary", HOLD, "bands", "4", "sparse", "exchange"),
    ("primary", MAIN, "differences", "v_Q"),
    ("tests", HOLD, "H2", "quantities", "imb_bishop_pair"),
    ("inputs", "manifests", "2025-09.jsonl"),
    ("sensitivities", "S8-blitz", MAIN, "s8_bands", "eligible"),
    ("diagnostics", HOLD, "bands", "6", "holdout_split", "z"),
]


def _delete(d, path):
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    del cur[path[-1]]


@pytest.mark.parametrize("path", PLANTED, ids=lambda p: ".".join(p))
def test_planted_missing_values_are_detected(built, path):
    raw, ch = built
    rep = report_from(ch.tree)
    _delete(rep, path)
    res = C.compare(rep, ch, {"is_ancestor": lambda c: True})
    prefix = C.path_str(path)
    missing = [m for m in res["mismatched"] if m["reason"] == "missing in report"]
    assert missing and all(m["path"].startswith(prefix) for m in missing)
    assert res["coverage"]["missing_in_report"] == len(missing)
    assert CLI.exit_test(res)["passed"] is False


def test_checker_only_keys_are_not_flagged(built):
    raw, ch = built
    rep = report_from(ch.tree)
    tree = ch.tree
    # The checker tree holds strict readings, straddle-early splits, group
    # convergence flags and replicate_failed counts that the report lacks.
    assert "holdout_split_straddle_early" in tree["diagnostics"][HOLD]["bands"]["0"]
    assert "converged" in tree["diagnostics"][MAIN]["bands"]["0"]["groups"][0]
    assert "replicate_failed" in tree["primary"][MAIN]["bands"]["0"]["quantities"]["v_N"][
        "failures"]
    rep["primary"][MAIN]["bands"]["0"]["quantities"]["v_N"]["failures"].pop(
        "replicate_failed", None)
    for blk in rep["tests"][MAIN]["H1b"]["quantities"].values():
        blk["A"]["interval"].pop("unavailable_reason", None)
    res = C.compare(rep, ch, {"is_ancestor": lambda c: True})
    assert [m for m in res["mismatched"] if m["reason"] == "missing in report"] == []
    for n in ("robustness.<q>.label_strict", "robustness.<q>.by_test.<t>.statistics_strict.S2",
              "diagnostics.<m>.bands.<b>.holdout_split_straddle_early.z",
              "descriptives.<m>.<b>.status_basis.complete",
              "diagnostics.<m>.bands.<b>.groups[*].converged"):
        assert C.checker_only(n, "") is not None


def test_status_consistency_one_to_one_and_not():
    tree = {"primary": {MAIN: {"bands": {str(b): {"point_converged": b != 3}
                                         for b in range(4)}}}}
    rep = {"primary": {MAIN: {"bands": {str(b): {"status": "ok" if b != 3 else "fit failed",
                                                 "point_converged": b != 3}
                                        for b in range(4)}}}}
    sc = C.compare(rep, _checked(tree))["status_consistency"]["band_status"]
    assert sc["one_to_one"] is True and sc["n_distinct_report_values"] == 2
    rep["primary"][MAIN]["bands"]["1"]["status"] = "fit failed"
    sc = C.compare(rep, _checked(tree))["status_consistency"]["band_status"]
    assert sc["one_to_one"] is False
    rep2 = {"descriptives": {MAIN: {"0": {"status": "complete"}}}}
    sc = C.compare(rep2, _checked({"descriptives": {MAIN: {"0": {}}}}))[
        "status_consistency"]["descriptives_status"]
    assert sc["one_to_one"] is None


def test_i2_zero_floor():
    assert C.classify("rel4", 0.0, 5e-7)[0] == "match"
    assert C.classify("rel4", 0.0, 5e-6)[0] == "mismatch"


def test_cli_figures_worktree_failure_cleans_up(tmp_path):
    def runner(cmd, cwd=None, **kw):
        return SimpleNamespace(returncode=1, stdout="", stderr="")
    scratch = tmp_path / "s"
    args = SimpleNamespace(scratch=None, check="reports/check.json")
    import tempfile
    made = []
    orig = tempfile.mkdtemp

    def mk(**kw):
        made.append(orig(dir=tmp_path, **kw))
        return made[-1]
    tempfile_mk = CLI.tempfile.mkdtemp
    CLI.tempfile.mkdtemp = mk
    try:
        assert CLI.cmd_figures(args, root=tmp_path, runner=runner) == 2
    finally:
        CLI.tempfile.mkdtemp = tempfile_mk
    assert made and not any(Path(m).exists() for m in made)
    assert not scratch.exists()


def test_cli_figures_build_raises(tmp_path):
    root = tmp_path / "repo"
    (root / "reports").mkdir(parents=True)

    def runner(cmd, cwd=None, **kw):
        if cmd[:3] == ["git", "worktree", "add"]:
            import shutil
            shutil.copytree(root, cmd[4])
        elif cmd[:2] == ["uv", "run"]:
            raise OSError("no uv")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    args = SimpleNamespace(scratch=str(tmp_path / "scratch"), check="reports/check.json")
    assert CLI.cmd_figures(args, root=root, runner=runner) == 2


def test_status_consistency_failures_are_mismatches():
    tree = {"primary": {MAIN: {"bands": {str(b): {"point_converged": True} for b in range(3)}}}}
    rep = {"primary": {MAIN: {"bands": {str(b): {"status": "ok", "point_converged": True}
                                        for b in range(3)}}}}
    res = C.compare(rep, _checked(tree))
    assert res["mismatched"] == [] and CLI.exit_test(res)["passed"]
    rep["primary"][MAIN]["bands"]["2"]["status"] = "other"
    res = C.compare(rep, _checked(tree))
    mm = _by_path(res, "mismatched")["band_status"]
    assert mm["reason"] == "status mapping not one-to-one"
    assert res["coverage"]["status_mismatches"] == 1 and not CLI.exit_test(res)["passed"]
    rep2 = {"descriptives": {MAIN: {"0": {"status": "complete"}}}}
    res = C.compare(rep2, _checked({"descriptives": {MAIN: {"0": {}}}}))
    mm = _by_path(res, "mismatched")["descriptives_status"]
    assert mm["reason"] == "status basis missing"
    assert not CLI.exit_test(res)["passed"]


# ---------------------------------------------------------------------------
# Fixes after the first real run

def test_insufficient_quantity_rendered_in_report_form(built):
    raw, ch = built
    blk = ch.tree["sensitivities"]["S2"][MAIN]
    for q in ("imb_queen_vs_rooks", "dep_queen_vs_rooks"):
        rec = blk["bands"]["0"]["quantities"][q]
        assert rec["point"] is None and rec["insufficient_data"] is True
        iv = rec["interval"]
        assert iv["available"] is False and iv["lo"] is None and iv["hi"] is None
        assert iv["excludes_zero"] is False and iv["unavailable_reason"] == "insufficient data"
        assert rec["failures"]["failed"] == rec["failures"]["nan"] == 200
        assert rec["failures"]["share_failed"] == 1.0
        assert ch.tree["s5_side_by_side"] is not None
        # The band stays out of the trend, as rules.py decides.
        assert 0 not in blk["trends"][q]["bands_used"]
    other = blk["bands"]["0"]["quantities"]["imb_exchange"]
    assert other["point"] is not None and other["interval"]["available"]
    assert ch.tree["sensitivities"]["S8-blitz"][MAIN]["bands"]["0"]["quantities"][
        "imb_queen_vs_rooks"]["point"] is None
    assert C.CHECKER_CHANGES[1]["id"] == "insufficient_data_rendering"


def test_point_file_derived_none_when_insufficient(built):
    raw, ch = built
    key = (MAIN, "S2", 0)
    p = raw["points"][key]
    derived = dict(p["quantities"])
    derived["imb_queen_vs_rooks"] = None
    derived["dep_queen_vs_rooks"] = None
    files = {key: {"path": "x", "data": {
        "names": p["names"], "params": [p["params"][n] for n in p["names"]],
        "derived": derived, "sparse": p["sparse"], "counts": dict(p["counts"]),
        "converged": True, "code": {"commit": "9632575x", "dirty": False}}}}
    assert C.compare_point_files(raw["points"], files, "9632575")["mismatches"] == []
    files[key]["data"]["derived"]["imb_queen_vs_rooks"] = 1.0
    mm = C.compare_point_files(raw["points"], files, "9632575")["mismatches"]
    assert [m["path"] for m in mm] == ["x:derived.imb_queen_vs_rooks"]


def test_test_sign_compared_only_when_passing():
    def pair(rp, cp, rs, cs):
        rep = {"tests": {MAIN: {"H2": {"quantities": {"imb_exchange": {
            "B": {"passed": rp, "sign": rs}}}}}}}
        chk = {"tests": {MAIN: {"H2": {"quantities": {"imb_exchange": {
            "B": {"passed": cp, "sign": cs}}}}}}}
        return C.compare(rep, _checked(chk))
    path = "tests.2025-09.H2.quantities.imb_exchange.B.sign"
    res = pair(False, False, 1, 0)                   # failed test: report sign must be 0
    assert path in _by_path(res, "mismatched")
    res = pair(False, False, 0, 1)                   # checker's internal sign is ignored
    assert path in _by_path(res, "matched") and res["mismatched"] == []
    res = pair(True, False, 1, 1)                    # passed differs: sign must be 0,
    mm = _by_path(res, "mismatched")                 # and passed itself mismatches
    assert path in mm and "tests.2025-09.H2.quantities.imb_exchange.B.passed" in mm
    res = pair(True, True, 1, -1)
    assert path in _by_path(res, "mismatched")
    res = pair(True, True, -1, -1)
    assert path in _by_path(res, "matched")


def test_diagnostics_file_list_form():
    rd = {MAIN: {"bands": {"0": {"Q": 1.0, "groups": []}, "1": {"Q": 2.0, "groups": []}},
                 "flagged_bands": [], "p_flag": 0.01, "sha256": "h"}}
    data = {"bands": [{"band": 0, "Q": 1.0, "groups": []}, {"band": 1, "Q": 2.0, "groups": []}],
            "flagged_bands": [], "p_flag": 0.01, "allow_dirty": False, "month": MAIN}
    res = C.compare_diagnostic_files(rd, {MAIN: {"sha256": "h", "data": data}})
    assert res["summary"][MAIN]["all_equal"] is True and res["mismatches"] == []
    data["bands"][1]["Q"] = 3.0
    data["flagged_bands"] = [1]
    res = C.compare_diagnostic_files(rd, {MAIN: {"sha256": "h", "data": data}})
    reasons = {m["reason"] for m in res["mismatches"]}
    assert reasons == {"diagnostics file check failed: bands_equal",
                       "diagnostics file check failed: flagged_bands_equal"}


def test_diagnostics_file_subset():
    rd = {MAIN: {"bands": {"0": {"Q": 1.0, "p": float("nan"),
                                 "groups": [{"B_P": 0.4, "se": 0.02}],
                                 "holdout_split": {"z": 0.5}}},
                 "flagged_bands": [], "p_flag": 0.01, "sha256": "h"}}
    data = {"bands": [{"band": 0, "Q": 1.0, "p": float("nan"),
                       "groups": [{"B_P": 0.4, "se": 0.02, "iterations": 7, "seconds": 1.2}],
                       "holdout_split": {"z": 0.5, "reason": "x"}}],
            "flagged_bands": [], "p_flag": 0.01, "allow_dirty": False, "month": MAIN}
    res = C.compare_diagnostic_files(rd, {MAIN: {"sha256": "h", "data": data}})
    sm = res["summary"][MAIN]
    assert res["mismatches"] == [] and sm["all_equal"] is True
    assert sm["file_only_keys"] == ["0.groups[*].iterations", "0.groups[*].seconds",
                                    "0.holdout_split.reason"]
    data["bands"][0]["surprise"] = 1                  # file-only key outside the allowlist
    res = C.compare_diagnostic_files(rd, {MAIN: {"sha256": "h", "data": data}})
    assert res["summary"][MAIN]["file_only_disallowed"] == ["0.surprise"]
    assert res["mismatches"] and not res["summary"][MAIN]["all_equal"]
    del data["bands"][0]["surprise"]
    del data["bands"][0]["groups"][0]["se"]           # report key missing from the file
    res = C.compare_diagnostic_files(rd, {MAIN: {"sha256": "h", "data": data}})
    assert res["summary"][MAIN]["report_keys_missing_in_file"] == ["0.groups[*].se"]
    assert [m["reason"] for m in res["mismatches"]] == [
        "diagnostics file check failed: bands_equal"]


def test_cli_figures_build_metadata_ignored(tmp_path):
    root = tmp_path / "repo"
    (root / "reports" / "figures").mkdir(parents=True)
    (root / "reports" / "diagnostics").mkdir()
    rep = {"created_utc": "t0", "code_commit": {"commit": "old", "dirty": False},
           "tests": {"x": [1, 2]}, "v": 1.5}
    (root / "reports" / "report.json").write_text(json.dumps(rep))
    (root / "reports" / "figures" / "a.png").write_bytes(b"png")
    (root / "reports" / "diagnostics" / "d.json").write_text("{}")
    (root / "reports" / "check.json").write_text("{}")
    rebuilt = {"rep": None}

    def runner(cmd, cwd=None, **kw):
        if cmd[:3] == ["git", "worktree", "add"]:
            import shutil
            shutil.copytree(root, cmd[4])
        elif cmd[:2] == ["uv", "run"]:
            (cwd / "reports" / "report.json").write_text(json.dumps(rebuilt["rep"]))
        elif cmd[:3] == ["git", "worktree", "remove"]:
            import shutil
            shutil.rmtree(cmd[-1], ignore_errors=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    args = SimpleNamespace(scratch=str(tmp_path / "scratch"), check="reports/check.json")
    rebuilt["rep"] = {**rep, "created_utc": "t1",
                      "code_commit": {"commit": "new", "dirty": False}}
    assert CLI.cmd_figures(args, root=root, runner=runner) == 0
    fr = json.loads((root / "reports" / "check.json").read_text())["figures_rebuild"]
    assert fr["ignored_paths"] == ["code_commit.commit", "created_utc"]
    assert fr["rebuilt_commit"] == "new" and fr["report_json_differing_paths"] == []
    assert fr["report_json_equal_except_build_metadata"] and fr["all_identical"]
    assert fr["files"]["report.json"] == "differs" and not fr["all_bytes_identical"]
    # Any other difference is listed by path and fails.
    rebuilt["rep"] = {**rebuilt["rep"], "tests": {"x": [1, 3]},
                      "code_commit": {"commit": "new", "dirty": True}}
    assert CLI.cmd_figures(args, root=root, runner=runner) == 1
    fr = json.loads((root / "reports" / "check.json").read_text())["figures_rebuild"]
    assert fr["report_json_differing_paths"] == ["code_commit.dirty", "tests.x"]
    assert fr["all_identical"] is False


def test_fit_labels_and_estimator_properties(built):
    raw, ch = built
    s2 = ch.tree["sensitivities"]["S2"][MAIN]
    assert s2["label"] == {"class_terms": False, "cls": 0}
    assert s2["bands"]["3"]["label"] == {"class_terms": False, "cls": 0}
    assert "label" not in ch.tree["sensitivities"]["S3"][MAIN]          # class terms
    assert s2["spec"]["estimator"] == {"model": "glm"}
    ok = "values at Class = blitz, reference phase mix"
    rep = {"sensitivities": {"S2": {MAIN: {"label": ok, "spec": {"estimator": "binomial GLM"},
                                           "bands": {"3": {"label": ok}}}}}}
    res = C.compare(rep, ch)
    assert not [m for m in res["mismatched"] if m["path"].startswith("sensitivities.S2")
                and m["path"].endswith(("label", "estimator"))]
    for bad in ("values at Class = rapid, reference phase mix", "values at the reference mix"):
        rep["sensitivities"]["S2"][MAIN]["bands"]["3"]["label"] = bad
        res = C.compare(rep, ch)
        assert "sensitivities.2025-09.bands.3.label".replace("2025-09", "S2.2025-09") in \
            _by_path(res, "mismatched")
    assert C.fit_label_ok("at Class = 1, reference phase mix", {"class_terms": False,
                                                                 "cls": 1})[0]
    assert not C.fit_label_ok("reference phase mix", {"class_terms": True})[0]
    assert C.estimator_ok("Ordered logit (loss < draw < win)", {"model": "ordered"})[0]
    assert not C.estimator_ok("ordered logit", {"model": "glm"})[0]
    assert C.estimator_ok("fractional logit (binomial GLM)", {"model": "glm"})[0]


def test_replication_notes_required_only():
    path = "replication.H2.quantities.imb_exchange.notes"

    def run(rep_notes, chk_notes):
        rep = {"replication": {"H2": {"quantities": {"imb_exchange": {"notes": rep_notes}}}}}
        chk = {"replication": {"H2": {"quantities": {"imb_exchange": {"notes": chk_notes}}}}}
        return C.compare(rep, _checked(chk))
    # 7.5 requires a note: at least one must be there, any wording, any number.
    assert path in _by_path(run(["any wording"], ["n"]), "matched")
    assert path in _by_path(run(["a", "b"], ["n"]), "matched")
    assert path in _by_path(run([], ["n"]), "mismatched")
    # No note required: report notes are explanatory free text, excluded.
    for notes in ([], ["why it did not replicate"]):
        res = run(notes, [])
        assert _by_path(res, "excluded")[path]["reason"] == C.NOTES_EXCLUDED
        assert res["mismatched"] == []
    ch = C.CHECKER_CHANGES[-1]
    assert ch["id"] == "replication_notes_required_only"
    assert ch["supersedes"] == "replication_notes_presence"
    assert any(c["id"] == "replication_notes_presence" for c in C.CHECKER_CHANGES)


def test_spot_refit_total_requested():
    from piecevalue_check import refit as RF
    assert A.SPOT_TOTAL == 400
    files = [(MAIN, "primary", 0, 200 * i, 200 * i + 199, f"p{i}") for i in range(176)]
    chosen = RF.select_replicates(files, total=A.SPOT_TOTAL)
    assert len(chosen) == 400 and {c[4] for c in chosen} == {f[5] for f in files}
    import inspect
    assert "total=SPOT_TOTAL" in inspect.getsource(A.compute)
