"""Leaf-by-leaf comparison of reports/report.json with the checker's tree.

Every leaf of the report (a scalar, None, a list of scalars, or an empty
container) is classified by its normalised path with the tolerance table
``RULES``: compared under a kind, excluded with a reason, or unmapped. Lists
holding dicts are descended by index. The checker's value is taken from the
same path in its own tree (``assemble.Checked.tree``).

Normalised paths replace data-dependent keys by placeholders: months ``<m>``,
band numbers ``<b>``, quantity names ``<q>``, coefficient names ``<c>``, fit ids
under ``sensitivities`` and ``seeds_json`` ``<S>``, tests ``A``/``B`` ``<t>``,
hypotheses ``<H>``, manifest file names ``<file>``, list indices ``[*]``.

Matched entries carry the path, kind, |difference| and tolerance only.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Mapping

from .design import column_names
from .fits import FIT_IDS
from .ordered import CUT_NAMES
from .quantities import QUANTITY_NAMES
from .rules import QUANTITY_PATTERN

MONTHS = ("2025-09", "2024-09")
COEF_NAMES = (set(column_names()) | set(CUT_NAMES)
              | {f"d{p}_R" for p in "PNBRQ"})
FIT_KEYS = set(FIT_IDS) | {"primary"}
QSET = set(QUANTITY_NAMES)

# Tolerances
POINT_ABS, POINT_SE = 1e-6, 1e-4
REPL_ABS, REPL_REL, REPL_F32_REL = 1e-10, 1e-7, 1e-5
P_ABS = 1e-12
DERIVED_REL = 1e-12
Q_REL = 1e-4
LOG10P_ABS, P_FLOOR = 0.01, 1e-12
Z_ABS = POINT_ABS + POINT_SE
REL4_ZERO_ABS = 1e-6            # Q and I2 when the report value is 0

FREE = "free text"
SIGN_EXCLUDED = "spec 7.3: sign defined only for a passing test"
NOTES_EXCLUDED = ("explanatory note; spec 7.5 requires a note only when holdout test B is "
                  "not run")
VOCAB = "pipeline-internal vocabulary not defined by the spec; meaning compared through "
EXCL_REASONS = {
    "created_utc": "timestamp of the pipeline run; the checker cannot compute an equivalent",
    "schema_version": "pipeline-internal schema number; not defined by the spec",
    "replicates_sha256": "combined replicate digest whose construction is not documented; "
                         "per-file hashes are recorded in check.json inputs",
    "python": "the Python version is not pinned in uv.lock; the checker's version is "
              "recorded in check.json library_versions",
    "settings_text": "documentation text of the pipeline's library settings (glm, "
                     "ordered_logit); tol and maxiter are compared",
}


# ---------------------------------------------------------------------------
# Paths

def norm_key(path: tuple, i: int) -> str:
    k = path[i]
    prev = path[i - 1] if i > 0 else None
    prev2 = path[i - 2] if i > 1 else None
    if isinstance(k, int):
        return "[*]"
    if k in MONTHS:
        return "<m>"
    if prev == "sensitivities" and k in FIT_KEYS:
        return "<S>"
    if prev2 == "seeds_json" and k in FIT_KEYS:
        return "<S>"
    if prev == "manifests" and prev2 == "inputs":
        return "<file>"
    if k.isdigit():
        return "<b>"
    if k in QSET:
        return "<q>"
    if k in COEF_NAMES:
        return "<c>"
    if k in ("A", "B"):
        return "<t>"
    if k in ("H1b", "H2"):
        return "<H>"
    return k


def norm_path(path: tuple) -> str:
    out = ""
    for i in range(len(path)):
        n = norm_key(path, i)
        out += n if n == "[*]" else ("." + n if out else n)
    return out


def path_str(path: tuple) -> str:
    out = ""
    for k in path:
        if isinstance(k, int):
            out += f"[{k}]"
        elif "." in k or "[" in k:
            out += f'["{k}"]'
        else:
            out += ("." + k) if out else k
    return out


def leaves(obj, path: tuple = ()):
    """(path, value) of every leaf: scalars, None, lists of scalars (one leaf),
    empty dicts and lists; dicts and lists holding containers are descended."""
    if isinstance(obj, Mapping):
        if not obj:
            yield path, obj
            return
        for k, v in obj.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(obj, list):
        if obj and any(isinstance(v, (Mapping, list)) for v in obj):
            for i, v in enumerate(obj):
                yield from leaves(v, path + (i,))
        else:
            yield path, obj
    else:
        yield path, obj


def containers(obj, path: tuple = ()):
    if isinstance(obj, Mapping):
        yield path, obj
        for k, v in obj.items():
            yield from containers(v, path + (str(k),))
    elif isinstance(obj, list):
        yield path, obj
        for i, v in enumerate(obj):
            if isinstance(v, (Mapping, list)):
                yield from containers(v, path + (i,))


_MISSING = object()


def get(tree, path: tuple):
    cur = tree
    for k in path:
        if isinstance(cur, Mapping):
            if k in cur:
                cur = cur[k]
            elif isinstance(k, str) and k.isdigit() and int(k) in cur:
                cur = cur[int(k)]
            else:
                return _MISSING
        elif isinstance(cur, list) and isinstance(k, int):
            if 0 <= k < len(cur):
                cur = cur[k]
            else:
                return _MISSING
        else:
            return _MISSING
    return cur


# ---------------------------------------------------------------------------
# Rules (first match wins; fullmatch on the normalised path)

BR = r"(?:primary\.<m>\.bands\.<b>|sensitivities\.<S>\.<m>\.bands\.<b>|s7\.<m>\.band_record)"
QREC = (r"(?:" + BR + r"\.(?:coefficients\.<c>|quantities\.<q>)"
        r"|s5_side_by_side\.bands\.<b>\.<q>\.S5-with(?:out)?)")
FIT = r"(?:primary\.<m>|sensitivities\.<S>\.<m>)"
TR = r"(?:" + FIT + r"\.trends\.<q>|s7\.<m>\.swapped_trends\.<q>)"
TA = r"(?:tests\.<m>\.<H>\.quantities\.<q>\.<t>|ratios_item8\.<m>\.<q>\.ratios\.<q>\.test_a)"
DB = r"diagnostics\.<m>\.bands\.<b>"
HS = DB + r"\.holdout_split"

_R = [
    # Run metadata and environment
    (r"created_utc", ("excluded", EXCL_REASONS["created_utc"])),
    (r"schema_version", ("excluded", EXCL_REASONS["schema_version"])),
    (r"(limits|units|term)", ("excluded", FREE)),
    (r"licence", ("contains", None)),
    (r"months\.(main|holdout)", ("exact", None)),
    (r"bands\.<b>", ("exact", None)),
    (r"code_commit\.commit", ("git_ancestor", None)),
    (r"code_commit\.dirty", ("exact", None)),
    (r"(allow_dirty|allow_incomplete|allow_dirty_points|complete)", ("exact", None)),
    (r"(dirty_point_files|incomplete_primary_sets)", ("exact", None)),
    (r"figures", ("files", None)),
    (r"library_versions\.python", ("excluded", EXCL_REASONS["python"])),
    (r"library_versions\.\w+", ("exact", None)),
    (r"inputs\.manifests\.<file>", ("exact", None)),
    (r"inputs\.replicates\.files", ("exact", None)),
    (r"inputs\.replicates\.sha256", ("excluded", EXCL_REASONS["replicates_sha256"])),
    (r"reference_mix\.path", ("path", None)),
    (r"reference_mix\.sha256", ("exact", None)),
    (r"reference_mix\.(wR|wM|wL)", ("derived", None)),
    # Seeds (copies of the committed seeds.json files) and settings
    (r"seeds\.scheme\.\w+", ("exact", None)),
    (r"seeds\.seeds_json\..*", ("exact", None)),
    (r"settings\.rules\.item10\.min_trend_bands", ("exact", None)),
    (r"settings\.rules\.item10\.\w+", ("excluded", FREE)),
    (r"settings\.rules\.(multiplicity|test_a)", ("excluded", FREE)),
    (r"settings\.rules\.\w+(\.<H>)?", ("exact", None)),
    (r"settings\.(glm|ordered_logit)\.(tol|maxiter)", ("exact", None)),
    (r"settings\.(glm|ordered_logit)\.\w+", ("excluded", EXCL_REASONS["settings_text"])),
    # Band ratings, games, descriptives
    (r"band_ratings\.<m>\.<b>\.(rating_sum|rating_n)", ("exact", None)),
    (r"band_ratings\.<m>\.<b>\.(rating|m)", ("derived", None)),
    (r"games_per_band\.<m>\.<b>", ("exact", None)),
    (r"descriptives\.<m>\.<b>\.(draw_rate_all_selected_games|draw_rate_games_with_positions"
     r"|band_rating|white_score)", ("derived", None)),
    (r"descriptives\.<m>\.<b>\.draw_rate_labels\.\w+", ("excluded", FREE)),
    (r"descriptives\.<m>\.<b>\.status", ("excluded", VOCAB + "compared through status_basis (quota booleans) by the one-to-one status consistency check")),
    (r"descriptives\.<m>\.<b>\.(\w+\.)?\w+", ("exact", None)),
    # Band records (primary, sensitivities, S7) and S5 side by side
    (BR + r"\.coefficient_names", ("exact", None)),
    (BR + r"\.coefficients_note", ("excluded", FREE)),
    (BR + r"\.status", ("excluded", VOCAB + "point_converged")),
    (BR + r"\.label", ("fit_label", None)),
    (BR + r"\.(failures_overall\.\w+|point_converged|replicates_(complete|expected|found"
     r"|missing))", ("exact", None)),
    (BR + r"\.sparse\.\w+\.(black_win|white_win|sufficient|n_games)", ("exact", None)),
    (QREC + r"\.point", ("point", None)),
    (QREC + r"\.(fit_failed|insufficient_data)", ("exact", None)),
    (QREC + r"\.failures\.share_failed", ("derived", None)),
    (QREC + r"\.failures\.\w+", ("exact", None)),
    (r"s5_side_by_side\.month", ("exact", None)),
    # Fit blocks
    (FIT + r"\.(bands_missing|bands_expected)", ("exact", None)),
    (FIT + r"\.(trends|differences)", ("exact", None)),
    (r"sensitivities\.<S>\.<m>\.label", ("fit_label", None)),
    (r"sensitivities\.<S>\.<m>\.(note|source|trends_note)", ("excluded", FREE)),
    (r"sensitivities\.<S>\.<m>\.spec\.(class_terms|clock|n_resamples|resample_unit)",
     ("exact", None)),
    (r"sensitivities\.<S>\.<m>\.spec\.estimator", ("estimator", None)),
    (r"sensitivities\.<S>\.<m>\.spec\.description", ("excluded", FREE)),
    (r"sensitivities\.<S>\.<m>\.s8_bands\.eligibility_error", ("presence", None)),
    (r"sensitivities\.<S>\.<m>\.s8_bands\.\w+", ("exact", None)),
    (r"sensitivities\.primary\.<m>\.spec\.(class_terms|clock|n_resamples|resample_unit)",
     ("exact", None)),
    (TR + r"\.(available|bands_used)", ("exact", None)),
    (TR + r"\.point", ("point", None)),
    (TR + r"\.p", ("pvalue", None)),
    (TR + r"\.status", ("excluded", VOCAB + "available")),
    (TR + r"\.reason", ("excluded", FREE)),
    (TR + r"\.weights\.<b>", ("replicate", None)),
    (TR + r"\.(weights|bands_dropped)", ("exact", None)),
    (TR + r"\.bands_dropped\.<b>", ("excluded", VOCAB + "bands_used")),
    (FIT + r"\.differences\.<q>\.run", ("exact", None)),
    (FIT + r"\.differences\.<q>\.point", ("point", None)),
    (FIT + r"\.differences\.<q>\.reason", ("excluded", FREE)),
    (r"s7\.<m>\.band", ("exact", None)),
    (r"s7\.<m>\.swap_rule", ("excluded", FREE)),
    (r"s7\.<m>\.width_ratio_to_primary\.<q>", ("replicate", None)),
    # Tests (and test A of the ratios)
    (r"tests\.<m>\.<H>\.quantities\.<q>\.<t>\.sign", ("test_sign", None)),
    (TA + r"\.(available|interval_excludes_zero|passed|sign|run|material)", ("exact", None)),
    (TA + r"\.(slope|difference)", ("point", None)),
    (TA + r"\.(p|p_holm|p_holm_input)", ("pvalue", None)),
    (TA + r"\.(note|reason)", ("excluded", FREE)),
    (r"tests\.<m>\.<H>\.quantities\.<q>\.(conflict|effect|label|sign)", ("exact", None)),
    (r"tests\.<m>\.<H>\.status", ("exact", None)),
    (r"tests\.<m>\.bands_missing", ("exact", None)),
    # Replication, headlines, holdout test B
    (r"replication\.<H>\.headline", ("exact", None)),
    (r"replication\.<H>\.quantities\.<q>\.(replicated|tests)", ("exact", None)),
    (r"replication\.<H>\.quantities\.<q>\.notes", ("notes_required", None)),
    (r"headlines\.<H>", ("exact", None)),
    (r"holdout_test_b\.run", ("exact", None)),
    (r"holdout_test_b\.(reason|note)", ("excluded", FREE)),
    # Robustness (lenient label; the strict reading is recorded as an alternative)
    (r"robustness\.<q>\.label", ("exact", None)),
    (r"robustness\.<q>\.by_test\.<t>\.(label|sensitivities)", ("exact", None)),
    (r"robustness\.<q>\.by_test\.<t>\.main_statistic", ("point", None)),
    (r"robustness\.<q>\.by_test\.<t>\.statistics\.S[23]", ("point", None)),
    (r"robustness\.<q>\.by_test\.<t>\.detail\.S[23]",
     ("excluded", VOCAB + "statistics and label")),
    # Ratios (item 8)
    (r"ratios_item8\.<m>\.<q>\.(any_ratio_moves|pawn_value_only)", ("exact", None)),
    (r"ratios_item8\.<m>\.<q>\.ratios\.<q>\.moves", ("exact", None)),
    (r"ratios_item8\.<m>\.<q>\.ratios\.<q>\.difference", ("point", None)),
    (r"ratios_item8\.<m>\.<q>\.ratios\.<q>\.(difference_not_run_reason|difference_note)",
     ("excluded", FREE)),
    # Diagnostics
    (r"diagnostics\.<m>\.(flagged_bands|p_flag|sha256)", ("exact", None)),
    (r"diagnostics\.<m>\.path", ("path", None)),
    (DB + r"\.(df|flag|groups_failed|groups_used)", ("exact", None)),
    (DB + r"\.(Q|I2)", ("rel4", None)),
    (DB + r"\.p", ("log10p", None)),
    (DB + r"\.pooled_B_P", ("point", None)),
    (DB + r"\.pooled_se", ("point_self", None)),
    (DB + r"\.groups", ("exact", None)),
    (DB + r"\.groups\[\*\]\.(games|games_in_files|positions|shards|date_first|date_last)",
     ("exact", None)),
    (DB + r"\.groups\[\*\]\.<q>", ("point", None)),
    (DB + r"\.groups\[\*\]\.se", ("point_self", None)),
    (DB + r"\.groups\[\*\]\.error", ("presence", None)),
    (DB + r"\.groups\[\*\]\.status", ("excluded", VOCAB + "B_P (None when failed) and "
                                      "groups_failed")),
    (HS + r"\.first_shards", ("exact", None)),
    (HS + r"\.rule", ("excluded", FREE)),
    (HS + r"\.(early|later)", ("exact", None)),
    (HS + r"\.(early|later)\.groups", ("exact", None)),
    (HS + r"\.(early|later)\.<q>", ("point", None)),
    (HS + r"\.(early|later)\.se", ("point_self", None)),
    (HS + r"\.difference", ("point", None)),
    (HS + r"\.se", ("point_self", None)),
    (HS + r"\.z", ("z", None)),
    # Intervals anywhere
    (r".*\.(interval|difference_interval)\.(lo|hi)", ("replicate", None)),
    (r".*\.(interval|difference_interval)\.(available|complete|excludes_zero|failed"
     r"|replicates)", ("exact", None)),
    (r".*\.(interval|difference_interval)\.share_failed", ("derived", None)),
    (r".*\.(interval|difference_interval)\.unavailable_reason", ("presence", None)),
    (r".*\.(interval|difference_interval)", ("interval_none", None)),
]
RULES = [(re.compile(p), k) for p, k in _R]

# Containers whose key sets (or list lengths) are compared, because their keys
# depend on results or data.
KEYSETS = [re.compile(p) for p in (
    r"robustness", r"robustness\.<q>\.by_test", r"ratios_item8", r"ratios_item8\.<m>",
    FIT + r"\.bands", DB.rsplit(r"\.<b>", 1)[0], DB + r"\.groups", r"s5_side_by_side\.bands",
    r"sensitivities", r"sensitivities\.<S>", r"tests\.<m>\.<H>\.quantities",
    r"replication\.<H>\.quantities", r"s7", TR + r"\.weights",
)]


def rule_for(npath: str):
    for rx, kind in RULES:
        if rx.fullmatch(npath):
            return kind
    return None


# ---------------------------------------------------------------------------
# Value comparison

def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def exact_equal(a, b) -> bool:
    if _is_missing(a) and _is_missing(b):
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _num(a) and _num(b):
        return a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        a2 = {str(k): v for k, v in a.items()}
        b2 = {str(k): v for k, v in b.items()}
        return set(a2) == set(b2) and all(exact_equal(a2[k], b2[k]) for k in a2)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(exact_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _numeric(r, c, tol, kind_name):
    """(status, diff, tol, reason) for numeric kinds with an absolute tolerance."""
    if _is_missing(r) and _is_missing(c):
        return "match", 0.0, tol, None
    if _is_missing(r) or _is_missing(c):
        return "mismatch", None, tol, "missing on one side"
    if not (_num(r) and _num(c)):
        return "mismatch", None, tol, "not numeric on both sides"
    if math.isinf(r) or math.isinf(c):
        ok = r == c
        return ("match" if ok else "mismatch"), 0.0 if ok else None, tol, \
            None if ok else "infinite value differs"
    d = abs(float(r) - float(c))
    if d <= tol:
        return "match", d, tol, None
    return "mismatch", d, tol, f"{kind_name}: |difference| above tolerance"


def classify(kind: str, r, c, se: float | None = None, ctx: dict | None = None):
    """(status, diff, tol, reason); status 'match', 'float32' or 'mismatch'."""
    ctx = ctx or {}
    if c is _MISSING:
        return "mismatch", None, None, "no checker value at this path"
    if kind == "exact":
        ok = exact_equal(r, c)
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "exact comparison differs"
    if kind == "point":
        s = float(se) if _finite(se) else 0.0
        res = _numeric(r, c, POINT_ABS + POINT_SE * s, "point")
        if res[0] == "mismatch" and not _finite(se) and res[3] and "tolerance" in res[3]:
            return res[:3] + (res[3] + " (no checker SE; absolute tolerance only)",)
        return res
    if kind == "point_self":
        s = float(c) if _finite(c) else 0.0
        return _numeric(r, c, POINT_ABS + POINT_SE * s, "point")
    if kind == "z":
        return _numeric(r, c, Z_ABS, "z")
    if kind == "pvalue":
        return _numeric(r, c, P_ABS, "p-value")
    if kind == "derived":
        tol = DERIVED_REL * max(1.0, abs(r)) if _num(r) else DERIVED_REL
        return _numeric(r, c, tol, "derived")
    if kind == "rel4":
        tol = Q_REL * abs(r) if _num(r) and r != 0 else REL4_ZERO_ABS
        return _numeric(r, c, tol, "relative 1e-4")
    if kind == "replicate":
        if not _num(r):
            return _numeric(r, c, REPL_ABS, "replicate")
        tol = max(REPL_ABS, REPL_REL * abs(r))
        st, d, _, why = _numeric(r, c, tol, "replicate")
        if st == "mismatch" and d is not None:
            tol2 = max(REPL_ABS, REPL_F32_REL * abs(r))
            if d <= tol2:
                return "float32", d, tol2, None
            return "mismatch", d, tol2, "replicate: |difference| above the float32 band"
        return st, d, tol, why
    if kind == "log10p":
        if _is_missing(r) and _is_missing(c):
            return "match", 0.0, LOG10P_ABS, None
        if not (_num(r) and _num(c)):
            return "mismatch", None, LOG10P_ABS, "missing on one side"
        if r < P_FLOOR and c < P_FLOOR:
            return "match", 0.0, LOG10P_ABS, None
        if r <= 0 or c <= 0:
            return "mismatch", None, LOG10P_ABS, "p not positive on one side"
        d = abs(math.log10(r) - math.log10(c))
        return ("match", d, LOG10P_ABS, None) if d <= LOG10P_ABS else \
            ("mismatch", d, LOG10P_ABS, "|difference of log10 p| above 0.01")
    if kind == "presence":
        ok = _is_missing(r) == _is_missing(c)
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "present on one side only"
    if kind == "contains":
        ok = isinstance(r, str) and isinstance(c, str) and c in r
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else f"does not contain {c!r}"
    if kind == "path":
        ok = isinstance(r, str) and isinstance(c, str) and (
            r == c or r.replace(os.sep, "/").endswith("/" + c))
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "path differs"
    if kind == "files":
        ok = isinstance(r, list) and all(isinstance(x, str) for x in r) and \
            sorted({os.path.basename(x) for x in r}) == sorted(set(c or []))
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "file list differs from reports/figures"
    if kind == "git_ancestor":
        f = ctx.get("is_ancestor")
        ok = bool(f and f(r))
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "not a commit in this repository's history (ancestor of HEAD)"
    if kind == "fit_label":
        ok, why = fit_label_ok(r, c)
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, why
    if kind == "estimator":
        ok, why = estimator_ok(r, c)
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, why
    if kind == "list_len":
        ok = isinstance(r, list) and isinstance(c, list) and len(r) == len(c)
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "number of notes differs from the checker's note rule"
    if kind == "notes_nonempty":
        ok = isinstance(r, list) and len(r) >= 1
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "spec 7.5 requires a note (holdout test B not run); none given"
    if kind == "interval_none":
        ok = _is_missing(r) and (_is_missing(c) or (
            isinstance(c, Mapping) and not c.get("available") and c.get("replicates", 0) == 0))
        return ("match" if ok else "mismatch"), 0.0 if ok else None, 0.0, \
            None if ok else "interval missing on one side"
    raise ValueError(kind)


ITEM9_PHRASE = "reference phase mix"         # spec Changes item 9
CLASS_TOKENS = {0: ("blitz", "0"), 1: ("rapid", "1")}


def fit_label_ok(r, c) -> tuple[bool, str | None]:
    """Spec item 9 property of a label: a fit without class terms says
    'at Class = c, reference phase mix' with c its class (blitz/0, rapid/1); a
    fit with class terms does not carry the item-9 phrase. The exact wording
    beyond that is not fixed by the spec."""
    if not isinstance(c, Mapping) or not isinstance(r, str):
        return False, "label missing or not text"
    low = r.lower()
    if c.get("class_terms"):
        return (ITEM9_PHRASE not in low), (None if ITEM9_PHRASE not in low else
                                           "item-9 phrase on a fit with class terms")
    m = re.search(r"at class\s*=\s*([a-z0-9]+)\s*,\s*reference phase mix", low)
    if not m:
        return False, "label lacks 'at Class = c, reference phase mix' (spec item 9)"
    if m.group(1) not in CLASS_TOKENS.get(c.get("cls"), ()):
        return False, "label's class differs from the fit's class"
    return True, None


def estimator_ok(r, c) -> tuple[bool, str | None]:
    """Property of the estimator text: 'ordered' for the ordered logit (spec 6.3
    S1); otherwise a binomial GLM / fractional logit (spec 6.1) and no 'ordered'."""
    if not isinstance(c, Mapping) or not isinstance(r, str):
        return False, "estimator missing or not text"
    low = r.lower()
    if c.get("model") == "ordered":
        return ("ordered" in low), (None if "ordered" in low else
                                    "ordered-logit fit not described as ordered")
    ok = "ordered" not in low and any(w in low for w in ("glm", "binomial", "fractional"))
    return ok, None if ok else "GLM fit not described as a binomial GLM / fractional logit"


def _finite(x) -> bool:
    return _num(x) and math.isfinite(x)


def _alt_value(path: tuple, checked) -> dict:
    out = dict(checked.alt_values.get(path, {}))
    for prefix, name, alt_prefix in checked.alt_prefixes:
        n = len(prefix)
        if path[:n] == tuple(prefix):
            out[name] = get(checked.tree, tuple(alt_prefix) + path[n:])
    return out


def _jsonable(v):
    if isinstance(v, float) and not math.isfinite(v):
        return "NaN" if math.isnan(v) else ("Infinity" if v > 0 else "-Infinity")
    if v is _MISSING:
        return "<no value>"
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "tolist"):
        return _jsonable(v.tolist())
    return v


# ---------------------------------------------------------------------------
# The walk

def compare(report: dict, checked, ctx: dict | None = None) -> dict:
    """Classify every report leaf; check key sets of result-dependent containers."""
    matched, mismatched, excluded, unmapped, alternatives = [], [], [], [], []
    n_float32 = 0
    total = 0
    for path, r in leaves(report):
        total += 1
        np_ = norm_path(path)
        rule = rule_for(np_)
        ps = path_str(path)
        if rule is None:
            unmapped.append({"path": ps, "normalised": np_})
            continue
        kind, reason = rule
        c_override = _MISSING
        if kind == "test_sign":
            # Spec 7.3: a test's sign is defined only when it passes; compare it
            # only when the test passed on both sides.
            rp = get(report, path[:-1] + ("passed",))
            cp = get(checked.tree, path[:-1] + ("passed",))
            kind = "exact"
            if not (rp is True and cp is True):
                c_override = 0       # the report's convention for a failed test
        if kind == "notes_required":
            # Spec 7.5 requires a note only when holdout test B is not run; other
            # notes are explanatory free text (checker change 13).
            cn = get(checked.tree, path)
            if isinstance(cn, list) and len(cn) == 0:
                kind, reason = "excluded", NOTES_EXCLUDED
            else:
                kind = "notes_nonempty"
        if kind == "excluded":
            excluded.append({"path": ps, "reason": reason})
            continue
        c = get(checked.tree, path) if c_override is _MISSING else c_override
        se = checked.se.get(path)
        st, d, tol, why = classify(kind, r, c, se, ctx)
        if st == "mismatch":
            mismatched.append({"path": ps, "report": _jsonable(r), "check": _jsonable(c),
                               "tol": tol, "reason": why})
        else:
            k = kind if st == "match" else f"{kind} (float32 arithmetic)"
            n_float32 += st == "float32"
            matched.append({"path": ps, "kind": k, "diff": d, "tol": tol})
        for name, alt in _alt_value(path, checked).items():
            ast_, *_ = classify(kind, r, alt, se, ctx)
            alternatives.append({"path": ps, "alternative": name,
                                 "default_matches": st != "mismatch",
                                 "alternative_matches": ast_ != "mismatch"})
    keychecks = {"matched": 0}
    for path, cont in containers(report):
        np_ = norm_path(path)
        if not any(rx.fullmatch(np_) for rx in KEYSETS):
            continue
        c = get(checked.tree, path)
        ps = path_str(path) + "#keys"
        if isinstance(cont, Mapping):
            rk = sorted(map(str, cont))
            ck = sorted(map(str, c)) if isinstance(c, Mapping) else None
        else:
            rk = len(cont)
            ck = len(c) if isinstance(c, list) else None
        if rk == ck:
            keychecks["matched"] += 1
            matched.append({"path": ps, "kind": "key set", "diff": 0.0, "tol": 0.0})
        elif c is _MISSING and cont in ({}, []):
            keychecks["matched"] += 1
        else:
            mismatched.append({"path": ps, "report": rk, "check": ck if c is not _MISSING
                               else "<no value>", "tol": 0.0,
                               "reason": "key set (or length) differs"})
    n_leaf_mm = sum(1 for m in mismatched if not m["path"].endswith("#keys"))
    n_leaf_m = sum(1 for m in matched if m["kind"] != "key set")
    missing = missing_in_report(report, checked.tree)
    mismatched += missing
    sc = status_consistency(report, checked)
    status_mm = status_mismatches(sc)
    mismatched += status_mm
    coverage = {"total_leaves": total, "compared": n_leaf_m + n_leaf_mm,
                "matched": n_leaf_m, "mismatched": n_leaf_mm, "float32": n_float32,
                "excluded": len(excluded), "unmapped": len(unmapped),
                "container_checks": keychecks["matched"] + sum(
                    1 for m in mismatched if m["path"].endswith("#keys")),
                "missing_in_report": len(missing), "status_mismatches": len(status_mm)}
    assert coverage["total_leaves"] == (coverage["compared"] + coverage["excluded"]
                                        + coverage["unmapped"])
    return {"matched": matched, "mismatched": mismatched, "excluded": excluded,
            "unmapped": unmapped, "alternative_readings": alternatives,
            "coverage": coverage, "status_consistency": sc}


# ---------------------------------------------------------------------------
# Reverse walk: values the checker has that the report lacks

# Checker-only leaves: (regex on the normalised path, or on the display path if
# the entry starts with "path:", reason). A checker leaf whose normalised path
# has a rule other than "excluded" and that the report lacks is "missing in
# report" unless it matches here. Leaves without any rule (for example
# holdout_split_straddle_early, label_strict) are never flagged; they are listed
# for the record.
CHECKER_ONLY = [
    (r".*\.holdout_split_straddle_early(\..*)?", "alternative straddle reading (C4)"),
    (r"robustness\.<q>(\.by_test\.<t>)?\.(label_strict|statistics_strict(\..*)?"
     r"|sensitivities_strict|detail_strict(\..*)?|readings_differ)",
     "strict robustness reading (C3)"),
    (r"diagnostics\.<m>\.bands\.<b>\.groups\[\*\]\.converged", "checker's own convergence flag"),
    (r".*\.status_basis(\..*)?", "checker's status basis (C4)"),
    (r"descriptives\.<m>\.<b>\.draw_rate_labels(\..*)?", "missing() marker of free text"),
    (r".*\.failures\.replicate_failed", "checker's replicate-failure count; the report has "
                                          "not_converged"),
    (r"(?!(primary\.<m>\.bands|sensitivities\.<S>\.<m>\.bands|s7\.<m>\.band_record"
     r"|s5_side_by_side)).*\.(interval|difference_interval)\.unavailable_reason",
     "rules.percentile_interval's reason field outside band records"),
    (r"path:sensitivities\.(S6|S7|S8-rapid)\.[^.]+\.bands_missing",
     "fits with fewer than eight bands have no trend and no bands-missing list"),
    (r"path:primary\.[^.]+\.bands_expected",
     "the top-level primary block has no bands_expected; compared under "
     "sensitivities.primary"),
]
_CHECKER_ONLY = [(re.compile(p[5:]) if p.startswith("path:") else re.compile(p),
                  p.startswith("path:"), why) for p, why in CHECKER_ONLY]


def checker_only(npath: str, pstr: str) -> str | None:
    for rx, on_path, why in _CHECKER_ONLY:
        if rx.fullmatch(pstr if on_path else npath):
            return why
    return None


def _report_has(report, path: tuple) -> str:
    """'found', 'leaf_ancestor' (a prefix of the path is a leaf in the report,
    already compared by the forward walk) or 'missing'."""
    cur = report
    for k in path:
        if isinstance(cur, Mapping):
            if str(k) in cur:
                cur = cur[str(k)]
            elif k in cur:
                cur = cur[k]
            else:
                return "missing"
        elif isinstance(cur, list):
            if isinstance(k, int) and 0 <= k < len(cur):
                cur = cur[k]
            else:
                return "missing"
        else:
            return "leaf_ancestor"
    return "found"


def missing_in_report(report: dict, tree: dict) -> list[dict]:
    out = []
    for path, v in leaves(tree):
        if not path:
            continue
        st = _report_has(report, path)
        if st != "missing":
            continue
        np_ = norm_path(path)
        rule = rule_for(np_)
        if rule is None or rule[0] == "excluded":
            continue
        ps = path_str(path)
        if checker_only(np_, ps):
            continue
        out.append({"path": ps, "report": "<missing>", "check": _jsonable(v), "tol": None,
                    "reason": "missing in report"})
    return out


# ---------------------------------------------------------------------------
# Status consistency: excluded status strings against the checker's equivalent

STATUS_FAMILIES = {
    "band_status": (re.compile(BR + r"\.status"), ("point_converged",),
                    "point_converged"),
    "trend_status": (re.compile(TR + r"\.status"), ("available",), "available"),
    "diagnostic_group_status": (re.compile(DB + r"\.groups\[\*\]\.status"), ("B_P",),
                                "B_P is not None"),
    "descriptives_status": (re.compile(r"descriptives\.<m>\.<b>\.status"), ("status_basis",),
                            "status_basis booleans (C4)"),
}


def _equivalent(fam: str, c):
    if c is _MISSING:
        return _MISSING
    if fam == "diagnostic_group_status":
        return not _is_missing(c)
    if isinstance(c, Mapping):
        return tuple(sorted((str(k), _jsonable(v)) for k, v in c.items()))
    return _jsonable(c)


def status_mismatches(sc: dict) -> list[dict]:
    """Mismatch entries (path = the family name) for status families with report
    entries whose mapping is not one-to-one, or whose checker basis is missing."""
    out = []
    for fam, v in sc.items():
        if not v.get("n"):
            continue
        if v.get("one_to_one") is None:
            out.append({"path": fam, "report": None, "check": None, "tol": None,
                        "reason": "status basis missing"})
        elif not v["one_to_one"]:
            out.append({"path": fam, "report": None, "check": None, "tol": None,
                        "reason": "status mapping not one-to-one"})
    return out


def status_consistency(report: dict, checked) -> dict:
    """For each excluded status field: whether the report's distinct values map
    one-to-one onto the checker's equivalent field. Counts and a flag for
    printing; the mapping itself (with the strings) only for check.json."""
    pairs: dict[str, list] = {f: [] for f in STATUS_FAMILIES}
    for path, r in leaves(report):
        np_ = norm_path(path)
        for fam, (rx, sib, _) in STATUS_FAMILIES.items():
            if rx.fullmatch(np_):
                c = get(checked.tree, path[:-1] + sib)
                pairs[fam].append((r if isinstance(r, (str, int, float, bool)) or r is None
                                   else str(r), _equivalent(fam, c)))
    out = {}
    for fam, pl in pairs.items():
        basis = STATUS_FAMILIES[fam][2]
        if not pl:
            out[fam] = {"n": 0, "equivalent": basis, "one_to_one": None}
            continue
        if any(c is _MISSING for _, c in pl):
            out[fam] = {"n": len(pl), "equivalent": basis, "one_to_one": None,
                        "note": "equivalent field missing in the checker for some entries",
                        "n_distinct_report_values": len({r for r, _ in pl})}
            continue
        fwd: dict = {}
        back: dict = {}
        for r, c in pl:
            fwd.setdefault(r, set()).add(c)
            back.setdefault(c, set()).add(r)
        one = all(len(v) == 1 for v in fwd.values()) and all(len(v) == 1 for v in back.values())
        out[fam] = {"n": len(pl), "equivalent": basis,
                    "n_distinct_report_values": len(fwd),
                    "n_distinct_checker_values": len(back), "one_to_one": one,
                    "mapping": {str(r): sorted(map(str, v)) for r, v in fwd.items()}}
    return out


def structure_walk(report: dict) -> dict:
    """Counts only: leaves with a comparison rule, excluded, unmapped (normalised
    paths), and the exclusion reasons with counts. Reads no values."""
    mapped = excl = 0
    reasons: Counter = Counter()
    kinds: Counter = Counter()
    unmapped: Counter = Counter()
    for path, _ in leaves(report):
        np_ = norm_path(path)
        rule = rule_for(np_)
        if rule is None:
            unmapped[np_] += 1
        elif rule[0] == "excluded":
            excl += 1
            reasons[rule[1]] += 1
        else:
            mapped += 1
            kinds[rule[0]] += 1
    return {"total_leaves": mapped + excl + sum(unmapped.values()), "mapped": mapped,
            "excluded": excl, "unmapped": sum(unmapped.values()),
            "unmapped_paths": dict(sorted(unmapped.items())),
            "exclusion_reasons": dict(reasons.most_common()),
            "kinds": dict(kinds.most_common())}


# ---------------------------------------------------------------------------
# Point files and diagnostics files

POINT_COUNT_EXACT = ("games", "games_with_positions", "positions", "n_excluded_null_clock")
POINT_COUNTS_NOT_COMPARED = ("draw_rate", "white_score", "games_by_pattern", "describe_band")


def compare_point_files(points: dict, files: dict, commit_prefix: str) -> dict:
    """The checker's point refits against the committed point files: names,
    params and derived quantities (point tolerance with the checker's SE),
    sparse statuses, counts the checker computes, converged, and code.commit /
    code.dirty."""
    mism, n_ok, n_values = [], 0, 0
    commit_ok = 0
    for key, f in sorted(files.items()):
        d = f["data"]
        p = points.get(key)
        bad = []

        def add(field, rv, cv, tol, why):
            bad.append({"path": f"{f['path']}:{field}", "report": _jsonable(rv),
                        "check": _jsonable(cv), "tol": tol, "reason": why})

        code = d.get("code") or {}
        if isinstance(code.get("commit"), str) and code["commit"].startswith(commit_prefix) \
                and code.get("dirty") is False:
            commit_ok += 1
        else:
            add("code", code.get("commit"), commit_prefix, 0.0,
                "code.commit does not start with the expected prefix or code.dirty is not false")
        if p is None or "params" not in p:
            add("refit", None, None, None, "no checker refit for this point file")
            mism += bad
            continue
        names = list(d.get("names") or [])
        if names != list(p["names"]):
            add("names", names, p["names"], 0.0, "coefficient names differ")
        params = d.get("params")
        if isinstance(params, Mapping):
            params = [params.get(n) for n in names]
        for n, v in zip(names, params or []):
            n_values += 1
            st, dd, tol, why = classify("point", v, p["params"].get(n, _MISSING),
                                        p["se"].get(n), {})
            if st == "mismatch":
                add(f"params.{n}", v, p["params"].get(n), tol, why)
        for q, v in (d.get("derived") or {}).items():
            n_values += 1
            cq = p["quantities"].get(q, _MISSING)
            pat = QUANTITY_PATTERN.get(q)
            if pat is not None and not (p["sparse"].get(pat) or {}).get("sufficient", True):
                cq = None              # spec 6.1: insufficient data, no value
            st, dd, tol, why = classify("point", v, cq, p["quantities_se"].get(q), {})
            if st == "mismatch":
                add(f"derived.{q}", v, cq, tol, why)
        for pat, rec in (d.get("sparse") or {}).items():
            mine = p["sparse"].get(pat, {})
            if isinstance(rec, Mapping):
                for k in ("n_games", "white_win", "black_win", "sufficient"):
                    if k in rec and not exact_equal(rec[k], mine.get(k)):
                        add(f"sparse.{pat}.{k}", rec[k], mine.get(k), 0.0, "sparse differs")
            elif not exact_equal(bool(rec), mine.get("sufficient")):
                add(f"sparse.{pat}", rec, mine.get("sufficient"), 0.0, "sparse differs")
        counts = d.get("counts") or {}
        for k in POINT_COUNT_EXACT:
            if k in counts and not exact_equal(counts[k], p["counts"].get(k)):
                add(f"counts.{k}", counts[k], p["counts"].get(k), 0.0, "count differs")
        if "base_weight_sum" in counts:
            st, *_ , why = classify("derived", counts["base_weight_sum"],
                                    p["counts"].get("base_weight_sum"), None, {})
            if st == "mismatch":
                add("counts.base_weight_sum", counts["base_weight_sum"],
                    p["counts"].get("base_weight_sum"), None, why)
        if not exact_equal(d.get("converged"), p["converged"]):
            add("converged", d.get("converged"), p["converged"], 0.0, "converged differs")
        if bad:
            mism += bad
        else:
            n_ok += 1
    return {"summary": {"n_files": len(files), "n_files_matching": n_ok,
                        "n_values_compared": n_values, "n_mismatches": len(mism),
                        "code_commit_ok": commit_ok, "expected_commit_prefix": commit_prefix,
                        "counts_not_compared": list(POINT_COUNTS_NOT_COMPARED),
                        "fingerprint": "compared inside each point refit "
                                       "(refit.compare_fingerprint; X_sha256 not reproduced)"},
            "mismatches": mism}


def diag_file_bands(bands):
    """The diagnostics file stores bands as a list of dicts with a 'band' key;
    the report as a dict keyed by the band string. Convert the file's form."""
    if isinstance(bands, list):
        out = {}
        for e in bands:
            e = dict(e)
            out[str(e.pop("band"))] = e
        return out
    return bands


def _collapse(path: tuple) -> str:
    return re.sub(r"\[\d+\]", "[*]", path_str(path))


def diag_subset(report_bands, file_bands) -> dict:
    """Every leaf the report carries must be in the file with an equal value
    (exact_equal: None and NaN alike); keys only the file has (run metadata such
    as groups[*].iterations) are listed with indices collapsed, not failed."""
    rb, fb = _jsonable(report_bands), _jsonable(file_bands)
    missing, differ, n = [], [], 0
    for path, v in leaves(rb):
        n += 1
        fv = get(fb, path)
        if fv is _MISSING:
            missing.append(_collapse(path))
        elif not exact_equal(_float_back(v), _float_back(fv)):
            differ.append(_collapse(path))
    file_only = sorted({_collapse(p) for p, _ in leaves(fb) if get(rb, p) is _MISSING})
    disallowed = [k for k in file_only if k.split(".", 1)[-1] not in DIAG_FILE_ONLY_ALLOWED]
    missing, differ = sorted(set(missing)), sorted(set(differ))
    return {"equal": not missing and not differ and not disallowed, "n_report_leaves": n,
            "missing_in_file": missing, "differ": differ, "file_only_keys": file_only,
            "file_only_disallowed": disallowed}


DIAG_FILE_ONLY_ALLOWED = ("groups[*].iterations", "groups[*].seconds", "holdout_split.reason")


def _float_back(v):
    if v == "NaN":
        return float("nan")
    return v


def compare_diagnostic_files(report_diag: dict, files: dict) -> dict:
    """reports/diagnostics/<month>.json against the report's diagnostics block:
    bands, flagged_bands and p_flag identical, the report's sha256 equal to the
    file's, the file's allow_dirty false."""
    out, mism = {}, []
    for m, f in files.items():
        rd = (report_diag or {}).get(m)
        if f is None or rd is None:
            out[m] = {"present": False}
            mism.append({"path": f"diagnostics file {m}", "report": None, "check": None,
                         "tol": None, "reason": "file or report block missing"})
            continue
        d = f["data"]
        res = {"present": True,
               "sha256_equal": rd.get("sha256") == f["sha256"],
               "bands_equal": None,
               "flagged_bands_equal": exact_equal(d.get("flagged_bands"),
                                                  rd.get("flagged_bands")),
               "p_flag_equal": exact_equal(d.get("p_flag"), rd.get("p_flag")),
               "allow_dirty_false": d.get("allow_dirty") is False,
               "month_equal": d.get("month") == m}
        sub = diag_subset(rd.get("bands"), diag_file_bands(d.get("bands")))
        res["bands_equal"] = sub["equal"]
        res["all_equal"] = all(res.values())
        res["n_report_leaves"] = sub["n_report_leaves"]
        res["report_keys_missing_in_file"] = sub["missing_in_file"]
        res["values_differ"] = sub["differ"]
        res["file_only_keys"] = sub["file_only_keys"]
        res["file_only_disallowed"] = sub["file_only_disallowed"]
        out[m] = res
        for k, ok in res.items():
            if k in ("bands_equal", "sha256_equal", "flagged_bands_equal", "p_flag_equal",
                     "allow_dirty_false", "month_equal") and not ok:
                mism.append({"path": f"reports/diagnostics/pawn-slope-{m}.json:{k}",
                             "report": None, "check": None, "tol": 0.0,
                             "reason": f"diagnostics file check failed: {k}"})
    return {"summary": out, "mismatches": mism}


# ---------------------------------------------------------------------------
# Changes to the checker after the first real run (written to check.json)

_DECIDED = "decided before inspecting any effect on tests or labels"
CHECKER_CHANGES = [
    {"id": "replicates_found_boolean", "date": "2026-12-21",
     "paths": "primary.<m>.bands.<b>.replicates_found, sensitivities.<S>.<m>.bands.<b>."
              "replicates_found, s7.<m>.band_record.replicates_found",
     "change": "replicates_found is the boolean found == expected (the report's form); the "
               "count is kept as replicates_found_count and compared through "
               "replicates_expected and replicates_missing",
     "basis": "report vocabulary; spec 6.4 (resamples counted, never dropped silently)",
     "decision": _DECIDED},
    {"id": "insufficient_data_rendering", "date": "2026-12-21",
     "paths": "<fit>.<m>.bands.<b>.quantities.(imb|dep)_<pattern>.* and "
              "s5_side_by_side.bands.<b>.(imb|dep)_<pattern>.* wherever the checker's own "
              "sparse status of the pattern is insufficient (queen_vs_rooks in S2, S5-with, "
              "S5-without, S8-rapid, S8-blitz); point files derived.<q>; S7 "
              "width_ratio_to_primary of such a quantity",
     "change": "such a quantity has point None, interval unavailable (lo/hi None, "
               "excludes_zero false, reason 'insufficient data'), every replicate counted as "
               "failed and as nan (share_failed 1.0); the point-file derived value is None; "
               "the S7 width ratio is NaN (its interval is unavailable); which bands enter "
               "trends and differences is unchanged",
     "basis": "spec 6.1 ('reported as insufficient data'); Changes item 7 (sparse rule "
              "within every sensitivity); item 10 (decided once on the full-data fit, "
              "applied to all replicates); shared choice rules_s7_swap",
     "decision": _DECIDED},
    {"id": "test_sign_passing_only", "date": "2026-12-21",
     "paths": "tests.<m>.<H>.quantities.<q>.(A|B).sign",
     "change": "compared exactly only when the test passed in both the report and the "
               "checker; otherwise excluded ('spec 7.3: sign defined only for a passing "
               "test'); passed itself is compared exactly",
     "basis": "spec 7.3 (a quantity's sign is the sign of the passing test)",
     "decision": _DECIDED},
    {"id": "s8_blitz_bands_from_own_files", "date": "2026-12-21",
     "paths": "sensitivities.S8-blitz.<m>.s8_bands.(present|missing|ineligible_point_files)",
     "change": "present/missing describe S8-blitz's own replicate files on disk (none: "
               "present [], missing = all eligible bands); S8-blitz results are still "
               "compared with S2's",
     "basis": "Changes item 10 (no S8-blitz replicates are run; S2's results are shown "
              "under S8-blitz)",
     "decision": _DECIDED},
    {"id": "diagnostics_file_bands_form", "date": "2026-12-21",
     "paths": "reports/diagnostics/pawn-slope-<m>.json bands, flagged_bands, p_flag",
     "change": "the file's bands (a list of dicts with a 'band' key) are converted to the "
               "report's dict keyed by band string (the 'band' key dropped) before "
               "comparison; flagged_bands and p_flag are compared too",
     "basis": "storage form of the same diagnostic (spec Changes item 8)",
     "decision": _DECIDED},
    {"id": "diagnostics_file_subset", "date": "2026-12-21",
     "paths": "reports/diagnostics/pawn-slope-<m>.json bands (file-only keys such as "
              "groups[*].iterations, groups[*].seconds, holdout_split.reason)",
     "change": "every leaf the report's diagnostics bands carry must be in the file with an "
               "equal value (a report key missing from the file fails); keys only the file "
               "has are recorded as file_only_keys (indices collapsed) without failing",
     "basis": "spec Changes item 8 lists the reported statistics; run metadata in the file "
              "is not report content",
     "decision": _DECIDED + " (it affects none)"},
    {"id": "figures_rebuild_build_metadata", "date": "2026-12-21",
     "paths": "figures_rebuild: reports/report.json code_commit.commit and created_utc",
     "change": "the rebuilt report.json is compared leaf by leaf with the committed one, "
               "ignoring exactly code_commit.commit and created_utc (recorded as "
               "ignored_paths, with the rebuilt commit); any other differing path is listed "
               "and fails; all_identical = every other file under reports/ byte-identical "
               "and report_json_equal_except_build_metadata",
     "basis": "a rebuild at a later commit necessarily records that commit and a new time",
     "decision": _DECIDED + " (which it cannot affect)"},
    {"id": "test_sign_failed_is_zero", "date": "2026-12-21",
     "paths": "tests.<m>.<H>.quantities.<q>.(A|B).sign",
     "change": "replaces test_sign_passing_only's exclusion: when the test passed on both "
               "sides the sign is compared exactly as before; otherwise the report's sign "
               "must be exactly 0",
     "basis": "spec 7.3 (a sign belongs to a passing test; 0 is the report's convention "
              "for a failed test)",
     "decision": _DECIDED},
    {"id": "fit_labels_property", "date": "2026-12-21",
     "paths": "sensitivities.<S>.<m>.bands.<b>.label, sensitivities.<S>.<m>.label, "
              "sensitivities.<S>.<m>.spec.estimator",
     "change": "no longer free text. Labels: the spec fixes only the item-9 phrase, so a "
               "derived property is compared: a fit without class terms must say 'at "
               "Class = c, reference phase mix' with c its class (blitz/0 or rapid/1), a fit "
               "with class terms must not carry the phrase. Estimator: 'ordered' for the "
               "ordered logit, a binomial GLM / fractional logit wording (glm, binomial or "
               "fractional, no 'ordered') otherwise. Exact strings are not derivable from "
               "the spec and are not built from the report",
     "basis": "spec Changes item 9; spec 6.1 and 6.3 S1; fit definitions",
     "decision": _DECIDED},
    {"id": "replication_notes_presence", "date": "2026-12-21",
     "paths": "replication.<H>.quantities.<q>.notes",
     "change": "the number of notes (and so whether there is one) is compared with the "
               "checker's note rule: one note when test B is not run in the holdout",
     "basis": "spec 7.5 ('the report says so')",
     "decision": _DECIDED},
    {"id": "diag_file_only_allowlist", "date": "2026-12-21",
     "paths": "reports/diagnostics/pawn-slope-<m>.json bands",
     "change": "file-only keys must be among groups[*].iterations, groups[*].seconds and "
               "holdout_split.reason; any other file-only key fails",
     "basis": "spec Changes item 8; tightens diagnostics_file_subset",
     "decision": _DECIDED},
    {"id": "spot_refit_count", "date": "2026-12-21",
     "paths": "spot_refits",
     "change": "spot refits request total = 400 replicates (at least one per batch file, "
               "the remainder spread over files at random with the fixed seed)",
     "basis": "approved check plan (at least one per batch file, about 400 in all)",
     "decision": _DECIDED},
    {"id": "replication_notes_required_only", "date": "2026-12-21",
     "supersedes": "replication_notes_presence",
     "paths": "replication.<H>.quantities.<q>.notes",
     "change": "supersedes change 10: when the checker's 7.5 rule requires the note "
               "(holdout test B not run for the quantity) the report must have at least one "
               "note, else it fails; otherwise the notes are free text and excluded "
               "('explanatory note; spec 7.5 requires a note only when holdout test B is "
               "not run')",
     "basis": "spec 7.5 (requires a note when holdout test B is not run; does not forbid "
              "other notes)",
     "decision": "made after the fifth real run showed an explanatory note in the report; "
                 "the note text was read to diagnose it"},
]
