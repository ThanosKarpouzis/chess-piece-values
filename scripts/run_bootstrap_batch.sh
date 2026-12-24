#!/usr/bin/env bash
# One resumable bootstrap batch, sized to run as a single background command (under 2 hours).
#
# Usage:
#   scripts/run_bootstrap_batch.sh MONTHS FITS BANDS [MINUTES] [options] [-- EXTRA_RUN_ARGS...]
#
#   MONTHS   comma-separated, e.g. 2025-09 or 2025-09,2024-09
#   FITS     comma-separated fit ids, e.g. primary or primary,S2
#   BANDS    e.g. 0-7 or 3,7
#   MINUTES  budget passed to --max-minutes (default 100); no batch starts after it
#
# Options:
#   --out DIR         replicate directory (default: data/replicates)
#   --check-dir DIR   where the size-check JSONs go (default: a temporary directory, so the
#                     committed docs/phase3-check-*.json are never rewritten)
#   Everything after "--" goes to `python -m piecevalue.bootstrap run` (for example
#   --allow-dirty, --batch-size, --replicates 0-3).
#
# Exit codes: 0 ok; 64 bad arguments; 2 size gate failed; 3 another check_month check failed or
# check_month crashed (no JSON); 1 if the bootstrap run exited non-zero (its own code is logged).
# A scratch --out is not counted by the size gate (only data/ in the repository is).
#
# Steps: bootstrap run (4 workers), then scripts/check_month.py for every month that has a
# manifest (size gate counts all of data/ including data/replicates/ and git history), then the
# bootstrap status and the size summary.
#
# This script does NOT commit or push. Afterwards the operator commits the new batches with
# explicit paths, for example:
#   git add data/replicates/2025-09/primary && git commit -m "..." && git push
# ---end-usage---
set -euo pipefail

usage() { sed -n '2,/^# ---end-usage---$/p' "$0" | grep -v -e '^# ---end-usage---$' | sed 's/^# \{0,1\}//'; exit "${1:-64}"; }

pos=()
out=""
check_dir=""
extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --out) out="${2:?--out needs a value}"; shift 2 ;;
    --check-dir) check_dir="${2:?--check-dir needs a value}"; shift 2 ;;
    --) shift; extra=("$@"); break ;;
    -*) echo "unknown option: $1" >&2; usage 64 ;;
    *) pos+=("$1"); shift ;;
  esac
done
if [ "${#pos[@]}" -lt 3 ] || [ "${#pos[@]}" -gt 4 ]; then
  echo "expected MONTHS FITS BANDS [MINUTES]" >&2
  usage 64
fi
months="${pos[0]}"; fits="${pos[1]}"; bands="${pos[2]}"; minutes="${pos[3]:-100}"
if ! [[ "$minutes" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "MINUTES must be a number, got: $minutes" >&2
  exit 64
fi

abspath() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
[ -n "$out" ] && out="$(abspath "$out")"
[ -n "$check_dir" ] && check_dir="$(abspath "$check_dir")"
cd "$(dirname "$0")/.."
out_args=()
[ -n "$out" ] && out_args=(--out "$out")
if [ -z "$check_dir" ]; then
  check_dir="$(mktemp -d)"
  trap 'rm -rf "$check_dir"' EXIT
fi
mkdir -p "$check_dir"

start=$SECONDS
rc=0
echo "== bootstrap run: months=$months fits=$fits bands=$bands budget=${minutes} min"
uv run python -m piecevalue.bootstrap run --month "$months" --fits "$fits" --bands "$bands" \
  --max-minutes "$minutes" --workers 4 "${out_args[@]}" "${extra[@]}" || rc=$?
echo "== bootstrap run exit code $rc after $((SECONDS - start)) s"

size_fail=0
other_fail=0
IFS=',' read -ra month_list <<< "$months"
for m in "${month_list[@]}"; do
  json="$check_dir/phase3-check-$m.json"
  echo "== size check $m (written to $json)"
  rm -f "$json"
  crc=0
  uv run python scripts/check_month.py "$m" --out "$json" > /dev/null || crc=$?
  if [ ! -s "$json" ]; then
    echo "$m: check_month produced no JSON (exit $crc)" >&2
    other_fail=1
    continue
  fi
  vrc=0
  uv run python - "$json" "$crc" <<'PY' || vrc=$?
import json, sys
r = json.load(open(sys.argv[1]))
crc = int(sys.argv[2])
s = r["checks"]["size"]
mb = s.get("repository_mb")
print(f"{r['month']}: size ok={s['ok']} working tree {s['working_tree_mb']:.1f} MB, "
      f"repository {'n/a' if mb is None else f'{mb:.1f} MB'} of {s['budget_bytes'] / 1e6:.0f} MB "
      f"(gated on {s['gated_on']}); all checks ok={r['ok']}")
failed = [k for k, c in r["checks"].items() if not c.get("ok")]
if failed:
    print(f"{r['month']}: failed checks: {', '.join(failed)}", file=sys.stderr)
if not s["ok"]:
    sys.exit(2)
if failed or not r["ok"] or crc != 0:
    if not failed:
        print(f"{r['month']}: check_month exit {crc}, top-level ok={r['ok']}", file=sys.stderr)
    sys.exit(3)
PY
  if [ "$vrc" -eq 2 ]; then size_fail=1; elif [ "$vrc" -ne 0 ]; then other_fail=1; fi
done

echo "== bootstrap status"
uv run python -m piecevalue.bootstrap status --month "$months" --fits "$fits" "${out_args[@]}"

if [ "$size_fail" -ne 0 ]; then
  echo "SIZE GATE FAILED" >&2
  exit 2
fi
if [ "$other_fail" -ne 0 ]; then
  echo "CHECK FAILED (see above)" >&2
  exit 3
fi
if [ "$rc" -ne 0 ]; then exit 1; fi
exit 0
