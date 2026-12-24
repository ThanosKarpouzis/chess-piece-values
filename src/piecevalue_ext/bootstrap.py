"""Bootstrap runner of the extension (docs/spec-low-ratings.md sections 5 to 7).

Writes the point fits and the replicate batches of bands 100 and 101 under
``extension/low-ratings/replicates/`` in the main study's file formats, so that
``piecevalue.bootstrap.read_replicates`` reads them::

    2025-09/<fit_id>/seeds.json
    2025-09/<fit_id>/point-band<b>.json
    2025-09/<fit_id>/band<b>-r<start:04d>-<end:04d>.parquet    (start and end inclusive)

Seeds, resampling weights, records and file writing are imported from ``piecevalue.bootstrap``;
fits, bands and replicate counts come from ``piecevalue_ext.fits``. S2 and S3 have a point fit
only.

Order of work: first every missing point fit, then every missing batch, one task each, on
"spawn" workers whose BLAS uses one thread.

- Gate: nothing is fitted for bands 100 and 101 before the model checks have passed
  (``piecevalue_ext.modelcheck.require_passed``). There is no option to skip this.
- Resuming: existing files are skipped and never rewritten. Every batch takes its start values
  from the point JSON as read back from disk, after checking that the point fit has the same
  data fingerprint and the same code (``CODE_FILES``) as this run.
- The default directory takes results from a clean working tree only. ``allow_dirty`` works
  with another ``out``, which is also needed for band 0 (the reproduction check).
- One run at a time per output directory. Temporary files of a killed run are deleted at the
  next start.
- A replicate whose fit raises is stored as a failed row. A batch in which too many raise
  (``piecevalue.bootstrap.batch_aborts``) is not written.
- After the first error no further task is started; running ones finish and are written. The
  same holds once ``max_minutes`` have passed, so a run can exceed them by one batch.

Logs hold timings and failure counts, never an estimate.

CLI::

    python -m piecevalue_ext.bootstrap run [--fits primary,S2,S3,S7] [--bands 100,101]
        [--max-minutes N] [--workers 4] [--out DIR] [--allow-dirty]
    python -m piecevalue_ext.bootstrap status [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from piecevalue import bootstrap as B
from piecevalue.extract import code_commit
from piecevalue.model import single_thread_env
from piecevalue_ext import common, fits

BATCH_SIZE = 200
MONTH = common.MONTH
# Files whose change between the point fit's commit and HEAD refuses a resume.
EXT_CODE_FILES = tuple(f"src/piecevalue_ext/{n}.py"
                       for n in ("fits", "load", "common", "bootstrap"))
CODE_FILES = B.CODE_FILES + EXT_CODE_FILES


def default_out(root) -> Path:
    return common.ext_dir(root) / "replicates"


def _is_default(root, out) -> bool:
    return Path(out).resolve() == default_out(root).resolve()


# --------------------------------------------------------------------------- refusals


def require_checks(root, bands) -> None:
    """Refuse the new bands until checks 1 to 4 have passed (``RuntimeError`` otherwise)."""
    if set(bands) & set(common.LOW_BAND_IDS):
        from piecevalue_ext import modelcheck

        modelcheck.require_passed(root)


def require_out(root, out, bands, allow_dirty: bool) -> None:
    """Refuse an output directory or working tree that may not take this run's results."""
    default = _is_default(root, out)
    if not default and any(B._under(Path(out), Path(root) / d) for d in ("data", "extension")):
        raise RuntimeError(f"{out}: replicates go to {default_out(root)} or outside data/ and "
                           "extension/")
    if default and not set(bands) <= set(common.LOW_BAND_IDS):
        raise RuntimeError(f"{default_out(root)} holds bands {common.LOW_BAND_IDS} only; use "
                           "another --out")
    if allow_dirty and not default:
        return
    commit = code_commit()
    if commit["dirty"] is not False:
        raise RuntimeError(f"working tree is dirty or unknown ({commit}); commit the code first, "
                           "or use --allow-dirty with another --out")


def code_change(point_commit, repo=None) -> str | None:
    """Why HEAD may not resume from a point fit made at ``point_commit``, or None if it may:
    no file of ``CODE_FILES`` differs between the two commits."""
    repo = B.CODE_REPO if repo is None else Path(repo)
    if why := B.code_change(point_commit, repo):  # main study's files, unknown commits
        return why
    d = B._git(repo, "diff", "--name-only", point_commit, "HEAD", "--", *EXT_CODE_FILES)
    if d.returncode:
        return f"git diff failed: {d.stderr.strip()}"
    if changed := d.stdout.split():
        return f"code changed since the point fit's commit {point_commit}: {', '.join(changed)}"
    return None


# --------------------------------------------------------------------------- tasks (in a worker)


def run_point(root, out, fit_id: str, band: int) -> dict:
    """Fit one band on all its data and write its point JSON."""
    B._check_parent()
    t0 = time.perf_counter()
    prep = B._get_prep(fits, root, MONTH, fit_id, band)
    t1 = time.perf_counter()
    res = fits.fit(prep)
    path = B.fit_dir(out, MONTH, fit_id) / B.point_name(band)
    record = B.point_record(prep, res)
    if _is_default(root, out) and record["code"]["dirty"] is not False:
        raise RuntimeError(f"{path.name}: the working tree became dirty during the run; "
                           "not written")
    written = B.write_once(path, B._dumps(record))
    return {"file": path.name, "written": written, "prepare_seconds": t1 - t0,
            "fit_seconds": time.perf_counter() - t1, "not_converged": int(not res.converged),
            "peak_rss_mb": B._peak_rss_mb()}


def load_point(prep, out) -> dict:
    """The band's point JSON, checked against the prepared data and the code at HEAD."""
    path = B.fit_dir(out, MONTH, prep.fit_id) / B.point_name(prep.band)
    point = json.loads(path.read_text())
    B.check_point(point, prep, path)
    if why := code_change(point["code"]["commit"]):
        raise RuntimeError(f"{path}: refusing to resume: {why}")
    return point


def run_batch(root, out, batch: B.Batch) -> dict:
    """Fit one batch of replicates and write its file."""
    B._check_parent()
    t0 = time.perf_counter()
    prep = B._get_prep(fits, root, MONTH, batch.fit_id, batch.band)
    start = B._start_params(load_point(prep, out))
    unit = fits.get_spec(batch.fit_id).resample_unit
    index = B.fit_index(fits, batch.fit_id)
    t1 = time.perf_counter()
    results = []
    for r in batch.replicates():
        B._check_parent()
        weights = B.replicate_weights(prep, unit, index, r)
        try:
            results.append(fits.fit(prep, weights, start_params=start))
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - stored as a failed replicate
            results.append(B.RaisedFit(params=np.full(len(prep.names), np.nan),
                                       error=B._exception_text(exc)))
    raised = [r for r in results if isinstance(r, B.RaisedFit)]
    if B.batch_aborts(len(raised), len(results)):
        raise B.BatchAborted(f"{len(raised)} of {len(results)} replicates raised (first: "
                             f"{raised[0].error}); batch not written")
    table = B.batch_table(prep.names, list(batch.replicates()), results)
    written = B.write_once(B.fit_dir(out, MONTH, batch.fit_id) / batch.name, B.table_bytes(table))
    secs = time.perf_counter() - t1
    return {"file": batch.name, "written": written, "prepare_seconds": t1 - t0,
            "fit_seconds": secs, "seconds_per_fit": secs / len(results),
            "replicates": len(results), "raised": len(raised),
            "not_converged": sum(not r.converged for r in results),
            "peak_rss_mb": B._peak_rss_mb()}


# --------------------------------------------------------------------------- run


def _run_tasks(tasks, workers: int, deadline: float | None, logs: list, errors: list) -> int:
    """Run (fit id, band, function, arguments) tasks in order, at most ``workers`` at a time.

    Starts no task after ``deadline`` or once ``errors`` is not empty. Returns the number of
    tasks not started. ``workers=0`` runs them in this process (tests).
    """
    todo = deque(tasks)

    def may_start():
        return todo and not errors and (deadline is None or time.time() < deadline)

    def finish(fit_id, band, get):
        try:
            rec = {"fit_id": fit_id, "band": band, **get()}
        except Exception as exc:  # noqa: BLE001 - reported; stops the run
            errors.append({"fit_id": fit_id, "band": band, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[bootstrap] {fit_id} band {band}: {errors[-1]['error']}", file=sys.stderr,
                  flush=True)
        else:
            logs.append(rec)
            print(f"[bootstrap] {fit_id} {rec['file']}: {rec['fit_seconds']:.1f} s, "
                  f"{rec['not_converged']} not converged", file=sys.stderr, flush=True)

    if workers <= 0:
        while may_start():
            fit_id, band, fn, args = todo.popleft()
            finish(fit_id, band, lambda: fn(*args))
    elif may_start():
        env = single_thread_env()
        with B._env(env), ProcessPoolExecutor(  # spawned workers inherit the environment
                max_workers=min(workers, len(todo)),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=B._worker_init, initargs=(env, os.getpid())) as pool:
            running = {}
            while running or may_start():
                while len(running) < workers and may_start():
                    fit_id, band, fn, args = todo[0]
                    try:
                        running[pool.submit(fn, *args)] = (fit_id, band)
                    except BrokenProcessPool as exc:  # a worker died since the last submission
                        errors.append({"fit_id": fit_id, "band": band,
                                       "error": f"not started: {exc}"})
                        break
                    todo.popleft()
                for f in wait(running, return_when=FIRST_COMPLETED).done:
                    finish(*running.pop(f), f.result)
    return len(todo)


def run(root, fit_ids=fits.SUPPORTED_FITS, bands=common.LOW_BAND_IDS, *, out=None, workers=4,
        max_minutes=None, allow_dirty=False, replicates: range | None = None,
        batch_size=BATCH_SIZE) -> dict:
    """Write every missing point fit and batch of the given fits and bands.

    A fit is run for those of ``bands`` it covers (S2: not 100). ``replicates`` (a range) and
    ``batch_size`` are for tests and the band-0 check; results use the defaults. Returns timings
    and counts, no estimates.
    """
    root = Path(root).resolve()
    out = default_out(root) if out is None else Path(out).resolve()
    pairs = [(f, b) for f in fit_ids for b in bands
             if b in fits.get_spec(f).new_bands + fits.get_spec(f).check_bands]
    if not pairs:
        raise ValueError(f"no fit of {tuple(fit_ids)} covers a band of {tuple(bands)}")
    bands = sorted({b for _, b in pairs})
    require_checks(root, bands)
    require_out(root, out, bands, allow_dirty)
    t0 = time.time()
    deadline = None if max_minutes is None else t0 + 60.0 * float(max_minutes)
    logs, errors = [], []
    # replicates/ is committed, so its lock file lies in the git-ignored scratch directory
    lock = common.scratch_dir(root) / "bootstrap" if _is_default(root, out) else out
    with B.run_lock(lock):
        n_tmp = B.clean_temporaries(out)
        for f in dict.fromkeys(f for f, _ in pairs):
            B.ensure_seeds(fits, out, MONTH, f, fits.get_spec(f).resample_unit)
        points = [(f, b, run_point, (root, out, f, b)) for f, b in pairs
                  if not (B.fit_dir(out, MONTH, f) / B.point_name(b)).exists()]
        batches = []
        for f, b in pairs:
            reps = range(fits.get_spec(f).n_resamples)
            if replicates is not None:
                reps = range(max(replicates.start, 0), min(replicates.stop, reps.stop))
            batches += [(f, b, run_batch, (root, out, x))
                        for x in B.plan_batches(out, MONTH, f, b, reps, batch_size)]
        not_started = _run_tasks(points, workers, deadline, logs, errors)
        # a point fit left out by an error or the time limit also holds back every batch
        not_started += (len(batches) if not_started or errors
                        else _run_tasks(batches, workers, deadline, logs, errors))
    return {"out": str(out), "seconds": time.time() - t0, "temporaries_removed": n_tmp,
            "planned": len(points) + len(batches), "written": sum(r["written"] for r in logs),
            "not_started": not_started, "tasks": logs, "errors": errors}


def _print_status(root, out) -> None:
    for r in B.status(fits, root, out, [MONTH], fits.SUPPORTED_FITS):
        print(f"{r['fit_id']:<8} band {r['band']}: point {'yes' if r['point'] else 'no'}, "
              f"{r['done']}/{r['n_resamples']} replicates, {r['bytes']} bytes"
              + (f", missing {','.join(r['missing'])}" if r["missing"] else "")
              + (f", REPEATED {r['repeated']}" if r["repeated"] else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="piecevalue_ext.bootstrap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="write the missing point fits and batches")
    r.add_argument("--fits", default=",".join(fits.SUPPORTED_FITS), help="comma-separated fit ids")
    r.add_argument("--bands", default=",".join(map(str, common.LOW_BAND_IDS)),
                   help="comma-separated band numbers")
    r.add_argument("--max-minutes", type=float, default=None,
                   help="start no batch after this many minutes")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--allow-dirty", action="store_true",
                   help="accept a dirty working tree; needs another --out")
    s = sub.add_parser("status", help="files present and replicates missing")
    for p in (r, s):
        p.add_argument("--out", type=Path, default=None,
                       help="replicate directory (default: extension/low-ratings/replicates)")
        p.add_argument("--root", default=".", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        _print_status(a.root, a.out if a.out is not None else default_out(a.root))
        return 0
    try:
        summary = run(a.root, [f.strip() for f in a.fits.split(",")],
                      [int(b) for b in a.bands.split(",")], out=a.out, workers=a.workers,
                      max_minutes=a.max_minutes, allow_dirty=a.allow_dirty)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(B._json_safe(summary), indent=1))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
