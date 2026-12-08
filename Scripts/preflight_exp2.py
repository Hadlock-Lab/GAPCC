#!/usr/bin/env python
"""Preflight for exp2_cdc_harness.py.  version 2026-12-08a

Checks packages, gapcc.py identity, and the CDC data BEFORE you start a
multi-hour run. Run it from anywhere:

    python preflight_exp2.py
    python preflight_exp2.py --data-dir /path/to/cdc_diabetes --gapcc /path/to/gapcc.py

Every path it reports is absolute, so a "not found" tells you exactly where
it looked.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys

VERSION = "2026-12-08a"
HERE = os.path.dirname(os.path.abspath(__file__))

# md5 of the gapcc.py this harness was written against
KNOWN = {
    "ece982f4eb877ffeb5cb443d2d72a4bb":
        "current as of 2026-12-01 (global_est forwarded, 644 lines)",
    "95b642673fa64fc6250557698f46335c":
        "SUPERSEDED 2026-12-01 20:04 (global_est NOT forwarded)",
}

blockers = []


def ok(msg):
    print(f"[ OK ] {msg}")


def bad(msg):
    print(f"[FAIL] {msg}")
    blockers.append(msg)


def warn(msg):
    print(f"[warn] {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--gapcc", default=None)
    ap.add_argument("--n-eval", type=int, default=16000)
    args = ap.parse_args()

    print(f"preflight {VERSION}")
    print(f"python {sys.version.split()[0]}  ({sys.executable})")
    print(f"script dir: {HERE}\n")

    # ---------------------------------------------------------- 1 packages
    print("1. packages")
    for mod, pipname in (("numpy", "numpy"), ("pandas", "pandas"),
                         ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                         ("xgboost", "xgboost"), ("numba", "numba")):
        try:
            m = __import__(mod)
            ok(f"{mod:12s} {getattr(m, '__version__', '?')}")
        except ImportError:
            bad(f"pip install {pipname}")

    # ----------------------------------------------------------- 2 gapcc
    print("\n2. gapcc.py")
    cands = [args.gapcc] if args.gapcc else []
    cands += [os.path.join(HERE, "gapcc.py"),
              os.path.join(os.getcwd(), "gapcc.py"),
              os.path.join(os.path.dirname(HERE), "gapcc.py")]
    gp = next((os.path.abspath(c) for c in cands
               if c and os.path.exists(c)), None)
    if gp is None:
        bad("gapcc.py not found. Looked in:\n       "
            + "\n       ".join(os.path.abspath(c) for c in cands if c)
            + "\n       -> pass --gapcc /full/path/to/gapcc.py")
    else:
        raw = open(gp, "rb").read()
        md5 = hashlib.md5(raw).hexdigest()
        nlines = len(raw.decode("utf-8", "replace").splitlines())
        ok(f"{gp}\n       {len(raw):,} B  {nlines} lines  md5={md5}")
        if md5 in KNOWN:
            note = KNOWN[md5]
            (warn if "SUPERSEDED" in note else ok)(f"version: {note}")
        else:
            warn("md5 not recognised -- newer or modified copy. The harness "
                 "will still run; note the md5 in the writeup.")
        try:
            spec = importlib.util.spec_from_file_location("g_pf", gp)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ok("imports cleanly")
            for fn in ("build_gapcc", "adjust_probabilities", "apccv",
                       "subset_intervals"):
                if hasattr(mod, fn):
                    ok(f"has {fn}()")
                else:
                    bad(f"gapcc.py is missing {fn}()")
            # the harness passes these two keywords; a version that does not
            # accept them would fail only after the first build completes
            import inspect
            sig = inspect.signature(mod.adjust_probabilities)
            for kw in ("global_est", "anchor"):
                if kw in sig.parameters:
                    ok(f"adjust_probabilities accepts {kw}=")
                else:
                    bad(f"adjust_probabilities has no {kw}= parameter")
        except Exception as exc:                              # noqa: BLE001
            bad(f"gapcc.py failed to import: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ 3 data
    print("\n3. data")
    dd = args.data_dir
    if dd is None:
        cwd = os.getcwd()
        roots = [HERE, cwd, os.path.dirname(HERE), os.path.dirname(cwd)]
        cands = []
        for r in roots:
            for tail in (("data", "cdc_diabetes"), ("cdc_diabetes",),
                         ("data",)):
                c = os.path.abspath(os.path.join(r, *tail))
                if c not in cands:
                    cands.append(c)
        dd = next((c for c in cands
                   if os.path.exists(os.path.join(c, "features.csv"))
                   and os.path.exists(os.path.join(c, "target.csv"))),
                  None)
        if dd is None:
            bad("features.csv + target.csv not found. Looked in:\n       "
                + "\n       ".join(cands)
                + "\n       -> pass --data-dir /full/path")
            dd = None
    dd = os.path.abspath(dd) if dd else None
    if dd:
        print(f"       using: {dd}")
        try:
            import numpy as np
            import pandas as pd
            fx = os.path.join(dd, "features.csv")
            ty = os.path.join(dd, "target.csv")
            for f in (fx, ty):
                if not os.path.exists(f):
                    bad(f"missing {f}")
            if os.path.exists(fx) and os.path.exists(ty):
                if os.path.getsize(fx) == 0 or os.path.getsize(ty) == 0:
                    bad("features.csv or target.csv is empty")
                else:
                    X = pd.read_csv(fx)
                    y = pd.read_csv(ty).iloc[:, 0]
                    ok(f"features.csv  {len(X):,} rows x {X.shape[1]} cols")
                    ok(f"target.csv    {len(y):,} rows, name={y.name!r}")
                    if len(X) != len(y):
                        bad(f"row mismatch: {len(X):,} vs {len(y):,}")
                    nnum = X.select_dtypes(include=[np.number]).shape[1]
                    if nnum == X.shape[1]:
                        ok(f"all {nnum} feature cols numeric")
                    else:
                        warn(f"only {nnum}/{X.shape[1]} cols numeric; "
                             "non-numeric cols are dropped")
                    yv = (y.values > 0).astype(int)
                    npos, nneg = int(yv.sum()), int((1 - yv).sum())
                    ok(f"target binary: {npos:,} pos "
                       f"({100 * yv.mean():.1f}%) / {nneg:,} neg")
                    pp, pn = npos // 3, nneg // 3
                    ok(f"per-pool (3-way split): {pp:,} pos / {pn:,} neg")
                    # feasibility of the actual design
                    worst = 0.50
                    need_pos = int(round(args.n_eval * worst))
                    need_neg = args.n_eval - need_pos
                    if need_pos > pp or need_neg > pn:
                        bad(f"n_eval={args.n_eval:,} at p_eval=0.50 needs "
                            f"{need_pos:,} pos; pool has {pp:,}. "
                            f"Max feasible n_eval = {2 * min(pp, pn):,}")
                    else:
                        ok(f"n_eval={args.n_eval:,} feasible at every "
                           f"p_eval up to 0.50")
                    if len(X) != 253680:
                        warn(f"expected 253,680 rows for UCI 891, "
                             f"got {len(X):,}")
        except Exception as exc:                              # noqa: BLE001
            bad(f"could not read the data: {type(exc).__name__}: {exc}")

    # ---------------------------------------------------------- verdict
    print("\n" + "=" * 60)
    if blockers:
        print(f"{len(blockers)} BLOCKER(S) -- fix these first:\n")
        for b in blockers:
            print(f"  * {b.splitlines()[0]}")
        sys.exit(1)
    print("ALL CHECKS PASSED. Next:")
    print("  python exp2_cdc_harness.py --smoke --workers 8")
    print("  caffeinate -i python exp2_cdc_harness.py --workers 8")
    sys.exit(0)


if __name__ == "__main__":
    main()
