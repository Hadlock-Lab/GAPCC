#!/usr/bin/env python
"""Preflight for exp1_synth_harness.py.  version 2026-12-08a

No external data is needed for Experiment 1 -- the Gaussians are generated.
So this checks packages, gapcc.py, the interval API, and runs one real
replicate end to end.

    python preflight_exp1.py
    python preflight_exp1.py --gapcc /path/to/gapcc.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import os
import sys

VERSION = "2026-12-08a"
HERE = os.path.dirname(os.path.abspath(__file__))

KNOWN = {
    "ece982f4eb877ffeb5cb443d2d72a4bb":
        "current as of 2026-12-01 (global_est forwarded, 644 lines)",
    "95b642673fa64fc6250557698f46335c":
        "SUPERSEDED 2026-12-01 20:04 (global_est NOT forwarded)",
}

blockers = []


def ok(m):
    print(f"[ OK ] {m}")


def bad(m):
    print(f"[FAIL] {m}")
    blockers.append(m)


def warn(m):
    print(f"[warn] {m}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gapcc", default=None)
    args = ap.parse_args()

    print(f"preflight {VERSION}  (Experiment 1, synthetic Gaussians)")
    print(f"python {sys.version.split()[0]}  ({sys.executable})")
    print(f"script dir: {HERE}\n")

    print("1. packages")
    for mod, pipname in (("numpy", "numpy"), ("pandas", "pandas"),
                         ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                         ("numba", "numba")):
        try:
            m = __import__(mod)
            ok(f"{mod:10s} {getattr(m, '__version__', '?')}")
        except ImportError:
            bad(f"pip install {pipname}")
    # xgboost is optional here: the harness uses HistGradientBoosting
    try:
        import xgboost
        ok(f"xgboost    {xgboost.__version__}  (optional, not used)")
    except ImportError:
        warn("xgboost absent -- fine, the harness uses "
             "sklearn HistGradientBoostingClassifier")

    print("\n2. gapcc.py")
    cands = [args.gapcc] if args.gapcc else []
    cands += [os.path.join(HERE, "gapcc.py"),
              os.path.join(os.getcwd(), "gapcc.py"),
              os.path.join(os.path.dirname(HERE), "gapcc.py")]
    gp = next((os.path.abspath(c) for c in cands
               if c and os.path.exists(c)), None)
    mod = None
    if gp is None:
        bad("gapcc.py not found. Looked in:\n       "
            + "\n       ".join(os.path.abspath(c) for c in cands if c)
            + "\n       -> pass --gapcc /full/path/to/gapcc.py")
    else:
        raw = open(gp, "rb").read()
        md5 = hashlib.md5(raw).hexdigest()
        ok(f"{gp}\n       {len(raw):,} B  "
           f"{len(raw.decode('utf-8', 'replace').splitlines())} lines  "
           f"md5={md5}")
        note = KNOWN.get(md5)
        if note:
            (warn if "SUPERSEDED" in note else ok)(f"version: {note}")
        else:
            warn("md5 not recognised -- newer or modified copy; note it in "
                 "the writeup")
        try:
            spec = importlib.util.spec_from_file_location("g_pf1", gp)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ok("imports cleanly")
            for fn in ("build_gapcc", "adjust_probabilities",
                       "subset_intervals", "apccv"):
                if hasattr(mod, fn):
                    ok(f"has {fn}()")
                else:
                    bad(f"gapcc.py is missing {fn}()")
            if hasattr(mod, "subset_intervals"):
                sig = inspect.signature(mod.subset_intervals)
                for kw in ("anchor", "level", "global_est"):
                    if kw in sig.parameters:
                        ok(f"subset_intervals accepts {kw}=")
                    else:
                        bad(f"subset_intervals has no {kw}= parameter")
        except Exception as exc:                              # noqa: BLE001
            bad(f"gapcc.py failed to import: {type(exc).__name__}: {exc}")

    print("\n3. one real replicate, end to end")
    if mod is None:
        bad("skipped -- gapcc.py did not load")
    else:
        try:
            sys.path.insert(0, HERE)
            import importlib as _il
            h = _il.import_module("exp1_synth_harness")
            rec = h.one_rep((0, 0.30, 0.05, 12345, gp))
            if not rec.get("ok"):
                bad(f"replicate failed: {rec.get('error')}")
            else:
                ok(f"truth={rec['truth']}  est={rec['est']:.1f}  "
                   f"bins={rec['n_bins']}  build={rec['build_s']:.2f}s")
                ok(f"interval coverage this replicate: "
                   f"poisbin={rec['poisbin_cov']} pois={rec['pois_cov']} "
                   f"nbinom={rec['nbinom_cov']}")
                ok(f"q_i in range: {rec['q_out_of_range'] == 0} "
                   f"(min {rec['q_min']:.4f} max {rec['q_max']:.4f})")
                ok(f"partition identity |sum(Q)-T| = "
                   f"{abs(rec['subset_sum_minus_T']):.2e}")
                have = [c for c in ("V_alea", "V_cal", "V_dep") if c in rec]
                if len(have) == 3:
                    tot = sum(rec[c] for c in have)
                    ok("variance split: " + ", ".join(
                        f"{c}={rec[c]/tot:.1%}" for c in have))
                else:
                    warn(f"variance components present: {have} -- the "
                         "decomposition table will be partial")
                est_s = rec["build_s"] + 0.5
                ok(f"rough cost ~{est_s:.1f}s/replicate; 6,000 replicates on "
                   f"8 workers ~= {6000*est_s/8/60:.0f} min")
        except Exception as exc:                              # noqa: BLE001
            bad(f"replicate raised: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 62)
    if blockers:
        print(f"{len(blockers)} BLOCKER(S):\n")
        for b in blockers:
            print(f"  * {b.splitlines()[0]}")
        sys.exit(1)
    print("ALL CHECKS PASSED. Next:")
    print("  python exp1_synth_harness.py --smoke --workers 8")
    print("  caffeinate -i python exp1_synth_harness.py --workers 8")
    sys.exit(0)


if __name__ == "__main__":
    main()
