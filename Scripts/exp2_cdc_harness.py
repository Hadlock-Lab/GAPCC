#!/usr/bin/env python
"""Experiment 2 (CDC type 2 diabetes): population count under prior shift.

Re-runs the CDC prevalence-shift experiment against the CURRENT gapcc.py,
whose default global estimator is APCCv and whose total is anchored to it.
The manuscript's existing numbers were produced by an earlier algorithm that
compared GAPCC against APCC; under the current code the anchored total is
APCCv by construction, so the old framing cannot be reproduced and the
comparison has to be restated.

DESIGN
  35 cells: 5 calibration prevalences x 7 evaluation prevalences
  200 replicates per cell = 7,000 replicates
  n_train = 5,000   n_cal = 10,000   n_eval = 16,000

ARMS
  apcc            ratio estimator, calibration-fixed m1/m0  (clipped to [0,1])
  apccv           Tasche's variance-optimised prior (clipped)

  Each arm's UNCLIPPED value is also recorded per replicate as raw_<arm>,
  with ae_apcc_raw / ae_apccv_raw, so the clipping analysis can report how
  often and how far the ratio estimators leave [0,1]. These are columns,
  not separate arms.
  gapcc_anch      shipped default: global_est='apccv', anchor=True.
                  EXPECTED to equal apccv exactly; that is the anchoring
                  identity and the harness asserts it rather than assuming it
  gapcc_unanch    anchor=False. The only arm whose total can differ from
                  APCCv, so the only one that shows what the per-bin structure
                  contributes before anchoring overwrites the total

WHY BOTH GAPCC ARMS
  With anchor=True the per-bin corrections decide only how the total is
  DISTRIBUTED, not what it is. Reporting only that arm would make the figure
  a tautology. The unanchored arm is a non-default configuration and must be
  labelled as such wherever it is reported.

CLIPPING ANALYSIS (retained per author request)
  Every replicate records apcc_raw and apccv_raw before clipping, the clip
  indicator, and whether GAPCC produced any out-of-range per-item value.
  GAPCC sums per-item probabilities each in [0,1], so it cannot leave range;
  the harness checks that claim rather than asserting it.

USAGE
  python exp2_cdc_harness.py --smoke --workers 8          # ~2 min, sanity
  caffeinate -i python exp2_cdc_harness.py --workers 8    # the real run
  python exp2_cdc_harness.py --analyse results/<dir>/replicates.csv

  Resume an interrupted run (checkpointed per replicate):
  python exp2_cdc_harness.py --workers 8 --resume results/<dir>

DATA
  CDC Diabetes Health Indicators, UCI dataset 891.
  Needs features.csv and target.csv; run preflight_exp2.py first.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-12

# 35 cells. Calibration prevalences span plausible development settings;
# evaluation prevalences span deployment from rare to balanced.
P_CALS = (0.05, 0.10, 0.15, 0.20, 0.30)
P_EVALS = (0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.50)

ARMS = ("apcc", "apccv", "gapcc_anch", "gapcc_unanch")

# Tasche's 19-point grid, as in the published APCCv formulation.
PI_GRID = tuple(np.round(np.arange(0.05, 0.96, 0.05), 3))

BUILD_KW = dict(lower_recur=0.05, upper_recur=0.94, n_times=100,
                N_rec=30, min_bin_size=50, lower_alpha=0.05,
                upper_alpha=0.95, n_alpha=300, n_cpus=1, n_runs=20,
                N_perm=100)


# ------------------------------------------------------------ plumbing
def find_data_dir(explicit=None):
    if explicit:
        return os.path.abspath(explicit)
    cwd = os.getcwd()
    roots = [HERE, cwd, os.path.dirname(HERE), os.path.dirname(cwd)]
    cands = []
    for r in roots:
        for tail in (("data", "cdc_diabetes"), ("cdc_diabetes",), ("data",)):
            c = os.path.abspath(os.path.join(r, *tail))
            if c not in cands:
                cands.append(c)
    for c in cands:
        if (os.path.exists(os.path.join(c, "features.csv"))
                and os.path.exists(os.path.join(c, "target.csv"))):
            return c
    return cands[0]


def load_gapcc(path=None):
    cands = [path] if path else []
    cands += [os.path.join(HERE, "gapcc.py"),
              os.path.join(os.getcwd(), "gapcc.py")]
    for c in cands:
        if c and os.path.exists(c):
            spec = importlib.util.spec_from_file_location("gapcc_mod", c)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["gapcc_mod"] = mod
            spec.loader.exec_module(mod)
            mod.__source_path__ = c
            return mod
    raise FileNotFoundError(f"gapcc.py not found; looked in {cands}")


def load_cdc(data_dir):
    """Three disjoint pools so train/calibration/evaluation never overlap."""
    X = pd.read_csv(os.path.join(data_dir, "features.csv"))
    y = pd.read_csv(os.path.join(data_dir, "target.csv")).iloc[:, 0]
    y = (y.values > 0).astype(int)
    X = X.select_dtypes(include=[np.number]).values.astype(np.float32)
    rng = np.random.default_rng(12345)       # fixed: same split every run
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return {n: (X[pos[k::3]], X[neg[k::3]])
            for n, k in (("train", 0), ("cal", 1), ("eval", 2))}


def draw(Xpos, Xneg, n, prev, rng):
    npos = int(round(n * prev))
    nneg = n - npos
    if npos < 1 or nneg < 1 or npos > len(Xpos) or nneg > len(Xneg):
        raise ValueError(f"infeasible draw n={n} prev={prev}")
    ip = rng.choice(len(Xpos), npos, replace=False)
    ineg = rng.choice(len(Xneg), nneg, replace=False)
    X = np.vstack([Xpos[ip], Xneg[ineg]])
    y = np.concatenate([np.ones(npos, int), np.zeros(nneg, int)])
    o = rng.permutation(len(y))
    return X[o], y[o]


# ---------------------------------------------------------- estimators
def apcc_from_scores(s_eval, s_cal, y_cal):
    m1 = float(s_cal[y_cal == 1].mean())
    m0 = float(s_cal[y_cal == 0].mean())
    d = m1 - m0
    if abs(d) < EPS:
        return np.nan, d
    return (float(s_eval.mean()) - m0) / d, d


def h_pi(s, pi, p_cal):
    s = np.clip(np.asarray(s, float), 1e-12, 1 - 1e-12)
    lr = (s / (1 - s)) * ((1 - p_cal) / max(p_cal, 1e-12))
    return 1.0 / (1.0 + ((1 - pi) / pi) / np.maximum(lr, 1e-12))


def apccv_alpha(s_eval, s_cal, y_cal, p_cal):
    """Tasche Eq. A10: the pi minimising the delta-method asymptotic
    variance of the ratio estimator built on the recalibrated score."""
    best, best_pi = np.inf, np.nan
    for pi in PI_GRID:
        he, hc = h_pi(s_eval, pi, p_cal), h_pi(s_cal, pi, p_cal)
        d = float(hc[y_cal == 1].mean()) - float(hc[y_cal == 0].mean())
        if abs(d) < 1e-9:
            continue
        obj = float(np.var(he, ddof=1)) / d ** 2
        if obj < best:
            best, best_pi = obj, float(pi)
    if not np.isfinite(best_pi):
        return np.nan, np.nan
    a, _ = apcc_from_scores(h_pi(s_eval, best_pi, p_cal),
                            h_pi(s_cal, best_pi, p_cal), y_cal)
    return a, best_pi


# -------------------------------------------------------- one replicate
def run_one(task):
    pools, p_cal, p_eval, rep, opts = task
    out = dict(p_cal=p_cal, p_eval=p_eval, rep=rep, status="ok", reason="")
    try:
        # Imports inside the try: a worker-side ImportError raised at module
        # scope kills the whole pool and discards every finished replicate.
        from xgboost import XGBClassifier
        G = load_gapcc(opts.get("gapcc_path"))

        base = (1_000_003 * rep
                + 7919 * int(round(p_cal * 1000))
                + 101 * int(round(p_eval * 10000)))
        r_tr = np.random.default_rng(base + 1)
        r_ca = np.random.default_rng(base + 2)
        r_ev = np.random.default_rng(base + 3)

        # The classifier is trained at the CALIBRATION prevalence: the model
        # and its calibration set come from the same development population,
        # which is the situation the method is written for.
        Xtr, ytr = draw(*pools["train"], opts["n_train"], p_cal, r_tr)
        model = XGBClassifier(n_estimators=200, max_depth=4,
                              learning_rate=0.1, eval_metric="logloss",
                              n_jobs=1, random_state=base + 7,
                              tree_method="hist").fit(Xtr, ytr)

        Xc, yc = draw(*pools["cal"], opts["n_cal"], p_cal, r_ca)
        Xe, ye = draw(*pools["eval"], opts["n_eval"], p_eval, r_ev)

        sc = model.predict_proba(Xc)[:, 1].astype(float)
        se = model.predict_proba(Xe)[:, 1].astype(float)

        p_cal_act = float(yc.mean())
        p_true = float(ye.mean())
        out.update(p_cal_act=p_cal_act, p_true=p_true,
                   n_eval=len(ye), true_count=float(ye.sum()),
                   mean_score_cal=float(sc.mean()),
                   mean_score_eval=float(se.mean()),
                   gapcc_source=os.path.basename(
                       getattr(G, "__source_path__", "?")))

        est, raw = {}, {}

        # --- APCC, raw then clipped. The raw value is what the clipping
        # --- analysis needs; the clipped value is what a deployment uses.
        a_apcc, denom = apcc_from_scores(se, sc, yc)
        raw["apcc"] = float(a_apcc)
        est["apcc"] = float(np.clip(a_apcc, 0, 1)) if np.isfinite(a_apcc) \
            else np.nan
        out["apcc_denominator"] = float(denom)
        out["apcc_clipped_lo"] = int(np.isfinite(a_apcc) and a_apcc < 0)
        out["apcc_clipped_hi"] = int(np.isfinite(a_apcc) and a_apcc > 1)

        # --- APCCv, raw then clipped
        a_v, pi_star = apccv_alpha(se, sc, yc, p_cal_act)
        raw["apccv"] = float(a_v)
        est["apccv"] = float(np.clip(a_v, 0, 1)) if np.isfinite(a_v) \
            else est["apcc"]
        out["apccv_pi_star"] = float(pi_star)
        out["apccv_clipped_lo"] = int(np.isfinite(a_v) and a_v < 0)
        out["apccv_clipped_hi"] = int(np.isfinite(a_v) and a_v > 1)

        # --- GAPCC: build once, then both combining rules off the same
        # --- calibration object so the arms are paired within replicate.
        Pc = np.column_stack([1 - sc, sc])
        Pe = np.column_stack([1 - se, se])
        with contextlib.redirect_stdout(io.StringIO()):
            cal = G.build_gapcc(yc, Pc, **BUILD_KW)
            Qa = np.asarray(G.adjust_probabilities(
                Pe, cal, verbose=False, global_est="apccv",
                anchor=True, return_CI=False))
            Qu = np.asarray(G.adjust_probabilities(
                Pe, cal, verbose=False, global_est="apccv",
                anchor=False, return_CI=False))
        adict, _ = cal
        out["n_bins"] = int(len(adict))
        est["gapcc_anch"] = float(Qa[:, 1].mean())
        est["gapcc_unanch"] = float(Qu[:, 1].mean())
        raw["gapcc_anch"] = est["gapcc_anch"]
        raw["gapcc_unanch"] = est["gapcc_unanch"]

        # --- the out-of-range claim, checked rather than asserted
        qa, qu = Qa[:, 1], Qu[:, 1]
        out["gapcc_anch_oor"] = int((qa < -1e-9).any() or (qa > 1 + 1e-9).any())
        out["gapcc_unanch_oor"] = int((qu < -1e-9).any() or (qu > 1 + 1e-9).any())
        out["gapcc_finite"] = int(bool(np.isfinite(qa).all()
                                       and np.isfinite(qu).all()))

        # --- the anchoring identity, measured every replicate
        out["anchor_gap"] = (abs(est["gapcc_anch"] - est["apccv"])
                             if np.isfinite(est["apccv"]) else np.nan)

        for a in ARMS:
            v = est[a]
            out[f"p_hat_{a}"] = v
            out[f"ae_{a}"] = abs(v - p_true)
            out[f"bias_{a}"] = v - p_true
            out[f"raw_{a}"] = raw[a]
        # unclipped APCC error, for the clipping paragraph
        out["ae_apcc_raw"] = (abs(raw["apcc"] - p_true)
                              if np.isfinite(raw["apcc"]) else np.nan)
        out["ae_apccv_raw"] = (abs(raw["apccv"] - p_true)
                               if np.isfinite(raw["apccv"]) else np.nan)
    except Exception as exc:                                  # noqa: BLE001
        out["status"] = "fail"
        out["reason"] = f"{type(exc).__name__}: {exc}"
    return out


# ------------------------------------------------------------- analysis
def analyse_results(path):
    df = pd.read_csv(path) if path.endswith(".csv") else pd.read_json(
        path, lines=True)
    ok = df[df.status == "ok"].copy()
    print(f"\nreplicates: {len(df)}   ok: {len(ok)}   failed: {len(df) - len(ok)}")
    if len(ok) == 0:
        return
    for r in df[df.status != "ok"].reason.value_counts().head(5).items():
        print(f"   FAIL {r[1]:>5}x  {r[0][:90]}")

    print("\n" + "=" * 78)
    print("THE ANCHORING IDENTITY (gapcc_anch should equal apccv exactly)")
    print("=" * 78)
    g = ok.anchor_gap.dropna()
    print(f"  max |gapcc_anch - apccv| over {len(g)} replicates = {g.max():.3e}")
    print(f"  mean = {g.mean():.3e}")
    if g.max() < 1e-9:
        print("  => identity HOLDS. The anchored total is APCCv by construction.")
    else:
        print("  => identity DOES NOT hold; investigate before reporting.")

    print("\n" + "=" * 78)
    print("MAE in percentage points, by cell")
    print("=" * 78)
    hdr = f"{'p_cal':>6} {'p_eval':>7} {'n':>5} " + " ".join(
        f"{a:>13s}" for a in ARMS)
    print(hdr)
    rows = []
    for (pc, pe), c in ok.groupby(["p_cal", "p_eval"]):
        line = f"{pc:>6.2f} {pe:>7.2f} {len(c):>5} "
        rec = dict(p_cal=pc, p_eval=pe, n=len(c))
        for a in ARMS:
            m = 100 * c[f"ae_{a}"].mean()
            line += f"{m:13.3f} "
            rec[f"mae_{a}_pp"] = m
            rec[f"bias_{a}_pp"] = 100 * c[f"bias_{a}"].mean()
            rec[f"sd_{a}_pp"] = 100 * c[f"p_hat_{a}"].std(ddof=1)
        # paired deltas vs APCC, with Monte Carlo standard error
        for a in ("apccv", "gapcc_unanch"):
            d = 100 * (c[f"ae_{a}"] - c["ae_apcc"])
            rec[f"delta_{a}_vs_apcc_pp"] = d.mean()
            rec[f"delta_{a}_vs_apcc_mcse"] = d.std(ddof=1) / np.sqrt(len(d))
        d = 100 * (c["ae_gapcc_unanch"] - c["ae_apccv"])
        rec["delta_unanch_vs_apccv_pp"] = d.mean()
        rec["delta_unanch_vs_apccv_mcse"] = d.std(ddof=1) / np.sqrt(len(d))
        rec["apcc_clip_rate"] = c.apcc_clipped_lo.mean()
        rec["apccv_clip_rate"] = c.apccv_clipped_lo.mean()
        rec["n_bins_mean"] = c.n_bins.mean()
        rows.append(rec)
        print(line)
    cells = pd.DataFrame(rows)
    out = os.path.join(os.path.dirname(path), "cells.csv")
    cells.to_csv(out, index=False)
    print(f"\n  wrote {out}")

    print("\n" + "=" * 78)
    print("CLIPPING ANALYSIS (retained)")
    print("=" * 78)
    n_lo = int(ok.apcc_clipped_lo.sum())
    n_hi = int(ok.apcc_clipped_hi.sum())
    print(f"  APCC below 0: {n_lo} of {len(ok)} replicates "
          f"({100 * n_lo / len(ok):.1f}%)")
    print(f"  APCC above 1: {n_hi}")
    if n_lo:
        sub = ok[ok.apcc_clipped_lo == 1]
        print(f"  those negatives occur at p_eval in "
              f"{sorted(sub.p_eval.unique())}")
        print(f"  most negative raw APCC estimate: {ok.raw_apcc.min():.4f}")
    n_lo_v = int(ok.apccv_clipped_lo.sum())
    print(f"  APCCv below 0: {n_lo_v} ({100 * n_lo_v / len(ok):.1f}%)")
    oor = int(ok.gapcc_anch_oor.sum() + ok.gapcc_unanch_oor.sum())
    print(f"  GAPCC per-item values out of [0,1]: {oor}  "
          f"(structural: each q_i is a probability)")
    print("\n  effect of clipping on MAE, at the cells where it fires:")
    for pe, c in ok.groupby("p_eval"):
        if c.apcc_clipped_lo.sum() == 0:
            continue
        print(f"    p_eval={pe:<5} clip rate {100 * c.apcc_clipped_lo.mean():5.1f}%"
              f"   MAE clipped {100 * c.ae_apcc.mean():6.3f}"
              f"   unclipped {100 * c.ae_apcc_raw.mean():6.3f} pp")

    print("\n" + "=" * 78)
    print("HEADLINE: paired comparisons pooled over all cells")
    print("=" * 78)
    for a, b in (("apccv", "apcc"), ("gapcc_unanch", "apcc"),
                 ("gapcc_unanch", "apccv")):
        d = 100 * (ok[f"ae_{a}"] - ok[f"ae_{b}"])
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"  {a:14s} - {b:12s} {d.mean():+7.4f} pp  "
              f"95% CI [{d.mean() - 1.96 * se:+.4f}, {d.mean() + 1.96 * se:+.4f}]"
              f"   {'favours ' + a if d.mean() < 0 else 'favours ' + b}")
    print(f"\n  mean bins built by GAPCC: {ok.n_bins.mean():.2f}")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--gapcc", default=None)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--recycle", type=int, default=15,
                    help="replicates per worker before the pool is recycled; "
                         "bounds memory growth on long runs")
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-cal", type=int, default=10000)
    ap.add_argument("--n-eval", type=int, default=16000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyse", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.analyse:
        analyse_results(args.analyse)
        return

    missing = []
    for _m, _p in (("numpy", "numpy"), ("pandas", "pandas"),
                   ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                   ("xgboost", "xgboost"), ("numba", "numba")):
        try:
            __import__(_m)
        except ImportError:
            missing.append(_p)
    if missing:
        print("MISSING PACKAGES:\n    pip install " + " ".join(missing))
        sys.exit(1)

    args.data_dir = find_data_dir(args.data_dir)
    G = load_gapcc(args.gapcc)
    print(f"gapcc source: {G.__source_path__}")
    print(f"data dir:     {args.data_dir}")
    pools = load_cdc(args.data_dir)
    for k, (xp, xn) in pools.items():
        print(f"  {k:5s} pool: {len(xp):,} pos / {len(xn):,} neg")

    p_cals, p_evals, reps = list(P_CALS), list(P_EVALS), args.reps
    if args.smoke:
        p_cals, p_evals, reps = [0.15], [0.01, 0.30], 2

    opts = dict(n_train=args.n_train, n_cal=args.n_cal,
                n_eval=args.n_eval, gapcc_path=args.gapcc)

    # fail fast on an infeasible draw rather than 2 hours in
    for pe in p_evals:
        npos = int(round(args.n_eval * pe))
        if npos > len(pools["eval"][0]) or args.n_eval - npos > len(pools["eval"][1]):
            print(f"INFEASIBLE: p_eval={pe} needs {npos:,} positives, "
                  f"pool has {len(pools['eval'][0]):,}. Lower --n-eval.")
            sys.exit(1)

    tasks = [(pools, pc, pe, r, opts)
             for pc in p_cals for pe in p_evals for r in range(reps)]
    print(f"\ndesign: {len(p_cals)} p_cal x {len(p_evals)} p_eval x "
          f"{reps} reps = {len(tasks)} replicates")
    print(f"  n_train={args.n_train:,} n_cal={args.n_cal:,} "
          f"n_eval={args.n_eval:,}")
    print(f"  arms: {', '.join(ARMS)}")

    od = args.resume or os.path.join(
        HERE, "results", time.strftime("exp2_%Y%m%d_%H%M%S"))
    os.makedirs(od, exist_ok=True)
    ckpt = os.path.join(od, "partial.jsonl")
    rows, done = [], set()
    if os.path.exists(ckpt):
        for line in open(ckpt):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(r)
            done.add((r["p_cal"], r["p_eval"], r["rep"]))
        print(f"  resuming: {len(done)} replicates already present")

    t0 = time.time()
    todo = [t for t in tasks if (t[1], t[2], t[3]) not in done]
    batch = max(args.workers, args.recycle * args.workers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(ckpt, "a") as fh:
            for b0 in range(0, len(todo), batch):
                chunk = todo[b0:b0 + batch]
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for r in ex.map(run_one, chunk, chunksize=1):
                        rows.append(r)
                        fh.write(json.dumps(r, default=str) + "\n")
                        fh.flush()
                el = (time.time() - t0) / 60
                frac = len(rows) / max(len(tasks), 1)
                eta = el / max(frac, 1e-9) - el
                print(f"  {len(rows)}/{len(tasks)}  {el:.1f} min"
                      f"   ETA {eta:.0f} min", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "replicates.csv"), index=False)
    nfail = int((df.status != "ok").sum())
    with open(os.path.join(od, "run.json"), "w") as fh:
        json.dump(dict(n=len(df), failures=nfail, reps=reps,
                       p_cals=p_cals, p_evals=p_evals, arms=list(ARMS),
                       n_train=args.n_train, n_cal=args.n_cal,
                       n_eval=args.n_eval,
                       gapcc_source=G.__source_path__,
                       runtime_min=(time.time() - t0) / 60), fh, indent=1)
    print(f"\n{len(df)} replicates, {nfail} failures, "
          f"{(time.time() - t0) / 60:.1f} min")
    print(f"results in {od}")
    analyse_results(os.path.join(od, "replicates.csv"))


if __name__ == "__main__":
    main()
