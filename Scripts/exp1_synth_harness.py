#!/usr/bin/env python
"""Experiment 1 (synthetic Gaussians): count recovery and interval calibration.

Replaces the Experiment 1 currently in the manuscript, whose conclusion
("use the Poisson rather than the Poisson-Binomial") recommends a count
distribution the current gapcc.py no longer uses.  The Methods section and
subset_intervals() both use a NEGATIVE BINOMIAL built on the full variance
decomposition; the old experiment never tested it.

What this measures, per replicate
---------------------------------
A. Point recovery of the population count on data with known ground truth.

B. Coverage of the population-count interval under THREE interval models,
   all built from the same point estimate so the comparison is paired:

     poisbin   Var = sum q_i (1 - q_i)            (aleatoric only)
     pois      Var = sum q_i                      (aleatoric, Poisson approx)
     nbinom    Var = V_alea + V_cal + V_dep       (what the Methods derives)

   The first two are the manuscript's old candidates and account only for
   Bernoulli sampling at fixed q_i.  The third adds calibration and
   deployment estimation error via the delta method.

C. Coverage of SUBSET intervals on score-defined subsets, with the subset
   truth known exactly.  This is the paper's actual contribution and the
   synthetic setting is the only place it can be checked against exact
   ground truth.  Subsets are score quintiles of the deployment set.

Design
------
  5 calibration prevalences x 6 deployment prevalences = 30 cells.
  --reps per cell (default 200; the manuscript's old run used 60, whose
  coverage standard error of ~6 pp cannot distinguish 92% from nominal).

Interval construction
---------------------
For poisbin and pois a central interval is taken from the matching discrete
distribution (Poisson-Binomial is approximated by a normal on its own
variance, which is what a central +-1.96 sd interval does and is how the
manuscript's old experiment formed it).  For nbinom the harness reuses
gapcc.subset_intervals(), i.e. the shipped code path, rather than
reimplementing it.

Usage
-----
  python preflight_exp1.py
  python exp1_synth_harness.py --smoke --workers 8
  caffeinate -i python exp1_synth_harness.py --workers 8

Resume after an interruption (nothing already done is recomputed):
  python exp1_synth_harness.py --workers 8 --resume results/<dir>

Reanalyse an existing run without recomputing:
  python exp1_synth_harness.py --analyse results/<dir>/replicates.csv
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm, nbinom, poisson

VERSION = "2026-12-08a"
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- design
CAL_PREVS = (0.10, 0.30, 0.50, 0.70, 0.90)
DEP_PREVS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75)
N_TRAIN = 10_000
N_CAL = 20_000       # matches the manuscript's "test set of 20,000"
N_DEP = 10_000       # matches the manuscript's "10,000 further samples"
N_QUANTILE_SUBSETS = 5
LEVEL = 0.95

# build_gapcc settings, matched to the Experiment 2 harness so the two runs
# are comparable.  n_cpus=1 is essential: build_gapcc would otherwise spawn
# its own workers inside each pool worker and oversubscribe the machine.
BUILD_KW = dict(lower_recur=0.05, upper_recur=0.94, n_times=100,
                N_rec=30, min_bin_size=50, lower_alpha=0.05,
                upper_alpha=0.95, n_alpha=300, n_cpus=1, n_runs=20,
                N_perm=100)

# Gaussian generator, exactly as the manuscript describes it:
# five dimensions, covariance proportional to the identity; the positive class
# has unit variance centred a distance of one from the origin, the negative
# class variance three centred at the origin.
DIM = 5
MU1_DIST = 1.0
SD1 = 1.0
SD0 = np.sqrt(3.0)

_G = None            # gapcc module, one per worker


# ------------------------------------------------------------ gapcc load
def load_gapcc(path=None):
    cands = [path] if path else []
    cands += [os.path.join(HERE, "gapcc.py"),
              os.path.join(os.getcwd(), "gapcc.py"),
              os.path.join(os.path.dirname(HERE), "gapcc.py")]
    for c in cands:
        if c and os.path.exists(c):
            spec = importlib.util.spec_from_file_location("gapcc_h",
                                                          os.path.abspath(c))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.__gapcc_path__ = os.path.abspath(c)
            return mod
    raise FileNotFoundError(
        "gapcc.py not found. Looked in:\n  "
        + "\n  ".join(os.path.abspath(c) for c in cands if c)
        + "\nPass --gapcc /full/path/to/gapcc.py")


# ------------------------------------------------------------- the data
def draw_gaussian(n, prevalence, rng):
    """n five-dimensional points at the given class prevalence.

    Returns (X, y).  The number of positives is binomial, not fixed, so the
    deployment prevalence is itself random -- which is the realistic case and
    is what the count estimate has to recover.
    """
    n1 = int(rng.binomial(n, prevalence))
    n0 = n - n1
    mu1 = np.full(DIM, MU1_DIST / np.sqrt(DIM))      # distance 1 from origin
    X1 = rng.normal(mu1, SD1, size=(n1, DIM))
    X0 = rng.normal(0.0, SD0, size=(n0, DIM))
    X = np.vstack([X1, X0])
    y = np.concatenate([np.ones(n1, int), np.zeros(n0, int)])
    order = rng.permutation(n)
    return X[order], y[order]


# -------------------------------------------------------- interval models
def interval_poisbin(q, level=LEVEL):
    """Central interval from the Poisson-Binomial variance, normal approx."""
    mean = float(q.sum())
    var = float((q * (1.0 - q)).sum())
    zc = norm.ppf(0.5 + level / 2.0)
    half = zc * np.sqrt(max(var, 0.0))
    return mean, max(0.0, mean - half), mean + half, np.sqrt(max(var, 0.0))


def interval_pois(q, level=LEVEL):
    """Central interval from the Poisson model: variance equals the mean."""
    mean = float(q.sum())
    lo = float(poisson.ppf(0.5 - level / 2.0, max(mean, 1e-12)))
    hi = float(poisson.ppf(0.5 + level / 2.0, max(mean, 1e-12)))
    return mean, lo, hi, np.sqrt(max(mean, 0.0))


def interval_from_variance(mean, var, level=LEVEL):
    """Negative binomial when overdispersed, normal otherwise.

    This mirrors what gapcc.subset_intervals does, and is used only for the
    *decomposed-variance* arm when subset_intervals is not being called
    directly.
    """
    mean = float(mean)
    var = float(var)
    if mean <= 0:
        return mean, 0.0, 0.0, np.sqrt(max(var, 0.0))
    if var > mean:
        r = mean * mean / (var - mean)
        p = r / (r + mean)
        return (mean, float(nbinom.ppf(0.5 - level / 2.0, r, p)),
                float(nbinom.ppf(0.5 + level / 2.0, r, p)), np.sqrt(var))
    zc = norm.ppf(0.5 + level / 2.0)
    half = zc * np.sqrt(max(var, 0.0))
    return mean, max(0.0, mean - half), mean + half, np.sqrt(max(var, 0.0))


# ------------------------------------------------------------ one replicate
def one_rep(task):
    """One replicate of one cell.  Returns a flat dict, or an error record."""
    global _G
    (rep, p_cal, p_dep, seed, gapcc_path) = task
    if _G is None:
        _G = load_gapcc(gapcc_path)
    rng = np.random.default_rng(seed)
    rec = {"rep": rep, "p_cal": p_cal, "p_dep": p_dep, "seed": seed}

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier

        # --- train, calibrate, deploy; all three drawn independently -----
        Xtr, ytr = draw_gaussian(N_TRAIN, p_cal, rng)
        if ytr.sum() < 2 or (1 - ytr).sum() < 2:
            raise ValueError("degenerate training draw")
        # XGBoost in the manuscript; HistGradientBoosting is the sklearn
        # equivalent and avoids a second dependency.  Either is a
        # log-loss-trained tree ensemble with no tuning, which is what the
        # experiment specifies.
        clf = HistGradientBoostingClassifier(
            max_iter=100, random_state=int(seed) % (2**31))
        clf.fit(Xtr, ytr)

        Xcal, ycal = draw_gaussian(N_CAL, p_cal, rng)
        Xdep, ydep = draw_gaussian(N_DEP, p_dep, rng)
        s_cal = clf.predict_proba(Xcal)[:, 1].astype(float)
        s_dep = clf.predict_proba(Xdep)[:, 1].astype(float)
        # gapcc.build_gapcc / adjust_probabilities take the full two-column
        # predict_proba matrix, not the positive-class column alone.
        P_cal = np.column_stack([1.0 - s_cal, s_cal])
        P_dep = np.column_stack([1.0 - s_dep, s_dep])

        truth = int(ydep.sum())
        rec["truth"] = truth
        rec["p_dep_realized"] = truth / N_DEP
        rec["auc_dep"] = float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"])
            .roc_auc_score(ydep, s_dep)) if 0 < truth < N_DEP else np.nan

        # --- build the correction on the calibration set ------------------
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            out = _G.build_gapcc(ycal, P_cal, **BUILD_KW)
        rec["build_s"] = time.time() - t0
        alpha_dict = out[0]
        rec["n_bins"] = len(alpha_dict)

        # --- point estimate: the shipped default (anchored, APCCv) --------
        with contextlib.redirect_stdout(io.StringIO()):
            q = _G.adjust_probabilities(P_dep, out, verbose=False,
                                        global_est="apccv", anchor=True,
                                        return_CI=False)
        # adjust_probabilities returns an (N, 2) matrix of class
        # probabilities; column 1 is P(Y=1).  Flattening it instead would
        # double-count and inflate the estimate by roughly 5x.
        q = np.asarray(q, float)
        if q.ndim == 2:
            if q.shape[1] != 2:
                raise ValueError(f"unexpected q shape {q.shape}")
            q = q[:, 1]
        q = q.ravel()
        if q.shape[0] != N_DEP:
            raise ValueError(f"q has {q.shape[0]} rows, expected {N_DEP}")
        info = {}
        rec["est"] = float(q.sum())
        rec["err"] = rec["est"] - truth
        rec["abs_err"] = abs(rec["err"])
        rec["method"] = str(info.get("method", ""))
        rec["fallback_reason"] = str(info.get("fallback_reason", ""))
        # the structural claim the manuscript makes: q_i in [0,1]
        rec["q_min"] = float(q.min())
        rec["q_max"] = float(q.max())
        rec["q_out_of_range"] = int((q < 0).sum() + (q > 1).sum())

        # --- A. population interval, three models ------------------------
        # poisbin and pois use only the aleatoric term, as the old
        # experiment did.
        for name, fn in (("poisbin", interval_poisbin), ("pois", interval_pois)):
            mean, lo, hi, sd = fn(q, LEVEL)
            rec[f"{name}_lo"], rec[f"{name}_hi"] = lo, hi
            rec[f"{name}_sd"] = sd
            rec[f"{name}_cov"] = int(lo <= truth <= hi)
            rec[f"{name}_width"] = hi - lo
            rec[f"{name}_std_err"] = (rec["err"] / sd) if sd > 0 else np.nan

        # nbinom: call the shipped code path on the whole deployment set
        full = np.ones(N_DEP, bool)
        with contextlib.redirect_stdout(io.StringIO()):
            si = _G.subset_intervals(out, s_dep, [full], anchor=True,
                                     level=LEVEL, global_est="apccv")
        T = float(np.ravel(si["T"])[0])
        lo = float(np.ravel(si["lo"])[0])
        hi = float(np.ravel(si["hi"])[0])
        sd = float(np.ravel(si["sd"])[0])
        rec["nbinom_T"] = T
        rec["nbinom_lo"], rec["nbinom_hi"] = lo, hi
        rec["nbinom_sd"] = sd
        rec["nbinom_cov"] = int(lo <= truth <= hi)
        rec["nbinom_width"] = hi - lo
        rec["nbinom_std_err"] = ((T - truth) / sd) if sd > 0 else np.nan
        for comp in ("V_alea", "V_cal", "V_dep"):
            if comp in si:
                rec[comp] = float(np.ravel(si[comp])[0])
        # consistency: the anchored point estimate and subset_intervals' T
        # should agree on the full set
        rec["T_minus_est"] = T - rec["est"]

        # --- B. subset intervals on score quintiles ----------------------
        # Quintiles of the DEPLOYMENT score distribution: they partition the
        # deployment set exactly, so subset truths sum to the population
        # truth and subset estimates sum to the anchored total.
        edges = np.quantile(s_dep, np.linspace(0, 1, N_QUANTILE_SUBSETS + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        masks, sub_truth = [], []
        for k in range(N_QUANTILE_SUBSETS):
            m = (s_dep >= edges[k]) & (s_dep < edges[k + 1])
            masks.append(m)
            sub_truth.append(int(ydep[m].sum()))
        with contextlib.redirect_stdout(io.StringIO()):
            ssi = _G.subset_intervals(out, s_dep, masks, anchor=True,
                                      level=LEVEL, global_est="apccv")
        Ts = np.ravel(np.asarray(ssi["T"], float))
        los = np.ravel(np.asarray(ssi["lo"], float))
        his = np.ravel(np.asarray(ssi["hi"], float))
        sds = np.ravel(np.asarray(ssi["sd"], float))
        for k in range(N_QUANTILE_SUBSETS):
            tk = sub_truth[k]
            rec[f"q{k+1}_truth"] = tk
            rec[f"q{k+1}_n"] = int(masks[k].sum())
            rec[f"q{k+1}_est"] = float(Ts[k])
            rec[f"q{k+1}_err"] = float(Ts[k]) - tk
            rec[f"q{k+1}_lo"], rec[f"q{k+1}_hi"] = float(los[k]), float(his[k])
            rec[f"q{k+1}_sd"] = float(sds[k])
            rec[f"q{k+1}_cov"] = int(los[k] <= tk <= his[k])
            rec[f"q{k+1}_width"] = float(his[k] - los[k])
            rec[f"q{k+1}_miss_low"] = int(tk < los[k])
            rec[f"q{k+1}_miss_high"] = int(tk > his[k])
        # the partition identity: subset estimates should sum to the total
        rec["subset_sum_minus_T"] = float(Ts.sum()) - T
        rec["subset_truth_sum"] = int(sum(sub_truth))

        rec["ok"] = 1
        rec["error"] = ""
    except Exception as exc:                                  # noqa: BLE001
        rec["ok"] = 0
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


# ------------------------------------------------------------------ driver
def build_tasks(reps, gapcc_path, master_seed=20261208):
    ss = np.random.SeedSequence(master_seed)
    children = ss.spawn(len(CAL_PREVS) * len(DEP_PREVS) * reps)
    tasks, n = [], 0
    for p_cal in CAL_PREVS:
        for p_dep in DEP_PREVS:
            for rep in range(reps):
                seed = int(children[n].generate_state(1, dtype=np.uint32)[0])
                tasks.append((rep, p_cal, p_dep, seed, gapcc_path))
                n += 1
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--gapcc", default=None)
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    ap.add_argument("--smoke", action="store_true",
                    help="4 cells x 2 reps, to prove the path works")
    ap.add_argument("--resume", default=None, metavar="RESULTS_DIR")
    ap.add_argument("--analyse", default=None, metavar="REPLICATES_CSV")
    args = ap.parse_args()

    if args.analyse:
        analyse(pd.read_csv(args.analyse))
        return

    g = load_gapcc(args.gapcc)
    gpath = g.__gapcc_path__
    gmd5 = hashlib.md5(open(gpath, "rb").read()).hexdigest()
    print(f"exp1 synthetic harness {VERSION}")
    print(f"gapcc.py : {gpath}\n           md5={gmd5}")

    reps = 2 if args.smoke else args.reps
    tasks = build_tasks(reps, gpath)
    if args.smoke:
        keep = {(0.10, 0.01), (0.10, 0.50), (0.90, 0.01), (0.50, 0.25)}
        tasks = [t for t in tasks if (t[1], t[2]) in keep]

    # resume
    done, rundir = set(), args.resume
    if args.resume:
        pj = os.path.join(args.resume, "partial.jsonl")
        if os.path.exists(pj):
            with open(pj) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                        done.add((r["rep"], r["p_cal"], r["p_dep"]))
                    except Exception:                         # noqa: BLE001
                        pass
            print(f"resume: {len(done):,} replicates already done")
        tasks = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        rundir = os.path.join(args.outdir, f"exp1_{stamp}")
    os.makedirs(rundir, exist_ok=True)

    print(f"cells    : {len(CAL_PREVS)} cal x {len(DEP_PREVS)} dep = "
          f"{len(CAL_PREVS)*len(DEP_PREVS)}")
    print(f"reps     : {reps} per cell")
    print(f"to run   : {len(tasks):,} replicates on {args.workers} workers")
    print(f"sizes    : n_train={N_TRAIN:,} n_cal={N_CAL:,} n_dep={N_DEP:,}")
    print(f"outdir   : {rundir}\n")
    if not tasks:
        print("nothing to do")
        return

    t0 = time.time()
    rows, pj = [], os.path.join(rundir, "partial.jsonl")
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers, maxtasksperchild=40) as pool, open(pj, "a") as fh:
        for i, rec in enumerate(pool.imap_unordered(one_rep, tasks,
                                                    chunksize=1), 1):
            rows.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(tasks):
                el = (time.time() - t0) / 60
                rate = i / el if el > 0 else 0
                eta = (len(tasks) - i) / rate if rate > 0 else 0
                nfail = sum(1 for r in rows if not r.get("ok"))
                print(f"  {i:>6,}/{len(tasks):,}  {el:6.1f} min  "
                      f"{rate:5.1f}/min  eta {eta:5.1f} min  fails {nfail}",
                      flush=True)

    # merge any resumed rows
    if args.resume and os.path.exists(pj):
        allrows = []
        with open(pj) as fh:
            for line in fh:
                try:
                    allrows.append(json.loads(line))
                except Exception:                             # noqa: BLE001
                    pass
        rows = allrows

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rundir, "replicates.csv"), index=False)
    runtime = (time.time() - t0) / 60
    json.dump({"version": VERSION, "gapcc_path": gpath, "gapcc_md5": gmd5,
               "cal_prevs": list(CAL_PREVS), "dep_prevs": list(DEP_PREVS),
               "reps": reps, "n_train": N_TRAIN, "n_cal": N_CAL,
               "n_dep": N_DEP, "n_quantile_subsets": N_QUANTILE_SUBSETS,
               "level": LEVEL, "n": len(df), "runtime_min": runtime,
               "build_kw": {k: (v if not isinstance(v, tuple) else list(v))
                            for k, v in BUILD_KW.items()},
               "workers": args.workers,
               "generator": {"dim": DIM, "mu1_distance": MU1_DIST,
                             "sd1": SD1, "sd0": float(SD0)},
               "utc": datetime.now(timezone.utc).isoformat()},
              open(os.path.join(rundir, "run.json"), "w"), indent=1)
    print(f"\ndone in {runtime:.1f} min -> {rundir}")
    analyse(df, rundir)


# ----------------------------------------------------------------- analysis
def analyse(df, rundir=None):
    ok = df[df.get("ok", 1) == 1].copy()
    nfail = len(df) - len(ok)
    print("\n" + "=" * 74)
    print(f"EXPERIMENT 1 -- {len(ok):,} replicates ({nfail} failures)")
    print("=" * 74)
    if nfail:
        print("\nfailure modes:")
        print(df[df.get("ok", 1) == 0]["error"].value_counts().head(10)
              .to_string())
    if not len(ok):
        return

    # ---- 0. structural checks -------------------------------------------
    print("\n0. STRUCTURAL CHECKS")
    if "q_out_of_range" in ok:
        n_oor = int(ok["q_out_of_range"].sum())
        print(f"   q_i outside [0,1]        : {n_oor} of "
              f"{len(ok)*N_DEP:,} items  "
              f"(min {ok['q_min'].min():.6f}, max {ok['q_max'].max():.6f})")
        print("     -> the manuscript's structural claim "
              f"{'HOLDS' if n_oor == 0 else 'FAILS'}")
    if "T_minus_est" in ok:
        print(f"   |subset_intervals T - anchored sum| max: "
              f"{ok['T_minus_est'].abs().max():.3e}")
    if "subset_sum_minus_T" in ok:
        print(f"   |sum of quintile estimates - total|  max: "
              f"{ok['subset_sum_minus_T'].abs().max():.3e}")
        print("     -> the partition identity: quintile estimates sum to the "
              "anchored total")
    if "fallback_reason" in ok:
        fb = ok["fallback_reason"].fillna("").astype(str)
        nfb = int((fb.str.len() > 0).sum())
        print(f"   replicates with a fallback: {nfb}")
        if nfb:
            print(fb[fb.str.len() > 0].value_counts().head(5).to_string())
    if "n_bins" in ok:
        print(f"   bins per replicate: mean {ok['n_bins'].mean():.1f}, "
              f"range {int(ok['n_bins'].min())}-{int(ok['n_bins'].max())}")

    # ---- 1. point recovery ----------------------------------------------
    print("\n1. POINT RECOVERY of the population count")
    ok["rel_err"] = ok["err"] / ok["truth"].replace(0, np.nan)
    print(f"   mean signed error : {ok['err'].mean():+.1f} cases")
    print(f"   mean |error|      : {ok['abs_err'].mean():.1f} cases")
    print(f"   median rel. error : {ok['rel_err'].median():+.4%}")

    # ---- 2. THE HEADLINE: three interval models -------------------------
    print("\n2. POPULATION INTERVAL COVERAGE, three models (nominal "
          f"{LEVEL:.0%})")
    print("   poisbin = sum q(1-q)      aleatoric only  (old candidate)")
    print("   pois    = sum q           aleatoric only  (old recommendation)")
    print("   nbinom  = V_alea+V_cal+V_dep              (current Methods)")
    print()
    hdr = f"   {'model':9s} {'coverage':>9s} {'mean width':>11s} " \
          f"{'sd(std.err)':>12s} {'cells>=90%':>11s}"
    print(hdr)
    print("   " + "-" * (len(hdr) - 3))
    cov_by_cell = {}
    for name in ("poisbin", "pois", "nbinom"):
        c = f"{name}_cov"
        if c not in ok:
            continue
        g = ok.groupby(["p_cal", "p_dep"])[c].mean()
        cov_by_cell[name] = g
        se = ok[f"{name}_std_err"].replace([np.inf, -np.inf], np.nan)
        print(f"   {name:9s} {ok[c].mean():8.1%} "
              f"{ok[f'{name}_width'].mean():11.1f} "
              f"{se.std():12.2f} {int((g >= 0.90).sum()):>7d}/{len(g)}")
    print("\n   (sd of the standardized error should be 1.0 if the variance "
          "model is right)")

    if {"poisbin", "pois", "nbinom"} <= set(cov_by_cell):
        nb, po, pb = cov_by_cell["nbinom"], cov_by_cell["pois"], cov_by_cell["poisbin"]
        print(f"\n   nbinom beats pois    in {int((nb > po).sum())}/{len(nb)} cells")
        print(f"   nbinom beats poisbin in {int((nb > pb).sum())}/{len(nb)} cells")
        try:
            from scipy.stats import wilcoxon
            for other, lab in ((po, "pois"), (pb, "poisbin")):
                d = (nb - other).values
                if np.any(d != 0):
                    st, p = wilcoxon(d)
                    print(f"   Wilcoxon nbinom vs {lab:8s}: p = {p:.2e}")
        except Exception as exc:                              # noqa: BLE001
            print(f"   (wilcoxon unavailable: {exc})")

        print("\n   coverage by cell (rows = calibration prevalence):")
        for name in ("poisbin", "pois", "nbinom"):
            print(f"\n   -- {name} --")
            piv = ok.pivot_table(index="p_cal", columns="p_dep",
                                 values=f"{name}_cov", aggfunc="mean")
            print((piv * 100).round(1).to_string())

    # ---- 3. subset coverage ---------------------------------------------
    print("\n3. SUBSET INTERVAL COVERAGE on score quintiles (nominal "
          f"{LEVEL:.0%})")
    print("   Q1 = lowest-scoring fifth ... Q5 = highest-scoring fifth")
    print(f"\n   {'subset':7s} {'mean truth':>11s} {'mean est':>10s} "
          f"{'bias':>8s} {'coverage':>9s} {'width':>8s} {'miss lo':>8s} "
          f"{'miss hi':>8s}")
    for k in range(1, N_QUANTILE_SUBSETS + 1):
        if f"q{k}_cov" not in ok:
            continue
        t = ok[f"q{k}_truth"].mean()
        e = ok[f"q{k}_est"].mean()
        print(f"   Q{k:<6d} {t:11.1f} {e:10.1f} {e - t:+8.1f} "
              f"{ok[f'q{k}_cov'].mean():8.1%} {ok[f'q{k}_width'].mean():8.1f} "
              f"{ok[f'q{k}_miss_low'].mean():7.1%} "
              f"{ok[f'q{k}_miss_high'].mean():7.1%}")
    print("\n   -> coverage is expected to degrade where the expected count "
          "is small;\n      the manuscript currently recommends intervals "
          "only above ~100 cases.")

    # ---- 4. variance decomposition --------------------------------------
    if {"V_alea", "V_cal", "V_dep"} <= set(ok.columns):
        print("\n4. VARIANCE DECOMPOSITION of the population interval")
        tot = ok["V_alea"] + ok["V_cal"] + ok["V_dep"]
        for comp, lab in (("V_alea", "count noise"),
                          ("V_cal", "calibration"),
                          ("V_dep", "global estimate")):
            frac = (ok[comp] / tot.replace(0, np.nan)).mean()
            print(f"   {lab:17s} {frac:6.1%}")
        print("   -> this is the term the old Poisson/Poisson-Binomial "
              "intervals omit entirely")

    # ---- per-cell table --------------------------------------------------
    if rundir:
        aggs = {"truth": "mean", "est": "mean", "err": "mean",
                "abs_err": "mean", "n_bins": "mean"}
        for name in ("poisbin", "pois", "nbinom"):
            if f"{name}_cov" in ok:
                aggs[f"{name}_cov"] = "mean"
                aggs[f"{name}_width"] = "mean"
        for k in range(1, N_QUANTILE_SUBSETS + 1):
            if f"q{k}_cov" in ok:
                aggs[f"q{k}_cov"] = "mean"
                aggs[f"q{k}_err"] = "mean"
        cells = ok.groupby(["p_cal", "p_dep"]).agg(aggs)
        cells["n"] = ok.groupby(["p_cal", "p_dep"]).size()
        cells.to_csv(os.path.join(rundir, "cells.csv"))
        print(f"\nwrote {os.path.join(rundir, 'cells.csv')}")

    print("\n" + "=" * 74)
    print("WHAT TO SEND BACK: replicates.csv, cells.csv, run.json, and this "
          "console output.")
    print("=" * 74)


if __name__ == "__main__":
    main()
