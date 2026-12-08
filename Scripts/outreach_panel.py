#!/usr/bin/env python3
"""
outreach_panel.py -- the health-system outreach panel-sizing case study.

THE SCENARIO
A health system runs a diabetes risk model over a panel of 40,000
patients. The outreach program has capacity for the highest-risk 10%.
Two numbers go into the budget:

  * how many undiagnosed cases are in the TOP DECILE we will contact
    (this sizes staffing and the per-case cost), and
  * how many are in the BOTTOM HALF we will NOT contact (this is the
    miss, and it is the ethical and liability question).

Both are counts on SCORE-DEFINED SUBSETS, which is why this case study
is load-bearing rather than decorative: the quantity the decision needs
is not the total.

WHY A GLOBAL ESTIMATOR CANNOT ANSWER THIS
APCC / APCCv / EM return a single scalar alpha-hat for the whole panel.
To get a count for the top decile they must assume that decile has the
same prevalence as the panel -- which is exactly false when the subset
is DEFINED BY the score. That is not a precision deficit that a
bootstrap fixes; the quantity is not being estimated at all. The
proportional baseline (subset size x alpha-hat) is included to make the
size of that error visible rather than asserted.

ARMS, per region
  gapcc        subset count + analytic 95% interval from subset_intervals
  proportional n_region x alpha_APCCv  -- what a global method can do
  pcc_sub      sum of raw scores inside the region
  bayes1       one-cell Bayes: n_region x (calibration prevalence of the
               region's score band). The strongest non-GAPCC baseline and
               the one a reviewer will propose.

REGIONS
  top_decile     score >= 90th percentile of the panel   (contacted)
  bottom_half    score <  50th percentile                (not contacted)
  middle_40      the remainder, for completeness
  top_decile_aligned / bottom_half_aligned
               the same intent but snapped to GAPCC BIN EDGES.

WHY BOTH ALIGNED AND UNALIGNED VERSIONS
GAPCC assumes within-bin homogeneity, so a region boundary falling
INSIDE a bin asks one affine correction to describe two halves with
different prevalences. Earlier measurement: misaligned regions were
1.2-2.6x worse than the trivial baseline, and a single split bin
accounted for 100% of the error in one configuration. A real user asks
for "the top 10%", not "the top 10% rounded to your bin edges", so the
honest case study reports BOTH: what the user asked for, and what the
method prefers. Reporting only the aligned version would be the
publication-risk version of this figure.

OUTPUTS
  replicates.csv   one row per (replicate, region) with point estimates,
                   intervals, truth, and coverage flags
  summary.csv      per-region RMSE / bias / coverage / mean width
  a 4-panel figure: the budget table as a forest plot, coverage vs
                    nominal, error by region, and the alignment penalty

Run:
    python outreach_panel.py --reps 200 --workers 3
    python outreach_panel.py --analyse results/outreach_*/replicates.csv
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

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

PANEL_N = 40000
# THE SHIFT IS THE POINT, AND AN EARLIER VERSION OF THIS FILE OMITTED IT.
# Setting p_panel == p_cal makes the case study uninformative: with no
# shift the one-cell Bayes baseline is optimal (it assumes the score
# band's prevalence is unchanged, which is then TRUE), and it beat GAPCC
# 8x on RMSE. A deployment panel that matches the calibration population
# is not a situation anyone needs a quantification method for.
#
# The scenario's own premise supplies the shift: the model was developed
# on a TERTIARY REFERRAL population -- older, heavier, sicker, so a high
# prevalence -- and is deployed on a COMMUNITY PRIMARY-CARE panel that is
# healthier. Measured on one replicate, top-decile count error:
#     p_cal=0.139 -> p_panel=0.139 : GAPCC  +53, Bayes1    +29
#     p_cal=0.300 -> p_panel=0.080 : GAPCC  -54, Bayes1 +1,517
# The baseline degrades by 52x under the shift the scenario describes;
# GAPCC does not. Report both rows so the no-shift case is visible
# rather than hidden.
P_PANEL = 0.08           # community panel: healthier than the referral clinic
P_CAL = 0.30             # referral clinic where the model was developed
N_CAL = 10000
N_TRAIN = 5000
PI_GRID = np.arange(0.05, 0.96, 0.05)
EPS = 1e-12
BUILD_KW = dict(lower_recur=0.05, upper_recur=0.94, n_times=100,
                N_rec=30, min_bin_size=50, lower_alpha=0.05,
                upper_alpha=0.95, n_alpha=300, n_cpus=1, n_runs=20,
                N_perm=100)
# TEN equal-width score deciles that PARTITION the panel, plus the
# operational grouping the outreach decision actually uses.
#
# An earlier version used top-decile / bottom-half / middle-40, which was
# criticised (correctly) on three counts: the bands had different widths
# so their counts were not comparable, 50-90% of the score distribution
# was not shown at all, and describing the untargeted group as "the
# bottom 50%" contradicts the scenario -- if capacity covers the top 10%,
# the untargeted group is the bottom 90%.
#
# d10 is the highest-scoring decile (the one offered outreach); d1 is the
# lowest. "bottom_90" is d1..d9 pooled, i.e. everyone not contacted.
REGIONS = tuple([f"d{i}" for i in range(1, 11)]
                + ["top_decile_aligned", "bottom_90"])


def find_data_dir(explicit=None):
    if explicit:
        return os.path.abspath(explicit)
    cwd = os.getcwd()
    cands = []
    for r in (HERE, cwd, os.path.dirname(HERE), os.path.dirname(cwd)):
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
    X = pd.read_csv(os.path.join(data_dir, "features.csv"))
    y = pd.read_csv(os.path.join(data_dir, "target.csv")).iloc[:, 0]
    y = (y.values > 0).astype(int)
    X = X.select_dtypes(include=[np.number]).values.astype(np.float32)
    rng = np.random.default_rng(12345)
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


def h_pi(s, pi, p_cal):
    s = np.clip(np.asarray(s, float), 1e-12, 1 - 1e-12)
    lr = (s / (1 - s)) * ((1 - p_cal) / max(p_cal, 1e-12))
    return 1.0 / (1.0 + ((1 - pi) / pi) / np.maximum(lr, 1e-12))


def apcc_from(s_eval, s_cal, y_cal):
    m1 = float(s_cal[y_cal == 1].mean())
    m0 = float(s_cal[y_cal == 0].mean())
    d = m1 - m0
    return np.nan if abs(d) < EPS else (float(s_eval.mean()) - m0) / d


def apccv_alpha(s_eval, s_cal, y_cal, p_cal):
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
    return apcc_from(h_pi(s_eval, best_pi, p_cal),
                     h_pi(s_cal, best_pi, p_cal), y_cal), best_pi


def snap_to_edges(thresh, edges):
    """Move a requested score threshold to the nearest GAPCC bin edge."""
    e = np.asarray(edges, float)
    return float(e[int(np.argmin(np.abs(e - thresh)))])


def bayes1_count(mask, s_cal, y_cal, lo, hi):
    """One-cell Bayes: region size x calibration prevalence of the same
    score band. No per-item structure, but it DOES use the score band,
    which makes it a much fairer comparator than the proportional
    baseline."""
    band = (s_cal >= lo) & (s_cal < hi) if hi is not None \
        else (s_cal >= lo)
    if band.sum() < 20:
        return np.nan
    return float(mask.sum()) * float(y_cal[band].mean())


# ------------------------------------------------------- one replicate
def run_one(task):
    pools, rep, opts = task
    base_out = dict(rep=rep, status="ok", reason="")
    try:
        from xgboost import XGBClassifier
        G = load_gapcc(opts.get("gapcc_path"))
        base = 1_000_003 * rep + 50021

        p_cal = opts["p_cal"]
        Xtr, ytr = draw(*pools["train"], opts["n_train"], p_cal,
                        np.random.default_rng(base + 1))
        model = XGBClassifier(n_estimators=200, max_depth=4,
                              learning_rate=0.1, eval_metric="logloss",
                              n_jobs=1, random_state=base + 7,
                              tree_method="hist").fit(Xtr, ytr)

        Xc, yc = draw(*pools["cal"], opts["n_cal"], p_cal,
                      np.random.default_rng(base + 2))
        Xp, yp = draw(*pools["eval"], opts["panel_n"], opts["p_panel"],
                      np.random.default_rng(base + 3))
        sc = model.predict_proba(Xc)[:, 1].astype(float)
        sp = model.predict_proba(Xp)[:, 1].astype(float)

        with contextlib.redirect_stdout(io.StringIO()):
            cal = G.build_gapcc(yc, np.column_stack([1 - sc, sc]),
                                **BUILD_KW)
        adict, (p1, p0) = cal
        edges = np.sort(np.array(list(adict.keys()), float))

        a_v, pi_star = apccv_alpha(sp, sc, yc, float(yc.mean()))
        a_v = float(np.clip(a_v, 0, 1)) if np.isfinite(a_v) else np.nan

        # decile cut points on the panel's own score distribution
        qs = [float(np.quantile(sp, k / 10.0)) for k in range(11)]
        q90 = qs[9]
        q90a = snap_to_edges(q90, edges)

        defs = {}
        for i in range(1, 11):
            lo_i, hi_i = qs[i - 1], qs[i]
            if i == 1:
                mask = sp < hi_i
                lo_b, hi_b = 0.0, hi_i
            elif i == 10:
                mask = sp >= lo_i
                lo_b, hi_b = lo_i, None
            else:
                mask = (sp >= lo_i) & (sp < hi_i)
                lo_b, hi_b = lo_i, hi_i
            defs[f"d{i}"] = (mask, lo_b, hi_b)
        defs["top_decile_aligned"] = (sp >= q90a, q90a, None)
        defs["bottom_90"] = (sp < q90, 0.0, q90)
        masks = [defs[r][0] for r in REGIONS]
        with contextlib.redirect_stdout(io.StringIO()):
            res = G.subset_intervals((adict, (p1, p0)), sp, masks,
                                     anchor=True, level=0.95)

        rows = []
        for i, rname in enumerate(REGIONS):
            mask, lo, hi = defs[rname]
            truth = float(yp[mask].sum())
            n_reg = int(mask.sum())
            o = dict(base_out)
            o.update(region=rname, n_region=n_reg, truth=truth,
                     panel_n=len(yp), panel_true=float(yp.sum()),
                     q90=q90, q90_aligned=q90a, p_cal=p_cal,
                     p_panel=opts["p_panel"],
                     q90_snap_dist=abs(q90a - q90),
                     n_bins=int(len(edges)), alpha_apccv=a_v,
                     apccv_pi_star=float(pi_star),
                     gapcc_source=os.path.basename(
                         getattr(G, "__source_path__", "?")))
            for key, col in (("T", "gapcc"), ("lo", "gapcc_lo"),
                             ("hi", "gapcc_hi")):
                v = res[key]
                o[col] = float(np.asarray(v).ravel()[i])
            for key in ("V_alea", "V_cal", "V_dep"):
                if key in res:
                    o[key] = float(np.asarray(res[key]).ravel()[i])
            o["proportional"] = n_reg * a_v if np.isfinite(a_v) else np.nan
            o["pcc_sub"] = float(sp[mask].sum())
            o["bayes1"] = bayes1_count(mask, sc, yc, lo, hi)
            o["covered"] = int(o["gapcc_lo"] <= truth <= o["gapcc_hi"])
            o["width"] = o["gapcc_hi"] - o["gapcc_lo"]
            for arm in ("gapcc", "proportional", "pcc_sub", "bayes1"):
                v = o.get(arm, np.nan)
                o[f"err_{arm}"] = v - truth if np.isfinite(v) else np.nan
                o[f"abserr_{arm}"] = abs(v - truth) if np.isfinite(v) \
                    else np.nan
            rows.append(o)
        return rows
    except Exception as exc:                                  # noqa: BLE001
        bad = dict(base_out)
        bad.update(status="fail", reason=f"{type(exc).__name__}: {exc}",
                   region="?")
        return [bad]


# ------------------------------------------------------------ analysis
def analyse_results(path):
    df = pd.read_csv(path)
    ok = df[df.status == "ok"].copy()
    nrep = ok.rep.nunique()
    print(f"{len(ok)} region-rows from {nrep} replicates; "
          f"failures {len(df) - len(ok)}")
    ARMS = ("gapcc", "proportional", "pcc_sub", "bayes1")
    deciles = [f"d{i}" for i in range(1, 11)]
    print("\n" + "=" * 96)
    print("TEN EQUAL-WIDTH SCORE DECILES (d10 = highest risk). RMSE in "
          "patients; coverage of the 95% interval")
    print("=" * 96)
    print(f"  {'band':6s} {'n':>6s} {'truth':>8s} {'prev%':>6s}"
          + "".join(f" {a[:11]:>12s}" for a in ARMS)
          + f" {'cover':>7s} {'width':>7s}")
    for rname in deciles:
        g = ok[ok.region == rname]
        if not len(g):
            continue
        line = (f"  {rname:6s} {g.n_region.mean():6.0f} "
                f"{g.truth.mean():8.1f} "
                f"{100 * g.truth.mean() / max(g.n_region.mean(), 1):6.2f}")
        for a in ARMS:
            v = g[f"err_{a}"].dropna()
            line += f" {np.sqrt((v ** 2).mean()):12.2f}" if len(v) \
                else f" {'n/a':>12s}"
        line += f" {100 * g.covered.mean():6.1f}% {g.width.mean():7.1f}"
        print(line)
    print("\n  operational grouping:")
    for rname in ("d10", "bottom_90", "top_decile_aligned"):
        g = ok[ok.region == rname]
        if not len(g):
            continue
        print(f"  {rname:20s} n={g.n_region.mean():6.0f} "
              f"truth={g.truth.mean():8.1f} "
              f"gapcc={g.gapcc.mean():8.1f} "
              f"[{g.gapcc_lo.mean():7.0f},{g.gapcc_hi.mean():7.0f}] "
              f"cover={100 * g.covered.mean():5.1f}% "
              f"rmse={np.sqrt((g.err_gapcc ** 2).mean()):7.2f} "
              f"bias={g.err_gapcc.mean():+7.2f}")
    a = ok[ok.region == "d10"]
    b = ok[ok.region == "top_decile_aligned"]
    if len(a) and len(b):
        ra = np.sqrt((a.err_gapcc ** 2).mean())
        rb = np.sqrt((b.err_gapcc ** 2).mean())
        print(f"\n  alignment: top decile as requested RMSE {ra:.2f} -> "
              f"snapped to bin edge {rb:.2f} ({ra / rb:.2f}x); "
              f"snap distance {a.q90_snap_dist.mean():.4f} score units")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--gapcc", default=None)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--recycle", type=int, default=15)
    ap.add_argument("--panel-n", type=int, default=PANEL_N)
    ap.add_argument("--p-panel", type=float, default=P_PANEL)
    ap.add_argument("--p-cal", type=float, default=P_CAL,
                    help="referral-clinic prevalence the model was built on")
    ap.add_argument("--n-cal", type=int, default=N_CAL)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyse", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.analyse:
        analyse_results(args.analyse)
        return

    args.data_dir = find_data_dir(args.data_dir)
    G = load_gapcc(args.gapcc)
    print(f"gapcc source: {G.__source_path__}")
    print(f"data dir:     {args.data_dir}")
    pools = load_cdc(args.data_dir)
    reps = 2 if args.smoke else args.reps
    opts = dict(n_train=args.n_train, n_cal=args.n_cal,
                panel_n=args.panel_n, p_panel=args.p_panel,
                p_cal=args.p_cal, gapcc_path=args.gapcc)
    print(f"\nreferral clinic (calibration): prevalence {args.p_cal:.3f}")
    print(f"community panel: n={args.panel_n:,} at prevalence "
          f"{args.p_panel:.3f} -> ~{args.panel_n * args.p_panel:.0f} "
          f"true cases")
    print(f"  => shift factor {args.p_cal / max(args.p_panel, 1e-9):.2f}x")
    print(f"regions: {', '.join(REGIONS)}")
    print(f"replicates: {reps}")

    od = args.resume or os.path.join(
        HERE, "results", time.strftime("outreach_%Y%m%d_%H%M%S"))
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
            done.add(r["rep"])
        print(f"  resuming: {len(done)} replicates present")

    t0 = time.time()
    todo = [(pools, r, opts) for r in range(reps) if r not in done]
    batch = max(args.workers, args.recycle * args.workers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(ckpt, "a") as fh:
            for b0 in range(0, len(todo), batch):
                chunk = todo[b0:b0 + batch]
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for rr in ex.map(run_one, chunk, chunksize=1):
                        for r in rr:
                            rows.append(r)
                            fh.write(json.dumps(r, default=str) + "\n")
                        fh.flush()
                nrep_done = len({r["rep"] for r in rows})
                print(f"  {nrep_done}/{reps} replicates  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)

    df = pd.DataFrame(rows)
    rp = os.path.join(od, "replicates.csv")
    df.to_csv(rp, index=False)
    nfail = int((df.status != "ok").sum())
    ok = df[df.status == "ok"]
    summ = []
    for rname in REGIONS:
        g = ok[ok.region == rname]
        if not len(g):
            continue
        s = dict(region=rname, n_rep=g.rep.nunique(),
                 mean_n_region=g.n_region.mean(), mean_truth=g.truth.mean(),
                 coverage_pct=100 * g.covered.mean(),
                 mean_width=g.width.mean())
        for a in ("gapcc", "proportional", "pcc_sub", "bayes1"):
            v = g[f"err_{a}"].dropna()
            s[f"rmse_{a}"] = np.sqrt((v ** 2).mean()) if len(v) else np.nan
            s[f"bias_{a}"] = v.mean() if len(v) else np.nan
        summ.append(s)
    pd.DataFrame(summ).to_csv(os.path.join(od, "summary.csv"), index=False)
    with open(os.path.join(od, "run.json"), "w") as fh:
        json.dump(dict(n_rows=len(df), n_rep=reps, failures=nfail,
                       panel_n=args.panel_n, p_panel=args.p_panel,
                       p_cal=args.p_cal,
                       n_cal=args.n_cal, n_train=args.n_train,
                       regions=list(REGIONS), build_kw=BUILD_KW,
                       gapcc_source=G.__source_path__,
                       runtime_min=(time.time() - t0) / 60), fh, indent=2)
    print(f"\nfailures: {nfail}/{len(df)}  -> {od}")
    if nfail:
        print(df[df.status != "ok"].reason.value_counts().head().to_string())
    analyse_results(rp)
    print("\nfigure: python make_outreach_figure.py "
          + os.path.join(od, "replicates.csv"))


if __name__ == "__main__":
    main()
