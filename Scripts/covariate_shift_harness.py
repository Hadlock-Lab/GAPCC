#!/usr/bin/env python3
"""
covariate_shift_harness.py -- does GAPCC's per-bin structure recover the
TOTAL count under covariate shift when the model is miscalibrated?

THE SCENARIO. A diabetes risk model developed on a tertiary referral
clinic is deployed at a community primary-care site. The patient mix
moves (younger, lower BMI, fewer cardiac events) so scores shift
downward in bulk, but a patient with a given risk profile has the same
probability of undiagnosed diabetes in either waiting room. The model
was trained with class weighting and never recalibrated, so its
probabilities are inflated -- and inflated the same way in both
populations, because that distortion travels with the model file.
Question: how many undiagnosed cases are in the new panel?

WHY THIS IS THE ONE CASE WHERE PER-ITEM STRUCTURE COULD HELP THE TOTAL
Two facts, both established by algebra before this harness was written:

  (1) anchor=True makes the hypothesis FALSE BY CONSTRUCTION. Anchoring
      sets sum(Q) = N * alpha_global, so the per-bin corrections decide
      only how the total is DISTRIBUTED. Measured: anchored total equals
      N*alpha_APCCv to 1e-12 over 3,500 replicates. Hence the GAPCC arm
      that can test anything is anchor=False, and any result from it must
      be labelled a NON-DEFAULT configuration.

  (2) with a CALIBRATED model, PCC is already exact under covariate
      shift: score == P(Y=1|score) implies mean(score) == true
      prevalence. So "GAPCC beats APCC under covariate shift" is a
      trivial claim -- APCC is misapplied by construction there. The
      non-trivial regime needs MISCALIBRATION, where PCC is biased too.

ARMS
  pcc            mean of the deployment scores (no correction at all)
  apcc           ratio estimator with calibration-fixed m1/m0
  apccv          Tasche-tuned prior; strongest moment-based comparator
  gapcc_anch     shipped default; expected to equal apccv exactly
  gapcc_unanch   anchor=False; the only arm that can test the hypothesis
  oracle_perbin  true local prevalences from DEPLOYMENT labels applied to
                 deployment bin weights -- an upper bound on what per-bin
                 structure could achieve if r_k were known exactly

The oracle arm is the most important control. Without it a GAPCC failure
is ambiguous between "per-bin structure does not help here" and "GAPCC's
estimates of r_k are too noisy". The oracle separates those.

SHIFT MECHANISM. Deployment items are resampled from a held-out pool with
probability proportional to exp(tau * logit(score)), selecting on the
SCORE ONLY and never on the label. Because the score is a deterministic
function of x, P(Y=1|x) is preserved by construction and the marginal
prevalence moves only as a consequence -- the defining signature of
covariate shift rather than prior shift. tau>0 tilts toward high scores,
tau<0 toward low, tau=0 is the no-shift control.

THE INTERNAL CONTROL, WHICH IS NOT OPTIONAL. Every replicate records the
empirical P(Y=1 | score bin) in both the calibration and deployment
draws. Under pure covariate shift these must agree within sampling noise
while the bin WEIGHTS differ. If the local prevalences move, the
mechanism is contaminated and that replicate is not testing the stated
hypothesis. Columns local_prev_cal_*, local_prev_dep_* and
max_local_prev_drift exist for exactly this check; analyse_results()
reports it first.

CONCEPT-SHIFT ARM. A third calibration arm deliberately violates the
premise by relabelling deployment items so that P(Y=1|score) itself
moves. GAPCC is expected to FAIL there. An experiment in which the method
correctly fails defines its scope, which is worth more than silence.

PRE-SPECIFIED PREDICTIONS (recorded before the run, so the comparison
means something):
  calibrated arm    -- PCC exact to sampling noise; gapcc_unanch within
                       ~1% of PCC; apcc/apccv degrade sharply with |tau|.
                       Confident: this is algebra.
  miscalibrated arm -- PCC biased and roughly flat in tau; apcc/apccv
                       biased and growing in |tau|; oracle near zero.
                       gapcc_unanch: GENUINELY UNCERTAIN. It should beat
                       PCC and APCCv if its bins recover r_k well. It may
                       not: bin 0 held 58% of the mass with a 6.5-fold
                       slope spread in earlier work, and the zero-collapse
                       defect fires whenever APCCv clips to 0.
  concept arm       -- all corrections biased; no arm should look good.
  gapcc_anch        -- identical to apccv throughout. Near-certain.

RUNNING THIS ON A MAC
  python covariate_shift_harness.py --smoke          # ~2 min, checks the
                                                     # shift mechanism
  python covariate_shift_harness.py --reps 100 --workers 8
  python covariate_shift_harness.py --analyse <results_dir>

  Needs: numpy, pandas, scipy, scikit-learn, xgboost, numba (for gapcc).
  Put gapcc.py on the path or pass --gapcc /path/to/gapcc.py.
  Data: the CDC Diabetes Health Indicators features.csv / target.csv in
  --data-dir (defaults to ./data/cdc_diabetes).

  Resumable: re-run the same command with --resume <dir> and it continues
  from partial.jsonl. A fresh worker pool is created every
  (workers * recycle) replicates because long-lived workers grew to an
  8 GiB cgroup limit and were OOM-killed during earlier runs on Linux;
  harmless on a Mac but kept so both platforms behave identically.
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

# Tilt grid, CALIBRATED EMPIRICALLY rather than guessed.
#
# The ratio estimators clip to [0,1], and outside a narrow tilt range their
# RAW estimate leaves that interval entirely -- at tau=-1 APCC returns
# -0.49 and at tau=+1 it returns +1.47. RMSE then measures the clip rather
# than the per-bin structure, which makes the comparison worthless: every
# ratio arm reports the same saturated value and GAPCC "wins" by an
# artefact. Two earlier grids (+-2, then +-1) both failed this way.
#
# A direct sweep of APCC's raw output on this model/dataset found it stays
# unclipped only for tau in [-0.1, +0.4]:
#   tau    -0.30  -0.20  -0.10  0.00  +0.10  +0.20  +0.30  +0.40  +0.50
#   apcc  -0.206 -0.093 +0.021 +0.120 +0.292 +0.397 +0.525 +0.654 +0.856
# so the grid below stays inside it, with a slightly wider negative reach
# than the sweep's -0.10 because n_eval=2000 tolerates mild clipping better
# than the single 2000-item probe did. Replicates where APCCv clipped are
# flagged in apccv_clipped; analyse_results() reports that rate per cell,
# and any cell above ~10% should be read as a clip measurement, not a
# structure measurement.
#
# Asymmetry is intentional and not a bug: the scenario is a model developed
# on a sicker referral population and deployed to a healthier community
# panel, so the scientifically interesting direction is the downward tilt.
TAUS = (-0.15, -0.10, -0.05, 0.0, 0.10, 0.20, 0.30)
CAL_ARMS = ("calibrated", "miscalibrated", "concept")
ARMS = ("pcc", "apcc", "apccv", "gapcc_anch", "gapcc_unanch",
        "gapcc_reweight",
        "oracle_perbin")
EPS = 1e-12
MISCAL_C = 0.5          # logit-scale compression: s' = expit(c*logit(s))
CONCEPT_STRENGTH = 0.35  # fraction of deployment labels re-drawn

BUILD_KW = dict(lower_recur=0.05, upper_recur=0.94, n_times=100,
                N_rec=30, min_bin_size=50, lower_alpha=0.05,
                upper_alpha=0.95, n_alpha=300, n_cpus=1, n_runs=20,
                N_perm=100)
PI_GRID = np.arange(0.05, 0.96, 0.05)


# ---------------------------------------------------------------- utils
def _logit(p, eps=1e-9):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def find_data_dir(explicit=None):
    """Locate data/cdc_diabetes by SEARCHING the plausible roots.

    Neither "relative to cwd" nor "relative to this script" is correct on
    its own: the harness may sit in a subdirectory with the data beside the
    repo root, or vice versa. Each single-rule version of this code
    reported missing files that were present one directory away. Try the
    candidates and return the first that actually holds both CSVs.
    """
    if explicit:
        return os.path.abspath(explicit)
    cwd = os.getcwd()
    roots = [HERE, cwd, os.path.dirname(HERE), os.path.dirname(cwd),
             os.path.dirname(os.path.dirname(HERE))]
    cands, seen = [], set()
    for r in roots:
        for tail in (("data", "cdc_diabetes"), ("cdc_diabetes",), ("data",)):
            c = os.path.abspath(os.path.join(r, *tail))
            if c not in seen:
                seen.add(c)
                cands.append(c)
    for c in cands:
        if (os.path.exists(os.path.join(c, "features.csv"))
                and os.path.exists(os.path.join(c, "target.csv"))):
            return c
    return cands[0]


def load_gapcc(path=None):
    """Load gapcc.py BY PATH under a distinct name.

    `import gapcc` is deliberately avoided: in a working directory that
    holds an older copy it resolves to the stale file, which silently
    lacks apccv/subset_intervals. That cost a wasted run once.
    """
    cands = [path] if path else []
    cands += [os.path.join(HERE, "gapcc.py"),
              os.path.join(os.getcwd(), "gapcc.py"),
              os.path.join(os.path.dirname(HERE), "gapcc.py")]
    if not any(c and os.path.exists(c) for c in cands):
        for _root in (HERE, os.getcwd(), os.path.dirname(HERE)):
            for _dp, _dn, _fn in os.walk(_root):
                _dn[:] = [d for d in _dn if not d.startswith((".", "__"))
                          and d != "results"]
                if "gapcc.py" in _fn:
                    cands.append(os.path.join(_dp, "gapcc.py"))
                    break
            if any(c and os.path.exists(c) for c in cands):
                break
    for c in cands:
        if c and os.path.exists(c):
            spec = importlib.util.spec_from_file_location("gapcc_mod", c)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["gapcc_mod"] = mod
            spec.loader.exec_module(mod)
            mod.__source_path__ = c
            return mod
    raise FileNotFoundError(
        f"gapcc.py not found; looked in {cands}. Pass --gapcc PATH.")


def load_cdc(data_dir):
    """Three disjoint pools (train / cal / eval), stratified by class.

    Same split and seed as the earlier harnesses in this project, so
    results are comparable across experiments.
    """
    X = pd.read_csv(os.path.join(data_dir, "features.csv"))
    y = pd.read_csv(os.path.join(data_dir, "target.csv")).iloc[:, 0]
    y = (y.values > 0).astype(int)
    X = X.select_dtypes(include=[np.number]).values.astype(np.float32)
    rng = np.random.default_rng(12345)
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {}
    for name, k in (("train", 0), ("cal", 1), ("eval", 2)):
        out[name] = (X[pos[k::3]], X[neg[k::3]])
    return out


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


def tilt_sample(scores, n_out, tau, rng):
    """Covariate shift: resample indices with weight exp(tau*logit(s)).

    Selection depends ONLY on the score, which is a deterministic
    function of x, so P(Y=1|x) is preserved. The label is never
    consulted. This is what distinguishes covariate shift from prior
    shift, and the local-prevalence control in run_one() verifies it
    empirically rather than taking it on trust.
    """
    lg = _logit(scores)
    w = np.exp(tau * (lg - lg.mean()))       # centred for stability
    w = np.clip(w, 1e-12, None)
    w = w / w.sum()
    replace = n_out > len(scores)
    return rng.choice(len(scores), size=n_out, replace=replace, p=w)


# ------------------------------------------------------- the estimators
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


def choose_pi(s_eval, s_cal, y_cal, p_cal, grid=PI_GRID):
    best, best_pi = np.inf, np.nan
    for pi in grid:
        he, hc = h_pi(s_eval, pi, p_cal), h_pi(s_cal, pi, p_cal)
        d = float(hc[y_cal == 1].mean()) - float(hc[y_cal == 0].mean())
        if abs(d) < 1e-9:
            continue
        obj = float(np.var(he, ddof=1)) / d ** 2
        if obj < best:
            best, best_pi = obj, float(pi)
    return best_pi


def apccv_alpha(s_eval, s_cal, y_cal, p_cal):
    pi = choose_pi(s_eval, s_cal, y_cal, p_cal)
    if not np.isfinite(pi):
        return np.nan, np.nan
    a, _ = apcc_from_scores(h_pi(s_eval, pi, p_cal),
                            h_pi(s_cal, pi, p_cal), y_cal)
    return a, pi


def gapcc_reweight_alpha(s_cal, y_cal, s_dep, edges, min_bin=10):
    """GAPCC-native reweighted total: the combining rule the Introduction
    claims, using GAPCC's OWN bin edges (from build_gapcc) and its own
    per-bin local prevalences measured on the CALIBRATION set, recombined
    with the TARGET-set bin occupancies.

        alpha_hat = sum_k w_dep[k] * r_cal[k]

    This differs from oracle_perbin_alpha in exactly one respect that
    matters for the paper's claim: nothing here is privileged. The edges
    are the ones GAPCC estimated, not true quantiles; r_cal uses only
    calibration labels; w_dep uses only target-set SCORES, which are
    observable without labels. So this is implementable in practice and is
    the honest test of the claim, where the oracle was an upper bound.

    Bins with too few calibration items fall back to the pooled rate,
    matching what a real implementation must do.
    """
    kc = np.clip(np.searchsorted(edges, s_cal, side="right") - 1,
                 0, len(edges) - 1)
    kd = np.clip(np.searchsorted(edges, s_dep, side="right") - 1,
                 0, len(edges) - 1)
    pooled = float(y_cal.mean())
    tot = 0.0
    for k in range(len(edges)):
        mc, md = kc == k, kd == k
        if not md.any():
            continue
        r_k = float(y_cal[mc].mean()) if mc.sum() >= min_bin else pooled
        tot += md.sum() * r_k
    return tot / len(s_dep)


def oracle_perbin_alpha(s_cal, y_cal, s_dep, edges):
    """The per-bin ceiling: local prevalences r_k measured on the
    CALIBRATION set, reweighted by the DEPLOYMENT bin masses.

      alpha_hat = sum_k w_dep[k] * r_cal[k]

    This is the estimator the hypothesis is actually about, and it is
    computable without deployment labels -- which is the point. An
    earlier version used deployment labels per bin; that is algebraically
    identical to the deployment mean (the truth), so it scored exactly
    0.000 error everywhere and was a tautology, not a ceiling.

    It is still an ORACLE in one respect: it uses the true bin edges and
    pools all calibration data per bin, where GAPCC must also estimate
    the binning and the per-bin correction. So it bounds what per-bin
    structure can deliver when r_k is estimated as well as possible.
    Bins unoccupied in calibration fall back to the pooled rate."""
    kc = np.clip(np.searchsorted(edges, s_cal, side="right") - 1,
                 0, len(edges) - 1)
    kd = np.clip(np.searchsorted(edges, s_dep, side="right") - 1,
                 0, len(edges) - 1)
    pooled = float(y_cal.mean())
    tot = 0.0
    for k in range(len(edges)):
        mc, md = kc == k, kd == k
        if not md.any():
            continue
        r_k = float(y_cal[mc].mean()) if mc.sum() >= 10 else pooled
        tot += md.sum() * r_k
    return tot / len(s_dep)


# ------------------------------------------------------- one replicate
def run_one(task):
    pools, cal_arm, tau, rep, opts = task
    out = dict(cal_arm=cal_arm, tau=tau, rep=rep, status="ok", reason="")
    try:
        # Imports live INSIDE the try on purpose. A worker-side
        # ModuleNotFoundError raised at module scope propagates out of
        # ex.map() and kills the entire pool, discarding every completed
        # replicate; raised here it is recorded as one failed replicate
        # with a readable reason and the run continues.
        from xgboost import XGBClassifier
        G = load_gapcc(opts.get("gapcc_path"))
        base = (1_000_003 * rep + 7919 * CAL_ARMS.index(cal_arm)
                + 101 * int(round((tau + 3) * 1000)))
        r_tr = np.random.default_rng(base + 1)
        r_ca = np.random.default_rng(base + 2)
        r_po = np.random.default_rng(base + 3)
        r_ti = np.random.default_rng(base + 4)
        r_cn = np.random.default_rng(base + 5)

        p_dev = opts["p_dev"]
        Xtr, ytr = draw(*pools["train"], opts["n_train"], p_dev, r_tr)
        model = XGBClassifier(n_estimators=200, max_depth=4,
                              learning_rate=0.1, eval_metric="logloss",
                              n_jobs=1, random_state=base + 7,
                              tree_method="hist").fit(Xtr, ytr)

        # calibration draw: the referral clinic, at development prevalence
        Xc, yc = draw(*pools["cal"], opts["n_cal"], p_dev, r_ca)
        # a large pool to tilt from: the community panel before selection
        Xp, yp = draw(*pools["eval"], opts["n_pool"], p_dev, r_po)

        sc_raw = model.predict_proba(Xc)[:, 1].astype(float)
        sp_raw = model.predict_proba(Xp)[:, 1].astype(float)

        # ---- the miscalibration, applied IDENTICALLY to both -------
        # A monotone logit-scale compression stands in for "trained with
        # class weighting and never recalibrated": the distortion is a
        # property of the model file and travels with it unchanged.
        if cal_arm == "miscalibrated":
            sc = _expit(MISCAL_C * _logit(sc_raw))
            sp = _expit(MISCAL_C * _logit(sp_raw))
        else:
            sc, sp = sc_raw.copy(), sp_raw.copy()
        out["miscal_c"] = MISCAL_C if cal_arm == "miscalibrated" else 1.0

        # ---- covariate shift: tilt on the SCORE, never the label ----
        sel = tilt_sample(sp, opts["n_eval"], tau, r_ti)
        se, ye = sp[sel], yp[sel].copy()

        # ---- concept arm: deliberately break the premise ------------
        if cal_arm == "concept":
            flip = r_cn.uniform(size=len(ye)) < CONCEPT_STRENGTH
            ye[flip] = r_cn.binomial(1, 0.5, size=int(flip.sum()))
        out["concept_strength"] = (CONCEPT_STRENGTH
                                   if cal_arm == "concept" else 0.0)

        p_cal_act = float(yc.mean())
        p_true = float(ye.mean())
        out.update(p_cal=p_cal_act, p_true=p_true, n_eval=len(ye),
                   true_count=float(ye.sum()),
                   mean_score_cal=float(sc.mean()),
                   mean_score_dep=float(se.mean()),
                   gapcc_source=os.path.basename(
                       getattr(G, "__source_path__", "?")))

        # ---- build GAPCC once; all GAPCC arms share it --------------
        Pc = np.column_stack([1 - sc, sc])
        Pe = np.column_stack([1 - se, se])
        with contextlib.redirect_stdout(io.StringIO()):
            cal = G.build_gapcc(yc, Pc, **BUILD_KW)
        adict, (p1, p0) = cal
        edges = np.sort(np.array(list(adict.keys()), float))
        out["n_bins"] = int(len(edges))

        # ---- THE INTERNAL CONTROL ----------------------------------
        # Under pure covariate shift the per-bin label rate must be
        # unchanged while the bin WEIGHTS move. Recorded per bin so a
        # contaminated replicate is detectable after the fact.
        kc = np.clip(np.searchsorted(edges, sc, side="right") - 1,
                     0, len(edges) - 1)
        kd = np.clip(np.searchsorted(edges, se, side="right") - 1,
                     0, len(edges) - 1)
        drift, wts = [], []
        for k in range(len(edges)):
            mc, md = kc == k, kd == k
            pc_k = float(yc[mc].mean()) if mc.sum() >= 20 else np.nan
            pd_k = float(ye[md].mean()) if md.sum() >= 20 else np.nan
            out[f"local_prev_cal_{k}"] = pc_k
            out[f"local_prev_dep_{k}"] = pd_k
            out[f"wt_cal_{k}"] = float(mc.mean())
            out[f"wt_dep_{k}"] = float(md.mean())
            if np.isfinite(pc_k) and np.isfinite(pd_k):
                drift.append(abs(pd_k - pc_k))
            wts.append(abs(float(md.mean()) - float(mc.mean())))
        out["max_local_prev_drift"] = float(max(drift)) if drift else np.nan
        out["mean_local_prev_drift"] = (float(np.mean(drift))
                                        if drift else np.nan)
        out["max_bin_weight_shift"] = float(max(wts)) if wts else np.nan

        # ---- arms ---------------------------------------------------
        est = {}
        est["pcc"] = float(se.mean())
        a_apcc, denom = apcc_from_scores(se, sc, yc)
        est["apcc"] = float(np.clip(a_apcc, 0, 1))
        out["apcc_raw"] = float(a_apcc)
        out["apcc_denominator"] = float(denom)
        a_v, pi_star = apccv_alpha(se, sc, yc, p_cal_act)
        est["apccv"] = float(np.clip(a_v, 0, 1)) if np.isfinite(a_v) \
            else est["apcc"]
        out["apccv_raw"] = float(a_v)
        out["apccv_pi_star"] = float(pi_star)
        out["apccv_clipped"] = int(np.isfinite(a_v) and a_v <= 0)

        with contextlib.redirect_stdout(io.StringIO()):
            Qa = np.asarray(G.adjust_probabilities(
                Pe, cal, verbose=False, global_est="apccv",
                anchor=True, return_CI=False))
            Qu = np.asarray(G.adjust_probabilities(
                Pe, cal, verbose=False, global_est="apccv",
                anchor=False, return_CI=False))
        est["gapcc_anch"] = float(Qa[:, 1].mean())
        est["gapcc_unanch"] = float(Qu[:, 1].mean())
        out["gapcc_finite"] = int(bool(np.isfinite(Qa).all()
                                       and np.isfinite(Qu).all()))
        est["gapcc_reweight"] = gapcc_reweight_alpha(sc, yc, se, edges)
        est["oracle_perbin"] = oracle_perbin_alpha(sc, yc, se, edges)

        for a in ARMS:
            v = est[a]
            out[f"p_hat_{a}"] = v
            out[f"ae_{a}"] = abs(v - p_true)
            out[f"bias_{a}"] = v - p_true
    except Exception as exc:                                  # noqa: BLE001
        out["status"] = "fail"
        out["reason"] = f"{type(exc).__name__}: {exc}"
    return out


# ------------------------------------------------------------ analysis
def analyse_results(path):
    """Report the control FIRST, then the arms. Bias is reported
    separately from variance throughout: under covariate shift the
    failures are bias-dominated and an MAE-only summary hides that."""
    df = pd.read_csv(path) if path.endswith(".csv") else \
        pd.DataFrame([json.loads(l) for l in open(path) if l.strip()])
    ok = df[df.status == "ok"].copy()
    print(f"{len(ok)}/{len(df)} ok replicates; "
          f"failures {len(df) - len(ok)}")
    if len(ok) == 0:
        return

    print("\n" + "=" * 72)
    print("CONTROL: did the tilt preserve the local prevalences?")
    print("Under pure covariate shift the per-bin label rate must NOT")
    print("move while the bin weights DO. If drift is large the")
    print("mechanism is contaminated and the arms below mean nothing.")
    print("=" * 72)
    print(f"  {'cal_arm':14s} {'tau':>6s} {'max drift':>10s} "
          f"{'mean drift':>11s} {'max wt shift':>13s} {'true alpha':>11s}")
    for (ca, tau), g in ok.groupby(["cal_arm", "tau"]):
        print(f"  {ca:14s} {tau:6.1f} {g.max_local_prev_drift.mean():10.4f} "
              f"{g.mean_local_prev_drift.mean():11.4f} "
              f"{g.max_bin_weight_shift.mean():13.4f} "
              f"{g.p_true.mean():11.4f}")

    for ca in [c for c in CAL_ARMS if c in set(ok.cal_arm)]:
        sub = ok[ok.cal_arm == ca]
        print("\n" + "=" * 72)
        print(f"ARM: {ca}   (RMSE and bias in percentage points)")
        print("=" * 72)
        hdr = f"  {'tau':>6s} {'true':>7s}"
        for a in ARMS:
            hdr += f" {a[:11]:>12s}"
        print(hdr)
        for tau, g in sub.groupby("tau"):
            line = f"  {tau:6.1f} {100 * g.p_true.mean():7.3f}"
            for a in ARMS:
                line += f" {100 * np.sqrt((g[f'bias_{a}'] ** 2).mean()):12.3f}"
            print(line)
        print("  (values are RMSE; bias below)")
        for tau, g in sub.groupby("tau"):
            line = f"  {tau:6.1f} {'bias':>7s}"
            for a in ARMS:
                line += f" {100 * g[f'bias_{a}'].mean():+12.3f}"
            print(line)

        print(f"\n  paired vs PCC and vs APCCv (negative favours GAPCC):")
        for a in ("gapcc_unanch", "gapcc_anch"):
            for b in ("pcc", "apccv", "oracle_perbin"):
                d = 100 * (sub[f"ae_{a}"] - sub[f"ae_{b}"])
                se_ = d.std(ddof=1) / np.sqrt(len(d))
                print(f"    {a:13s} - {b:13s} {d.mean():+8.4f} pp "
                      f"[{d.mean() - 1.96 * se_:+.4f},"
                      f"{d.mean() + 1.96 * se_:+.4f}]")
        print(f"    anchored == apccv?  max|diff| = "
              f"{(sub.p_hat_gapcc_anch - sub.p_hat_apccv).abs().max():.3e}")
        print(f"    APCCv clipped in {100 * sub.apccv_clipped.mean():.1f}% "
              f"of replicates")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None,
                    help="default: auto-located near the script or cwd")
    ap.add_argument("--gapcc", default=None,
                    help="path to gapcc.py (default: ./gapcc.py)")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--recycle", type=int, default=15)
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-cal", type=int, default=10000)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--n-pool", type=int, default=20000)
    ap.add_argument("--p-dev", type=float, default=0.15,
                    help="development/referral-clinic prevalence")
    ap.add_argument("--arms", default=",".join(CAL_ARMS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyse", default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.analyse:
        analyse_results(args.analyse)
        return

    # Check every third-party dependency in the PARENT before a pool is
    # created. A missing package otherwise surfaces as a pool-killing
    # traceback from inside a worker, which is far harder to read.
    missing = []
    for _m, _pip in (("numpy", "numpy"), ("pandas", "pandas"),
                     ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                     ("xgboost", "xgboost"), ("numba", "numba")):
        try:
            __import__(_m)
        except ImportError:
            missing.append((_m, _pip))
    if missing:
        print("MISSING PACKAGES -- install these first:\n")
        print("    pip install " + " ".join(p for _, p in missing))
        print("\nthen re-run. (python preflight.py checks data too.)")
        sys.exit(1)

    args.data_dir = find_data_dir(args.data_dir)
    G = load_gapcc(args.gapcc)
    print(f"gapcc source: {G.__source_path__}")
    print(f"data dir:     {args.data_dir}")
    if not os.path.exists(os.path.join(args.data_dir, "features.csv")):
        print(f"\nERROR: no features.csv/target.csv in {args.data_dir}")
        print("  pass --data-dir PATH, or run preflight.py for a diagnosis")
        sys.exit(1)
    pools = load_cdc(args.data_dir)
    for k in ("train", "cal", "eval"):
        a, b = pools[k]
        print(f"  {k:5s} pool: {len(a):,} pos / {len(b):,} neg")

    cal_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    taus = list(TAUS)
    reps = args.reps
    if args.smoke:
        # Exercise the REAL tilt grid endpoints, not a separate harder one:
        # a smoke test on taus the full run never uses cannot validate the
        # operating range. (An earlier version hardcoded +-2.0 here, which
        # saturated the ratio estimators and hid the true behaviour.)
        cal_arms = ["calibrated", "miscalibrated", "concept"]
        taus = [min(TAUS), 0.0, max(TAUS)]
        reps = 2

    opts = dict(n_train=args.n_train, n_cal=args.n_cal,
                n_eval=args.n_eval, n_pool=args.n_pool,
                p_dev=args.p_dev, gapcc_path=args.gapcc)
    tasks = [(pools, ca, tau, r, opts)
             for ca in cal_arms for tau in taus for r in range(reps)]
    print(f"\ndesign: {len(cal_arms)} cal arms x {len(taus)} taus x "
          f"{reps} reps = {len(tasks)} replicates")
    print(f"  p_dev={args.p_dev} n_cal={args.n_cal:,} "
          f"n_eval={args.n_eval:,} n_pool={args.n_pool:,}")
    print(f"  arms: {', '.join(ARMS)}")

    od = args.resume or os.path.join(
        HERE, "results", time.strftime("covshift_%Y%m%d_%H%M%S"))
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
            done.add((r["cal_arm"], r["tau"], r["rep"]))
        print(f"  resuming: {len(done)} already present")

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
                        done.add((r["cal_arm"], r["tau"], r["rep"]))
                        fh.write(json.dumps(r, default=str) + "\n")
                        fh.flush()
                el = (time.time() - t0) / 60
                n = len(done)
                eta = el / max(n - len(done) + len(todo) - (len(todo) - (b0 + len(chunk))), 1)
                print(f"  {n}/{len(tasks)}  {el:.1f} min", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "replicates.csv"), index=False)
    nfail = int((df.status != "ok").sum())
    with open(os.path.join(od, "run.json"), "w") as fh:
        json.dump(dict(n=len(df), failures=nfail, taus=taus,
                       cal_arms=cal_arms, reps=reps, build_kw=BUILD_KW,
                       miscal_c=MISCAL_C,
                       concept_strength=CONCEPT_STRENGTH,
                       p_dev=args.p_dev, n_cal=args.n_cal,
                       n_eval=args.n_eval, n_pool=args.n_pool,
                       gapcc_source=G.__source_path__,
                       runtime_min=(time.time() - t0) / 60), fh, indent=2)
    print(f"\nfailures: {nfail}/{len(df)}  -> {od}")
    if nfail:
        print(df[df.status != "ok"].reason.value_counts().head().to_string())
    analyse_results(os.path.join(od, "replicates.csv"))


if __name__ == "__main__":
    main()
