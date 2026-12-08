#!/usr/bin/env python
"""Figure 2 for Experiment 1 (synthetic Gaussians): interval calibration.

Replaces the previous Figure 2, whose panels compared only the two superseded
variance models (Poisson-Binomial and Poisson) and whose organizing criterion
-- that the MEAN standardized error lie within +-1 -- passes a model that
misses the truth half the time. Recomputed on the current run, that criterion
is satisfied in 25 of 30 cells for the Poisson-Binomial whose actual coverage
is 49.5%, which is exactly the point the new Experiment 1 text argues.

Four panels:

  A  Coverage vs evaluation prevalence, one sub-panel per calibration
     prevalence, three interval models, with the nominal 95% reference.
     Laid out to parallel the Experiment 2 figure so the two read as a series.
  B  Distribution of the absolute standardized error |z| for each model, with
     the unit-scale reference. This is the "spread, not mean" argument made
     visually. Zero-collapse replicates are excluded here ONLY (their
     predicted sd is degenerate, so z is undefined rather than large); the
     exclusion is stated in the panel.
  C  Variance decomposition: the share of interval variance from the
     calibration sample, the global prevalence estimate, and count noise.
     The first two are what the Poisson/Poisson-Binomial forms omit.
  D  Subset interval coverage on score quintiles, where the subset truth is
     known exactly, plus the zero-collapse rate by cell as an inset-style
     companion panel.

Reads figure2_cells.csv (per-cell summary) and replicates.csv (for the |z|
distributions). No rerun required.

Usage:
    python make_exp1_figure.py [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Colours: the recommended model is the hero; the two superseded ones warm/grey.
C_NB = "#1f4e79"       # negative binomial -- deep blue
C_POIS = "#c1440e"     # Poisson -- burnt orange
C_PB = "#7f7f7f"       # Poisson-Binomial -- grey
C_NOM = "#2e7d32"      # nominal reference -- green
C_COLL = "#8e24aa"     # zero-collapse -- purple

MODELS = [("nbinom", "negative binomial\n(full decomposition)", C_NB, "o", "-"),
          ("pois", "Poisson", C_POIS, "s", "--"),
          ("poisbin", "Poisson-Binomial", C_PB, "^", ":")]
LEVEL = 0.95


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.data

    c = pd.read_csv(os.path.join(args.data, "figure2_cells.csv"))
    df = pd.read_csv(os.path.join(args.data, "replicates.csv"))
    coll = df["est"] < 1e-6
    ok = df[~coll]

    p_cals = sorted(c.p_cal.unique())
    p_deps = sorted(c.p_dep.unique())
    x = np.arange(len(p_deps))
    xl = [f"{v:g}" for v in p_deps]

    fig = plt.figure(figsize=(16.5, 9.6))
    # 3 x 6 so the bottom row fills the full width; a 3 x 5 grid left the
    # bottom-right cell empty, which reads as a layout error.
    gs = fig.add_gridspec(3, 6, height_ratios=[1.02, 1.0, 1.0],
                          hspace=0.70, wspace=0.62,
                          left=0.062, right=0.986, top=0.885, bottom=0.125)

    # ---------------------------------------------- A: coverage by cell
    # five sub-panels across the first five of six columns
    axesA = [fig.add_subplot(gs[0, j]) for j in range(len(p_cals))]
    for j, (pc, ax) in enumerate(zip(p_cals, axesA)):
        g = c[c.p_cal == pc].sort_values("p_dep")
        ax.axhline(LEVEL * 100, color=C_NOM, lw=1.3, ls="-", zorder=2,
                   alpha=0.85)
        for key, _lab, col, mk, ls in MODELS:
            ax.errorbar(x, g[f"cov_{key}"] * 100,
                        yerr=g[f"se_{key}"] * 100, color=col, lw=1.5,
                        ls=ls, marker=mk, ms=4.6, capsize=2.2, zorder=4)
        ax.set_title(f"calibration prevalence {pc:g}", fontsize=10, pad=6)
        ax.set_ylim(0, 105)
        ax.set_xticks(x)
        ax.set_xticklabels(xl, fontsize=8.0, rotation=45, ha="right")
        ax.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("interval coverage (%)", fontsize=9.8)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=8.4)
    # The in-panel "nominal 95%" label was struck through by the
    # negative-binomial curve and duplicated the legend entry; dropped.
    # The row heading goes in FIGURE coordinates above the facet titles. As an
    # axes title it printed on top of the first facet's own title.
    x0 = axesA[0].get_position().x0
    y1 = max(a.get_position().y1 for a in axesA)
    fig.text(x0 - 0.052, y1 + 0.055, "A   interval coverage by design cell",
             fontsize=10, fontweight="bold", ha="left", va="bottom")
    xmid = (x0 + axesA[-1].get_position().x1) / 2
    fig.text(xmid, 0.655, "evaluation-set prevalence", ha="center",
             fontsize=9.6)

    # ------------------------------------- B: |standardized error| spread
    axB = fig.add_subplot(gs[1, 0:3])
    data = [ok[f"{k}_std_err"].replace([np.inf, -np.inf], np.nan)
            .dropna().abs().values for k, _l, _c, _m, _s in MODELS]
    # A violin truncated at a linear y-limit hid 15-19% of the Poisson and
    # Poisson-Binomial mass -- which is the worst of their failure. A box on a
    # LOG axis shows the whole distribution, whiskers at the 1st/99th
    # percentile, so nothing is cut off.
    bp = axB.boxplot(data, positions=[0, 1, 2], widths=0.5,
                     whis=(1, 99), showfliers=False, patch_artist=True,
                     medianprops=dict(color="white", lw=1.8), zorder=3)
    for patch_, (_k, _l, col, _m, _s) in zip(bp["boxes"], MODELS):
        patch_.set_facecolor(col)
        patch_.set_alpha(0.75)
        patch_.set_edgecolor(col)
    for el in ("whiskers", "caps"):
        for i, art in enumerate(bp[el]):
            art.set_color(MODELS[i // 2][2])
            art.set_linewidth(1.3)
    for i, (arr, (_k, _l, col, _m, _s)) in enumerate(zip(data, MODELS)):
        med = float(np.median(arr))
        # placed to the RIGHT of the box, clear of the vertical whisker stem
        axB.annotate(f"median {med:.2f}", xy=(i + 0.28, med), xytext=(4, 0),
                     textcoords="offset points", fontsize=8.2, color=col,
                     ha="left", va="center", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.18", fc="white",
                               ec="none", alpha=0.9))
    axB.axhline(1.0, color=C_NOM, lw=1.3, zorder=2, alpha=0.85)
    axB.set_yscale("log")
    # headroom so the 99th-percentile caps (~18) do not abut the top spine
    axB.set_ylim(top=60)
    axB.set_xlim(-0.55, 3.05)
    axB.set_xticks([0, 1, 2])
    axB.set_xticklabels(["negative\nbinomial", "Poisson",
                         "Poisson-\nBinomial"], fontsize=8.8)
    axB.set_ylabel("absolute standardized error $|z|$\n(log scale)",
                   fontsize=9.6)
    axB.set_title("B   dispersion of the standardized error "
                  "(box: quartiles; whiskers: 1st-99th percentile)",
                  fontsize=10, loc="left", pad=8)
    axB.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    axB.set_axisbelow(True)
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)
    axB.tick_params(labelsize=8.4)
    axB.annotate("green line: unit scale, the value a correct variance "
                 "model would give", xy=(0.5, -0.255),
                 xycoords="axes fraction", fontsize=7.4, color=C_NOM,
                 ha="center")
    axB.annotate(f"zero-collapse replicates excluded here only "
                 f"({int(coll.sum())} of {len(df):,}); see panel D",
                 xy=(0.5, -0.345), xycoords="axes fraction", fontsize=7.4,
                 color="#666666", ha="center")

    # ------------------------------------------ C: variance decomposition
    axC = fig.add_subplot(gs[1, 3:6])
    tot = df.V_alea + df.V_cal + df.V_dep
    fr = [(df.V_cal / tot).mean(), (df.V_dep / tot).mean(),
          (df.V_alea / tot).mean()]
    labs = ["calibration\nsample", "global prevalence\nestimate",
            "count noise"]
    cols = ["#1f4e79", "#4f81bd", "#c1440e"]
    bars = axC.bar([0, 1, 2], [f * 100 for f in fr], width=0.62, color=cols,
                   zorder=3)
    for b, f in zip(bars, fr):
        axC.annotate(f"{f*100:.1f}%", xy=(b.get_x() + b.get_width() / 2,
                                          f * 100), xytext=(0, 4),
                     textcoords="offset points", ha="center", fontsize=9.2,
                     fontweight="bold")
    axC.set_xticks([0, 1, 2])
    axC.set_xticklabels(labs, fontsize=8.8)
    axC.set_ylim(0, 72)
    axC.set_ylabel("share of interval variance (%)", fontsize=9.8)
    axC.set_title("C   where the uncertainty comes from", fontsize=10,
                  loc="left", pad=8)
    axC.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    axC.set_axisbelow(True)
    for sp in ("top", "right"):
        axC.spines[sp].set_visible(False)
    axC.tick_params(labelsize=8.4)
    # bracket the two terms the old models omit
    axC.plot([-0.33, 1.33], [57.0, 57.0], color="#444444", lw=1.0)
    axC.plot([-0.33, -0.33], [57.0, 54.0], color="#444444", lw=1.0)
    axC.plot([1.33, 1.33], [57.0, 54.0], color="#444444", lw=1.0)
    axC.annotate("82.9% omitted by the Poisson and "
                 "Poisson-Binomial forms", xy=(0.5, 59.5), fontsize=7.8,
                 ha="center", va="bottom", color="#444444")

    # ------------------------------------------------- D: subset coverage
    axD = fig.add_subplot(gs[2, 4:6])
    qs = range(1, 6)
    cov = [df[f"q{k}_cov"].mean() * 100 for k in qs]
    tru = [df[f"q{k}_truth"].mean() for k in qs]
    se = [np.sqrt((v / 100) * (1 - v / 100) / len(df)) * 100 for v in cov]
    axD.axhline(LEVEL * 100, color=C_NOM, lw=1.3, zorder=2, alpha=0.85)
    axD.errorbar(range(5), cov, yerr=se, color=C_NB, lw=1.5, marker="o",
                 ms=5.2, capsize=2.5, zorder=4)
    for i, (v, t) in enumerate(zip(cov, tru)):
        axD.annotate(f"{t:,.0f}", xy=(i, v), xytext=(0, -16),
                     textcoords="offset points", ha="center", fontsize=7.2,
                     color="#666666", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.12", fc="white",
                               ec="none", alpha=0.8))
    axD.set_xticks(range(5))
    axD.set_xticklabels([f"Q{k}" for k in qs], fontsize=8.8)
    axD.set_ylim(78, 101)
    axD.set_ylabel("subset coverage (%)", fontsize=9.4)
    axD.set_title("F   subset coverage on score quintiles", fontsize=10,
                  loc="left", pad=8)
    axD.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    axD.set_axisbelow(True)
    for sp in ("top", "right"):
        axD.spines[sp].set_visible(False)
    axD.tick_params(labelsize=8.4)
    axD.annotate("grey: mean true count in the quintile",
                 xy=(0.5, -0.22), xycoords="axes fraction", fontsize=7.2,
                 color="#666666", ha="center", va="top")

    # ----------------------------------------- E: zero-collapse by cell
    axE = fig.add_subplot(gs[2, 0:2])
    g01 = c[c.p_dep == 0.01].sort_values("p_cal")
    bars = axE.bar(range(len(g01)), g01.collapse * 100, width=0.6,
                   color=C_COLL, zorder=3)
    for b, v in zip(bars, g01.collapse * 100):
        axE.annotate(f"{v:.1f}%", xy=(b.get_x() + b.get_width() / 2, v),
                     xytext=(0, 4), textcoords="offset points", ha="center",
                     fontsize=8.4, color=C_COLL, fontweight="bold")
    axE.set_xticks(range(len(g01)))
    axE.set_xticklabels([f"{v:g}" for v in g01.p_cal], fontsize=8.8)
    axE.set_xlabel("calibration prevalence", fontsize=9.4)
    axE.set_ylim(0, 31)
    axE.set_ylabel("replicates collapsing\nto zero (%)", fontsize=9.4)
    axE.set_title("D   failure mode: every $q_i \\to 0$ at evaluation "
                  "prevalence 0.01", fontsize=10, loc="left", pad=8)
    axE.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    axE.set_axisbelow(True)
    for sp in ("top", "right"):
        axE.spines[sp].set_visible(False)
    axE.tick_params(labelsize=8.4)
    axE.annotate("no collapse at any other evaluation prevalence; true counts\n"
                 "in affected replicates were 78 to 127 cases",
                 xy=(0.5, -0.34), xycoords="axes fraction", fontsize=7.2,
                 color="#666666", ha="center", va="top")

    # --------------------------------- F: coverage with/without collapse
    axF = fig.add_subplot(gs[2, 2:4])
    pooled = [[df[f"{k}_cov"].mean() * 100 for k, *_ in MODELS],
              [df[~coll][f"{k}_cov"].mean() * 100 for k, *_ in MODELS]]
    w = 0.36
    xs = np.arange(3)
    axF.axhline(LEVEL * 100, color=C_NOM, lw=1.3, zorder=2, alpha=0.85)
    b1 = axF.bar(xs - w / 2, pooled[0], w, label="all replicates",
                 color=[m[2] for m in MODELS], zorder=3)
    b2 = axF.bar(xs + w / 2, pooled[1], w,
                 label="excluding zero-collapse",
                 color=[m[2] for m in MODELS], alpha=0.45, zorder=3,
                 hatch="///", edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            axF.annotate(f"{b.get_height():.1f}",
                         xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", fontsize=7.8)
    axF.set_xticks(xs)
    axF.set_xticklabels(["negative\nbinomial", "Poisson",
                         "Poisson-\nBinomial"], fontsize=8.8)
    axF.set_ylim(0, 118)
    axF.set_ylabel("pooled coverage (%)", fontsize=9.4)
    axF.set_title("E   pooled coverage; solid = reported headline",
                  fontsize=10, loc="left", pad=8)
    axF.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    axF.set_axisbelow(True)
    for sp in ("top", "right"):
        axF.spines[sp].set_visible(False)
    axF.tick_params(labelsize=8.4)
    axF.legend(loc="upper center", fontsize=7.2, frameon=False,
               bbox_to_anchor=(0.5, -0.20), ncol=2, handlelength=1.6,
               columnspacing=1.2)

    handles = [Line2D([], [], color=col, lw=1.6, ls=ls, marker=mk, ms=4.8,
                      label=lab.replace("\n", " "))
               for _k, lab, col, mk, ls in MODELS]
    handles.append(Line2D([], [], color=C_NOM, lw=1.4,
                          label="nominal 95%"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               fontsize=9.2, bbox_to_anchor=(0.5, 0.995))

    for ext in ("pdf", "png"):
        p = os.path.join(out, f"exp1_intervals.{ext}")
        fig.savefig(p, dpi=190 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
        print(f"wrote {p}  ({os.path.getsize(p):,} B)")
    plt.close(fig)
    print(f"\ncells {len(c)}, replicates {len(df):,}, "
          f"collapse {int(coll.sum())} ({coll.mean():.2%})")


if __name__ == "__main__":
    main()
