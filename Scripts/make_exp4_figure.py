#!/usr/bin/env python
"""Figure for Experiment 4 (covariate shift): a single panel.

The prose carries 54 numeric tokens but describes only the POSITIVE tilt
direction, which hides the shape of the result. The ratio estimators are
minimized exactly at zero shift and degrade in BOTH directions -- 10.1 pp at
tau = -0.15, essentially as bad as the +0.20 cell -- while PCC is flat-and-high
(miscalibration it cannot correct) and the reweighted rule is flat-and-low with
no trend in shift at all. Three qualitatively different behaviours on one axis.

Deliberately a single panel, with a thin companion strip for the shift
magnitude. The evidence is 15 replicates per tilt level, a demonstration rather
than a systematic study, and the figure is sized to match that weight. Error
bars are Monte Carlo standard errors and are visibly wide on the ratio arms;
that is honest and is left visible.

Reads figure4_cells.csv. No rerun required.

Usage:
    python make_exp4_figure.py [--data DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C_RW = "#1f4e79"      # GAPCC reweighted -- the hero, deep blue
C_APCCV = "#c1440e"   # APCCv (= anchored GAPCC) -- burnt orange
C_APCC = "#e8a87c"    # APCC -- pale orange
C_PCC = "#2e7d32"     # PCC -- green
C_CTRL = "#777777"    # no-shift control marker

SERIES = [
    ("gapcc_reweight", "GAPCC, per-bin reweighted (eq. 24)", C_RW, "o", "-", 2.0),
    ("pcc", "PCC", C_PCC, "^", (0, (4, 2)), 1.5),
    ("apccv", "APCCv  =  anchored GAPCC (default)", C_APCCV, "s", "-", 1.6),
]
# APCC tracks APCCv to within 1 pp at every tilt level, so plotting it as a
# fourth equal-weight curve produced two indistinguishable lines. It is drawn
# as a wide pale track beneath APCCv instead -- the same device the Experiment 2
# figure uses for a coincident pair -- and the legend says so.
APCC_TRACK = ("apcc", "APCC (pale track; within 1 pp of APCCv throughout)",
              "#f0b68c")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.data

    c = pd.read_csv(os.path.join(args.data, "figure4_cells.csv")).sort_values("tau")
    tau = c.tau.values
    n_per = int(c.n.iloc[0])

    fig = plt.figure(figsize=(9.2, 7.6))
    # Taller figure and a bigger bottom margin: the legend previously sat in
    # the inter-panel gap and was sliced by the strip's top spine.
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.20], hspace=0.09,
                          left=0.115, right=0.975, top=0.905, bottom=0.295)
    ax = fig.add_subplot(gs[0])
    axs = fig.add_subplot(gs[1], sharex=ax)

    # ---- no-shift control marker, drawn first so curves sit on top
    ax.axvline(0.0, color=C_CTRL, lw=1.0, ls="-", alpha=0.55, zorder=1)
    # Inside the axes, in the clear band between the reweighted curve (~0.55)
    # and the APCCv minimum (~1.6). At the top it collided with the title.
    ax.annotate("no-shift\ncontrol", xy=(0.004, 0.95), xytext=(4, 0),
                textcoords="offset points", fontsize=7.8, color=C_CTRL,
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                          alpha=0.85))

    ax.plot(tau, c[f"mae_{APCC_TRACK[0]}"], color=APCC_TRACK[2], lw=7.5,
            solid_capstyle="round", zorder=2, label=APCC_TRACK[1])
    for key, lab, col, mk, ls, lw in SERIES:
        ax.errorbar(tau, c[f"mae_{key}"], yerr=c[f"se_{key}"], color=col,
                    lw=lw, ls=ls, marker=mk, ms=5.4, capsize=2.6,
                    label=lab, zorder=4)

    ax.set_yscale("log")
    ax.set_ylim(0.25, 40)
    ax.set_ylabel("mean absolute error of the population\n"
                  "prevalence estimate (percentage points)", fontsize=10.2)
    ax.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9, labelbottom=False)
    ax.set_yticks([0.3, 0.5, 1, 2, 5, 10, 20])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

    # annotate the V: minimum of the ratio arms is at the control
    imin = int(np.argmin(c.mae_apccv.values))
    # Placed in the empty upper-left region, not below the minimum where it
    # crossed the reweighted curve and the control label.
    ax.annotate("ratio estimators are best at zero shift\nand degrade in "
                "both directions",
                xy=(tau[imin], c.mae_apccv.iloc[imin]),
                xytext=(-0.138, 30.0), textcoords="data",
                fontsize=8.4, color=C_APCCV, ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.26", fc="white",
                          ec=C_APCCV, lw=0.8, alpha=0.95),
                arrowprops=dict(arrowstyle="-|>", color=C_APCCV, lw=1.0,
                                shrinkA=6, shrinkB=5,
                                connectionstyle="arc3,rad=-0.28"))
    # annotate the flat reweighted arm
    ax.annotate("reweighted rule is flat in the shift",
                xy=(tau[-2], c.mae_gapcc_reweight.iloc[-2]), xytext=(0, -34),
                textcoords="offset points", fontsize=8.2, color=C_RW,
                ha="center", va="top",
                arrowprops=dict(arrowstyle="-|>", color=C_RW, lw=1.0,
                                shrinkA=2, shrinkB=4,
                                connectionstyle="arc3,rad=-0.2"))

    ax.set_title("Covariate shift: the binned quantities recover what the "
                 "ratio adjustment loses", fontsize=11, loc="left", pad=10)

    # ---------------- companion strip: the shift magnitude is real and graded
    axs.bar(tau, c.wt_shift * 100, width=0.022, color="#b0b0b0", zorder=3)
    axs.axvline(0.0, color=C_CTRL, lw=1.0, alpha=0.55, zorder=1)
    axs.set_ylim(0, 11)
    axs.set_yticks([0, 5, 10])
    axs.set_ylabel("bin-weight\nshift (%)", fontsize=8.6)
    axs.set_xlabel(r"score tilt $\tau$   "
                   r"(negative: target skews low-scoring;  "
                   r"positive: high-scoring)", fontsize=10.2)
    axs.grid(axis="y", color="#ececec", lw=0.7, zorder=0)
    axs.set_axisbelow(True)
    for sp in ("top", "right"):
        axs.spines[sp].set_visible(False)
    axs.tick_params(labelsize=9)
    axs.set_xticks(tau)
    axs.set_xticklabels([f"{t:g}" for t in tau], fontsize=9)

    # Legend in FIGURE coordinates, below the companion strip, so it cannot
    # be clipped by an axes boundary.
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.075), handlelength=2.8,
               columnspacing=2.2, labelspacing=0.5)

    fig.text(0.5, 0.028,
             f"Markers are means over {n_per} replicates per tilt level; "
             "error bars are Monte Carlo standard errors. Log vertical scale.",
             ha="center", fontsize=7.6, color="#666666")

    for ext in ("pdf", "png"):
        p = os.path.join(out, f"covariate_shift.{ext}")
        fig.savefig(p, dpi=200 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
        print(f"wrote {p}  ({os.path.getsize(p):,} B)")
    plt.close(fig)
    print(f"\ntilt levels {len(c)}, {n_per} reps each, "
          f"{int(c.n.sum())} replicates total")


if __name__ == "__main__":
    main()
