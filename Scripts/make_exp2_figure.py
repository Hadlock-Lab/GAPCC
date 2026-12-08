#!/usr/bin/env python
"""Figure for Experiment 2 (CDC type 2 diabetes): three curves.

Panel A (5 sub-panels, one per calibration prevalence)
    MAE of the prevalence estimate vs evaluation prevalence, three curves:
      APCC                  the classical ratio estimator
      APCCv / GAPCC         ONE line -- they coincide to 1e-12, so plotting
                            both would draw two identical curves.  Drawn as
                            a wide pale APCCv track with the GAPCC marker
                            on top, which makes the coincidence visible
                            rather than hiding it.
      GAPCC unanchored      the only arm that can differ from APCCv
Panel B (same 5 sub-panels)
    Paired within-replicate difference APCCv - APCC, with Monte Carlo
    standard errors and BH-significant cells marked.  Negative favours
    APCCv.

Reads figure_data.csv (per-cell summary) written by the analysis step, and
replicates.csv only for the footer counts.

Usage:
    python make_exp2_figure.py [--data DIR] [--out DIR]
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
from matplotlib.patches import Patch

# ---- colours: APCC warm, APCCv/GAPCC the hero, unanchored a muted variant
C_APCC = "#c1440e"      # burnt orange
C_COINC = "#1f4e79"     # deep blue, the APCCv/GAPCC line
C_COINC_TRACK = "#9dc3e6"  # pale blue wide track underneath
C_UNANCH = "#2e7d32"    # green: distinct from the grey used for
                        # not-significant bars in panel B
C_SIG = "#1f4e79"
C_NS = "#b0b0b0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.data

    c = pd.read_csv(os.path.join(args.data, "figure_data.csv"))
    p_cals = sorted(c.p_cal.unique())
    p_evals = sorted(c.p_eval.unique())
    x = np.arange(len(p_evals))
    xl = [f"{v:g}" for v in p_evals]

    coincide = c.coincide_max.max()
    n_tot = int(c.n.sum())

    fig, axes = plt.subplots(2, len(p_cals), figsize=(16.5, 7.4),
                             sharex=True)

    # ------------------------------------------------ Panel A: MAE curves
    # Row A keeps ONE shared scale (the panels are directly comparable),
    # but starts just below the data floor rather than at 0, which would
    # leave the lower third of every panel empty and compress the
    # differences that matter.
    ymax = max((c.mae_apcc + c.se_apcc).max(),
               (c.mae_apccv + c.se_apccv).max(),
               c.mae_gapcc_unanch.max()) * 1.04
    ymin = min(c.mae_apcc.min(), c.mae_apccv.min(),
               c.mae_gapcc_unanch.min()) * 0.90
    for j, pc in enumerate(p_cals):
        ax = axes[0, j]
        g = c[c.p_cal == pc].sort_values("p_eval")
        # the coincident pair: wide pale track = APCCv, marker = GAPCC
        ax.plot(x, g.mae_apccv, color=C_COINC_TRACK, lw=7,
                solid_capstyle="round", zorder=2)
        ax.errorbar(x, g.mae_apccv, yerr=g.se_apccv, color=C_COINC,
                    lw=1.6, marker="o", ms=5.5, mfc="white", mew=1.6,
                    capsize=2.5, zorder=4)
        ax.errorbar(x, g.mae_apcc, yerr=g.se_apcc, color=C_APCC,
                    lw=1.6, marker="s", ms=4.5, capsize=2.5, zorder=3)
        # drawn ON TOP of the blue line with an offset dash so it reads as
        # a distinct series where it separates, and visibly tracks the
        # anchored line where it does not
        ax.plot(x, g.mae_gapcc_unanch, color=C_UNANCH, lw=1.4,
                ls=(2, (3, 2.5)), marker="^", ms=4.2, zorder=5,
                alpha=0.95)
        ax.set_title(f"calibration prevalence {pc:g}", fontsize=10.5,
                     pad=7)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", color="#e8e8e8", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if j == 0:
            ax.set_ylabel("mean absolute error\n(percentage points)",
                          fontsize=10)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=9)

    # ------------------------------------- Panel B: paired difference
    # Row B uses a PER-PANEL y scale: the effect spans -1.36 pp at the
    # largest shift down to -0.03 pp at the smallest, and a shared scale
    # flattens the small-but-significant cells to invisible slivers.  Each
    # sub-panel is annotated with its own range so the reader cannot
    # mistake one panel's bar height for another's.
    for j, pc in enumerate(p_cals):
        ax = axes[1, j]
        g = c[c.p_cal == pc].sort_values("p_eval")
        cols = [C_SIG if s else C_NS for s in g.sig]
        ax.axhline(0, color="#444444", lw=1.0, zorder=2)
        ax.bar(x, g.diff_v_apcc, yerr=g.diff_se, color=cols, width=0.62,
               capsize=2.5, error_kw=dict(lw=1.0, ecolor="#555555"),
               zorder=3)
        blo = float((g.diff_v_apcc - g.diff_se).min())
        bhi = float((g.diff_v_apcc + g.diff_se).max())
        span = max(bhi - blo, 0.02)
        ax.set_ylim(blo - 0.22 * span, max(bhi + 0.22 * span, 0.012))
        ax.grid(axis="y", color="#e8e8e8", lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(xl, fontsize=9)
        if j == 0:
            ax.set_ylabel("paired difference in MAE\nAPCCv $-$ APCC (pp)",
                          fontsize=10)
        # every panel keeps its own y tick labels: the scales differ
        ax.tick_params(labelsize=8.2)
        # Round tick values that always include 0, so the zero reference
        # line is numerically locatable in every panel.
        ax.yaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10],
                                          integer=False))
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FormatStrFormatter("%.2f"))
        # annotate the independent scale so a bar height in one panel is
        # not mistaken for the same effect size in another
        ax.text(0.5, 1.015, f"range {g.diff_v_apcc.min():.2f} to "
                            f"{g.diff_v_apcc.max():+.2f} pp",
                transform=ax.transAxes, fontsize=6.6, ha="center",
                va="bottom", color="#666666")

    fig.text(0.5, 0.055, "evaluation-set prevalence", ha="center",
             fontsize=11)
    fig.text(0.5, -0.040,
             "error bars: Monte Carlo standard error over 200 replicates "
             "per cell; panel B y-scales are independent",
             ha="center", fontsize=7.2, color="#666666")
    fig.text(0.012, 0.955, "A", fontsize=15, fontweight="bold")
    fig.text(0.012, 0.487, "B", fontsize=15, fontweight="bold")

    # The coincidence note goes in the figure's own band, not inside a data
    # panel: it is a statement about every panel in row A, and no in-panel
    # position stays clear of the data across all five columns.
    fig.text(0.5, -0.013,
             "APCCv and anchored GAPCC are a single line in every panel of A "
             r"(identical to $10^{-12}$ pp); the dashed green unanchored arm "
             "is a separate estimator.",
             ha="center", fontsize=8.0, color=C_COINC)

    handles = [
        Line2D([], [], color=C_APCC, lw=1.6, marker="s", ms=4.5,
               label="APCC"),
        (Line2D([], [], color=C_COINC, lw=1.6, marker="o", ms=5.5,
                mfc="white", mew=1.6,
                path_effects=None,
                label="APCCv = GAPCC anchored "
                      "(pale band marks the coincident pair, not an interval)")),
        Line2D([], [], color=C_UNANCH, lw=1.2, ls=(0, (4, 2)),
               marker="^", ms=3.8, label="GAPCC unanchored"),
        Patch(fc=C_SIG, label="difference significant (BH $q<0.05$)"),
        Patch(fc=C_NS, label="not significant"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=9.2, bbox_to_anchor=(0.5, 0.008))

    fig.suptitle("", y=0.99)
    fig.subplots_adjust(left=0.072, right=0.988, top=0.935, bottom=0.135,
                        wspace=0.26, hspace=0.21)

    for ext in ("pdf", "png"):
        p = os.path.join(out, f"cdc_diabetes.{ext}")
        fig.savefig(p, dpi=200 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
        print(f"wrote {p}  ({os.path.getsize(p):,} B)")
    plt.close(fig)
    print(f"\ncells {len(c)}, replicates {n_tot:,}, "
          f"coincidence max {coincide:.2e} pp")


if __name__ == "__main__":
    main()
