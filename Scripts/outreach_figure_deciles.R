#!/usr/bin/env Rscript
# ---------------------------------------------------------------------------
# outreach_figure_deciles.R
#
# Reproduces Figure "Risk-stratified counts in a managed care panel"
# (Experiment 4) in base R graphics, matching the Python/matplotlib original.
#
# USAGE
#   Rscript outreach_figure_deciles.R                 # looks for CSV beside the script
#   Rscript outreach_figure_deciles.R path/to/outreach_figure_data.csv
#
# INPUT
#   outreach_figure_data.csv -- per-decile means over the 200 replicates.
#   Columns: decile, n_patients, truth, gapcc, gapcc_lo, gapcc_hi,
#            pcc, bayes1, apccv_prop, coverage_pct, rmse_gapcc
#
# OUTPUT (written next to the CSV)
#   outreach_figure_deciles_R.pdf   7.6 x 5.0 in, vector, for LaTeX
#   outreach_figure_deciles_R.png   300 dpi raster, for slides
#
# DEPENDENCIES
#   Base R only. No packages required. Tested against R >= 4.0.
#
# NOTE ON EXACTNESS
#   This plots the SAME per-decile numbers as the Python figure, so the data
#   are identical, not merely similar. Base R and matplotlib differ slightly
#   in font metrics and default line joins, so glyph positions may shift by
#   a pixel or two. Colors, markers, line widths, axis limits, tick values
#   and the legend layout are matched deliberately.
# ---------------------------------------------------------------------------

## ---- locate and read the data --------------------------------------------
args <- commandArgs(trailingOnly = TRUE)

script_dir <- function() {
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) normalizePath(dirname(f)) else getwd()
}

csv_path <- if (length(args) >= 1) args[1] else
  file.path(script_dir(), "outreach_figure_data.csv")

if (!file.exists(csv_path)) {
  stop(sprintf(paste0("cannot find '%s'.\n",
                      "Pass the path explicitly:\n",
                      "  Rscript outreach_figure_deciles.R /path/to/outreach_figure_data.csv"),
               csv_path), call. = FALSE)
}

df <- read.csv(csv_path, stringsAsFactors = FALSE)

need <- c("decile", "truth", "gapcc", "gapcc_lo", "gapcc_hi",
          "pcc", "bayes1", "apccv_prop")
missing <- setdiff(need, names(df))
if (length(missing)) {
  stop(sprintf("CSV is missing required column(s): %s",
               paste(missing, collapse = ", ")), call. = FALSE)
}
df <- df[order(df$decile), ]
if (nrow(df) != 10L) {
  warning(sprintf("expected 10 deciles, found %d; plotting anyway", nrow(df)))
}

band_n <- if ("n_patients" %in% names(df)) round(mean(df$n_patients)) else 4000

## ---- style, matched to the Python original -------------------------------
COL <- list(
  truth  = "#5a5a5a",   # thick pale reference track
  gapcc  = "#1f5fa8",   # blue
  pcc    = "#7b4ea3",   # purple  (NOT grey: grey means truth only)
  bayes1 = "#2e8b57",   # green
  prop   = "#c0392b",   # red
  band   = "#1f5fa8",   # GAPCC interval ribbon (alpha applied below)
  cap    = "#8a7f5c",   # capacity shading, neutral khaki
  capln  = "#6b6244"
)
alpha <- function(col, a) {
  v <- col2rgb(col) / 255
  rgb(v[1], v[2], v[3], alpha = a)
}

x  <- df$decile
y0 <- 0
y1 <- 4000                       # top tick = band size = 100% prevalence

out_pdf <- file.path(dirname(csv_path), "outreach_figure_deciles_R.pdf")
out_png <- file.path(dirname(csv_path), "outreach_figure_deciles_R.png")

draw <- function() {
  par(mar = c(4.2, 4.6, 1.0, 4.4), xaxs = "i", yaxs = "i",
      mgp = c(2.6, 0.7, 0), cex.axis = 0.85, cex.lab = 0.95, lend = "butt")

  plot(NA, xlim = c(0.5, 10.5), ylim = c(y0, y1 * 1.03),
       axes = FALSE, xlab = "", ylab = "")

  ## capacity shading: the top decile, the group the program can contact
  rect(9.5, y0, 10.5, y1 * 1.03, col = alpha(COL$cap, 0.13), border = NA)
  segments(9.5, y0, 9.5, y1 * 1.03, col = COL$capln, lty = 3, lwd = 1.1)

  ## horizontal gridlines behind everything
  ticks <- seq(0, 4000, by = 500)
  abline(h = ticks, col = "grey88", lwd = 0.6)

  ## truth: thick pale track with open circles, drawn UNDER the estimates
  lines(x, df$truth, col = alpha(COL$truth, 0.40), lwd = 7)
  points(x, df$truth, pch = 21, bg = "white", col = COL$truth, cex = 1.25, lwd = 1.4)

  ## GAPCC 95% interval ribbon
  polygon(c(x, rev(x)), c(df$gapcc_lo, rev(df$gapcc_hi)),
          col = alpha(COL$band, 0.20), border = NA)

  ## estimators
  lines(x, df$pcc,        col = COL$pcc,    lwd = 1.9, lty = 2)
  points(x, df$pcc,       col = COL$pcc,    pch = 18, cex = 1.15)
  lines(x, df$bayes1,     col = COL$bayes1, lwd = 1.9, lty = 4)
  points(x, df$bayes1,    col = COL$bayes1, pch = 17, cex = 1.05)
  lines(x, df$apccv_prop, col = COL$prop,   lwd = 1.9, lty = 3)
  points(x, df$apccv_prop,col = COL$prop,   pch = 25, bg = COL$prop, cex = 1.0)
  lines(x, df$gapcc,      col = COL$gapcc,  lwd = 2.6)
  points(x, df$gapcc,     col = COL$gapcc,  pch = 22, bg = COL$gapcc, cex = 1.15)

  ## axes
  axis(1, at = 1:10, labels = 1:10, lwd = 0, lwd.ticks = 1)
  axis(2, at = ticks, labels = format(ticks, big.mark = ",", trim = TRUE),
       las = 1, lwd = 0, lwd.ticks = 1)
  mtext("Risk-score decile (1 = lowest risk, 10 = highest)", side = 1, line = 2.5, cex = 0.95)
  mtext(sprintf("Cases in band (%s patients per band)",
                format(band_n, big.mark = ",")), side = 2, line = 3.4, cex = 0.95)

  ## right axis: the same scale expressed as within-band prevalence
  pr <- seq(0, 100, by = 20)
  axis(4, at = pr / 100 * y1, labels = paste0(pr, "%"), las = 1,
       lwd = 0, lwd.ticks = 1, col.axis = "grey25")
  mtext("Prevalence within band", side = 4, line = 3.0, cex = 0.95, col = "grey25")

  box(col = "grey35")

  ## capacity label, opaque backing so the 4,000 gridline does not strike it
  text(9.42, y1 * 0.965, "outreach capacity (top decile)", adj = c(1, 1),
       cex = 0.74, col = "#584c3a")
  rect(xleft = 9.42 - strwidth("outreach capacity (top decile)", cex = 0.74) - 0.04,
       ybottom = y1 * 0.965 - strheight("X", cex = 0.74) * 1.5,
       xright = 9.46, ytop = y1 * 0.965 + strheight("X", cex = 0.74) * 0.4,
       col = "white", border = NA)
  text(9.42, y1 * 0.965, "outreach capacity (top decile)", adj = c(1, 1),
       cex = 0.74, col = "#584c3a")

  ## legend, inside the frame, upper left where no data sit
  legend("topleft", bty = "o", bg = "white", box.col = "grey75", box.lwd = 0.8,
         inset = c(0.015, 0.015), cex = 0.76, seg.len = 2.4, y.intersp = 1.25,
         legend = c("True count",
                    "GAPCC (shaded 95% interval)",
                    "PCC summed over band",
                    "One-cell Bayes",
                    expression(APCCv %*% "band size")),
         col    = c(COL$truth, COL$gapcc, COL$pcc, COL$bayes1, COL$prop),
         lty    = c(1, 1, 2, 4, 3),
         lwd    = c(5, 2.6, 1.9, 1.9, 1.9),
         pch    = c(21, 22, 18, 17, 25),
         pt.bg  = c("white", COL$gapcc, NA, NA, COL$prop),
         pt.cex = c(1.15, 1.1, 1.1, 1.0, 0.95))
}

## ---- emit both formats ----------------------------------------------------
pdf(out_pdf, width = 7.6, height = 5.0, useDingbats = FALSE); draw(); dev.off()
png(out_png, width = 7.6, height = 5.0, units = "in", res = 300, type = "cairo"); draw(); dev.off()

cat(sprintf("wrote %s\nwrote %s\n", out_pdf, out_png))

## ---- echo the headline numbers, so the figure can be checked -------------
top <- df[df$decile == 10, ]
cat(sprintf(paste0("\ntop decile: truth %.0f | GAPCC %.0f [%.0f, %.0f]",
                   " | PCC %.0f | Bayes %.0f | APCCv x size %.0f\n"),
            top$truth, top$gapcc, top$gapcc_lo, top$gapcc_hi,
            top$pcc, top$bayes1, top$apccv_prop))
cat(sprintf("sum of GAPCC decile counts = %.0f (APCCv population total)\n", sum(df$gapcc)))
cat(sprintf("top decile holds %.1f%% of the %.0f cases in the panel\n",
            100 * top$truth / sum(df$truth), sum(df$truth)))
