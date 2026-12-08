# Reproducing the GAPCC manuscript experiments

This directory contains the scripts that produced every number and figure in the
manuscript. Put `gapcc.py` (from the repository root) either in `scripts/` or in
the directory you run from, or pass `--gapcc /path/to/gapcc.py`.

## Environment

```
pip install -r requirements.txt
```

or, with conda:

```
conda env create -f environment.yml
conda activate gapcc
```

Recorded environment: Python 3.13.12 on macOS (Apple Silicon), numpy 2.4.4,
scipy 1.17.1, scikit-learn 1.8.0, numba 0.68.1, pandas 3.0.2, xgboost 3.4.1,
llvmlite 0.50.0. `matplotlib` is needed only to redraw the figures, not to
reproduce the result files. The Experiment 3 figure script is **R**, not Python,
and needs R 4.5.0 with `circlize`; `requirements.txt` does not cover it.

`capture_environment.py` regenerates `requirements.txt` and `environment.yml`
from whatever environment it is run in.

## Known limit on exact reproducibility

**Reruns reproduce to within Monte Carlo error, but not bit-for-bit.** One call
in `gapcc.py` (the permutation null in the bin-split test) draws from numpy's
global random stream, which no seed controls:

```python
Ysim = np.random.binomial(1, pr, size=len(Y))     # gapcc.py, in threshold_recursion
```

Every other random draw in these harnesses is seeded. Measured effect, from two
runs of the Experiment 1 smoke grid with identical seeds: 7 of 8 replicates were
identical to machine precision; one returned 17 bins rather than 19, changing
its estimate by 1e-12. Headline numbers are means over 200 replicates per cell
and are unaffected at the precision reported in the manuscript.

To make runs bit-reproducible, thread a seeded generator into
`threshold_recursion` and replace that call with `rng.binomial(...)`. This would
change published values very slightly, so it is deliberately **not** applied here.

## Data

Experiment 1 generates its own synthetic data; nothing to download.

Experiments 2, 3, and 4 use the CDC Diabetes Health Indicators dataset (UCI
dataset 891, `https://doi.org/10.24432/C53919`; the analyzed release has 253,680
records). `preflight_exp2.py` downloads it and writes `features.csv` and
`target.csv` into `./data/cdc_diabetes/`, which is where the harnesses look by
default. Use `--data-dir` to point elsewhere.

## Running the experiments

Each harness writes a timestamped directory under `results/` containing
`replicates.csv` (one row per replicate), `cells.csv` or `summary.csv`
(per-design-cell aggregates), and `run.json` (the grid, hyperparameters, seeds,
`gapcc.py` md5, and runtime). Set `--workers` to about the number of physical
cores. Runtimes below are for 8 workers on an Apple M4.

### Experiment 1 — count distributions on synthetic data

```
python preflight_exp1.py                      # checks the environment
python exp1_synth_harness.py --workers 8      # 30 cells x 200 reps = 6,000 replicates
```

About 3.5 hours. Produces the coverage comparison (negative binomial 92.5%,
Poisson 64.0%, Poisson-Binomial 49.5%), the variance decomposition, and the
zero-collapse rates.

### Experiment 2 — CDC type 2 diabetes

```
python preflight_exp2.py                      # downloads the CDC data
python exp2_cdc_harness.py --workers 8        # 35 cells x 200 reps = 7,000 replicates
```

About 45 minutes. Produces the APCC/APCCv/GAPCC comparison, the anchoring
identity check, and the clipping counts.

### Experiment 3 — risk-stratified counts in a rural population

```
python outreach_panel.py --workers 8          # 200 replicates
```

About 20 minutes. Produces the per-decile RMSE and coverage.

### Experiment 4 — covariate shift

```
python covariate_shift_harness.py --arms miscalibrated --reps 15 --workers 8
```

About 15 minutes. Seven tilt levels, 105 replicates.

`--smoke` on any harness runs a few cells as a quick check that the environment
works. **It is not a small reproduction**: the smoke grid uses different seeds
than the full run, because seeds are spawned from a sequence whose length
depends on the replicate count. Only a full run reproduces published values.

Each harness also takes `--analyse results/<dir>/replicates.csv` to recompute
the summary from an existing run, and `--resume results/<dir>` to continue an
interrupted one.

## Figures

Run after the corresponding harness, from inside its results directory:

```
python make_exp1_figure.py        # Figure 2, from Experiment 1
python make_exp2_figure.py        # Figure 3, from Experiment 2
Rscript outreach_figure_deciles.R # Figure 4, from Experiment 3  (needs R + circlize)
python make_exp4_figure.py        # Figure 5, from Experiment 4
```

The Python figure scripts read `replicates.csv` or a `*_cells.csv` summary from
the same directory and write both PDF and PNG.

## Hyperparameters

`gapcc.py` defaults are used throughout except as follows, and every run records
its own settings in `run.json`:

- `n_cpus=1` inside `build_gapcc`, because the harnesses parallelize across
  replicates instead. Leaving the default oversubscribes the pool.
- Experiment 1: `n_alpha=300`, `n_runs=20`, `N_perm=100`, `N_rec=30`,
  `min_bin_size=50`.
- Experiments 2, 3, and 4: XGBoost with 200 trees of maximum depth four, no
  hyperparameter tuning and no cross-validation.
- Experiment 1 uses scikit-learn's `HistGradientBoostingClassifier`, not
  XGBoost.

