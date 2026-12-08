#!/usr/bin/env python3
"""Record the Python environment that GAPCC / the manuscript experiments run in.

Run this with the SAME python that you use for the GAPCC work (i.e. with your
venv or conda environment activated):

    python capture_environment.py            # writes into ./env_capture/
    python capture_environment.py --out DIR  # or somewhere else

It writes four files:

  requirements.txt         the packages GAPCC and the experiment scripts import
                           directly, pinned to the versions installed here.
                           This is the one to put in the GitHub repo.
  environment.yml          the same pins in conda-style YAML, with the Python
                           version, in the conda env-export style.
  requirements-frozen.txt  full `pip freeze` of everything in the environment
                           (a complete record, but too long for a README).
  environment_info.txt     Python version, operating system, CPU, and where
                           this environment lives, for the record.

If a conda environment is active it also writes conda_env_export.yml
via `conda env export`.

It only READS the environment. It installs and changes nothing, and sends
nothing anywhere.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys

# Third-party packages imported by gapcc.py and by the experiment harnesses and
# figure scripts (found by reading their import statements). Distribution names,
# not module names: sklearn -> scikit-learn.
DIRECT = [
    ("numpy", "gapcc.py, all harnesses"),
    ("scipy", "gapcc.py (optimize, special, stats)"),
    ("scikit-learn", "gapcc.py (train_test_split); Experiment 1 classifier"),
    ("numba", "gapcc.py (@jit confusion-matrix and likelihood kernels)"),
    ("pandas", "harnesses and figure scripts"),
    ("xgboost", "classifier in Experiments 2, 3, and 4"),
]
# Needed only to REDRAW the figures from saved results. Absent from an
# environment that produced the result files, which is normal and not an error.
OPTIONAL = [
    ("matplotlib", "figure scripts only; not needed to reproduce the results"),
]
# numba pins its own llvmlite and numpy ranges, so record llvmlite as well.
ALSO_RECORD = ["llvmlite"]


def version_of(dist):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def cpu_description():
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="env_capture", help="output directory")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    py = platform.python_version()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    missing = []
    pins = []
    for dist, why in DIRECT:
        v = version_of(dist)
        if v is None:
            missing.append(dist)
        else:
            pins.append((dist, v, why))
    opt_pins, opt_absent = [], []
    for dist, why in OPTIONAL:
        v = version_of(dist)
        (opt_pins.append((dist, v, why)) if v else opt_absent.append((dist, why)))
    extra = [(d, version_of(d)) for d in ALSO_RECORD if version_of(d)]

    # ---- requirements.txt
    lines = [
        f"# GAPCC direct dependencies, pinned to the environment captured {stamp}",
        f"# Python {py}",
        "# Install with:  pip install -r requirements.txt",
        "",
    ]
    for dist, v, why in pins:
        lines.append(f"{dist}=={v}    # {why}")
    for dist, v in extra:
        lines.append(f"{dist}=={v}    # pulled in by numba; recorded because the pair must match")
    lines += ["", "# Needed only to redraw the figures from saved results:"]
    for dist, v, why in opt_pins:
        lines.append(f"{dist}=={v}    # {why}")
    for dist, why in opt_absent:
        lines.append(f"# {dist}    # {why}; NOT installed in the captured environment")
    with open(os.path.join(args.out, "requirements.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- environment.yml (hand-built, so it is short and readable)
    y = [
        "name: gapcc",
        "channels:",
        "  - conda-forge",
        "dependencies:",
        f"  - python={py}",
        "  - pip",
        "  - pip:",
    ]
    for dist, v, _ in pins:
        y.append(f"      - {dist}=={v}")
    for dist, v in extra:
        y.append(f"      - {dist}=={v}")
    for dist, v, _ in opt_pins:
        y.append(f"      - {dist}=={v}")
    for dist, _ in opt_absent:
        y.append(f"      # - {dist}   # figures only; not installed in the captured environment")
    with open(os.path.join(args.out, "environment.yml"), "w") as f:
        f.write("\n".join(y) + "\n")

    # ---- requirements-frozen.txt (pip freeze)
    frozen_ok = True
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            with open(os.path.join(args.out, "requirements-frozen.txt"), "w") as f:
                f.write(f"# pip freeze, captured {stamp}, Python {py}\n{r.stdout}")
        else:
            frozen_ok = False
            print("pip freeze failed:", r.stderr.strip()[:200])
    except Exception as e:
        frozen_ok = False
        print("pip freeze could not run:", e)

    # ---- conda export, only if a conda env is active
    conda_ok = None
    if os.environ.get("CONDA_DEFAULT_ENV") and shutil.which("conda"):
        r = subprocess.run(["conda", "env", "export", "--no-builds"],
                           capture_output=True, text=True, timeout=300)
        conda_ok = r.returncode == 0
        if conda_ok:
            with open(os.path.join(args.out, "conda_env_export.yml"), "w") as f:
                f.write(r.stdout)

    # ---- environment_info.txt
    info = [
        f"captured:        {stamp}",
        f"python:          {sys.version}",
        f"python path:     {sys.executable}",
        f"environment:     {sys.prefix}",
        f"virtual env:     {'yes' if sys.prefix != sys.base_prefix else 'no'}",
        f"conda env:       {os.environ.get('CONDA_DEFAULT_ENV', 'none active')}",
        f"operating system:{' ' + platform.platform()}",
        f"machine:         {platform.machine()}",
        f"cpu:             {cpu_description()}",
        f"logical cores:   {os.cpu_count()}",
    ]
    with open(os.path.join(args.out, "environment_info.txt"), "w") as f:
        f.write("\n".join(info) + "\n")

    # ---- console summary
    print(f"Python {py} on {platform.system()} {platform.machine()}")
    print(f"environment: {sys.prefix}")
    print()
    for dist, v, _ in pins:
        print(f"  {dist:14s} {v}")
    for dist, v in extra:
        print(f"  {dist:14s} {v}")
    for dist, v, _ in opt_pins:
        print(f"  {dist:14s} {v}   (figures only)")
    for dist, _ in opt_absent:
        print(f"  {dist:14s} not installed - fine, needed only to redraw figures")
    if missing:
        print("\nNOT INSTALLED, and REQUIRED (check you activated the right environment):")
        for d in missing:
            print("  ", d)
    print(f"\nfiles written to {os.path.abspath(args.out)}:")
    for fn in sorted(os.listdir(args.out)):
        print(f"  {fn}")
    if not frozen_ok:
        print("\nnote: requirements-frozen.txt was not written (see message above)")
    if missing:
        print("\nWARNING: required packages are missing; the requirements file is incomplete.")
        sys.exit(1)
    print("\nAll required packages recorded. Send requirements.txt and environment.yml.")


if __name__ == "__main__":
    main()
