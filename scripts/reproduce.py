#!/usr/bin/env python3
"""Regenerate the paper's tables, figures and source data.

Modes:
    python scripts/reproduce.py
        Tables and figures from existing results folders under --data-root
        (for example, the archived results). Takes minutes.

    python scripts/reproduce.py --rerun --workers 6
        Run every simulation first (missing runs only), then build tables
        and figures. About 1,100 core-hours in total; see README.

    python scripts/reproduce.py --quick
        Pipeline test: shortened runs (0.3 s, 2 seeds per ensemble family)
        written to quick_test/, then tables and figures from them. Takes a
        few minutes. The output is not scientific.

    python scripts/reproduce.py --verify
        Re-run the 10 s baseline condition (about 10 minutes) and compare the
        branch and cradle traces with source_data/figure4_ER_comparison.csv
        and source_data/figure3_leaflet_traces.csv.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOLERANCE_NM = 0.01  # allows for floating-point differences between platforms
sys.path.insert(0, str(HERE.parent / "src"))


def call(script: str, *args):
    cmd = [sys.executable, str(HERE / script), *map(str, args)]
    print("\n>", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def verify(source_data: Path, data_root: Path):
    from astrosim.conditions import BASELINE_NAME, all_conditions
    from astrosim.io import save_result
    from astrosim.model import run_simulation

    branch_path = source_data / "figure4_ER_comparison.csv"
    cradle_path = source_data / "figure3_leaflet_traces.csv"
    for p in (branch_path, cradle_path):
        if not p.exists():
            sys.exit(f"{p} not found")
    print(f"Running {BASELINE_NAME} (10 s simulated, about 10 minutes)...", flush=True)
    cfg = all_conditions()[BASELINE_NAME]
    res = run_simulation(cfg)
    save_result(res, cfg, data_root / "verify")

    branch_ref = np.genfromtxt(branch_path, delimiter=",", names=True)[f"Ca_branch_{BASELINE_NAME}_nM"]
    cradle_ref = np.loadtxt(cradle_path, delimiter=",", skiprows=1)[:, 1:].T
    checks = [("branch", res.Ca_ast * 1e9, branch_ref), ("cradle", res.Ca_i * 1e9, cradle_ref)]
    worst = 0.0
    for label, new, ref in checks:
        diff = np.abs(new - ref)
        worst = max(worst, float(diff.max()))
        print(f"{label} Ca2+: peak {new.max():.3f} nM (reference {ref.max():.3f} nM), "
              f"largest difference {diff.max():.2e} nM, largest relative difference {np.max(diff / np.abs(ref)):.2e}")
    print("PASS" if worst < TOLERANCE_NM else f"FAIL: differs from the reference by more than {TOLERANCE_NM} nM")
    if worst >= TOLERANCE_NM:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rerun", action="store_true", help="run all simulations first")
    mode.add_argument("--quick", action="store_true", help="shortened pipeline test")
    mode.add_argument("--verify", action="store_true", help="re-run the baseline and compare with source data")
    ap.add_argument("--data-root", default=".", help="folder holding the results folders")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    args = ap.parse_args()

    root = Path(args.data_root)
    figures, source_data = Path("figures"), Path("source_data")

    if args.verify:
        verify(source_data, root)
        return
    if args.quick:
        root = Path("quick_test")
        figures, source_data = root / "figures", root / "source_data"
        call("run_simulations.py", "--set", "all", "--quick", "--data-root", root, "--workers", args.workers)
    elif args.rerun:
        call("run_simulations.py", "--set", "all", "--skip-existing", "--data-root", root, "--workers", args.workers)

    call("make_tables.py", "--data-root", root, "--out", source_data)
    call("make_figures.py", "--data-root", root, "--out", figures, "--source-data", source_data)
    print(f"\nDone. Tables and figure data in {source_data}/, figures in {figures}/")


if __name__ == "__main__":
    main()
