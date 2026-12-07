#!/usr/bin/env python3
"""Run one or more condition sets and save the results.

Each run writes <name>.npz, <name>.manifest.json and <name>.branch_traces.csv
into the set's results folder under --data-root.

Sets (default output folder):
    main                17 runs   (results)
    ablation            4 runs    (results_ablation)
    sensitivity         10 runs   (results_sensitivity)
    dt_convergence      9 runs    (results_dtconv)
    dt_convergence_sub  3 runs    (results_dtconv_sub)
    seed_ensemble       270 runs  (results_seedens)
    boundary_ensemble   180 runs  (results_boundary)
    leaflet_width       2 runs    (results_leaflet_width)
    main_fick           17 runs   (results_fick)
    boundary_ensemble_fick 180 runs (results_boundary_fick)
    all                 every set above

Examples:
    python scripts/run_simulations.py --set main
    python scripts/run_simulations.py --set dt_convergence dt_convergence_sub --workers 12
    python scripts/run_simulations.py --set seed_ensemble --workers 6 --skip-existing
    python scripts/run_simulations.py --set all --quick --data-root quick_test
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.conditions import CONDITION_SETS, quick_version  # noqa: E402
from astrosim.io import run_exists, save_result  # noqa: E402
from astrosim.model import run_simulation  # noqa: E402

QUICK_SEEDS = 2  # seeds per ensemble family in --quick mode


def _run_one(job):
    cfg, out_dir = job
    t0 = time.time()
    try:
        result = run_simulation(cfg)
        save_result(result, cfg, out_dir)
    except Exception as exc:  # report the failure and continue with the batch
        return cfg.name, time.time() - t0, {"__error__": f"{type(exc).__name__}: {exc}"}
    return cfg.name, time.time() - t0, dict(result.clip_events)


def build_jobs(set_names, data_root: Path, variant: str, quick: bool, only, skip_existing: bool):
    jobs = []
    for set_name in set_names:
        builder, folder = CONDITION_SETS[set_name]
        out_dir = data_root / folder
        conds = builder(variant)
        if only:
            conds = {k: v for k, v in conds.items() if k in only}
        if quick:
            if set_name in ("dt_convergence", "dt_convergence_sub"):
                continue  # fine time steps are slow; not needed for a pipeline test
            conds = {k: quick_version(v) for k, v in conds.items()
                     if "ensemble" not in set_name or v.seed < QUICK_SEEDS}
        if skip_existing:
            conds = {k: v for k, v in conds.items() if not run_exists(out_dir, k)}
        jobs += [(cfg, out_dir) for cfg in conds.values()]
    return jobs


def run_jobs(jobs, workers: int):
    if not jobs:
        print("Nothing to run.")
        return []
    for _, out_dir in jobs:
        out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(jobs)} simulation(s) on {workers} worker(s).")
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with mp.Pool(workers) as pool:
            results = []
            for i, res in enumerate(pool.imap_unordered(_run_one, jobs), 1):
                results.append(res)
                print(f"  [{i}/{len(jobs)}] {res[0]} ({res[1]:.0f} s)", flush=True)
    else:
        results = []
        for i, job in enumerate(jobs, 1):
            res = _run_one(job)
            results.append(res)
            print(f"  [{i}/{len(jobs)}] {res[0]} ({res[1]:.0f} s)", flush=True)
    print(f"Finished in {time.time() - t0:.0f} s.")

    failed = [(n, c["__error__"]) for n, _, c in results if "__error__" in c]
    clipped = [(n, sum(c.values())) for n, _, c in results if "__error__" not in c and sum(c.values())]
    for name, err in failed:
        print(f"FAILED {name}: {err}")
    for name, count in clipped:
        print(f"Note: lower concentration bound engaged {count} times in {name}")
    if failed:
        print("Re-run the same command with --skip-existing (and fewer --workers if memory ran out).")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, nargs="+", choices=sorted(CONDITION_SETS) + ["all"],
                    help="one or more sets")
    ap.add_argument("--data-root", default=".", help="folder that holds the results folders (default: current folder)")
    ap.add_argument("--variant", choices=["corrected", "as_coded"], default="corrected")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    ap.add_argument("--only", nargs="*", help="run only these condition names")
    ap.add_argument("--skip-existing", action="store_true", help="skip runs that already have result files")
    ap.add_argument("--quick", action="store_true", help="0.3 s runs for testing the pipeline (not scientific output)")
    args = ap.parse_args()

    set_names = list(CONDITION_SETS) if "all" in args.set else args.set
    jobs = build_jobs(set_names, Path(args.data_root), args.variant, args.quick, args.only, args.skip_existing)
    results = run_jobs(jobs, args.workers)
    if any("__error__" in c for _, _, c in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
