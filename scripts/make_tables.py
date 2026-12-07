#!/usr/bin/env python3
"""Compute every table in the paper from saved results and write them as
CSV files to source_data/. Tables are also printed.

Outputs (source_data/):
    table1_ablation.csv
    table2_seed_ensemble.csv
    table2b_boundary_ensemble.csv
    table3_sensitivity.csv
    dt_convergence.csv
    single_runs_cicr.csv          CICR classification of every single run
    ensemble_runs.csv             per-run values for all ensembles
    boundary_exchange_single_runs.csv      Eq. 4 vs Fickian exchange, single runs
    table2b_boundary_ensemble_fick.csv     boundary ensemble, Fickian exchange
    boundary_exchange_ensemble.csv         Eq. 4 vs Fickian exchange, boundary ensemble

A results set that is missing is skipped with a message.

Usage:
    python scripts/make_tables.py [--data-root .] [--out source_data] [--only fick ...]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.analysis import recruitment, summarise_family, summarise_run  # noqa: E402
from astrosim.conditions import (  # noqa: E402
    ABLATION_SWEEP, BASELINE_NAME, BOUNDARY_ENSEMBLE_FREQS, BOUNDARY_ENSEMBLE_SPACINGS,
    CONDITION_SETS, FICK_SUFFIX, boundary_ensemble_fick_name, N_SEEDS, SEED_ENSEMBLE_FREQS, SEED_ENSEMBLE_SPACINGS, SENSITIVITY_DELTAS,
    SENSITIVITY_LABELS, SENSITIVITY_PARAMS, all_conditions, boundary_ensemble_name,
    dt_convergence_conditions, dt_convergence_subthreshold_conditions, leaflet_width_conditions,
    seed_ensemble_name, sensitivity_name,
)
from astrosim.io import load_run, run_exists  # noqa: E402

TRACE_KEYS = ["time", "Ca_ast", "IP3"]
TABLE_GROUPS = ["single", "ablation", "sensitivity", "dt", "ensembles", "fick"]


def folder(data_root: Path, set_name: str) -> Path:
    return data_root / CONDITION_SETS[set_name][1]


def write_csv(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {path}")


def single(results_dir: Path, name: str, keys=TRACE_KEYS):
    """RunSummary and config for one saved run, or None if missing."""
    if not run_exists(results_dir, name):
        return None
    data, cfg = load_run(results_dir, name, keys)
    return summarise_run(data, cfg), cfg, data


def missing(set_name, results_dir):
    print(f"Skipping {set_name}: no results in {results_dir}")


# --- Tables ------------------------------------------------------------------

def table_ablation(data_root: Path, out: Path):
    d = folder(data_root, "ablation")
    runs = {name: single(d, name) for name, _ in ABLATION_SWEEP}
    if any(v is None for v in runs.values()):
        return missing("ablation", d)
    full = runs["ablation_full"][0].delta_nm
    rows = []
    for name, label in ABLATION_SWEEP:
        r = runs[name][0]
        rows.append(dict(condition=label, baseline_nM=r.baseline_nm, peak_nM=r.peak_nm,
                         delta_nM=r.delta_nm, percent_of_full_delta=100 * r.delta_nm / full,
                         max_loop_gain_per_s=r.max_gain_per_s, cicr="yes" if r.cicr else "no"))
    write_csv(out / "table1_ablation.csv", rows)
    print_table("Table 1. Mechanism ablation", rows,
                ["condition", "baseline_nM", "peak_nM", "delta_nM", "percent_of_full_delta", "cicr"])


def ensemble_table(data_root: Path, out: Path, set_name, freqs, spacings, name_fn, csv_name, title, per_run):
    d = folder(data_root, set_name)
    rows = []
    for freq in freqs:
        for spacing in spacings:
            runs = []
            for seed in range(N_SEEDS):
                name = name_fn(freq, spacing, seed)
                res = single(d, name, TRACE_KEYS + ["spikes"])
                if res is None:
                    continue
                summary, cfg, data = res
                frac, onset = recruitment(data, cfg)
                runs.append((summary, frac, onset))
                per_run.append(dict(set=set_name, freq_hz=freq, spacing_s=spacing, seed=seed,
                                    cicr=int(summary.cicr), max_loop_gain_per_s=summary.max_gain_per_s,
                                    longest_gain_positive_s=summary.longest_gain_positive_s,
                                    baseline_nM=summary.baseline_nm, peak_delta_nM=summary.delta_nm,
                                    peak_time_s=summary.peak_time_s, mean_onset_of_fired_s=onset,
                                    recruited_fraction=frac))
            if runs:
                rows.append(dict(freq_hz=freq, spacing_s=spacing, **summarise_family(runs)))
    if not rows:
        return missing(set_name, d)
    write_csv(out / csv_name, rows)
    print_table(title, rows, ["freq_hz", "spacing_s", "n_runs", "n_cicr", "p_cicr", "p_cicr_lo", "p_cicr_hi",
                              "peak_delta_mean_nM", "peak_delta_ci95_nM", "latency_from_mean_onset_mean_s"])
    return rows


def table_fick_single_runs(data_root: Path, out: Path):
    """Each main condition with Eq. 4 and with Fickian boundary exchange."""
    eq4_dir, fick_dir = folder(data_root, "main"), folder(data_root, "main_fick")
    rows = []
    for name in all_conditions():
        a, b = single(eq4_dir, name), single(fick_dir, name + FICK_SUFFIX)
        if a is None or b is None:
            continue
        a, b = a[0], b[0]
        rows.append(dict(condition=name, delta_eq4_nM=a.delta_nm, delta_fick_nM=b.delta_nm,
                         delta_change_percent=100 * (b.delta_nm - a.delta_nm) / a.delta_nm,
                         max_loop_gain_eq4_per_s=a.max_gain_per_s, max_loop_gain_fick_per_s=b.max_gain_per_s,
                         cicr_eq4="yes" if a.cicr else "no", cicr_fick="yes" if b.cicr else "no"))
    if not rows:
        return missing("main_fick", fick_dir)
    write_csv(out / "boundary_exchange_single_runs.csv", rows)
    print_table("Boundary exchange: Eq. 4 vs Fickian, single runs", rows,
                ["condition", "delta_eq4_nM", "delta_fick_nM", "delta_change_percent",
                 "max_loop_gain_eq4_per_s", "max_loop_gain_fick_per_s", "cicr_eq4", "cicr_fick"])


def table_fick_ensemble(eq4_rows, fick_rows, out: Path):
    if not eq4_rows or not fick_rows:
        return
    key = lambda r: (r["freq_hz"], r["spacing_s"])  # noqa: E731
    eq4 = {key(r): r for r in eq4_rows}
    rows = []
    for r in fick_rows:
        a = eq4.get(key(r))
        if a is None:
            continue
        rows.append(dict(freq_hz=r["freq_hz"], spacing_s=r["spacing_s"], n_runs=r["n_runs"],
                         n_cicr_eq4=a["n_cicr"], n_cicr_fick=r["n_cicr"],
                         p_cicr_fick=r["p_cicr"], p_cicr_fick_lo=r["p_cicr_lo"], p_cicr_fick_hi=r["p_cicr_hi"],
                         peak_delta_eq4_nM=a["peak_delta_mean_nM"], peak_delta_fick_nM=r["peak_delta_mean_nM"],
                         peak_delta_fick_ci95_nM=r["peak_delta_ci95_nM"],
                         peak_change_percent=100 * (r["peak_delta_mean_nM"] - a["peak_delta_mean_nM"])
                         / a["peak_delta_mean_nM"]))
    write_csv(out / "boundary_exchange_ensemble.csv", rows)
    print_table("Boundary exchange: Eq. 4 vs Fickian, boundary ensemble", rows,
                ["freq_hz", "spacing_s", "n_cicr_eq4", "n_cicr_fick", "p_cicr_fick_lo", "p_cicr_fick_hi",
                 "peak_delta_eq4_nM", "peak_delta_fick_nM", "peak_change_percent"])


def table_sensitivity(data_root: Path, out: Path):
    base = single(folder(data_root, "main"), BASELINE_NAME)
    d = folder(data_root, "sensitivity")
    if base is None:
        return missing("sensitivity (needs the main baseline run)", folder(data_root, "main"))
    base_delta = base[0].delta_nm
    rows = []
    for label in SENSITIVITY_PARAMS:
        row = dict(parameter=SENSITIVITY_LABELS[label], key=SENSITIVITY_PARAMS[label])
        for delta in SENSITIVITY_DELTAS:
            res = single(d, sensitivity_name(label, delta))
            tag = f"{'plus' if delta > 0 else 'minus'}{abs(int(round(delta * 100)))}"
            row[f"delta_nM_{tag}"] = res[0].delta_nm if res else float("nan")
            row[f"percent_change_{tag}"] = (100 * (res[0].delta_nm - base_delta) / base_delta) if res else float("nan")
        rows.append(row)
    if all(r["delta_nM_minus20"] != r["delta_nM_minus20"] for r in rows):
        return missing("sensitivity", d)
    rows.sort(key=lambda r: -max(abs(r["percent_change_minus20"]), abs(r["percent_change_plus20"])))
    for r in rows:
        r["baseline_delta_nM"] = base_delta
    write_csv(out / "table3_sensitivity.csv", rows)
    print_table("Table 3. Sensitivity (% change in peak baseline-subtracted branch Ca2+)", rows,
                ["parameter", "percent_change_minus20", "percent_change_plus20"])


def table_dt(data_root: Path, out: Path):
    """Each condition at every time step, compared with the same condition
    at 10 us. Trace differences are taken after interpolating the finer
    trace onto the 10 us sample times."""
    import numpy as np

    def pct(x, ref):
        return 100 * (x - ref) / ref

    rows = []
    for set_name, builder in (("dt_convergence", dt_convergence_conditions),
                              ("dt_convergence_sub", dt_convergence_subthreshold_conditions)):
        d = folder(data_root, set_name)
        ref = None
        for name, cfg in builder().items():
            res = single(d, name, TRACE_KEYS + ["Ca_i"])
            if res is None:
                continue
            r, _, data = res
            rep = name[len("dtconv_"):name.rindex("_dt")]
            t, ca = data["time"], data["Ca_ast"] * 1e9
            stable = bool(np.all(np.isfinite(ca)) and np.all(np.isfinite(data["Ca_i"])))
            row = dict(condition=rep, dt_s=cfg.dt, baseline_nM=r.baseline_nm, peak_branch_nM=r.peak_nm,
                       delta_nM=r.delta_nm, peak_time_s=r.peak_time_s,
                       peak_cradle_nM=float(np.max(data["Ca_i"]) * 1e9))
            if ref is None or ref["condition"] != rep:
                ref = dict(condition=rep, t=t, ca=ca, row=row)
            fine = np.interp(ref["t"], t, ca)
            diff = float(np.max(np.abs(fine - ref["ca"])))
            row.update(
                branch_peak_change_vs_10us_percent=pct(row["peak_branch_nM"], ref["row"]["peak_branch_nM"]),
                delta_change_vs_10us_percent=pct(row["delta_nM"], ref["row"]["delta_nM"]),
                cradle_peak_change_vs_10us_percent=pct(row["peak_cradle_nM"], ref["row"]["peak_cradle_nM"]),
                max_abs_branch_diff_vs_10us_nM=diff,
                max_abs_branch_diff_vs_10us_percent_of_peak=100 * diff / ref["row"]["peak_branch_nM"],
                max_loop_gain_per_s=r.max_gain_per_s,
                cicr=("yes" if r.cicr else "no") if stable else "unstable",
                clip_events=clip_count(d, name),
            )
            rows.append(row)
    if not rows:
        return missing("dt_convergence", folder(data_root, "dt_convergence"))
    write_csv(out / "dt_convergence.csv", rows)
    print_table("Time-step convergence (changes relative to 10 us)", rows,
                ["condition", "dt_s", "peak_branch_nM", "delta_nM", "peak_cradle_nM",
                 "branch_peak_change_vs_10us_percent", "cradle_peak_change_vs_10us_percent",
                 "max_abs_branch_diff_vs_10us_nM", "cicr", "clip_events"])


def table_single_runs(data_root: Path, out: Path):
    rows = []
    for set_name, builder in (("main", all_conditions), ("leaflet_width", leaflet_width_conditions)):
        d = folder(data_root, set_name)
        for name in builder():
            res = single(d, name)
            if res is None:
                continue
            r = res[0]
            rows.append(dict(set=set_name, condition=name, baseline_nM=r.baseline_nm, peak_nM=r.peak_nm,
                             delta_nM=r.delta_nm, peak_time_s=r.peak_time_s,
                             max_loop_gain_per_s=r.max_gain_per_s,
                             longest_gain_positive_s=r.longest_gain_positive_s,
                             cicr="yes" if r.cicr else "no"))
    if not rows:
        return missing("main", folder(data_root, "main"))
    write_csv(out / "single_runs_cicr.csv", rows)
    print_table("CICR classification of single runs", rows,
                ["condition", "delta_nM", "max_loop_gain_per_s", "cicr"])


def clip_count(results_dir: Path, name: str) -> int:
    import json
    m = json.loads((results_dir / f"{name}.manifest.json").read_text())
    return int(sum(m.get("clip_events", {}).values()))


def print_table(title, rows, cols):
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1 else f"{v:.2f}"
        return str(v)
    cells = [[fmt(r[c]) for c in cols] for r in rows]
    widths = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(cols)]
    print(f"\n{title}")
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--out", default="source_data")
    ap.add_argument("--only", nargs="+", choices=TABLE_GROUPS, help="build only these groups of tables")
    args = ap.parse_args()
    data_root, out = Path(args.data_root), Path(args.out)
    todo = set(args.only or TABLE_GROUPS)

    if "single" in todo:
        table_single_runs(data_root, out)
    if "ablation" in todo:
        table_ablation(data_root, out)
    if "sensitivity" in todo:
        table_sensitivity(data_root, out)
    if "dt" in todo:
        table_dt(data_root, out)
    if "fick" in todo:
        table_fick_single_runs(data_root, out)
    per_run, boundary_rows, fick_rows = [], None, None
    if "ensembles" in todo:
        ensemble_table(data_root, out, "seed_ensemble", SEED_ENSEMBLE_FREQS, SEED_ENSEMBLE_SPACINGS,
                       seed_ensemble_name, "table2_seed_ensemble.csv", "Table 2. Seed ensemble", per_run)
    if "ensembles" in todo or "fick" in todo:
        boundary_rows = ensemble_table(data_root, out, "boundary_ensemble", BOUNDARY_ENSEMBLE_FREQS,
                                       BOUNDARY_ENSEMBLE_SPACINGS, boundary_ensemble_name,
                                       "table2b_boundary_ensemble.csv", "Table 2b. Boundary ensemble", per_run)
    if "fick" in todo:
        fick_rows = ensemble_table(data_root, out, "boundary_ensemble_fick", BOUNDARY_ENSEMBLE_FREQS,
                                   BOUNDARY_ENSEMBLE_SPACINGS, boundary_ensemble_fick_name,
                                   "table2b_boundary_ensemble_fick.csv",
                                   "Table 2b with Fickian boundary exchange", per_run)
        table_fick_ensemble(boundary_rows, fick_rows, out)
    if per_run and "ensembles" in todo and "fick" in todo:
        write_csv(out / "ensemble_runs.csv", per_run)


if __name__ == "__main__":
    main()
