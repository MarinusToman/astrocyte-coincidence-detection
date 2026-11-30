#!/usr/bin/env python3
"""Draw Figures 3-11 from saved results and write the data behind each
figure as CSV to source_data/.

Figures 9 and 11 are drawn from table2_seed_ensemble.csv and
table3_sensitivity.csv, so run make_tables.py first (reproduce.py does
this). A figure whose inputs are missing is skipped with a message.

Usage:
    python scripts/make_figures.py [--data-root .] [--out figures] [--source-data source_data]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.analysis import Z_95  # noqa: E402
from astrosim.conditions import (  # noqa: E402
    ABLATION_SWEEP, BASELINE_NAME, CONDITION_SETS, N_SEEDS, SEED_ENSEMBLE_SPACINGS, SWEEPS,
    seed_ensemble_name,
)
from astrosim.io import load_run, run_exists  # noqa: E402

ENSEMBLE_FREQ_HZ = 10.0  # frequency shown in Figures 8 and 9
PARTIAL_RECRUITMENT_SPACING_S = 2.0
DPI = 300


def folder(data_root: Path, set_name: str) -> Path:
    return data_root / CONDITION_SETS[set_name][1]


def write_columns(path: Path, columns: dict, fmt="%.10g"):
    """Write equal-length columns {header: array} to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    data = np.column_stack([np.asarray(columns[n], dtype=float) for n in names])
    np.savetxt(path, data, delimiter=",", header=",".join(names), comments="", fmt=fmt)


def read_csv(path: Path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)
    print(f"Wrote {out / name}.png")


def have(results_dir: Path, names, label):
    absent = [n for n in names if not run_exists(results_dir, n)]
    if absent:
        print(f"Skipping {label}: missing {absent} in {results_dir}")
        return False
    return True


# --- Figures 3-7 and 10: single-run traces ------------------------------------

def figure3(results_dir: Path, out: Path, src: Path):
    if not have(results_dir, [BASELINE_NAME], "figure3"):
        return
    data, cfg = load_run(results_dir, BASELINE_NAME, ["time", "Ca_i"])
    t, ca = data["time"], data["Ca_i"] * 1e9
    fig, ax = plt.subplots(figsize=(7, 4))
    for j in range(ca.shape[0]):
        ax.plot(t, ca[j], color="0.5", linewidth=0.7)
    ax.axvspan(cfg["stim_start"], cfg["stim_start"] + cfg["stim_len"], color="0.85", alpha=0.5, zorder=0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("[Ca$^{2+}$]$_{PsC}$ (nM)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, "figure3_leaflet_traces")
    cols = {"time_s": t}
    cols.update({f"Ca_PsC_{j + 1:02d}_nM": ca[j] for j in range(ca.shape[0])})
    write_columns(src / "figure3_leaflet_traces.csv", cols)


def trace_comparison(results_dir: Path, out: Path, src: Path, fig_name: str, members):
    if not have(results_dir, [c for c, _ in members], fig_name):
        return
    fig, (ax_ca, ax_ip3) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    cols = {}
    for cond, label in members:
        data, _ = load_run(results_dir, cond, ["time", "Ca_ast", "IP3"])
        t = data["time"]
        if "time_s" in cols and len(cols["time_s"]) != len(t):
            raise ValueError(f"{fig_name}: conditions have different time axes")
        cols["time_s"] = t
        cols[f"Ca_branch_{cond}_nM"] = data["Ca_ast"] * 1e9
        cols[f"IP3_branch_{cond}_nM"] = data["IP3"] * 1e9
        ax_ca.plot(t, data["Ca_ast"] * 1e9, label=label, linewidth=1.8)
        ax_ip3.plot(t, data["IP3"] * 1e9, label=label, linewidth=1.8)
    ax_ca.set_ylabel("[Ca$^{2+}$]$_b$ (nM)")
    ax_ip3.set_ylabel("[IP$_3$]$_b$ (nM)")
    ax_ip3.set_xlabel("Time (s)")
    ax_ca.legend(fontsize=8, frameon=False)
    ax_ca.grid(alpha=0.3)
    ax_ip3.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out, fig_name)
    write_columns(src / f"{fig_name}.csv", cols)


# --- Figures 8 and 9: onset-spacing ensemble -------------------------------------

def figure8(results_dir: Path, out: Path, src: Path):
    spacings = list(SEED_ENSEMBLE_SPACINGS)
    fig, axes = plt.subplots(1, len(spacings), figsize=(4.5 * len(spacings), 3.8), sharey=True)
    cols, drawn = {}, False
    for ax, spacing in zip(np.atleast_1d(axes), spacings):
        rows, t = [], None
        for seed in range(N_SEEDS):
            name = seed_ensemble_name(ENSEMBLE_FREQ_HZ, spacing, seed)
            if not run_exists(results_dir, name):
                continue
            data, cfg = load_run(results_dir, name, ["time", "Ca_ast"])
            t = data["time"]
            ca = data["Ca_ast"] * 1e9
            rows.append(ca - ca[t < cfg["stim_start"]].mean())
        if not rows:
            ax.set_title(f"{spacing:g} s spacing (no data)")
            continue
        drawn = True
        m = np.vstack(rows)
        mean = m.mean(axis=0)
        ci = Z_95 * m.std(axis=0, ddof=1) / np.sqrt(m.shape[0]) if m.shape[0] > 1 else np.zeros_like(mean)
        cols["time_s"] = t
        cols[f"mean_delta_Ca_{spacing:g}s_nM"] = mean
        cols[f"ci95_{spacing:g}s_nM"] = ci
        ax.plot(t, mean, color="k", linewidth=1.6)
        ax.fill_between(t, mean - ci, mean + ci, color="k", alpha=0.2, linewidth=0)
        ax.set_title(f"{spacing:g} s spacing (n = {m.shape[0]})")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)
        if spacing == PARTIAL_RECRUITMENT_SPACING_S:
            onsets = cfg["stim_start"] + spacing * np.arange(cfg["n_syn"])
            n_rec = int(np.sum(onsets < cfg["sim_time"]))
            ax.text(0.97, 0.95, f"only {n_rec}/{cfg['n_syn']} synapses\nreached onset in {cfg['sim_time']:g} s",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, style="italic", color="0.35")
    if not drawn:
        plt.close(fig)
        print(f"Skipping figure8: no seed-ensemble results in {results_dir}")
        return
    np.atleast_1d(axes)[0].set_ylabel(r"Baseline-subtracted [Ca$^{2+}$]$_b$ (nM)")
    fig.suptitle(f"{ENSEMBLE_FREQ_HZ:g} Hz, mean and 95% CI across {N_SEEDS} seeds", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, out, "figure8_onset_spacing_traces")
    write_columns(src / "figure8_onset_spacing_traces.csv", cols)


def figure9(out: Path, src: Path):
    table = src / "table2_seed_ensemble.csv"
    if not table.exists():
        print(f"Skipping figure9: {table} not found (run make_tables.py first)")
        return
    rows = [r for r in read_csv(table) if float(r["freq_hz"]) == ENSEMBLE_FREQ_HZ]
    if not rows:
        print(f"Skipping figure9: no {ENSEMBLE_FREQ_HZ:g} Hz rows in {table}")
        return
    sp = np.array([float(r["spacing_s"]) for r in rows])
    pk, pk_ci = (np.array([float(r[k]) for r in rows]) for k in ("peak_delta_mean_nM", "peak_delta_ci95_nM"))
    lt, lt_ci = (np.array([float(r[k]) for r in rows])
                 for k in ("latency_from_mean_onset_mean_s", "latency_from_mean_onset_ci95_s"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.8, 6.0), sharex=True)
    ax1.errorbar(sp, pk, yerr=pk_ci, fmt="-o", color="k", capsize=3)
    ax1.set_ylabel(r"Peak $\Delta$[Ca$^{2+}$]$_b$ (nM)")
    ax1.grid(alpha=0.3)
    ax2.errorbar(sp, lt, yerr=lt_ci, fmt="-o", color="k", capsize=3)
    ax2.set_ylabel("Time to peak from mean\nonset of fired synapses (s)")
    ax2.set_xlabel("Synaptic onset spacing (s)")
    ax2.grid(alpha=0.3)
    if PARTIAL_RECRUITMENT_SPACING_S in sp:
        i = int(np.where(sp == PARTIAL_RECRUITMENT_SPACING_S)[0][0])
        recruited = float(rows[i]["recruited_fraction_mean"])
        for ax, y in ((ax1, pk), (ax2, lt)):
            ax.annotate("*", (sp[i], y[i]), textcoords="offset points", xytext=(6, 6), fontsize=13, color="0.35")
        fig.text(0.02, 0.005, f"* partial recruitment at {sp[i]:g} s spacing "
                 f"({recruited * 100:.0f}% of synapses fired)",
                 fontsize=7.5, style="italic", color="0.35")
    fig.suptitle(f"{ENSEMBLE_FREQ_HZ:g} Hz, mean and 95% CI across {N_SEEDS} seeds", fontsize=10)
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    save(fig, out, "figure9_onset_spacing_summary")
    write_columns(src / "figure9_onset_spacing_summary.csv", {
        "spacing_s": sp, "peak_delta_mean_nM": pk, "peak_delta_ci95_nM": pk_ci,
        "latency_from_mean_onset_mean_s": lt, "latency_from_mean_onset_ci95_s": lt_ci,
    })


# --- Figure 11: sensitivity --------------------------------------------------------

def figure11(out: Path, src: Path):
    table = src / "table3_sensitivity.csv"
    if not table.exists():
        print(f"Skipping figure11: {table} not found (run make_tables.py first)")
        return
    rows = read_csv(table)[::-1]  # largest effect at the top
    labels = [r["parameter"] for r in rows]
    lo = [float(r["percent_change_minus20"]) for r in rows]
    hi = [float(r["percent_change_plus20"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    y = np.arange(len(labels))
    ax.barh(y, hi, color="#c0392b", label="+20%")
    ax.barh(y, lo, color="#2980b9", label="-20%")
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("% change in peak baseline-subtracted [Ca$^{2+}$]$_b$")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    save(fig, out, "figure11_sensitivity")
    with open(src / "figure11_sensitivity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "percent_change_minus20", "percent_change_plus20"])
        w.writerows(zip(labels[::-1], lo[::-1], hi[::-1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--source-data", default="source_data")
    args = ap.parse_args()
    root, out, src = Path(args.data_root), Path(args.out), Path(args.source_data)

    main_dir = folder(root, "main")
    figure3(main_dir, out, src)
    for fig_name, members in SWEEPS[1:]:
        trace_comparison(main_dir, out, src, fig_name, members)
    figure8(folder(root, "seed_ensemble"), out, src)
    figure9(out, src)
    trace_comparison(folder(root, "ablation"), out, src, "figure10_ablation", ABLATION_SWEEP)
    figure11(out, src)


if __name__ == "__main__":
    main()
