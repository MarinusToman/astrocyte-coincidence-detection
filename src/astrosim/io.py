"""Saving and loading results.

Each run is saved as three files named after the condition:

* ``<name>.npz``: every saved array (compressed NumPy archive).
* ``<name>.manifest.json``: config, resolved parameters, code commit and
  lower-bound clipping counts.
* ``<name>.branch_traces.csv``: time, branch [Ca2+] and branch [IP3] in nM.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import Config
from .model import SimulationResult

SAVED_ARRAYS = [
    "time", "V_pre", "V_post", "Glu", "I_Ca_pre", "I_Ca_post", "I_Na_pre",
    "I_Na_post", "I_K_pre", "I_K_post", "I_Ca_psc", "I_Ca_proc", "I_Na_psc",
    "I_Na_proc", "I_K_psc", "I_K_proc", "I_Ca_soma", "Ca_i", "Na_i", "K_i",
    "Ca_e", "Na_e", "K_e", "Ca_pre", "IP3_i", "Ca_ast", "Na_ast", "K_ast", "IP3",
]


def save_result(result: SimulationResult, cfg: Config, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = {name: getattr(result, name) for name in SAVED_ARRAYS}
    if result.spikes is not None:
        arrays["spikes"] = result.spikes.astype(np.uint8)

    np.savez_compressed(out_dir / f"{cfg.name}.npz", **arrays)

    manifest = cfg.manifest()
    manifest["clip_events"] = result.clip_events
    (out_dir / f"{cfg.name}.manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    csv_path = out_dir / f"{cfg.name}.branch_traces.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "Ca_branch_nM", "IP3_branch_nM"])
        for t, ca, ip3 in zip(result.time, result.Ca_ast * 1e9, result.IP3 * 1e9):
            w.writerow([f"{t:.6f}", f"{ca:.6f}", f"{ip3:.6f}"])


def load_result(path_npz: Path, keys=None) -> dict:
    """Load saved arrays; ``keys`` limits which arrays are read."""
    with np.load(path_npz) as d:
        names = d.files if keys is None else [k for k in keys if k in d.files]
        return {k: d[k] for k in names}


def load_run(results_dir: Path, name: str, keys=None):
    """Return (arrays, config_dict) for a saved run."""
    results_dir = Path(results_dir)
    data = load_result(results_dir / f"{name}.npz", keys)
    manifest = json.loads((results_dir / f"{name}.manifest.json").read_text())
    return data, manifest["config"]


def run_exists(results_dir: Path, name: str) -> bool:
    results_dir = Path(results_dir)
    return (results_dir / f"{name}.npz").exists() and (results_dir / f"{name}.manifest.json").exists()
