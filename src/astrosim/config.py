"""Simulation configuration.

A Config records every setting of a run (seed, time step, duration, firing
rate, synapse number, stimulation duration, onset spacing, parameter
variant and overrides). ``Config.manifest()`` adds the fully resolved
parameter set and the git commit, and is saved with every result.
"""
from __future__ import annotations

import dataclasses
import subprocess
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional

import yaml

from .params import Parameters, get_variant


@dataclass
class Config:
    name: str = "unnamed"
    variant: str = "corrected"  # "as_coded" or "corrected"

    seed: int = 1
    dt: float = 1e-5            # s
    sim_time: float = 10.0      # s
    save_period: int = 100      # save every N steps

    n_syn: int = 20
    freq_hz: float = 10.0       # Poisson firing rate
    poisson: bool = True        # Poisson vs regular spike train
    syn_stim_every: int = 1     # stimulate every Nth synapse
    # Use the dt-invariant Poisson generator and scale the spike current so
    # that the charge per spike does not depend on dt. Only set for the
    # time-step convergence checks.
    dt_invariant_stimulus: bool = False

    stim_start: float = 1.0     # s, onset of the first synapse's stimulation
    stim_len: float = 2.0       # s, stimulation duration per synapse
    staggered_onset: bool = False
    onset_spacing: float = 2.0  # s, spacing between synapse onsets when staggered
    i_mag: float = 10.0         # stimulus magnitude scale

    # Per-run parameter overrides, as {"group.field": value},
    # e.g. {"flags.J_er": 0}.
    param_overrides: dict = field(default_factory=dict)

    def resolve_parameters(self) -> Parameters:
        params = get_variant(self.variant)
        for dotted_key, value in self.param_overrides.items():
            params = _apply_override(params, dotted_key, value)
        return params

    def n_steps(self) -> int:
        return int(round(self.sim_time / self.dt)) + 1

    def to_dict(self) -> dict:
        return asdict(self)

    def to_yaml(self, path: Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        data = yaml.safe_load(Path(path).read_text())
        return cls(**data)

    def git_commit(self) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).resolve().parent,
            )
            if out.returncode == 0:
                return out.stdout.strip()
        except Exception:
            pass
        return None

    def manifest(self) -> dict:
        """Config, resolved parameters and code commit for one run."""
        return {
            "config": self.to_dict(),
            "resolved_parameters": dataclasses.asdict(self.resolve_parameters()),
            "code_commit": self.git_commit(),
        }


def _apply_override(params: Parameters, dotted_key: str, value) -> Parameters:
    parts = dotted_key.split(".")
    if len(parts) != 2:
        raise ValueError(f"param_overrides keys must be 'group.field', got {dotted_key!r}")
    group_name, field_name = parts
    group = getattr(params, group_name)
    new_group = replace(group, **{field_name: value})
    return replace(params, **{group_name: new_group})
