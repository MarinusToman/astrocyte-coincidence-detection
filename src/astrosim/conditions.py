"""Named simulation conditions for every result in the paper.

Each function returns {name: Config}. The condition sets are:

    main                17 single runs (Figures 3-7; Section 3.4 single runs)
    ablation            4   (Table 1, Figure 10)
    sensitivity         10  (Table 3, Figure 11)
    dt_convergence      9   (time-step check, three conditions x three dt)
    dt_convergence_sub  3   (time-step check, sub-threshold condition)
    seed_ensemble       270 (Table 2, Figures 8 and 9)
    boundary_ensemble   180 (Table 2b)
    leaflet_width       2   (100 nm leaflet check, Section 3.5)
    main_fick           17  (main runs with Fickian boundary exchange)
    boundary_ensemble_fick 180 (boundary ensemble with Fickian boundary exchange)

All sets use the CORRECTED parameters by default.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict, List, Tuple

from .config import Config
from .params import get_variant

BASE_KWARGS = dict(
    dt=1e-5, sim_time=10.0, save_period=100, n_syn=20, freq_hz=10.0,
    poisson=True, syn_stim_every=1, stim_start=1.0, stim_len=2.0,
    staggered_onset=False, onset_spacing=2.0, i_mag=10.0, seed=1,
)

BASELINE_NAME = "baseline_10hz_20syn_2s_ER_on"

# Staggered-onset runs use a 25 s window so that later synapses can fire.
# The AS_CODED variant keeps the original 10 s window.
ONSET_SPACING_SIM_TIME_CORRECTED = 25.0


def _base(variant: str) -> Config:
    return Config(name=BASELINE_NAME, variant=variant, **BASE_KWARGS)


# --- Main single-run conditions ----------------------------------------------

def all_conditions(variant: str = "corrected") -> Dict[str, Config]:
    """The 17 single-run conditions. The baseline is shared by the frequency
    (10 Hz), synapse-number (20) and duration (2 s) sweeps."""
    base = _base(variant)
    conds: Dict[str, Config] = {BASELINE_NAME: base}

    conds["ER_off"] = replace(base, name="ER_off", param_overrides={"flags.J_er": 0})

    for f in (5, 20, 30, 40):
        name = f"freq_{f}hz"
        conds[name] = replace(base, name=name, freq_hz=float(f))

    for n in (10, 30, 40, 50):
        name = f"nsyn_{n}"
        conds[name] = replace(base, name=name, n_syn=n)

    for dur in (0.5, 1.0):
        name = f"duration_{dur}s"
        conds[name] = replace(base, name=name, stim_len=dur)

    for spacing in (0.0, 0.25, 0.5, 1.0, 2.0):
        name = f"onset_spacing_{spacing}s"
        extra = {"sim_time": ONSET_SPACING_SIM_TIME_CORRECTED} if variant == "corrected" else {}
        conds[name] = replace(
            base, name=name, staggered_onset=True, onset_spacing=spacing, stim_len=2.0, **extra,
        )

    assert len(conds) == 17
    return conds


# Figure panels built from the main conditions: (figure, [(condition, legend label)]).
SWEEPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("figure3_leaflet_traces", [(BASELINE_NAME, "leaflet traces")]),
    ("figure4_ER_comparison", [(BASELINE_NAME, "With ER"), ("ER_off", "Without ER")]),
    ("figure5_frequency_comparison", [
        ("freq_5hz", "5 Hz"), (BASELINE_NAME, "10 Hz"), ("freq_20hz", "20 Hz"),
        ("freq_30hz", "30 Hz"), ("freq_40hz", "40 Hz"),
    ]),
    ("figure6_synapse_number_comparison", [
        ("nsyn_10", "10 syn"), (BASELINE_NAME, "20 syn"), ("nsyn_30", "30 syn"),
        ("nsyn_40", "40 syn"), ("nsyn_50", "50 syn"),
    ]),
    ("figure7_duration_comparison", [
        ("duration_0.5s", "0.5 s"), ("duration_1.0s", "1 s"), (BASELINE_NAME, "2 s"),
    ]),
]


# --- Mechanism ablation --------------------------------------------------------
#
# The full model and three single-pathway removals at the baseline stimulus.
ABLATION_CONDITIONS = {
    "ablation_full": {},
    "ablation_no_ip3_diffusion": {"flags.IP3_diff_proc": 0},
    "ablation_no_glu_spillover": {"flags.glu_spillover_proc": 0},
    "ablation_no_ca_transfer": {"flags.ICa_proc": 0},
}

ABLATION_SWEEP: List[Tuple[str, str]] = [
    ("ablation_full", "Full model"),
    ("ablation_no_ip3_diffusion", "No leaflet-to-branch IP3 diffusion"),
    ("ablation_no_ca_transfer", "No leaflet-to-branch Ca2+ exchange"),
    ("ablation_no_glu_spillover", "No direct glutamate spillover"),
]


def ablation_conditions(variant: str = "corrected") -> Dict[str, Config]:
    base = _base(variant)
    return {name: replace(base, name=name, param_overrides=dict(ov))
            for name, ov in ABLATION_CONDITIONS.items()}


# --- Time-step convergence ----------------------------------------------------
#
# Three conditions at three step sizes, with a dt-invariant stimulus so that
# every dt sees the same spike times and the same charge per spike.
DT_CONVERGENCE_REPS = ("freq_5hz", BASELINE_NAME, "freq_40hz")
DT_CONVERGENCE_VALUES = (1e-5, 5e-6, 1e-6)

# A condition without CICR, at the same three step sizes.
DT_CONVERGENCE_SUB_REP = "duration_0.5s"
DT_CONVERGENCE_SUB_VALUES = DT_CONVERGENCE_VALUES


def _dt_set(variant: str, reps, values) -> Dict[str, Config]:
    base_all = all_conditions(variant)
    conds: Dict[str, Config] = {}
    for rep_name in reps:
        for dt in values:
            name = f"dtconv_{rep_name}_dt{dt:g}"
            conds[name] = replace(base_all[rep_name], name=name, dt=dt, dt_invariant_stimulus=True)
    return conds


def dt_convergence_conditions(variant: str = "corrected") -> Dict[str, Config]:
    return _dt_set(variant, DT_CONVERGENCE_REPS, DT_CONVERGENCE_VALUES)


def dt_convergence_subthreshold_conditions(variant: str = "corrected") -> Dict[str, Config]:
    return _dt_set(variant, (DT_CONVERGENCE_SUB_REP,), DT_CONVERGENCE_SUB_VALUES)


# --- Local sensitivity analysis -------------------------------------------------
#
# Each parameter is changed by -20% and +20%, one at a time, at the baseline
# stimulus.
SENSITIVITY_PARAMS: Dict[str, str] = {
    "leaflet_D_Ca": "leaflet.D_Ca",
    "leaflet_D_IP3": "leaflet.D_IP3",
    "leaflet_length": "leaflet.length",
    "cicr_c1": "cicr.c1",
    "glu_spillover_frac": "ip3.branch_glu_spillover_frac",
}
SENSITIVITY_LABELS: Dict[str, str] = {
    "glu_spillover_frac": "Glutamate spillover fraction",
    "cicr_c1": "ER volume ratio (c1)",
    "leaflet_length": "Leaflet length",
    "leaflet_D_Ca": "Leaflet Ca2+ diffusion coefficient",
    "leaflet_D_IP3": "Leaflet IP3 diffusion coefficient",
}
SENSITIVITY_DELTAS = (-0.2, 0.2)


def sensitivity_name(label: str, delta: float) -> str:
    return f"sens_{label}_{'plus' if delta > 0 else 'minus'}{abs(int(round(delta * 100)))}"


def sensitivity_conditions(variant: str = "corrected") -> Dict[str, Config]:
    """10 conditions. The unperturbed reference is the main baseline."""
    params = get_variant(variant)
    base = _base(variant)
    conds: Dict[str, Config] = {}
    for label, dotted_key in SENSITIVITY_PARAMS.items():
        group_name, field_name = dotted_key.split(".")
        base_value = getattr(getattr(params, group_name), field_name)
        for delta in SENSITIVITY_DELTAS:
            name = sensitivity_name(label, delta)
            conds[name] = replace(base, name=name, param_overrides={dotted_key: base_value * (1.0 + delta)})
    return conds


# --- Stochastic ensembles -------------------------------------------------------
#
# seed_ensemble: 5, 7.5 and 10 Hz x 0.5, 1.0 and 2.0 s onset spacing, 30
# seeds each, 25 s window. At 2.0 s spacing only synapses with onset before
# 25 s (12 of 20) are stimulated.
#
# boundary_ensemble: 5 and 10 Hz x 0, 0.25 and 0.375 s onset spacing, 30
# seeds each, 15 s window (the last window at 0.375 s spacing closes at
# 10.125 s).
N_SEEDS = 30
SEED_ENSEMBLE_FREQS = (5.0, 7.5, 10.0)
SEED_ENSEMBLE_SPACINGS = (0.5, 1.0, 2.0)
SEED_ENSEMBLE_SIM_TIME = ONSET_SPACING_SIM_TIME_CORRECTED
BOUNDARY_ENSEMBLE_FREQS = (5.0, 10.0)
BOUNDARY_ENSEMBLE_SPACINGS = (0.0, 0.25, 0.375)
BOUNDARY_ENSEMBLE_SIM_TIME = 15.0


def seed_ensemble_name(freq: float, spacing: float, seed: int) -> str:
    return f"seedens_f{freq:g}hz_s{spacing:g}s_seed{seed}"


def boundary_ensemble_name(freq: float, spacing: float, seed: int) -> str:
    return f"boundary_f{freq:g}hz_s{spacing:g}s_seed{seed}"


def _ensemble(freqs, spacings, sim_time, name_fn: Callable, variant: str) -> Dict[str, Config]:
    if variant != "corrected":
        raise ValueError("the stochastic ensembles use the corrected variant only")
    conds: Dict[str, Config] = {}
    for freq in freqs:
        for spacing in spacings:
            for seed in range(N_SEEDS):
                name = name_fn(freq, spacing, seed)
                conds[name] = Config(name=name, variant=variant, **{
                    **BASE_KWARGS, "freq_hz": freq, "staggered_onset": True,
                    "onset_spacing": spacing, "stim_len": 2.0, "sim_time": sim_time, "seed": seed,
                })
    return conds


def seed_ensemble_conditions(variant: str = "corrected") -> Dict[str, Config]:
    return _ensemble(SEED_ENSEMBLE_FREQS, SEED_ENSEMBLE_SPACINGS, SEED_ENSEMBLE_SIM_TIME,
                     seed_ensemble_name, variant)


def boundary_ensemble_conditions(variant: str = "corrected") -> Dict[str, Config]:
    return _ensemble(BOUNDARY_ENSEMBLE_FREQS, BOUNDARY_ENSEMBLE_SPACINGS, BOUNDARY_ENSEMBLE_SIM_TIME,
                     boundary_ensemble_name, variant)


# --- Leaflet-width check ---------------------------------------------------------
#
# The model leaflet cross-section corresponds to a 20 nm diameter. A 100 nm
# leaflet has 25 times the cross-section. Leaflet transfer is
# (D / L) * dC * A, so scaling both leaflet diffusion coefficients by 25 is
# equivalent to a 25-fold cross-section.
LEAFLET_WIDTH_SCALE = 25.0


def leaflet_width_conditions(variant: str = "corrected") -> Dict[str, Config]:
    p = get_variant(variant)
    overrides = {
        "leaflet.D_Ca": p.leaflet.D_Ca * LEAFLET_WIDTH_SCALE,
        "leaflet.D_IP3": p.leaflet.D_IP3 * LEAFLET_WIDTH_SCALE,
    }
    base = _base(variant)
    return {
        "leaflet_100nm": replace(base, name="leaflet_100nm", param_overrides=dict(overrides)),
        "leaflet_100nm_no_glu_spillover": replace(
            base, name="leaflet_100nm_no_glu_spillover",
            param_overrides={**overrides, "flags.glu_spillover_proc": 0}),
    }


# --- Fickian boundary exchange ----------------------------------------------------
#
# The main single runs and the boundary ensemble repeated with Fickian
# branch boundary exchange in place of Eq. 4 (see params.BranchGeometry).
# Names carry the suffix "_fick".
FICK_OVERRIDE = {"branch.soma_exchange": "fick"}
FICK_SUFFIX = "_fick"


def _with_fick(conds: Dict[str, Config]) -> Dict[str, Config]:
    return {name + FICK_SUFFIX: replace(cfg, name=name + FICK_SUFFIX,
                                        param_overrides={**cfg.param_overrides, **FICK_OVERRIDE})
            for name, cfg in conds.items()}


def main_fick_conditions(variant: str = "corrected") -> Dict[str, Config]:
    return _with_fick(all_conditions(variant))


def boundary_ensemble_fick_conditions(variant: str = "corrected") -> Dict[str, Config]:
    return _with_fick(boundary_ensemble_conditions(variant))


def boundary_ensemble_fick_name(freq: float, spacing: float, seed: int) -> str:
    return boundary_ensemble_name(freq, spacing, seed) + FICK_SUFFIX


# --- Registry ---------------------------------------------------------------------
#
# Set name -> (builder, default output directory).
CONDITION_SETS: Dict[str, Tuple[Callable[[str], Dict[str, Config]], str]] = {
    "main": (all_conditions, "results"),
    "ablation": (ablation_conditions, "results_ablation"),
    "sensitivity": (sensitivity_conditions, "results_sensitivity"),
    "dt_convergence": (dt_convergence_conditions, "results_dtconv"),
    "dt_convergence_sub": (dt_convergence_subthreshold_conditions, "results_dtconv_sub"),
    "seed_ensemble": (seed_ensemble_conditions, "results_seedens"),
    "boundary_ensemble": (boundary_ensemble_conditions, "results_boundary"),
    "leaflet_width": (leaflet_width_conditions, "results_leaflet_width"),
    "main_fick": (main_fick_conditions, "results_fick"),
    "boundary_ensemble_fick": (boundary_ensemble_fick_conditions, "results_boundary_fick"),
}


def quick_version(cfg: Config) -> Config:
    """Shortened copy of a condition for pipeline testing (0.3 s, stimulus
    from 0.1 to 0.2 s). The output is not scientifically meaningful."""
    return replace(cfg, sim_time=0.3, stim_start=0.1, stim_len=0.1,
                   onset_spacing=cfg.onset_spacing * 0.05, save_period=10)
