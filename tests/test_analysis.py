"""Tests for the CICR criterion, summary statistics, condition sets and the
dt-invariant stimulus."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.analysis import (  # noqa: E402
    classify_cicr, er_net_flux, loop_gain, recruitment, reconstruct_h, summarise_family,
    summarise_run, wilson_interval,
)
from astrosim.branch import er_cicr_step  # noqa: E402
from astrosim.conditions import (  # noqa: E402
    ABLATION_CONDITIONS, BASELINE_NAME, CONDITION_SETS, DT_CONVERGENCE_REPS, DT_CONVERGENCE_VALUES,
    N_SEEDS, SEED_ENSEMBLE_FREQS, SEED_ENSEMBLE_SPACINGS, SENSITIVITY_PARAMS, all_conditions,
    quick_version,
)
from astrosim.config import Config  # noqa: E402
from astrosim.io import load_run, save_result  # noqa: E402
from astrosim.model import SPIKE_CURRENT_CALIBRATION_DT, run_simulation  # noqa: E402
from astrosim.params import CORRECTED  # noqa: E402
from astrosim.stimulus import (  # noqa: E402
    poisson_spike_times, poisson_spike_train, poisson_spike_train_dt_invariant, spike_mask_from_times,
    stimulation_windows,
)

REST = (100e-9, 160e-9, CORRECTED.cicr.h0)
FICK = replace(CORRECTED, branch=replace(CORRECTED.branch, soma_exchange="fick"))


# --- CICR criterion ------------------------------------------------------------

def test_er_flux_matches_model_update():
    """The analysis flux equals the flux the model integrates."""
    for ca, ip3, h in [REST, (300e-9, 400e-9, 0.6), (1e-6, 250e-9, 0.4)]:
        J, _, _ = er_cicr_step(ca, ip3, h, CORRECTED.cicr, 1e-5)
        assert er_net_flux(ca, ip3, h, CORRECTED) == pytest.approx(J, rel=1e-9, abs=1e-18)


def test_rest_is_stable_fixed_point():
    assert abs(er_net_flux(*REST, CORRECTED)) < 1e-11  # M/s
    g_nernst = loop_gain(np.array([REST[0]]), REST[1], REST[2], CORRECTED)[0]
    g_fick = loop_gain(np.array([REST[0]]), REST[1], REST[2], FICK)[0]
    assert g_nernst == pytest.approx(-2.46, abs=0.02)
    # the two boundary forms differ only in the boundary slope: -D/L^2 vs -0.028 /s
    assert g_nernst - g_fick == pytest.approx(0.08 - 0.0277, abs=1e-3)


def test_boundary_exchange_forms():
    """Both forms give zero flux at rest, both presets use Eq. 4, and the
    Fickian flux is (D/L)(C - Cs)."""
    from astrosim.branch import process_step
    from astrosim.params import AS_CODED

    assert CORRECTED.branch.soma_exchange == "nernst" and AS_CODED.branch.soma_exchange == "nernst"
    z = np.zeros(2)
    for p in (CORRECTED, FICK):
        flags = replace(p.flags, J_er=0)
        for ca in (100e-9, 300e-9):
            ca_new, _, _, i_density, *_ = process_step(ca, 15e-3, 130e-3, z, z, z, flags, p.cicr.h0, 160e-9,
                                                       z, z, p.branch, p.cicr, p.ip3, 1e-5, False,
                                                       p.leaflet.cross_section_area)
            if ca == 100e-9:
                assert i_density == 0.0 and ca_new == ca
            elif p is FICK:
                expected = -(p.branch.D_Ca / p.branch.length ** 2) * (ca - 100e-9) * 1e-5
                assert ca_new - ca == pytest.approx(expected, rel=1e-9)


def _isolated_branch(ip3_step_nm, dt=1e-4, T=6.0):
    """Branch ER system with Eq. 4 boundary exchange, driven by an IP3 step
    from 1 to 3 s."""
    from astrosim.analysis import _soma_slope_constant
    k = _soma_slope_constant(CORRECTED)
    n = int(T / dt)
    t = np.arange(n) * dt
    ip3 = np.where((t >= 1.0) & (t < 3.0), ip3_step_nm * 1e-9, 160e-9)
    ca = np.empty(n)
    h = CORRECTED.cicr.h0
    ca[0] = 100e-9
    for i in range(n - 1):
        J, _, h = er_cicr_step(ca[i], ip3[i], h, CORRECTED.cicr, dt)
        ca[i + 1] = ca[i] + dt * (J + k * np.log(100e-9 / ca[i]))
    return t, ca, ip3


def test_classifier_separates_weak_and_strong_ip3_input():
    t, ca, ip3 = _isolated_branch(170)
    weak = classify_cicr(t, ca, ip3, CORRECTED, stim_start=1.0)
    t, ca, ip3 = _isolated_branch(320)
    strong = classify_cicr(t, ca, ip3, CORRECTED, stim_start=1.0)
    assert not weak.cicr and weak.max_gain_per_s < 0
    assert strong.cicr and strong.max_gain_per_s > 0
    assert strong.delta_nm > weak.delta_nm > 0


def test_reconstructed_h_matches_integrated_h():
    dt = 1e-5
    n = 200_000
    t = np.arange(n) * dt
    ip3 = np.where(t >= 0.5, 400e-9, 160e-9)
    ca = 100e-9 + 200e-9 * np.clip(t - 0.5, 0, None)
    h = np.empty(n)
    h[0] = CORRECTED.cicr.h0
    for i in range(n - 1):
        h[i + 1] = er_cicr_step(ca[i], ip3[i], h[i], CORRECTED.cicr, dt)[2]
    sub = slice(None, None, 100)  # reconstruct from 1 ms samples, as saved
    h_rec = reconstruct_h(t[sub], ca[sub], ip3[sub], CORRECTED)
    assert np.max(np.abs(h_rec - h[sub])) < 1e-3


def test_wilson_interval():
    p, lo, hi = wilson_interval(1, 30)
    assert (round(p, 3), round(lo, 3), round(hi, 3)) == (0.033, 0.006, 0.167)
    assert wilson_interval(30, 30)[1] == pytest.approx(0.886, abs=1e-3)
    assert wilson_interval(0, 30)[2] == pytest.approx(0.114, abs=1e-3)


def test_er_off_run_is_not_cicr(tmp_path):
    cfg = replace(all_conditions()["ER_off"], sim_time=2.0)
    save_result(run_simulation(cfg), cfg, tmp_path)
    data, saved_cfg = load_run(tmp_path, "ER_off")
    s = summarise_run(data, saved_cfg)
    assert not s.cicr
    assert s.delta_nm < 2.0


# --- Recruitment and family summaries -------------------------------------------

def test_recruitment_against_hand_computed_case():
    n_syn, dt, stim_start, stim_len, spacing = 6, 1e-5, 1.0, 0.5, 1.0
    n_steps = int(round(4.0 / dt))
    iStart, _ = stimulation_windows(n_syn, stim_start, stim_len, dt, staggered=True, nISI=spacing)
    spikes = np.zeros((n_syn, n_steps), dtype=np.uint8)
    for j in (0, 1, 2):  # onsets 1, 2, 3 s fire; onsets 4, 5, 6 s are outside the trace
        spikes[j, iStart[j]] = 1
    cfg = dict(n_syn=n_syn, dt=dt, stim_start=stim_start, stim_len=stim_len,
               staggered_onset=True, onset_spacing=spacing)
    frac, onset = recruitment({"spikes": spikes}, cfg)
    assert frac == pytest.approx(0.5)
    assert onset == pytest.approx(2.0)


def test_latency_is_averaged_over_all_runs():
    from astrosim.analysis import RunSummary
    def run(cicr, peak_t):
        return RunSummary(cicr, 0.0, 0.0, 100.0, 120.0, peak_t, 20.0, 0.7)
    fam = summarise_family([(run(True, 5.0), 1.0, 2.0), (run(False, 7.0), 1.0, 2.0)])
    assert fam["n_cicr"] == 1
    assert fam["latency_from_mean_onset_mean_s"] == pytest.approx(4.0)


# --- Condition sets ---------------------------------------------------------------

def test_condition_set_sizes():
    sizes = {name: len(builder("corrected")) for name, (builder, _) in CONDITION_SETS.items()}
    assert sizes == {"main": 17, "ablation": 4, "sensitivity": 10, "dt_convergence": 9,
                     "dt_convergence_sub": 3, "seed_ensemble": 270, "boundary_ensemble": 180,
                     "leaflet_width": 2, "main_fick": 17, "boundary_ensemble_fick": 180}
    assert len(all_conditions("as_coded")) == 17


def test_condition_names_are_unique_across_sets():
    names = [n for builder, _ in CONDITION_SETS.values() for n in builder("corrected")]
    assert len(names) == len(set(names))


def test_ablation_flags():
    conds = CONDITION_SETS["ablation"][0]("corrected")
    assert set(conds) == set(ABLATION_CONDITIONS)
    f = conds["ablation_no_glu_spillover"].resolve_parameters().flags
    assert (f.glu_spillover_proc, f.IP3_diff_proc, f.ICa_proc) == (0, 1, 1)


def test_ablation_flags_change_the_simulation():
    base = Config(name="full", variant="corrected", sim_time=0.05, save_period=5, n_syn=4,
                  stim_start=0.01, stim_len=0.03)
    full = run_simulation(base)
    for key in ("flags.IP3_diff_proc", "flags.glu_spillover_proc", "flags.ICa_proc"):
        abl = run_simulation(replace(base, param_overrides={key: 0}))
        assert np.max(np.abs(full.Ca_ast - abl.Ca_ast)) > 1e-15 or np.max(np.abs(full.IP3 - abl.IP3)) > 1e-15


def test_sensitivity_perturbations():
    conds = CONDITION_SETS["sensitivity"][0]("corrected")
    assert len(conds) == 2 * len(SENSITIVITY_PARAMS)
    c = conds["sens_glu_spillover_frac_plus20"].resolve_parameters()
    assert c.ip3.branch_glu_spillover_frac == pytest.approx(0.12)


def test_seed_ensemble_seeds_differ():
    conds = CONDITION_SETS["seed_ensemble"][0]("corrected")
    assert len(conds) == len(SEED_ENSEMBLE_FREQS) * len(SEED_ENSEMBLE_SPACINGS) * N_SEEDS
    assert {c.seed for n, c in conds.items() if "_f5hz_s0.5s_" in n} == set(range(N_SEEDS))
    with pytest.raises(ValueError):
        CONDITION_SETS["seed_ensemble"][0]("as_coded")


def test_dt_convergence_sets_use_dt_invariant_stimulus():
    conds = CONDITION_SETS["dt_convergence"][0]("corrected")
    assert len(conds) == len(DT_CONVERGENCE_REPS) * len(DT_CONVERGENCE_VALUES)
    assert all(c.dt_invariant_stimulus for c in conds.values())
    assert all(c.dt_invariant_stimulus for c in CONDITION_SETS["dt_convergence_sub"][0]("corrected").values())
    assert not all_conditions()[BASELINE_NAME].dt_invariant_stimulus


def test_fick_sets_differ_only_in_boundary_exchange():
    main = CONDITION_SETS["main"][0]("corrected")
    fick = CONDITION_SETS["main_fick"][0]("corrected")
    for name, cfg in main.items():
        f = fick[name + "_fick"]
        assert f.resolve_parameters().branch.soma_exchange == "fick"
        assert replace(f, name=name, param_overrides=cfg.param_overrides) == cfg


def test_quick_version_is_short():
    q = quick_version(all_conditions()["onset_spacing_2.0s"])
    assert q.sim_time < 1 and q.stim_start < q.sim_time


# --- dt-invariant stimulus ----------------------------------------------------------

def test_dt_invariant_spike_times():
    times = poisson_spike_times(5, 10.0, 3.0, np.random.default_rng(7))
    for dt in (1e-4, 1e-6):
        mask = spike_mask_from_times(times, dt, int(round(3.0 / dt)))
        assert mask.sum() == sum(t.size for t in times)
    for dt in (1e-5, 5e-6, 1e-6):
        n_steps = int(round(3.0 / dt))
        spikes = poisson_spike_train_dt_invariant(5, 10.0, dt, n_steps, np.random.default_rng(42))
        ref = poisson_spike_times(5, 10.0, n_steps * dt, np.random.default_rng(42))
        assert [int(s.sum()) for s in spikes] == [t.size for t in ref]
    counts = [poisson_spike_train(5, 10.0, dt, int(round(3.0 / dt)), np.random.default_rng(42))[1:].sum()
              for dt in (1e-5, 1e-6)]
    assert counts[0] != counts[1]


def test_charge_per_spike_is_dt_invariant():
    def first_step_dv(dt, invariant):
        cfg = Config(name="q", variant="corrected", dt=dt, sim_time=2 * dt, save_period=1, n_syn=1,
                     stim_start=0.0, stim_len=10 * dt, dt_invariant_stimulus=invariant)
        spikes = np.zeros((1, cfg.n_steps()), dtype=bool)
        spikes[0, 0] = True
        return run_simulation(cfg, recorded_spikes=spikes).V_pre[0, 0] + 0.07

    plain = [first_step_dv(dt, False) for dt in (1e-5, 5e-6, 1e-6)]
    inv = [first_step_dv(dt, True) for dt in (1e-5, 5e-6, 1e-6)]
    assert plain[1] == pytest.approx(0.5 * plain[0], rel=0.05)
    assert inv[1] == pytest.approx(inv[0], rel=1e-6) and inv[2] == pytest.approx(inv[0], rel=1e-6)
    assert plain[0] == pytest.approx(inv[0], rel=1e-12)
    assert SPIKE_CURRENT_CALIBRATION_DT == 1e-5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
