"""Smoke tests on short simulations: zero-input equilibrium, leaflet-branch
mass balance, positivity without clipping, ER-off IP3 dynamics and
time-step convergence."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.config import Config  # noqa: E402
from astrosim.model import run_simulation  # noqa: E402

SHORT_KW = dict(sim_time=0.05, save_period=5, n_syn=4, seed=1)


def test_zero_input_equilibrium():
    """Without input the system stays close to rest. The tolerance allows
    for the slow relaxation of branch Ca2+ towards the fixed soma value."""
    cfg = Config(name="zero_input", variant="corrected", stim_start=1000.0, **SHORT_KW)
    res = run_simulation(cfg)
    assert np.all(np.isfinite(res.Ca_i)) and np.all(np.isfinite(res.Ca_ast))
    assert np.max(np.abs(res.Ca_i - 100e-9)) < 2e-8
    assert np.max(np.abs(res.Ca_ast - 100e-9)) < 2e-8
    assert np.max(np.abs(res.IP3 - 160e-9)) < 2e-8


def test_leaflet_branch_mass_balance():
    """One step of leaflet-branch Ca2+ exchange: the moles lost by the
    cradles equal the moles gained by the branch."""
    from dataclasses import replace

    from astrosim.branch import process_step
    from astrosim.concentrations import conc_step
    from astrosim.params import CORRECTED

    p = CORRECTED
    dt = 1e-5
    flags = replace(p.flags, ICa_soma=0, J_er=0)
    I_Ca_proc = np.array([1.3e-3, -2.1e-3, 0.0, 5.5e-4])  # A/m^2, positive = cradle to branch
    z = np.zeros_like(I_Ca_proc)
    ca_cradle0 = np.full(4, 200e-9)
    ecs = [np.full(4, v) for v in (p.ecs.Ca_e0, p.ecs.Na_e0, p.ecs.K_e0)]
    ca_cradle1 = conc_step(ca_cradle0, np.full(4, 15e-3), np.full(4, 130e-3), *ecs,
                           np.full(4, 50e-9), np.full(4, 50e-9),
                           z, z, z, I_Ca_proc, z, z, z, z, z, z,
                           flags, dt, p.ecs, p.psc, p.pre, p.leaflet)[0]
    ca_branch0 = 100e-9
    ca_branch1 = process_step(ca_branch0, 15e-3, 130e-3, I_Ca_proc, z, z, flags,
                              p.cicr.h0, 160e-9, z, z, p.branch, p.cicr, p.ip3, dt,
                              False, p.leaflet.cross_section_area)[0]

    branch_vol_L = np.pi * p.branch.radius ** 2 * p.branch.length * 1000.0
    lost_by_cradles = np.sum((ca_cradle0 - ca_cradle1) * p.psc.vol)
    gained_by_branch = (ca_branch1 - ca_branch0) * branch_vol_L
    assert gained_by_branch != 0
    assert gained_by_branch == pytest.approx(lost_by_cradles, rel=1e-6)


def test_positivity_without_clipping():
    """The lower concentration bound never engages during stimulation."""
    cfg = Config(name="positivity", variant="corrected", stim_start=0.01, stim_len=0.02, **SHORT_KW)
    res = run_simulation(cfg)
    assert sum(res.clip_events.values()) == 0, res.clip_events


def test_er_off_keeps_ip3_dynamic():
    """With ER release off, IP3 is frozen in AS_CODED and dynamic in CORRECTED."""
    asc = run_simulation(Config(name="a", variant="as_coded", param_overrides={"flags.J_er": 0}, **SHORT_KW))
    assert np.all(asc.IP3 == asc.IP3[0])
    cor = run_simulation(Config(name="c", variant="corrected", param_overrides={"flags.J_er": 0}, **SHORT_KW))
    assert not np.all(cor.IP3 == cor.IP3[0])


def test_step_size_convergence():
    """Halving dt changes the branch Ca2+ trace by less than 1 nM."""
    kw = dict(variant="corrected", sim_time=0.02, n_syn=4, seed=1, stim_start=0.0, stim_len=0.02)
    r1 = run_simulation(Config(name="dt1", dt=2e-5, save_period=5, **kw))
    r2 = run_simulation(Config(name="dt2", dt=1e-5, save_period=10, **kw))
    n = min(len(r1.time), len(r2.time))
    assert np.max(np.abs(r1.Ca_ast[:n] - r2.Ca_ast[:n])) < 1e-9


def test_eaat_uptake_is_independent_of_time_step():
    """A 1 ms, 1 mM glutamate pulse gives the same integrated EAAT flux at
    10 us and 1 us, and matches the analytical value Jmax * Glu * T * tau."""
    from types import SimpleNamespace

    from astrosim.params import CORRECTED
    from astrosim.psc import psc_step

    p = CORRECTED
    one = lambda v: np.array([v])  # noqa: E731
    leaks = SimpleNamespace(g_Ca_psc=one(0.0), g_Na_psc=one(0.0), g_K_psc=one(0.0))
    pulse_s, total_s, glu_M = 1e-3, 50e-3, 1e-3

    def integrated_flux(dt):
        J, total = one(0.0), 0.0
        for i in range(int(round(total_s / dt))):
            glu = one(glu_M if i * dt < pulse_s else 0.0)
            J = psc_step(p.psc.V_ast, glu, J, one(100e-9), one(p.ecs.Ca_e0), 100e-9,
                         one(p.psc.Na0), one(p.ecs.Na_e0), 15e-3, one(p.psc.K0), one(p.ecs.K_e0), 130e-3,
                         p.flags, leaks, one(160e-9), 160e-9, p.psc, p.leaflet, p.ip3, dt, p.ecs)[6]
            total += J[0] * dt
        return total

    coarse, fine = integrated_flux(1e-5), integrated_flux(1e-6)
    expected = p.psc.eaat_Jmax * glu_M * 1e3 * pulse_s * p.psc.eaat_tau
    assert fine == pytest.approx(coarse, rel=0.01)
    assert coarse == pytest.approx(expected, rel=0.01)


def test_saved_sample_count():
    """The number of saved samples is right whether or not save_period
    divides the number of steps, and the last sample is filled."""
    for sim_time, save_period in ((0.01, 10), (0.01, 7), (0.0123, 3)):
        cfg = Config(name="n", variant="corrected", sim_time=sim_time, save_period=save_period, n_syn=2,
                     stim_start=1.0)
        res = run_simulation(cfg)
        n_steps = cfg.n_steps()
        expected = len(range(2, n_steps + 1, save_period))
        assert res.time.shape == (expected,)
        assert res.time[-1] > 0
        assert res.time[0] == pytest.approx(2 * cfg.dt)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
