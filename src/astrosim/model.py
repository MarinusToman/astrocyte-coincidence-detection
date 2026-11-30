"""Top-level simulation: couples the synapse, cradle/leaflet and branch
modules in a forward-Euler time-stepping loop.

Before the loop, two steps without input set each compartment's leak
conductances so that the initial state is at rest.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from . import constants as c
from .branch import process_step
from .channels import leak_conductance
from .concentrations import conc_step
from .config import Config
from .params import Parameters
from .psc import psc_step
from .stimulus import poisson_spike_train, poisson_spike_train_dt_invariant, stimulation_windows
from .synapse import SynapseLeaks, pre_gating, synapse_step

# Each presynaptic spike is a current of i_mag*100 held for one time step,
# so its charge is proportional to dt. When dt_invariant_stimulus is set,
# the current is scaled by SPIKE_CURRENT_CALIBRATION_DT/dt so that the
# charge per spike is the same at every dt. At the standard dt the scale
# factor is 1.
SPIKE_CURRENT_CALIBRATION_DT = 1e-5  # s


@dataclass
class SimulationResult:
    """Saved traces. Per-synapse fields are (n_syn, n_saved) arrays;
    ``time`` and the branch fields ``I_Ca_soma, Ca_ast, Na_ast, K_ast, IP3``
    are (n_saved,)."""
    time: np.ndarray
    V_pre: np.ndarray
    V_post: np.ndarray
    Glu: np.ndarray
    I_Ca_pre: np.ndarray
    I_Ca_post: np.ndarray
    I_Na_pre: np.ndarray
    I_Na_post: np.ndarray
    I_K_pre: np.ndarray
    I_K_post: np.ndarray
    I_Ca_psc: np.ndarray
    I_Ca_proc: np.ndarray
    I_Na_psc: np.ndarray
    I_Na_proc: np.ndarray
    I_K_psc: np.ndarray
    I_K_proc: np.ndarray
    I_Ca_soma: np.ndarray
    Ca_i: np.ndarray
    Na_i: np.ndarray
    K_i: np.ndarray
    Ca_e: np.ndarray
    Na_e: np.ndarray
    K_e: np.ndarray
    Ca_pre: np.ndarray
    IP3_i: np.ndarray
    Ca_ast: np.ndarray
    Na_ast: np.ndarray
    K_ast: np.ndarray
    IP3: np.ndarray
    clip_events: dict  # number of times the lower concentration bound engaged
    spikes: Optional[np.ndarray] = None


def _initial_state(cfg: Config, params: Parameters, n_syn: int):
    V_pre = np.full(n_syn, -0.07)
    Ca_pre = np.full(n_syn, params.pre.Ca0)
    V_post = np.full(n_syn, -0.07)
    Ca_post = np.full(n_syn, params.post.Ca0)

    a_m, b_m, a_n, b_n, a_h, b_h, _, _ = pre_gating(V_pre * 1000.0, -70.0)
    x = np.zeros((n_syn, 4))
    x[:, 0] = a_m / (a_m + b_m)
    x[:, 1] = a_n / (a_n + b_n)
    x[:, 2] = a_h / (a_h + b_h)
    x[:, 3] = 0.0
    y = np.zeros((n_syn, 2))

    Ca_i = np.full(n_syn, params.psc.Ca0)
    Na_i = np.full(n_syn, params.psc.Na0)
    K_i = np.full(n_syn, params.psc.K0)
    Ca_e = np.full(n_syn, params.ecs.Ca_e0)
    Na_e = np.full(n_syn, params.ecs.Na_e0)
    K_e = np.full(n_syn, params.ecs.K_e0)

    Ca_ast = params.branch.Ca0
    Na_ast = params.branch.Na0
    K_ast = params.branch.K0
    IP3 = params.ip3.IP3_inf
    IP3_i = np.full(n_syn, params.ip3.IP3_inf)
    Jeaat = np.zeros(n_syn)
    h = params.cicr.h0

    state = dict(
        V_pre=V_pre, V_post=V_post, x=x, y=y, Ca_pre=Ca_pre, Ca_post=Ca_post,
        Ca_i=Ca_i, Na_i=Na_i, K_i=K_i, Ca_e=Ca_e, Na_e=Na_e, K_e=K_e,
        Ca_ast=Ca_ast, Na_ast=Na_ast, K_ast=K_ast, IP3=IP3, IP3_i=IP3_i,
        Jeaat=Jeaat, h=h,
    )
    return state


def _bootstrap_leak_conductances(cfg: Config, params: Parameters, state: dict, n_syn: int) -> SynapseLeaks:
    """Set leak conductances from two input-free steps (see module docstring)."""
    zero_leaks = SynapseLeaks(*[np.zeros(n_syn) for _ in range(9)])
    dt = cfg.dt

    V_ast = params.psc.V_ast

    # --- Pass 1: I_ext = 0, zero leaks ---
    (V_pre1, V_post1, x1, y1, Glu1,
     I_Ca_pre1, I_Na_pre1, I_K_pre1,
     I_Ca_post1, I_Na_post1, I_K_post1) = synapse_step(
        state["V_pre"], state["V_post"], state["x"], state["y"], np.zeros(n_syn),
        state["Ca_pre"], state["Ca_post"], state["Ca_e"], state["Na_e"], state["K_e"],
        params.flags, zero_leaks, params.pre, params.post, dt,
    )
    (I_Ca_psc1, I_Na_psc1, I_K_psc1, _ICa_p1, _INa_p1, _IK_p1,
     J1, _ip3_i_scratch1, _ip3_diff1) = psc_step(
        V_ast, Glu1, state["Jeaat"], state["Ca_i"], state["Ca_e"], state["Ca_ast"],
        state["Na_i"], state["Na_e"], state["Na_ast"], state["K_i"], state["K_e"], state["K_ast"],
        params.flags, zero_leaks, state["IP3_i"], state["IP3"],
        params.psc, params.leaflet, params.ip3, dt, params.ecs,
    )

    leaks = SynapseLeaks(
        g_Ca_pre=leak_conductance(I_Ca_pre1, state["Ca_e"], state["Ca_pre"], V_pre1, c.Z_CA, RT=c.RT_PRECISE),
        g_Na_pre=leak_conductance(I_Na_pre1, state["Na_e"], 15e-3, V_pre1, c.Z_NA, RT=c.RT_PRECISE),
        g_K_pre=leak_conductance(I_K_pre1, state["K_e"], 130e-3, V_pre1, c.Z_K, RT=c.RT_PRECISE),
        g_Ca_post=leak_conductance(I_Ca_post1, state["Ca_e"], state["Ca_post"], V_post1, c.Z_CA, RT=c.RT_PRECISE),
        g_Na_post=leak_conductance(I_Na_post1, state["Na_e"], 15e-3, V_post1, c.Z_NA, RT=c.RT_PRECISE),
        g_K_post=leak_conductance(I_K_post1, state["K_e"], 100e-3, V_post1, c.Z_K, RT=c.RT_PRECISE),
        g_Ca_psc=leak_conductance(I_Ca_psc1, state["Ca_e"], state["Ca_i"], V_ast, c.Z_CA, RT=c.RT_ROUNDED),
        g_Na_psc=leak_conductance(I_Na_psc1, state["Na_e"], state["Na_i"], V_ast, c.Z_NA, RT=c.RT_ROUNDED),
        g_K_psc=leak_conductance(I_K_psc1, state["K_e"], state["K_i"], V_ast, c.Z_K, RT=c.RT_ROUNDED),
    )

    # --- Pass 2: I_ext = 0, derived leaks, starting from pass-1's V/x/y/Glu/J ---
    (V_pre2, V_post2, x2, y2, Glu2, *_rest) = synapse_step(
        V_pre1, V_post1, x1, y1, np.zeros(n_syn),
        state["Ca_pre"], state["Ca_post"], state["Ca_e"], state["Na_e"], state["K_e"],
        params.flags, leaks, params.pre, params.post, dt,
    )
    (_ICa2, _INa2, _IK2, _ICap2, _INap2, _IKp2, J2, _ip3_i_scratch2, _ip3_diff2) = psc_step(
        V_ast, Glu2, J1, state["Ca_i"], state["Ca_e"], state["Ca_ast"],
        state["Na_i"], state["Na_e"], state["Na_ast"], state["K_i"], state["K_e"], state["K_ast"],
        params.flags, leaks, state["IP3_i"], state["IP3"],
        params.psc, params.leaflet, params.ip3, dt, params.ecs,
    )

    # V, gates, Glu and the EAAT flux carry over from the second step;
    # IP3_i keeps its initial value.
    state["V_pre"], state["V_post"], state["x"], state["y"] = V_pre2, V_post2, x2, y2
    state["Glu"] = Glu2
    state["Jeaat"] = J2
    return leaks


def run_simulation(cfg: Config, recorded_spikes: Optional[np.ndarray] = None) -> SimulationResult:
    """Run the simulation described by ``cfg``.

    If ``recorded_spikes`` (boolean, shape (n_syn, n_steps)) is given, it is
    used instead of drawing a Poisson train.
    """
    params = cfg.resolve_parameters()
    n_syn = cfg.n_syn
    dt = cfg.dt
    n_steps = cfg.n_steps()

    state = _initial_state(cfg, params, n_syn)
    leaks = _bootstrap_leak_conductances(cfg, params, state, n_syn)

    if recorded_spikes is not None:
        spikes = recorded_spikes
    elif cfg.poisson:
        rng = np.random.default_rng(cfg.seed)
        if cfg.dt_invariant_stimulus:
            spikes = poisson_spike_train_dt_invariant(n_syn, cfg.freq_hz, dt, n_steps, rng)
        else:
            spikes = poisson_spike_train(n_syn, cfg.freq_hz, dt, n_steps, rng)
    else:
        spikes = None  # regular train computed on the fly from ISI below

    freq_arr = np.full(n_syn, cfg.freq_hz)
    ISI = np.round((1.0 / freq_arr) / dt).astype(np.int64)
    iStart, iStop = stimulation_windows(
        n_syn, cfg.stim_start, cfg.stim_len, dt, cfg.staggered_onset, cfg.onset_spacing,
    )
    stim_mask = np.zeros(n_syn, dtype=bool)
    for j in range(n_syn):
        # synapse numbers are 1-based here: every Nth synapse is stimulated
        stim_mask[j] = ((j + 1) % cfg.syn_stim_every) == 0

    save_period = cfg.save_period
    # Steps run from i = 2 to n_steps and are saved at i = 2, 2 + save_period, ...
    n_saved = (n_steps - 2) // save_period + 1
    shape2 = (n_syn, n_saved)

    out = {name: np.zeros(shape2) for name in [
        "V_pre", "V_post", "Glu", "I_Ca_pre", "I_Ca_post", "I_Na_pre", "I_Na_post",
        "I_K_pre", "I_K_post", "I_Ca_psc", "I_Ca_proc", "I_Na_psc", "I_Na_proc",
        "I_K_psc", "I_K_proc", "Ca_i", "Na_i", "K_i", "Ca_e", "Na_e", "K_e",
        "Ca_pre", "IP3_i",
    ]}
    out["I_Ca_soma"] = np.zeros(n_saved)
    out["Ca_ast"] = np.zeros(n_saved)
    out["Na_ast"] = np.zeros(n_saved)
    out["K_ast"] = np.zeros(n_saved)
    out["IP3"] = np.zeros(n_saved)
    time_out = np.zeros(n_saved)

    clip_counts = {k: 0 for k in [
        "Ca_i", "Na_i", "K_i", "Ca_e", "Na_e", "K_e", "Ca_pre", "Ca_post",
    ]}

    resCount = 0
    saveCount = save_period

    V_pre, V_post, x, y = state["V_pre"], state["V_post"], state["x"], state["y"]
    Ca_pre, Ca_post = state["Ca_pre"], state["Ca_post"]
    Ca_i, Na_i, K_i = state["Ca_i"], state["Na_i"], state["K_i"]
    Ca_e, Na_e, K_e = state["Ca_e"], state["Na_e"], state["K_e"]
    Ca_ast, Na_ast, K_ast = state["Ca_ast"], state["Na_ast"], state["K_ast"]
    IP3, IP3_i, Jeaat, h = state["IP3"], state["IP3_i"], state["Jeaat"], state["h"]
    Glu_prev = state["Glu"]

    # The step index i is 1-based (i = 2 is the first step after the initial
    # state at i = 1), matching the stimulation-window indices. Column i - 2
    # of the spike array belongs to step i.
    steps = n_steps
    for i in range(2, steps + 1):
        if cfg.poisson:
            spike_now = spikes[:, i - 2]
            in_window = (i >= iStart) & (i <= iStop)
            charge_scale = (SPIKE_CURRENT_CALIBRATION_DT / dt) if cfg.dt_invariant_stimulus else 1.0
            I_stim = np.where(stim_mask & in_window, (cfg.i_mag * 100.0) * charge_scale * spike_now, 0.0)
        else:
            in_window = (i >= iStart) & (i <= iStop)
            regular_on = (np.mod(i - 1, ISI) <= 300)
            I_stim = np.where(stim_mask & in_window & regular_on, cfg.i_mag, 0.0)

        (V_pre, V_post, x, y, Glu,
         I_Ca_pre, I_Na_pre, I_K_pre,
         I_Ca_post, I_Na_post, I_K_post) = synapse_step(
            V_pre, V_post, x, y, I_stim,
            Ca_pre, Ca_post, Ca_e, Na_e, K_e,
            params.flags, leaks, params.pre, params.post, dt,
        )

        (I_Ca_psc, I_Na_psc, I_K_psc, I_Ca_proc, I_Na_proc, I_K_proc,
         Jeaat, IP3_i, IP3_diff) = psc_step(
            params.psc.V_ast, Glu_prev, Jeaat, Ca_i, Ca_e, Ca_ast,
            Na_i, Na_e, Na_ast, K_i, K_e, K_ast,
            params.flags, leaks, IP3_i, IP3,
            params.psc, params.leaflet, params.ip3, dt, params.ecs,
        )

        (Ca_i, Na_i, K_i, Ca_e, Na_e, K_e, Ca_pre, Ca_post, step_clips) = conc_step(
            Ca_i, Na_i, K_i, Ca_e, Na_e, K_e, Ca_pre, Ca_post,
            I_Ca_psc, I_Na_psc, I_K_psc,
            I_Ca_proc, I_Na_proc, I_K_proc,
            I_Ca_pre, I_Na_pre, I_K_pre, I_Ca_post,
            params.flags, dt, params.ecs, params.psc, params.pre, params.leaflet,
        )
        for k, v in step_clips.items():
            clip_counts[k] += v

        (Ca_ast, Na_ast, K_ast, ICa_soma, h, IP3) = process_step(
            Ca_ast, Na_ast, K_ast,
            I_Ca_proc, I_Na_proc, I_K_proc,
            params.flags, h, IP3, IP3_diff, Glu_prev,
            params.branch, params.cicr, params.ip3, dt, params.freeze_ip3_when_er_off,
            params.leaflet.cross_section_area,
        )

        Glu_prev = Glu

        if saveCount == save_period:
            out["V_pre"][:, resCount] = V_pre
            out["V_post"][:, resCount] = V_post
            out["Glu"][:, resCount] = Glu
            out["I_Ca_pre"][:, resCount] = I_Ca_pre
            out["I_Ca_post"][:, resCount] = I_Ca_post
            out["I_Na_pre"][:, resCount] = I_Na_pre
            out["I_Na_post"][:, resCount] = I_Na_post
            out["I_K_pre"][:, resCount] = I_K_pre
            out["I_K_post"][:, resCount] = I_K_post
            out["I_Ca_psc"][:, resCount] = I_Ca_psc
            out["I_Ca_proc"][:, resCount] = I_Ca_proc
            out["I_Na_psc"][:, resCount] = I_Na_psc
            out["I_Na_proc"][:, resCount] = I_Na_proc
            out["I_K_psc"][:, resCount] = I_K_psc
            out["I_K_proc"][:, resCount] = I_K_proc
            out["I_Ca_soma"][resCount] = ICa_soma
            out["Ca_i"][:, resCount] = Ca_i
            out["Na_i"][:, resCount] = Na_i
            out["K_i"][:, resCount] = K_i
            out["Ca_e"][:, resCount] = Ca_e
            out["Na_e"][:, resCount] = Na_e
            out["K_e"][:, resCount] = K_e
            out["Ca_ast"][resCount] = Ca_ast
            out["Na_ast"][resCount] = Na_ast
            out["K_ast"][resCount] = K_ast
            out["Ca_pre"][:, resCount] = Ca_pre
            out["IP3"][resCount] = IP3
            out["IP3_i"][:, resCount] = IP3_i
            time_out[resCount] = i * dt
            saveCount = 0
            resCount += 1
        saveCount += 1

    result = SimulationResult(
        time=time_out,
        clip_events=clip_counts,
        spikes=spikes if cfg.poisson else None,
        **out,
    )
    return result
