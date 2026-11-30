"""Presynaptic stimulus: Poisson or regular spike trains and per-synapse
stimulation windows (synchronous or staggered onset).

Two Poisson generators are provided:

* ``poisson_spike_train`` draws one Bernoulli trial per synapse and time
  step (probability freq*dt). The number of random draws depends on dt, so
  the same seed gives a different spike train at a different dt. Used for
  all conditions run at the standard dt.
* ``poisson_spike_train_dt_invariant`` draws continuous spike times first
  and then bins them, so the same seed gives the same spike times at any
  dt. Used for the time-step convergence checks.
"""
from __future__ import annotations

import numpy as np


def poisson_spike_train(noSyn: int, freq: float, dt: float, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Bernoulli spike train, shape (noSyn, n_steps): spikes[j, i] is True
    with probability freq*dt. Not dt-invariant (see module docstring)."""
    vt = rng.random((noSyn, n_steps))
    return (freq * dt) > vt


def poisson_spike_times(noSyn: int, freq: float, duration: float, rng: np.random.Generator) -> list:
    """Independent homogeneous Poisson spike times (s) for each synapse,
    each list < ``duration``, from exponential inter-spike intervals."""
    times = []
    for _j in range(noSyn):
        t = 0.0
        spikes_j = []
        while True:
            t += rng.exponential(1.0 / freq)
            if t >= duration:
                break
            spikes_j.append(t)
        times.append(np.asarray(spikes_j, dtype=np.float64))
    return times


def spike_mask_from_times(spike_times: list, dt: float, n_steps: int) -> np.ndarray:
    """Bin spike times onto the dt grid, shape (noSyn, n_steps):
    spikes[j, i] is True if synapse j has a spike in [i*dt, (i+1)*dt)."""
    noSyn = len(spike_times)
    spikes = np.zeros((noSyn, n_steps), dtype=bool)
    for j, times_j in enumerate(spike_times):
        if times_j.size == 0:
            continue
        idx = np.floor(times_j / dt).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < n_steps)]
        spikes[j, idx] = True
    return spikes


def poisson_spike_train_dt_invariant(noSyn: int, freq: float, dt: float, n_steps: int,
                                      rng: np.random.Generator) -> np.ndarray:
    """Same signature as ``poisson_spike_train``, but the spike times do not
    depend on dt, so runs at different dt share the same input."""
    duration = n_steps * dt
    spike_times = poisson_spike_times(noSyn, freq, duration, rng)
    return spike_mask_from_times(spike_times, dt, n_steps)


def regular_spike_mask(noSyn: int, freq: np.ndarray, dt: float, n_steps: int) -> np.ndarray:
    """Regular (non-Poisson) train: a 300-step pulse every
    round((1/freq)/dt) steps. Returns a boolean mask (noSyn, n_steps)."""
    ISI = np.round((1.0 / freq) / dt).astype(int)
    idx = np.arange(n_steps)
    mask = np.zeros((noSyn, n_steps), dtype=bool)
    for j in range(noSyn):
        mask[j, :] = (idx % ISI[j]) <= 300
    return mask


def stimulation_windows(noSyn: int, iSt: float, stim_len: float, dt: float,
                         staggered: bool, nISI: float):
    """Return (iStart, iStop) step indices for each synapse.

    staggered=False: all synapses are stimulated from iSt to iSt + stim_len.
    staggered=True: synapse j starts at iSt + j*nISI and is stimulated for
    stim_len. Spacing offsets the start of each train; it does not change
    the spike intervals within a train.
    """
    if staggered:
        onset = iSt + nISI * np.arange(noSyn)
    else:
        onset = np.full(noSyn, iSt, dtype=float)
    offset = onset + stim_len
    iStart = np.round(onset / dt).astype(np.int64)
    iStop = np.round(offset / dt).astype(np.int64)
    return iStart, iStop
