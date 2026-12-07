"""Analysis of saved results: CICR classification, response amplitude,
latency and summary statistics.

CICR criterion
--------------
Branch Ca2+ is fast and the IP3R inactivation gate h is slow (tau_h of
seconds; Li and Rinzel 1994). With IP3 and h held at their current values,
Ca2+ release is regenerative when the net ER flux into the cytosol rises
with [Ca2+]_b faster than the branch clears Ca2+, that is, when the loop
gain

    G(t) = d(J_ER + J_s) / d[Ca2+]_b   at fixed IP3 and h

is positive. J_ER = J_chan + J_leak - J_pump (release positive) and J_s is
the branch-soma exchange. G is about -2.4 /s at rest. A run is classified
as CICR if G stays positive for at least ``MIN_GAIN_DURATION_S`` after
stimulus onset. Leaflet exchange is not included in G; the ablation shows
it has no effect on the branch response.

h is reconstructed from the saved [Ca2+]_b and [IP3]_b traces, since dh/dt
depends only on these two and h itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants as c
from .params import Parameters

MIN_GAIN_DURATION_S = 0.02
Z_95 = 1.96


# --- ER flux and loop gain ---------------------------------------------------

def _soma_slope_constant(params: Parameters) -> float:
    """K such that d(J_s)/d[Ca] = -K / [Ca] for the Nernst form (J_s in M/s)."""
    b = params.branch
    area = np.pi * b.radius ** 2                   # m^2
    vol_L = np.pi * b.radius ** 2 * b.length * 1000.0  # L
    return b.gCa_soma * area * (c.RT_ROUNDED / (2 * c.F)) / (2 * c.F * vol_L)


def soma_slope(ca, params: Parameters):
    """d(J_s)/d[Ca]_b (1/s) for the selected boundary-exchange form."""
    b = params.branch
    if b.soma_exchange == "fick":
        return -b.D_Ca / b.length ** 2 * np.ones_like(np.asarray(ca, dtype=float))
    return -_soma_slope_constant(params) / ca


def er_net_flux(ca, ip3, h, params: Parameters):
    """Net ER flux into the cytosol, J_chan + J_leak - J_pump (M/s)."""
    p = params.cicr
    m = ip3 / (ip3 + p.d1)
    n = ca / (ca + p.d5)
    grad = p.c0 - (1.0 + p.c1) * ca
    return (p.r_c * m ** 3 * n ** 3 * h ** 3 * grad + p.r_l * grad
            - p.v_er * ca ** 2 / (p.k_er ** 2 + ca ** 2))


def loop_gain(ca, ip3, h, params: Parameters):
    """G = d(J_ER + J_s)/d[Ca]_b at fixed IP3 and h (1/s), by central difference."""
    ca = np.asarray(ca, dtype=float)
    dca = np.maximum(ca * 1e-6, 1e-15)
    slope = (er_net_flux(ca + dca, ip3, h, params) - er_net_flux(ca - dca, ip3, h, params)) / (2 * dca)
    return slope + soma_slope(ca, params)


def reconstruct_h(t, ca, ip3, params: Parameters, h0: float = None):
    """IP3R gate h from saved Ca2+ and IP3 traces, using the exact
    exponential update between samples."""
    p = params.cicr
    h = np.empty_like(ca, dtype=float)
    h[0] = p.h0 if h0 is None else h0
    for k in range(len(ca) - 1):
        q2 = p.d2 * (ip3[k] + p.d1) / (ip3[k] + p.d3)
        q1 = q2 + ca[k]
        h_inf = q2 / q1
        tau = 1.0 / (p.a2 * q1)
        h[k + 1] = h_inf + (h[k] - h_inf) * np.exp(-(t[k + 1] - t[k]) / tau)
    return h


# --- Per-run measures -------------------------------------------------------------

def baseline_subtracted_peak(ca_M, time_s, stim_start: float):
    """Returns (baseline_nM, peak_nM, peak_time_s, delta_nM). The baseline
    is the mean before ``stim_start``; the peak is the global maximum."""
    ca_nm = np.asarray(ca_M) * 1e9
    pre = time_s < stim_start
    baseline_nm = float(ca_nm[pre].mean()) if pre.any() else float(ca_nm[0])
    idx = int(np.argmax(ca_nm))
    peak_nm = float(ca_nm[idx])
    return baseline_nm, peak_nm, float(time_s[idx]), peak_nm - baseline_nm


@dataclass(frozen=True)
class RunSummary:
    cicr: bool
    max_gain_per_s: float
    longest_gain_positive_s: float
    baseline_nm: float
    peak_nm: float
    peak_time_s: float
    delta_nm: float
    min_h: float


def classify_cicr(time_s, ca_M, ip3_M, params: Parameters, stim_start: float,
                  min_duration: float = MIN_GAIN_DURATION_S) -> RunSummary:
    """Classify one run by the loop-gain criterion (module docstring)."""
    t = np.asarray(time_s, dtype=float)
    ca = np.asarray(ca_M, dtype=float)
    ip3 = np.asarray(ip3_M, dtype=float)
    h = reconstruct_h(t, ca, ip3, params)
    g = loop_gain(ca, ip3, h, params)

    after = t >= stim_start
    dt = np.diff(t, append=t[-1])
    pos = after & (g > 0)
    longest = cur = 0.0
    for p_k, d_k in zip(pos, dt):
        cur = cur + d_k if p_k else 0.0
        longest = max(longest, cur)

    baseline_nm, peak_nm, peak_time_s, delta_nm = baseline_subtracted_peak(ca, t, stim_start)
    return RunSummary(
        cicr=bool(longest >= min_duration),
        max_gain_per_s=float(g[after].max()) if after.any() else float("nan"),
        longest_gain_positive_s=float(longest),
        baseline_nm=baseline_nm, peak_nm=peak_nm, peak_time_s=peak_time_s, delta_nm=delta_nm,
        min_h=float(h[after].min()) if after.any() else float("nan"),
    )


def summarise_run(data: dict, cfg: dict) -> RunSummary:
    """Classify a saved run from its arrays and config dictionary."""
    from .config import Config
    params = Config(**cfg).resolve_parameters()
    return classify_cicr(data["time"], data["Ca_ast"], data["IP3"], params, cfg["stim_start"])


def recruitment(data: dict, cfg: dict):
    """Returns (fraction of synapses that fired, mean onset time of those
    synapses in s). A synapse counts as fired if it has at least one spike
    inside its own stimulation window."""
    from .stimulus import stimulation_windows

    spikes = data.get("spikes")
    n_syn = cfg["n_syn"]
    if spikes is None:
        return float("nan"), float("nan")
    n_steps = spikes.shape[1]
    iStart, iStop = stimulation_windows(
        n_syn, cfg["stim_start"], cfg["stim_len"], cfg["dt"],
        staggered=cfg["staggered_onset"], nISI=cfg["onset_spacing"],
    )
    if cfg["staggered_onset"]:
        onset_s = cfg["stim_start"] + cfg["onset_spacing"] * np.arange(n_syn)
    else:
        onset_s = np.full(n_syn, cfg["stim_start"], dtype=float)
    fired = np.zeros(n_syn, dtype=bool)
    for j in range(n_syn):
        start, stop = iStart[j], min(iStop[j], n_steps)
        if start < n_steps and stop > start:
            fired[j] = bool(spikes[j, start:stop].any())
    frac = float(fired.sum()) / n_syn
    mean_onset = float(onset_s[fired].mean()) if fired.any() else float("nan")
    return frac, mean_onset


# --- Summary statistics ------------------------------------------------------------

def mean_ci(values):
    """Mean and 95% CI half-width (normal approximation)."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    sem = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return float(v.mean()), Z_95 * sem


def wilson_interval(k: int, n: int, z: float = Z_95):
    """Proportion and Wilson score 95% interval: (p, lo, hi)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, max(0.0, mid - half), min(1.0, mid + half)


def summarise_family(runs):
    """Summarise repeated runs of one condition.

    ``runs`` is a list of (RunSummary, recruited_fraction, mean_onset_s).
    Latency is the time to peak measured from the mean onset of the
    synapses that fired, averaged over all runs.
    """
    n = len(runs)
    k = sum(r.cicr for r, _, _ in runs)
    p, lo, hi = wilson_interval(k, n)
    peak_mean, peak_ci = mean_ci([r.delta_nm for r, _, _ in runs])
    lat_mean, lat_ci = mean_ci([r.peak_time_s - onset for r, _, onset in runs])
    gain_mean, _ = mean_ci([r.max_gain_per_s for r, _, _ in runs])
    recruited_mean, _ = mean_ci([frac for _, frac, _ in runs])
    return dict(
        n_runs=n, n_cicr=k, p_cicr=p, p_cicr_lo=lo, p_cicr_hi=hi,
        peak_delta_mean_nM=peak_mean, peak_delta_ci95_nM=peak_ci,
        latency_from_mean_onset_mean_s=lat_mean, latency_from_mean_onset_ci95_s=lat_ci,
        max_gain_mean_per_s=gain_mean, recruited_fraction_mean=recruited_mean,
    )
