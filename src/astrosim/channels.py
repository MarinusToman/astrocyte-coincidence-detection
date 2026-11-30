"""Shared ionic-current functions.

Nernst potentials, leak channels, PMCA, NCX, NKA and the thin-process K+
current. All functions operate elementwise on scalars or (n_syn,) arrays.
"""
from __future__ import annotations

import numpy as np

from . import constants as c


def nernst_potential(out, in_, z, RT=c.RT_PRECISE):
    """Reversal potential (V)."""
    return (RT / (z * c.F)) * np.log(out / in_)


def leak_current(g, out, in_, V, z, RT=c.RT_PRECISE):
    """Ohmic leak current density."""
    E = nernst_potential(out, in_, z, RT=RT)
    return g * (V - E)


def leak_conductance(I, out, in_, V, z, RT=c.RT_PRECISE):
    """Leak conductance that cancels current I at potential V. Used once
    at t = 0 to set each compartment's leak conductances from the initial
    conditions."""
    E = nernst_potential(out, in_, z, RT=RT)
    return -I * (1.0 / (V - E))


def pmca_current(Ca, Vmax):
    """Plasma-membrane Ca2+-ATPase current density (A/m^2)."""
    Vmax_A = Vmax * 96485.0  # Vmax * F
    Kd = 0.2e-6  # M
    return Vmax_A * (Ca / (Kd + Ca))


def ncx_current(V, Na_i, Na_e, Ca_i, Ca_e, gamma, RT=c.RT_ROUNDED, I_max=1.0):
    """Na+/Ca2+ exchanger. Returns (I_Na, I_Ca) current densities (A/m^2).
    The energy partition `gamma` is 0.5 for the postsynaptic NCX and 0.35
    for the cradle NCX."""
    Nainout = (Na_i / Na_e) ** 3
    Cainout = Ca_i / Ca_e
    T1 = np.exp((gamma * c.F * V) / RT)
    T2 = np.exp(((gamma - 1.0) * c.F * V) / RT)
    I_ncx = I_max * ((Nainout * T1) - (Cainout * T2))
    I_Na = 3.0 * I_ncx
    I_Ca = -I_ncx
    return I_Na, I_Ca


def nka_current(Na_i, K_e, Kd_K, Kd_Na, Imax):
    """Na+/K+-ATPase current density. Returns (I_Na, I_K)."""
    KT = (1.0 / (1.0 + (Kd_K / K_e))) ** 2
    NaT = (1.0 / (1.0 + (Kd_Na / Na_i))) ** 3
    I_nka = KT * NaT * Imax
    I_K = -2.0 * I_nka
    I_Na = 3.0 * I_nka
    return I_Na, I_K


def k_thin_process_current(K, Kb, g, RT=c.RT_ROUNDED):
    """K+ current along a thin process."""
    dK = K - Kb
    return -g * (RT / c.F) * np.log(Kb / (Kb + dK))


def ip3_diffusion_current(ip3_i, ip3_e, length, D_ip3=2.8e-10):
    """IP3 diffusion expressed as a current density (A/m^2) from
    compartment i to compartment e (positive = out of i)."""
    dI = (ip3_e - ip3_i) * 1000.0  # M -> mol/m^3
    P = D_ip3 / length
    I_ip = -P * dI  # mol/(m^2 s)
    return I_ip * c.F  # A/m^2
