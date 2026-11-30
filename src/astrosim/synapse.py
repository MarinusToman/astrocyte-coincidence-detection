"""Pre- and postsynaptic compartments, vectorised over synapses (shape
(n_syn,)). Synapses do not interact within a step, so the vectorised
update equals a per-synapse loop."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants as c
from .channels import leak_current, ncx_current, nernst_potential, pmca_current
from .params import PresynapticParams, PostsynapticParams


def pre_gating(V_mV: np.ndarray, Vrest_mV: float):
    """Hodgkin-Huxley rate functions and VGCC activation. V and Vrest in mV."""
    dV = V_mV - Vrest_mV
    a_m = (2.5 - 0.1 * dV) / (np.exp(2.5 - 0.1 * dV) - 1.0)
    b_m = 4.0 * np.exp((Vrest_mV - V_mV) / 18.0)
    a_n = (0.1 - 0.01 * dV) / (np.exp(1.0 - 0.1 * dV) - 1.0)
    b_n = 0.125 * np.exp((Vrest_mV - V_mV) / 80.0)
    a_h = 0.07 * np.exp((Vrest_mV - V_mV) / 20.0)
    b_h = 1.0 / (1.0 + np.exp(3.0 - 0.1 * dV))
    m_inf = 1.0 / (1.0 + np.exp(-((V_mV + 24.758) / 8.429)))
    tau_m = np.where(
        V_mV >= -40.0,
        0.2702 + 1.1622 * np.exp(-((V_mV + 22.098) ** 2) / 164.19),
        0.6923 * np.exp((V_mV - 4.7) / 1089.372),
    )
    return a_m, b_m, a_n, b_n, a_h, b_h, m_inf, tau_m


@dataclass
class SynapseLeaks:
    """Leak conductances set once at t = 0 from the initial conditions."""
    g_Ca_pre: np.ndarray
    g_Na_pre: np.ndarray
    g_K_pre: np.ndarray
    g_Ca_post: np.ndarray
    g_Na_post: np.ndarray
    g_K_post: np.ndarray
    g_Ca_psc: np.ndarray
    g_Na_psc: np.ndarray
    g_K_psc: np.ndarray


def synapse_step(
    V_pre, V_post, x, y, I_ext,
    Ca_pre, Ca_post, Ca_e, Na_e, K_e,
    flags, leaks: SynapseLeaks, pre: PresynapticParams, post: PostsynapticParams,
    dt: float,
):
    """One synapse step, vectorised over synapses.

    x has shape (n_syn, 4): [m, n, h, s], s = VGCC activation.
    y has shape (n_syn, 2): [AMPA fraction, NMDA fraction].

    Returns updated (V_pre, V_post, x, y, Glu, I_Ca_pre, I_Na_pre, I_K_pre,
    I_Ca_post, I_Na_post, I_K_post).
    """
    mult = 1000.0
    conv = 1e-2  # uA/cm^2 -> A/m^2
    V_pre_mV = V_pre * mult
    Vrest_mV = -70.0
    dt_ms = dt * mult

    # --- Pre-synapse ---
    zCa = c.Z_CA
    RT = c.RT_PRECISE
    E_Ca = (RT / (zCa * c.F)) * np.log(Ca_e / Ca_pre)  # V
    E_Na = 115.0 + Vrest_mV  # mV
    E_K = -12.0 + Vrest_mV   # mV
    E_Leak = 10.6 + Vrest_mV  # mV

    a_m, b_m, a_n, b_n, a_h, b_h, m_inf, tau_m = pre_gating(V_pre_mV, Vrest_mV)

    gK = pre.g_K_mS_cm2 * x[:, 1] ** 4
    gNa = pre.g_Na_mS_cm2 * x[:, 0] ** 3 * x[:, 2]
    gCa = pre.g_Ca_mS_cm2 * x[:, 3] ** 3

    INa = gNa * (V_pre_mV - E_Na)
    IK = gK * (V_pre_mV - E_K)
    ICa = gCa * (V_pre_mV - (E_Ca * 1e3))

    ICa_pm_pre = pmca_current(Ca_pre, pre.pmca_Vmax)
    ILeak = pre.g_Leak_mS_cm2 * (V_pre_mV - E_Leak)
    Ionic = I_ext - (INa + IK + ILeak)
    dV = V_pre_mV + dt_ms * Ionic * (1.0 / pre.C_uF_cm2)

    x = x.copy()
    x[:, 0] = x[:, 0] + (a_m * (1 - x[:, 0]) - b_m * x[:, 0]) * dt_ms
    x[:, 1] = x[:, 1] + (a_n * (1 - x[:, 1]) - b_n * x[:, 1]) * dt_ms
    x[:, 2] = x[:, 2] + (a_h * (1 - x[:, 2]) - b_h * x[:, 2]) * dt_ms
    x[:, 3] = x[:, 3] + ((m_inf - x[:, 3]) / tau_m) * dt_ms

    V_pre_new = dV / mult
    I_Na = INa * conv
    I_K = IK * conv
    I_Ca = ICa * conv

    ICaL = leaks.g_Ca_pre * (V_pre_new - E_Ca)

    I_Ca = I_Ca * flags.ICa_VG
    ICa_l = ICaL * flags.ICa_L_pre
    ICa_pm_pre = ICa_pm_pre * flags.IPMCA_pre

    I_Na_pre = I_Na
    I_K_pre = I_K
    I_Ca_pre = I_Ca + ICa_l + ICa_pm_pre

    # --- Cleft (glutamate release); V_pre, Vp and Kp in volts ---
    Glu = pre.Tmax_glu / (1.0 + np.exp(-(V_pre_new - pre.Vp_glu) / pre.Kp_glu))

    # --- Post-synapse ---
    C_post = 0.01  # F/m^2
    Vrest_V = Vrest_mV / mult
    IAMPA = post.g_AMPA * y[:, 0] * (V_post - post.E_AMPA)
    INa_ampa = IAMPA
    IK_ampa = np.zeros_like(IAMPA)
    y = y.copy()
    y[:, 0] = y[:, 0] + (post.AMPA_alpha * Glu * (1 - y[:, 0]) - (post.AMPA_beta * y[:, 0])) * dt

    Mg_V = 1.0 / (1.0 + np.exp(-0.062 * V_post) * post.Mg0 / 3.57)
    INMDA = post.g_NMDA * y[:, 1] * (V_post - post.E_NMDA) * Mg_V
    ICa_nmda = INMDA
    IK_nmda = -1.0 * INMDA
    INa_nmda = 1.0 * INMDA
    y[:, 1] = y[:, 1] + (post.NMDA_alpha * Glu * (1 - y[:, 1]) - post.NMDA_beta * y[:, 1]) * dt

    INa_ncx, ICa_ncx = ncx_current(V_post, 15e-3, Na_e, Ca_post, Ca_e, gamma=0.5, RT=c.RT_PRECISE)

    E_Na_post = (RT / c.F) * np.log(Na_e / 15e-3)
    ICaL_post = leaks.g_Ca_post * (V_post - E_Ca)
    INaL_post = leaks.g_Na_post * (V_post - E_Na_post)

    INa_ampa = INa_ampa * flags.IAMPA
    IK_ampa = IK_ampa * flags.IAMPA
    ICa_nmda = ICa_nmda * flags.INMDA
    INa_nmda = INa_nmda * flags.INMDA
    IK_nmda = IK_nmda * flags.INMDA
    ICa_ncx = ICa_ncx * flags.INCX_post
    INa_ncx = INa_ncx * flags.INCX_post
    ICaL_post = ICaL_post * flags.ICa_L_post
    INaL_post = INaL_post * flags.INa_L_post

    I_Ca_post = ICa_nmda + ICa_ncx + ICaL_post
    I_Na_post = INa_ampa + INa_nmda + INa_ncx + INaL_post
    I_K_post = IK_ampa + IK_nmda

    Ionic_post = I_Ca_post + I_Na_post + I_K_post
    post_decay = (V_post - Vrest_V) / post.tau_v
    V_post_new = V_post + dt * ((-Ionic_post / C_post) - post_decay)

    return (
        V_pre_new, V_post_new, x, y, Glu,
        I_Ca_pre, I_Na_pre, I_K_pre,
        I_Ca_post, I_Na_post, I_K_post,
    )
