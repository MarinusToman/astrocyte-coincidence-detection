"""Perisynaptic cradle (PsC) and leaflet compartment, vectorised over
synapses. Leaflet geometry and diffusion coefficients come from
``params.leaflet``."""
from __future__ import annotations

import numpy as np

from . import constants as c
from .channels import k_thin_process_current, leak_current, ncx_current, ip3_diffusion_current
from .params import PscParams, LeafletGeometry, ExtracellularParams


def ip3_psc_step(ip3_i_prev, ip3_main_prev, glu, leaflet: LeafletGeometry, psc: PscParams, dt: float, ip3p):
    """Cradle IP3 update. Returns (ip3_i_updated, cradle-to-branch IP3
    diffusion current in A)."""
    prod_rate = ((ip3p.IP3_inf - ip3_i_prev) / ip3p.tau_ip3) + (ip3p.r_ip3 * glu * 1000.0)
    current_density = ip3_diffusion_current(ip3_i_prev, ip3_main_prev, leaflet.length, D_ip3=leaflet.D_IP3)
    diff_current = current_density * leaflet.cross_section_area  # A
    d_ip3_diffusion = -diff_current / (c.F * psc.vol)
    ip3_i_updated = ip3_i_prev + dt * (prod_rate + d_ip3_diffusion)
    return ip3_i_updated, diff_current


def psc_step(
    V, Glu, J, Ca_i, Ca_e, Ca_ast, Na_i, Na_e, Na_ast, K_i, K_e, K_ast,
    flags, gL, ip3_i, ip3_e,
    psc: PscParams, leaflet: LeafletGeometry, ip3p, dt: float,
    ecs: ExtracellularParams,
):
    """Cradle membrane currents and leaflet transfer.

    ``gL`` holds the leak conductances g_Ca_psc, g_Na_psc, g_K_psc set at
    t = 0. Returns (ICa, INa, IK, ICa_p, INa_p, IK_p, J_new, ip3_i_new,
    ip3_diff).
    """
    RT = c.RT_ROUNDED
    GluRel = Glu * 1e3  # mM

    # EAAT
    J0 = psc.eaat_J0
    tau = psc.eaat_tau
    J_new = J + dt * (((J0 * GluRel) * (1.0 / dt)) - (J / tau))
    IEAAT = -J_new * ((ecs.vol_ecs * c.Z_NA * c.F) / psc.sa)
    INa_eaat = IEAAT
    IK_eaat = -IEAAT * (1.0 / 3.0)

    # NCX
    INa_ncx, ICa_ncx = ncx_current(V, Na_i, Na_e, Ca_i, Ca_e, gamma=psc.ncx_gamma, RT=RT, I_max=psc.ncx_Imax)

    # NKA
    KT = (1.0 / (1.0 + (psc.nka_Kd_K / K_e))) ** 2
    NaT = (1.0 / (1.0 + (psc.nka_Kd_Na / Na_i))) ** 3
    INKA = KT * NaT * psc.nka_Imax
    IK_nka = -2.0 * INKA
    INa_nka = 3.0 * INKA

    # Kir
    g_kir = psc.kir_gMax * np.sqrt(K_e)
    E_kir = 0.025 * np.log(K_e / K_i)
    Ikir = g_kir * (V - E_kir)

    # Leaks
    ICa_l = leak_current(gL.g_Ca_psc, Ca_e, Ca_i, V, c.Z_CA, RT=RT)
    INa_l = leak_current(gL.g_Na_psc, Na_e, Na_i, V, c.Z_NA, RT=RT)
    IK_l = leak_current(gL.g_K_psc, K_e, K_i, V, c.Z_K, RT=RT)

    # Leaflet -> branch Ca2+ transfer
    dC = (Ca_ast - Ca_i) * 1000.0  # M -> mol/m^3
    P = leaflet.D_Ca / leaflet.length
    ICa_p = -P * dC
    ICa_p = ICa_p * c.Z_CA * c.F  # A/m^2

    INa_p = k_thin_process_current(Na_i, Na_ast, 1.0, RT=RT)
    IK_p = k_thin_process_current(K_i, K_ast, 1.0, RT=RT)

    # Leaflet IP3
    ip3_i_new, ip3_diff = ip3_psc_step(ip3_i, ip3_e, Glu, leaflet, psc, dt, ip3p)

    # Flags
    ICa_ncx = ICa_ncx * flags.INCX
    INa_ncx = INa_ncx * flags.INCX
    ICa_l = ICa_l * flags.ICa_L_ast
    INa_l = INa_l * flags.INa_L_ast
    IK_l = IK_l * flags.IK_L_ast
    INa_eaat = INa_eaat * flags.IEAAT
    IK_eaat = IK_eaat * flags.IEAAT
    INa_nka = INa_nka * flags.INKA_ast
    IK_nka = IK_nka * flags.INKA_ast
    Ikir = Ikir * flags.IKir
    ICa_p = ICa_p * flags.ICa_proc
    INa_p = INa_p * flags.INa_proc
    IK_p = IK_p * flags.IK_proc

    ICa = ICa_ncx + ICa_l
    INa = INa_eaat + INa_ncx + INa_nka + INa_l
    IK = IK_eaat + IK_nka + Ikir + IK_l

    return ICa, INa, IK, ICa_p, INa_p, IK_p, J_new, ip3_i_new, ip3_diff
