"""Astrocytic branch compartment: Ca2+/Na+/K+ exchange with the soma,
ER Ca2+-induced Ca2+ release (Li-Rinzel / De Pitta et al. 2009) and branch
IP3 dynamics.

Two settings differ between the model variants (see params.py):

  * ``params.cicr.a2``: IP3R inactivation rate constant.
  * ``params.freeze_ip3_when_er_off``: whether switching off ER release
    (flags.J_er = 0) also holds IP3 at its resting value (as_coded) or
    leaves IP3 dynamic (corrected).
"""
from __future__ import annotations

import numpy as np

from . import constants as c
from .channels import ip3_diffusion_current
from .params import BranchGeometry, CicrParams, Ip3Params


def er_cicr_step(Ca: float, IP3: float, h: float, cicr: CicrParams, dt: float):
    """ER flux and IP3R gate update. Returns (J_er, IP3, h_new).

    J_er is the net flux into the cytosol (M/s). Since
    c2 = c1*(Ca - Ca_er) = (1 + c1)*Ca - c0, the expression below equals
    J_chan + J_leak - J_pump with the release terms written as positive.
    IP3 is returned unchanged; it is updated in ``branch_ip3_step``.
    """
    d1, d2, d3, d5 = cicr.d1, cicr.d2, cicr.d3, cicr.d5
    q2 = d2 * ((IP3 + d1) / (IP3 + d3))
    q1 = q2 + Ca
    Ca_er = (cicr.c0 - Ca) / cicr.c1
    c2 = cicr.c1 * (Ca - Ca_er)

    h_inf = q2 / q1
    tau_h = 1.0 / (cicr.a2 * q1)
    m = IP3 / (IP3 + d1)
    n = Ca / (Ca + d5)

    J_chan = cicr.r_c * m ** 3 * n ** 3 * h ** 3 * c2
    J_leak = cicr.r_l * c2
    J_pump = cicr.v_er * (Ca ** 2 / (cicr.k_er ** 2 + Ca ** 2))
    J = -J_chan - J_leak - J_pump

    h_new = h + dt * ((h_inf - h) / tau_h)
    return J, IP3, h_new


def branch_ip3_step(IP3_prev, ip3_diff_from_leaflets, Ca, glu_spillover, branch: BranchGeometry, ip3p: Ip3Params, dt: float):
    """Branch IP3 update.

    ``ip3_diff_from_leaflets`` is the array of per-leaflet cradle-to-branch
    IP3 diffusion currents (A) from ``psc_step``. ``glu_spillover`` is the
    summed cradle glutamate times ``branch_glu_spillover_frac``, which
    drives IP3 production at the branch directly (see Ip3Params).
    """
    proc_rad = branch.radius
    proc_sa = proc_rad ** 2 * np.pi
    proc_vol = proc_rad ** 2 * branch.length * np.pi * 1000.0  # L

    hill = lambda x, K, n: x ** n / (x ** n + K ** n)

    IP_prod_rate_main = ((ip3p.IP3_inf - IP3_prev) / ip3p.tau_ip3) + (ip3p.r_ip3 * glu_spillover * 1000.0)

    IP_5p = (IP3_prev - ip3p.IP3_inf) * ip3p.r_5p
    IP_3k = ip3p.v_3k * hill(Ca, ip3p.K_D, 4) * hill(IP3_prev, ip3p.K_3, 1)
    IP_deg_rate_main = -IP_5p - IP_3k

    current_main_to_soma = ip3_diffusion_current(IP3_prev, ip3p.IP3_inf, branch.length, D_ip3=branch.D_IP3) * proc_sa

    net_current_from_pscs = np.sum(ip3_diff_from_leaflets)  # A
    d_ip3_from_pscs = net_current_from_pscs / (c.F * proc_vol)
    d_ip3_to_soma = -current_main_to_soma / (c.F * proc_vol)

    total_d_ip3 = IP_prod_rate_main + IP_deg_rate_main + d_ip3_from_pscs + d_ip3_to_soma
    return IP3_prev + dt * total_d_ip3


def process_step(
    Ca_i, Na_i, K_i,
    I_Ca_proc, I_Na_proc, I_K_proc,  # per-leaflet current densities (A/m^2), shape (n_syn,)
    flags, h, IP3, IP3_diff, glu,  # glu: per-synapse cleft glutamate, shape (n_syn,)
    branch: BranchGeometry, cicr: CicrParams, ip3p: Ip3Params,
    dt: float, freeze_ip3_when_er_off: bool, leaflet_csa: float,
):
    """Branch compartment update.

    ``leaflet_csa`` is the leaflet cross-sectional area (m^2). The same
    area converts the leaflet current densities to currents in
    ``conc_step``, so leaflet-branch exchange conserves mass.

    Returns (Ca_i_new, Na_i_new, K_i_new, ICa_soma_density, h_new, IP3_new).
    """
    proc_rad = branch.radius
    proc_vol = proc_rad ** 2 * branch.length * np.pi * 1000.0  # L
    soma_sa = proc_rad ** 2 * np.pi

    if branch.soma_exchange == "fick":
        flux = (branch.D_Ca / branch.length) * (Ca_i - branch.Ca_soma) * 1000.0  # mol/(m^2 s), out of the branch
        ICa_soma = flux * c.Z_CA * c.F * soma_sa
    elif branch.soma_exchange == "nernst":
        E_Ca = (c.RT_ROUNDED / (c.Z_CA * c.F)) * np.log(branch.Ca_soma / Ca_i)
        ICa_soma = branch.gCa_soma * (-E_Ca) * soma_sa
    else:
        raise ValueError(f"unknown soma_exchange {branch.soma_exchange!r}")

    J_er, IP3_unchanged, h_new = er_cicr_step(Ca_i, IP3, h, cicr, dt)
    # Ablation flags (default 1). IP3_diff_proc gates leaflet-to-branch IP3
    # diffusion; glu_spillover_proc gates glutamate-driven IP3 production at
    # the branch. Leaflet-to-branch Ca2+ exchange is gated by ICa_proc in
    # psc.py.
    glu_spillover = np.sum(glu) * ip3p.branch_glu_spillover_frac * flags.glu_spillover_proc
    IP3_diff_gated = IP3_diff * flags.IP3_diff_proc
    IP3_dynamic = branch_ip3_step(IP3_unchanged, IP3_diff_gated, Ca_i, glu_spillover, branch, ip3p, dt)

    ICa_soma = ICa_soma * flags.ICa_soma

    I_Ca_proc_A = I_Ca_proc * leaflet_csa
    I_Na_proc_A = I_Na_proc * leaflet_csa
    I_K_proc_A = I_K_proc * leaflet_csa

    ICa = ICa_soma - np.sum(I_Ca_proc_A)
    INa = -np.sum(I_Na_proc_A)
    IK = -np.sum(I_K_proc_A)
    ICa_soma_density = ICa_soma * (1.0 / soma_sa)

    if flags.J_er:
        Ca_i_new = Ca_i + dt * ((-ICa * (1.0 / (c.Z_CA * c.F * proc_vol))) + J_er)
        IP3_new = IP3_dynamic
    else:
        Ca_i_new = Ca_i + dt * (-ICa * (1.0 / (c.Z_CA * c.F * proc_vol)))
        if freeze_ip3_when_er_off:
            IP3_new = ip3p.IP3_inf  # as_coded: IP3 held at rest
        else:
            IP3_new = IP3_dynamic  # corrected: IP3 stays dynamic

    Na_i_new = Na_i + dt * (-INa * (1.0 / (c.Z_NA * c.F * proc_vol)))
    K_i_new = K_i + dt * (-IK * (1.0 / (c.Z_K * c.F * proc_vol)))

    return Ca_i_new, Na_i_new, K_i_new, ICa_soma_density, h_new, IP3_new
