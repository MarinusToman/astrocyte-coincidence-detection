"""Per-synapse concentration updates for the cleft (ECS), perisynaptic
cradle (PsC) and synaptic terminals.

Vectorised over synapses. Each synapse's ECS is independent; synapses are
coupled only through the branch (``branch.py``).
"""
from __future__ import annotations

import numpy as np

from . import constants as c
from .params import ExtracellularParams, PscParams, PresynapticParams, LeafletGeometry

FLOOR = 25e-9  # M, lower concentration bound


def conc_step(
    Ca_i, Na_i, K_i, Ca_e, Na_e, K_e, Ca_pre, Ca_post,
    I_Ca_psc, I_Na_psc, I_K_psc,
    I_Ca_proc, I_Na_proc, I_K_proc,
    I_Ca_pre, I_Na_pre, I_K_pre, I_Ca_post,
    flags, dt: float,
    ecs: ExtracellularParams, psc: PscParams, pre: PresynapticParams, leaflet: LeafletGeometry,
):
    """Returns updated (Ca_i, Na_i, K_i, Ca_e, Na_e, K_e, Ca_pre, Ca_post,
    clip_counts)."""
    RT = c.RT_PRECISE
    E_Ca = (RT / (2 * c.F)) * np.log(ecs.Ca_gecs / Ca_e)
    E_Na = (RT / c.F) * np.log(ecs.Na_gecs / Na_e)
    E_K = (RT / c.F) * np.log(ecs.K_gecs / K_e)

    gCa, gNa, gK = 2.0, 2.0, 1.0
    I_Ca_ecs = gCa * (-E_Ca) * flags.ICa_ecs
    I_Na_ecs = gNa * (-E_Na) * flags.INa_ecs
    I_K_ecs = gK * (-E_K) * flags.IK_ecs

    I_Ca_psc_A = I_Ca_psc * psc.sa
    I_Na_psc_A = I_Na_psc * psc.sa
    I_K_psc_A = I_K_psc * psc.sa
    I_Ca_proc_A = I_Ca_proc * leaflet.cross_section_area
    I_Na_proc_A = I_Na_proc * leaflet.cross_section_area
    I_K_proc_A = I_K_proc * leaflet.cross_section_area
    I_Ca_pre_A = I_Ca_pre * pre.sa
    I_Na_pre_A = I_Na_pre * pre.sa
    I_K_pre_A = I_K_pre * pre.sa
    I_Ca_post_A = I_Ca_post * pre.sa  # pre and post terminals share the same area
    I_Ca_ecs_A = I_Ca_ecs * ecs.sa_ecs
    I_Na_ecs_A = I_Na_ecs * ecs.sa_ecs
    I_K_ecs_A = I_K_ecs * ecs.sa_ecs

    Ca_i = Ca_i - dt * ((I_Ca_psc_A + I_Ca_proc_A) * (1.0 / (c.Z_CA * c.F * psc.vol)))
    Na_i = Na_i - dt * ((I_Na_psc_A + I_Na_proc_A) * (1.0 / (c.Z_NA * c.F * psc.vol)))
    K_i = K_i - dt * ((I_K_psc_A + I_K_proc_A) * (1.0 / (c.Z_K * c.F * psc.vol)))

    Ca_e = Ca_e - dt * ((I_Ca_ecs_A - I_Ca_psc_A - I_Ca_post_A - I_Ca_pre_A) * (1.0 / (c.Z_CA * c.F * ecs.vol_ecs)))
    Na_e = Na_e - dt * ((I_Na_ecs_A - I_Na_psc_A) * (1.0 / (c.Z_NA * c.F * ecs.vol_ecs)))
    K_e = K_e - dt * ((I_K_ecs_A - I_K_psc_A) * (1.0 / (c.Z_K * c.F * ecs.vol_ecs)))

    if flags.Ca_pre:
        Ca_pre = Ca_pre + dt * ((-I_Ca_pre_A) * (1.0 / (c.Z_CA * c.F * pre.vol)))
    if flags.Ca_post:
        Ca_post = Ca_post + dt * ((-I_Ca_post_A) * (1.0 / (c.Z_CA * c.F * pre.vol)))

    # Count how often the lower bound engages, so clipping is never silent.
    clip_counts = {
        "Ca_i": int(np.sum(Ca_i < FLOOR)), "Na_i": int(np.sum(Na_i < FLOOR)), "K_i": int(np.sum(K_i < FLOOR)),
        "Ca_e": int(np.sum(Ca_e < FLOOR)), "Na_e": int(np.sum(Na_e < FLOOR)), "K_e": int(np.sum(K_e < FLOOR)),
        "Ca_pre": int(np.sum(Ca_pre < FLOOR)), "Ca_post": int(np.sum(Ca_post < FLOOR)),
    }

    Ca_i = np.maximum(Ca_i, FLOOR)
    Na_i = np.maximum(Na_i, FLOOR)
    K_i = np.maximum(K_i, FLOOR)
    Ca_e = np.maximum(Ca_e, FLOOR)
    Na_e = np.maximum(Na_e, FLOOR)
    K_e = np.maximum(K_e, FLOOR)
    Ca_pre = np.maximum(Ca_pre, FLOOR)
    Ca_post = np.maximum(Ca_post, FLOOR)

    return Ca_i, Na_i, K_i, Ca_e, Na_e, K_e, Ca_pre, Ca_post, clip_counts
