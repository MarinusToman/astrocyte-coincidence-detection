#!/usr/bin/env python3
"""Compare forward Euler with an adaptive solver on the ER-CICR system.

The two-variable branch system (Ca2+ and the IP3R gate h) is driven by a
step in IP3 (160 nM to 600 nM at t = 1 s). It is integrated with the model's
own update function, astrosim.branch.er_cicr_step, at dt = 10 us, and with
scipy's LSODA (rtol 1e-8, atol 1e-12). The script prints both peaks and the
largest difference along the trace.

Usage:
    python scripts/check_adaptive_solver.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.analysis import er_net_flux  # noqa: E402
from astrosim.branch import er_cicr_step  # noqa: E402
from astrosim.params import CORRECTED  # noqa: E402

CICR = CORRECTED.cicr
IP3_REST = CORRECTED.ip3.IP3_inf
IP3_STEP = 0.6e-6  # M
STEP_TIME = 1.0    # s
SIM_TIME = 10.0    # s
DT = 1e-5          # s


def ip3_of_t(t: float) -> float:
    return IP3_REST if t < STEP_TIME else IP3_STEP


def run_euler():
    n = int(round(SIM_TIME / DT)) + 1
    t = np.linspace(0.0, SIM_TIME, n)
    ca, h = np.empty(n), np.empty(n)
    ca[0], h[0] = CORRECTED.branch.Ca0, CICR.h0
    for i in range(n - 1):
        J, _, h_new = er_cicr_step(ca[i], ip3_of_t(t[i]), h[i], CICR, DT)
        ca[i + 1] = ca[i] + DT * J
        h[i + 1] = h_new
    return t, ca, h


def rhs(t, y):
    ca, h = y
    ip3 = ip3_of_t(t)
    q2 = CICR.d2 * (ip3 + CICR.d1) / (ip3 + CICR.d3)
    q1 = q2 + ca
    return [er_net_flux(ca, ip3, h, CORRECTED), CICR.a2 * q1 * (q2 / q1 - h)]


def main():
    t, ca_e, h_e = run_euler()
    sol = solve_ivp(rhs, [0.0, SIM_TIME], [CORRECTED.branch.Ca0, CICR.h0], method="LSODA",
                    t_eval=t, rtol=1e-8, atol=1e-12, max_step=0.01)
    if not sol.success:
        sys.exit(f"solve_ivp failed: {sol.message}")
    ca_l, h_l = sol.y
    pe, pl = ca_e.max() * 1e9, ca_l.max() * 1e9
    print(f"Forward Euler (dt = {DT:g} s): peak {pe:.4f} nM at {t[np.argmax(ca_e)]:.3f} s")
    print(f"LSODA:                      peak {pl:.4f} nM at {t[np.argmax(ca_l)]:.3f} s")
    print(f"Peak difference: {abs(pe - pl):.4f} nM ({100 * abs(pe - pl) / pl:.4f}%)")
    print(f"Largest Ca2+ difference along the trace: {np.max(np.abs(ca_e - ca_l)) * 1e9:.4f} nM")
    print(f"Largest h difference along the trace: {np.max(np.abs(h_e - h_l)):.2e}")


if __name__ == "__main__":
    main()
