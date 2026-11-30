"""Physical constants and unit conversions.

Two values of the gas constant are used, as in the original MATLAB
implementation: R = 8.3145 J/(K mol) in the synapse, concentration and
Nernst functions, and R = 8.31 J/(K mol) in the NCX, cradle and branch
functions. The difference is about 0.01% and is kept so that the
"as_coded" variant reproduces the original implementation exactly.
"""
from __future__ import annotations

F = 96485.33  # Faraday constant, C/mol
R_PRECISE = 8.3145  # J/(K mol)
R_ROUNDED = 8.31    # J/(K mol)
T = 310.0  # K
Q_ELEM = 1.6002e-19  # C

RT_PRECISE = R_PRECISE * T
RT_ROUNDED = R_ROUNDED * T

Z_CA = 2
Z_NA = 1
Z_K = 1

DT_DEFAULT = 1e-5  # s, integration time step

NANO = 1e9   # M -> nM
MILLI = 1e3  # V -> mV, s -> ms, M -> mM
