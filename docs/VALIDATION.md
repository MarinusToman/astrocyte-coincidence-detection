# Validation

## Python port against the original MATLAB implementation

During development the Python port, run with the `as_coded` variant, was
compared with result files from the original MATLAB implementation. The
MATLAB and NumPy random number generators differ, so each MATLAB run was
replayed with its own recorded spike trains (`run_simulation(...,
recorded_spikes=...)`).

| Condition | Window | Max relative difference |
|---|---|---|
| Baseline (10 Hz, 20 synapses, ER on) | 0-1 s | cradle Ca2+ 3.0e-8, branch Ca2+ 4.8e-11, IP3 3.0e-14 |
| Baseline | 0-3 s (2 s of stimulation) | cradle Ca2+ 1.8e-4, branch Ca2+ 1.3e-6, IP3 1.2e-7 |
| ER off | 0-1 s | cradle Ca2+ 3.0e-8, branch Ca2+ 7.8e-11, IP3 0 |

The remaining differences are consistent with differences between the
MATLAB and NumPy exp and log functions accumulating over several hundred
thousand explicit steps. The original MATLAB code and result files are not
part of this repository.

## Reproducibility across platforms

The baseline condition run on Windows 11 (Python 3.13.5, NumPy 2.4.4) and
on Linux (Python 3.13, NumPy 2.5.3) gives identical branch Ca2+ and IP3
traces to six decimal places in nM. `python scripts/reproduce.py --verify`
repeats this check for the branch and cradle traces against
`source_data/figure4_ER_comparison.csv` and
`source_data/figure3_leaflet_traces.csv`.

## Numerical checks

- **Time step.** `results_dtconv` and `results_dtconv_sub`
  (`source_data/dt_convergence.csv`): four conditions, three with CICR and
  one without, at 10, 5 and 1 us. The table gives the branch and cradle
  peaks at each step and their change relative to 10 us. Before version
  1.0.1 the 1 us runs failed because the EAAT uptake term scaled with 1/dt
  (see `MODEL_CHANGES.md`).
- **EAAT uptake.** A unit test checks that a single glutamate pulse gives
  the same integrated EAAT flux at 10 us and 1 us.
- **Integrator.** `python scripts/check_adaptive_solver.py` compares
  forward Euler at 10 us with LSODA on the isolated ER-CICR system. The
  peaks agree to within 0.0003%.
- **Tests.** `python -m pytest` checks zero-input equilibrium,
  leaflet-branch mass balance, positivity without clipping, ER-off IP3
  dynamics, time-step convergence, the CICR criterion and the condition
  definitions.
