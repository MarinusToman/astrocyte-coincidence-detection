# Changes from the original MATLAB implementation

The model was first implemented in MATLAB. This package is a Python port of
that implementation. The `as_coded` parameter variant reproduces the
original behaviour; the `corrected` variant, used for every result in the
paper, differs in the three points below.

## Differences between the two variants

| | `as_coded` | `corrected` |
|---|---|---|
| IP3R inactivation rate constant a2 | 0.2e-6 1/(M s) | 2e5 1/(M s) |
| Leaflet Ca2+ diffusion coefficient | 250 um^2/s | 50 um^2/s |
| IP3 when ER release is switched off | held at 160 nM | dynamic |

**a2.** De Pitta et al. (2009) give a2 = 0.2 1/(uM s). Converting to molar
units requires multiplying by 1e6; the original code divided by 1e6. With
the original value tau_h is about 1e13 s, so the inactivation gate h never
moves from its initial value. With the corrected value tau_h is about 13 s
at rest.

**Leaflet Ca2+ diffusion.** 250 um^2/s lies within the range for free
Ca2+. 50 um^2/s is an effective value for buffered Ca2+ (Allbritton et al.
1992). The sensitivity analysis shows the branch response does not depend
on this value.

**ER-off IP3.** The original code reset IP3 to its resting value at every
step when ER release was switched off, which flattened the IP3 trace in the
ER-off condition. In the corrected variant the ER flag removes only the ER
flux.

## Parameter kept from the original code

c0 = 2.68 uM, compared with 2 uM in De Pitta et al. (2009). c0 sets the
total Ca2+ pool relative to the resting concentration. With 2.68 uM the
model's resting state (Ca2+ 100 nM, IP3 160 nM, h = 0.7338) is a fixed
point of the ER equations; with 2 uM the branch drifts at about -120 nM/s
before any input.

## Branch boundary Ca2+ exchange (version 1.1.0)

Both variants keep the boundary exchange of the original code (Eq. 4), a
Nernst-driven conductance, J_s = g_Ca,soma (-E_Ca) A_b / (z F Vol_b), to an
upstream compartment held at 100 nM. Near rest it is equivalent to
Fickian diffusion over the branch length with an effective coefficient of
about 17 um^2/s (rate constant 0.028 /s); at higher Ca2+ the logarithm
makes it weaker than the linear form.

Setting `branch.soma_exchange = "fick"` replaces it with Fickian diffusion,
J_s = (D_Ca / L_b)([Ca2+]_s - [Ca2+]_b), with D_Ca = 50 um^2/s as along
the leaflets: the same form as the branch IP3 boundary exchange. The
condition sets `main_fick` and `boundary_ensemble_fick` repeat the main
single runs and the boundary ensemble with this form, and
`source_data/boundary_exchange_*.csv` compares the two.

The branch IP3 diffusion coefficient is now an explicit parameter,
`branch.D_IP3`, with the same value as along the leaflets (280 um^2/s).

## Changes that apply to both variants

- **Staggered onsets.** Synapse j starts at stim_start + j x spacing. The
  original code built onset times with a MATLAB colon range, which is
  empty when the spacing is 0.
- **Simulation window for staggered onsets.** The corrected single runs
  and the 0.5-2.0 s ensemble use 25 s, so that later synapses can fire
  (`as_coded` keeps 10 s). At 2.0 s spacing, 12 of 20 synapses start within
  25 s. The boundary ensemble (0-0.375 s spacing) uses 15 s.
- **Saved arrays.** Branch quantities are stored once per time point rather
  than duplicated for every synapse.
- **Lower concentration bound.** Concentrations are bounded below at
  25 nM, as in the original code. Each run now records how often the bound
  engaged (`clip_events` in the manifest). It never engages at the standard
  time step in any reported condition.
- **Ablation flags.** `IP3_diff_proc` and `glu_spillover_proc` switch off
  leaflet-to-branch IP3 diffusion and glutamate-driven IP3 production at the
  branch. Both default to on.
- **Time-step checks.** With `dt_invariant_stimulus`, spike times are drawn
  independently of dt and the spike current is scaled so that the charge
  per spike is the same at every dt. Without this, runs at different dt
  receive different spike trains and different charge per spike. It is used
  only for the time-step convergence sets.
- **Configuration record.** Every result is saved with its full
  configuration, resolved parameter set and code commit.
- **EAAT uptake (version 1.0.1).** The original code added the EAAT
  source term once per time step (3e-3 M per mM glutamate), so the uptake
  rate scaled as 1/dt. It is now a rate, 300 M/s per mM glutamate (Table
  S7), which is the same value at dt = 10 us, so results at the standard
  step are unchanged to rounding. At finer steps the old term overloaded
  the cradle with Na+ and drained cleft Ca2+ through the postsynaptic NCX,
  which caused the failure at 1 us.
