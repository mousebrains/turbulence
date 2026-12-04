# Validation and Known Limitations

What this package's outputs have been checked against, what that check does
and does not cover, and what a paper using them should say. Written for
someone deciding whether to trust a number, or reviewing a manuscript that
rests on one.

Short version: **epsilon is validated against the ATOMIX community
benchmark and can be reported as an absolute quantity. Chi should be
reported as a relative field with a stated absolute systematic of order
1.5x** -- the absolute thermal-variance level is not anchored.


## Epsilon (TKE dissipation rate)

### What was checked

The [ATOMIX shear-probe benchmark](https://doi.org/10.1038/s41597-024-03323-y)
(Fer et al. 2024) publishes six dissipation datasets spanning four orders of
magnitude in epsilon, three instrument manufacturers, and both vertical and
moored-horizontal profilers. This package re-processes the benchmark's own
cleaned L3 spectra through its epsilon estimator and compares against the
published L4 dissipation.

Re-run after [issue #284](https://github.com/mousebrains/turbulence/issues/284)
(2026-12), 1416 spectra pooled across probes, in the reference's convention
(inertial-subrange log-bias correction off, see below):

| Dataset | Spectra | log10 bias | log10 RMSD | r | Within 0.5 decade |
|---------|---------|-----------|-----------|-----|------------------|
| Faroe Bank Channel (VMP2000) | 684 | +0.002 | 0.003 | 1.000 | 100% |
| Haro Strait (VMP250) | 64 | +0.006 | 0.014 | 1.000 | 100% |
| Haro Strait, constant speed | 64 | +0.006 | 0.021 | 0.999 | 100% |
| Rockall Trough (Epsilometer) | 362 | +0.087 | 0.095 | 0.999 | 100% |
| Baltic Sea (MSS90-L) | 122 | +0.002 | 0.003 | 1.000 | 100% |
| Minas Passage (MR1000) | 120 | +0.029 | 0.029 | 1.000 | 100% |

At the v0.4.0 release the same table read +0.009 / 0.012, +0.009 / 0.025,
+0.007 / 0.023, +0.089 / 0.096, +0.006 / 0.008 and +0.031 / 0.031 (bias /
RMSD); products carrying `software_version` 0.4.0 are of that estimator.

Full per-level detail, including the L1 -> L2 and L1 -> L4 comparisons that
cover the rest of the chain, is in [atomix_benchmark.md](atomix_benchmark.md).

### What that does not establish

- **It is agreement with a reference, not with truth.** The ATOMIX L4 is a
  community consensus product. A bias this package shares with the reference
  implementation would not appear anywhere in the table above.
- **It validates the algorithm, not your calibration.** Every entry uses the
  benchmark's declared shear-probe sensitivities. On your own data the
  dominant epsilon uncertainty is almost always the calibration constants,
  not the estimator -- `sens` enters as `sens^-2`, and `diff_gain` likewise.
  A decimal slip in `diff_gain` is a factor of 100:
  [issue #178](https://github.com/mousebrains/turbulence/issues/178) turned on
  exactly that question -- a 0.09 that looked like a slip for ~0.9 (109x in
  epsilon), and that measurement put on the right rung; Rockland has since
  confirmed 0.09 (the tidal build's 1/10 gain was never changed back). Audit
  them with
  `rsi-tpw sensors --cal-dir` and `--diff-gain` before believing a level, and
  resolve an outlier by measurement, not by the fleet's consensus.
- **Production departs from the reference on purpose in one place.** The
  inertial-subrange fit averages the log of the spectrum, which reads low by
  `exp(1.5 (psi(d/2) - ln(d/2)))` for `d` degrees of freedom (0.85 at the
  9.5 of a 4 s window of 1 s FFTs with two accelerometers); ODAS and the
  reference have that bias, and production now removes it
  (`isr_log_bias_correction`, on by default; the attribute of that name on a
  dissipation file says). Run that way, the entries with inertial-subrange
  spectra read higher than the reference by what the correction predicts:
  Haro Strait +0.017 and +0.016 (RMSD 0.038), Minas Passage +0.038 (0.038).
- **One constant was chosen on this benchmark.** `X_ISR = 0.01`, the upper
  limit of the inertial-subrange fit, was picked because the reference
  matches it (ODAS 4.5.1 uses 0.02). The margin on the method switch, 1.6
  until 2026-12 and also fitted here, is gone: with the e/e_10 model of
  Lueck et al. (2024, eq. 19) no margin is needed.
- **The estimator reads low when few FFT bins lie below `K_95`**, a bias the
  benchmark shares and cannot show. On a synthetic Nasmyth spectrum run
  through the whole chain (1 s FFT, 4 s window; median over truth, n = 1194
  per cell):

  | speed | 1e-10 | 1e-9 | 1e-8 | 1e-7 | 1e-6 W/kg |
  |---|---|---|---|---|---|
  | 0.3 m/s | 0.48 | 0.76 | 0.87 | 0.93 | 0.97 |
  | 0.7 m/s | 0.84 | 0.93 | 0.97 | 0.98 | 0.99 |
  | 1.0 m/s | 0.92 | 0.97 | 0.98 | 0.99 | 0.99 |

  Before the high-pass correction of 2026-12 the first row was 0.36, 0.58,
  0.76, 0.87, 0.93; with a 0.5 s FFT it is 0.12, 0.32, 0.71, 0.87, 0.95
  now. The 1e-10 column rests on 5 to 7 bins (1 to 3 at 0.3 m/s) of a
  noise-free synthetic; treat it as the sign and rough size of the effect,
  not a correction factor. Full table and what causes the remainder:
  [epsilon_mathematics.md](epsilon_mathematics.md), Section 6.
- **The two VMP250 entries rest on 64 spectra each.** Their third digit is
  not meaningful.
- **Speed is an input, not a validated output.** Epsilon scales steeply with
  the profiling speed used for the frequency-to-wavenumber conversion. On a
  VMP falling freely that speed is well determined from pressure; on a glider
  or MicroRider it comes from a flight model or an EM sensor and carries its
  own systematic (see `docs/glider_dive_geometry_forecast.md`).


## Chi (thermal variance dissipation rate)

### The absolute level is not anchored

There is no chi equivalent of the ATOMIX benchmark, and three separate
attempts to anchor the absolute level from within the data failed
([issue #179](https://github.com/mousebrains/turbulence/issues/179)).

The specific trap: fitting a per-bead FP07 time constant reconciles the two
thermistors on an instrument beautifully -- on ARCTERX-2022 the SN 194 pair
went from 1.77x to 0.98x and SN 428 from 0.73x to 1.06x, with the cross-probe
warning count going from 11 to 0. **That is a relative fix, and it makes the
uncertainty look far smaller than it is.** Both beads share the same fitted
tau and the same `diff_gain`, so the pair spread is now tight *because it was
tuned*, and the pair spread is no longer a valid estimator of chi's systematic
error. Reading +-25% off it would be wrong.

The same applies to `fp07_response` ([runbook](fp07pair/runbook.md)), the
measured per-bead correction: it removes the response part of the pair
disagreement by construction and leaves the pair's geometric mean on the
default tau model. It deliberately keeps the flat gain `ln G` (SN 194 -0.14,
SN 428 +0.09), so the residual pair ratio says something about calibration,
nothing about the absolute response.

`fp07_slow_response` (issue #252) is relative too. It divides a bead's slow
parallel path, `|(1-beta) + beta/(1 + i 2 pi f tau_s)|^2`, out of that bead's
spectra; for T2005 (SN 194 T2, 2021-06-29 to 2022-06-20, beta 0.124, tau_s
110 ms) that raises its Method-1 chi by 1.18-1.30x per window (median ln
+0.25 on a SUNRISE 2021 WaltonSmith file). Three limits:

- **It corrects the bead to its partner's norm (A1).** T1592 reads like T1593
  on the same port and every other pair checked is flat, but whether that norm
  itself has a slow path is untested: JAC_T cannot test it, because its own
  response time sits on tau_s. If the norm had one, T2005 is under-corrected,
  never over-corrected.
- **beta is not tightly constrained.** It ranges 0.09-0.13 across single-pole
  model choices for the bead's fast response (0.124 with it fitted); the chi
  change at the plateau is `(1-beta)^-2`, 1.21-1.32x over that range.
- **It needs calibrated temperature.** The path is relative to the DC level
  an in-situ calibration fixes (`|H_slow(0)| = 1`), and its products must not
  carry `fp07_tau_scale` or `fp07_response`, which were fitted on spectra that
  already contain it (refused).

No decomposition of the T2005 pairs' chi ratio is claimed. The design review
measured an uncorrected ln(chi2/chi1) of -0.54 on SUNRISE 2021 WaltonSmith
(745 windows) and -0.76 on Pelican after the swap (167), with the same beads
(not re-measured here). The 0.22 between them is not explained by the slow
path, which is the same in both.

Report an absolute systematic of order **1.5x**.

### The Kraichnan constant q is a second systematic

Every chi product fits the Kraichnan spectrum with `q_K = 5.26`, a forced,
unstratified DNS value
([Bogucki et al. 1997](https://doi.org/10.1017/S0022112097005727)). The pool
experiment often cited beside it
([Bogucki et al. 2012](https://doi.org/10.1175/JPO-D-11-0214.1)) imposed 5.26
rather than measuring it: its shear data were not usable (angle of attack
~10 degrees). Estimates in stratified
flow run 7.3-9.9: 7.3 +- 0.4 in sheared stratified DNS
([Smyth 1999](https://doi.org/10.1017/S0022112099006734), as quoted by Bogucki
et al. 2012) and, with epsilon fixed from shear probes, a geometric mean of 7.5
(arithmetic 8.54;
[Nash & Moum 2002](https://doi.org/10.1175/1520-0485(2002)032%3C2312:MEOTSF%3E2.0.CO;2))
and 7.9 +- 2.5 at Cox number >= 50, 9.9 +- 2.4 over all segments
([Sanchez et al. 2011](https://doi.org/10.1175/JPO-D-11-025.1)). Decaying DNS
gives 3.4 ([Antonia & Orlandi 2003](https://doi.org/10.1063/1.1577346)). No
value has been established for the water we sample, so q is an unpriced
systematic ([issue #179](https://github.com/mousebrains/turbulence/issues/179))
and is not part of the 1.5x above. Its effect depends on the method:

- **Method 1** (`kB` from shear epsilon) fits the spectrum's level with `kB`
  held, so a q error moves chi. If the water's `q_K` were 3.4 or 9.9, chi
  analyzed at 5.26 would be about 20% low or up to 45% high: an elasticity
  `d ln(chi) / d ln(q)` of 0.3-0.6, larger at large `kB`, where more of the
  band lies below the spectral peak and the model's level there is
  proportional to `q * chi`.
- **Method 2** cannot see q. The Kraichnan shape depends on `kB` and `q` only
  through `kB / sqrt(6 q)`, so for a temperature-spectrum fit "epsilon too
  high" and "q too small" are one hypothesis
  ([issue #256](https://github.com/mousebrains/turbulence/issues/256)). The
  fitted `kB` absorbs the error: chi is nearly unchanged and epsilon_T scales
  as `(5.26/q)^2` (x0.44 at 7.9, x0.28 at 9.9). A comparison of Method-2
  epsilon with shear epsilon tests q and the FP07 response together.

These are **simulation results**, not measurements of q: expected-value
(scatter-free) Kraichnan spectra generated at `q_K` = 3.4, 5.26, 7.9 and 9.9,
attenuated by the default `lueck` response at 0.7 m/s plus the electronics
noise model (`nu` 1.2e-6, 1-s FFTs at 512 Hz), and analyzed at 5.26 by this
package's Method 1 and iterative Method 2 (2026-10-29). Over epsilon 1e-9 to
1e-7 W/kg, Method-1 chi was 0.76-0.84 of the truth at `q_K` 3.4 and 1.23-1.45
at 9.9 (0.998-0.999 at 5.26). At epsilon <= 1e-8, Method-2 chi stayed within
3% of its value at 5.26 and epsilon_T within 6% of `(5.26/q)^2`; at 1e-7 that
speed no longer resolves the rolloff and both drift.

The shear-anchored FP07 time constants in the literature (Goto et al. 2016,
Ijichi & St. Laurent 2025) were fitted against shear epsilon at `q = 5.26`, so
they carry this systematic too, along with their fitting method and their
platform ([chi_mathematics.md](chi_mathematics.md#speed-dependent-time-constant)).

### `fom` near 1.0 does not mean the spectral fit is good

Chi's figure of merit is the ratio of observed to model variance *integrated*
over the fit range, so a mid-band deficit cancels against excesses at the
band edges. Measured on CASPER-West (VMP-250IR SN 194, Kraichnan model,
2504 windows with `K_max_ratio > 1.2`), the observed-to-model ratio is
structured by roughly a factor of two across the band -- and structured in
the part of the band where the noise model contributes essentially nothing,
so it is not a noise-subtraction artifact. **`fom` for those exact windows is
1.001** (p10 0.987, p90 1.002).
[Issue #191](https://github.com/mousebrains/turbulence/issues/191) has the
per-band numbers. Do not use `fom` alone as evidence that a chi spectrum was
well fit. Every per-profile chi product now also carries `mad_shape`, the
per-bin spread of `log10(observed/model)` over the same band, which cannot
cancel. A perfect fit sits at a spectral-scatter floor (0.166 dex at 9.5
degrees of freedom), not at 0; on those CASPER-West windows it reads a median
of 0.27 against a noise null of 0.16. See
[chi_mathematics.md](chi_mathematics.md#spectral-shape-mad_shape).

### Near the noise floor: unbiased per window, censored in the mean

Until [issue #284](https://github.com/mousebrains/turbulence/issues/284) chi
read high wherever noise mattered, because the estimator kept only the bins
and the differences that fluctuated upward: by 1.2-2.2x at a true chi of 1e-10
K^2/s and 1.8-5x at 3e-11 on a glider (Method 2, 0.3-0.4 m/s), 1.02-1.15x and
1.06-1.5x on a VMP (Method 1, 0.7-1.05 m/s), on spectra drawn from the model
itself. Products made before the change carry that bias, and so does any
product with `chi.noise_subtraction: clipped`; one made after carries the
attribute `noise_subtraction = "signed"`, in the per-profile chi files and in
the binned and combined products made from them (`mixed` where signed and
clipped inputs were aggregated). A chi product WITHOUT the attribute is
clipped.

The signed estimator
([chi_mathematics.md](chi_mathematics.md#noise-subtraction-and-the-band-noise_subtraction))
removes it where the Batchelor wavenumber is known: with kB from epsilon the
mean of estimated over true chi is 0.99-1.01 at every chi with more than half
the windows detected, and 0 for noise (independent bins, n = 2000 per cell);
0.96-1.00 through the real spectral estimator with Goodman on (n = 1200). What
remains:

- **Method 2's kB fit is untouched**, and Method-2 chi is only as good as it.
  The fitted kB still reads high near the floor (1.05-1.15x at chi 3e-11 to
  1e-10) and low where kB reaches the anti-alias wavenumber K_AA. Mean of
  estimated over true chi among detected windows, iterative fit, signed
  (clipped), from an independent review's Monte Carlo on model-consistent
  spectra (9.5 degrees of freedom, n = 4000 probe-windows per cell, standard
  error 0.002-0.006):

  | geometry | epsilon (kB / K_AA, cpm) | chi 3e-11 | 1e-10 | 3e-10 | 1e-9 | 1e-8 |
  |---|---|---|---|---|---|---|
  | glider 0.4 m/s | 1e-10 (41 / 220) | 1.03 (1.93) | 1.01 (1.18) | 1.01 (1.06) | 1.00 (1.02) | 1.00 (1.00) |
  | | 1e-9 (72 / 220) | 1.06 (2.98) | 1.06 (1.40) | 1.04 (1.11) | 1.03 (1.04) | 1.01 (1.01) |
  | | 1e-8 (129 / 220) | 0.94 (5.03) | 0.96 (1.55) | 1.02 (1.12) | 1.06 (1.04) | 1.04 (1.00) |
  | | 1e-7 (229 / 220) | 0.67 (15.1) | 0.65 (1.84) | 0.72 (0.99) | 0.84 (0.87) | 1.03 (1.00) |
  | VMP 0.7 m/s | 1e-10 (41 / 126) | 1.04 (1.27) | 1.03 (1.07) | 1.01 (1.03) | 1.01 (1.01) | 1.00 (1.00) |
  | | 1e-9 (72 / 126) | 1.03 (1.43) | 1.05 (1.14) | 1.06 (1.08) | 1.04 (1.05) | 1.02 (1.02) |
  | | 1e-8 (129 / 126) | 0.74 (1.46) | 0.83 (0.99) | 0.93 (0.97) | 1.01 (1.01) | 1.06 (1.02) |
  | | 1e-7 (229 / 126) | 0.40 (2.14) | 0.46 (0.75) | 0.55 (0.63) | 0.68 (0.65) | 0.91 (0.86) |

  So it is within 7% on a glider from chi 3e-11 to 1e-8 with kB well below
  K_AA (epsilon 1e-10 to 1e-8) and 9.5 degrees of freedom, and nowhere else by
  right: 0.74-0.93 on a VMP at epsilon 1e-8, where the clipped estimate was
  closer at chi 1e-10 and 3e-10 (its high bias offset the low kB); 0.40-0.91
  at epsilon 1e-7; and higher with fewer degrees of freedom (glider, epsilon
  1e-9: 1.12 / 1.09 / 1.04 at chi 3e-11 / 1e-10 / 1e-9 with 5.7, and 1.22 /
  1.13 / 1.07 with 3.8; n = 2000). Its rms error exceeds the clipped
  estimator's in 12 of that Monte Carlo's 56 cells (the review's count), all
  at chi 1e-9 and above or with kB at or beyond K_AA. At chi 1e-11 it is
  1.05-1.25x. epsilon_T, which goes as kB^4, is not improved by this change.
- **The `K_max_ratio >= 0.5` gate on `K_T` and `Gamma` is now a cut on chi at
  a given epsilon.** K_max is where the model signal at the window's own
  amplitude falls to a quarter of the noise, so K_max/kB no longer says that
  some bin far out happened to be high: it says chi is large enough for its
  epsilon. Under Method 1 the gate removes essentially all low-chi windows at
  moderate-to-high epsilon from `K_T` / `Gamma` (they are still in `chiMean`,
  marked `chiQCFallback`). Review Monte Carlo, glider 0.4 m/s, percent of
  two-probe windows eligible, clipped -> signed (n = 2000): epsilon 1e-8, chi
  1e-11 / 3e-11: 70 -> 0 / 86 -> 0.4; epsilon 1e-7, chi 3e-11 / 1e-10 / 3e-10:
  68 -> 0 / 88 -> 0 / 96 -> 0; VMP 0.7 m/s, epsilon 1e-8, chi 3e-11 / 1e-10:
  74 -> 0 / 86 -> 17. On real ARCTERX-2025 products recomputed both ways from
  their stored spectra through the production combine and mixing steps, the
  same cells empty but hold few windows, so the totals barely move: all 349
  Interior VMP profiles (Method 1, 49,145 windows) 69.4% -> 68.8% eligible
  (-0.6 points, 16-84% over files -0.7 to -0.4), with 95 -> 24% at chi < 1e-11
  and epsilon 1e-10 to 1e-9 (n = 322), 90 -> 0% (82) and 93 -> 69% at chi
  1e-11 to 1e-10 (916) for epsilon 1e-9 to 1e-8; `K_T` median x0.993, `Gamma`
  median x0.997. Glider osu685 as processed (Method 2, every 10th chi file,
  85,116 windows): 87.9% -> 95.1% eligible (+7.2 points, +6.9 to +7.5), because
  3,899 windows are newly detected and fewer fail `fom`; its worst cell is 97
  -> 91% (chi 1e-10 to 1e-9, epsilon 1e-8 to 1e-7, n = 817). That glider
  product's shear epsilon includes a probe that is faulty in 420 of its 797
  files, so its epsilon bins are unreliable; the eligibility total does not
  use epsilon under Method 2.
  Tables by decade, the method and what was not measured (no glider
  deployment actually processed with Method 1, no other campaign) are in
  [chi_mathematics.md](chi_mathematics.md#what-the-k_max_ratio-floor-selects).
  A deployment with more low-chi water at high epsilon would lose more. The
  gate and its 0.5 are unchanged in this release.
- **Censoring.** Only detected windows are reported, and detection favors
  windows whose noise came out high. A mean over detected windows is 1.00-1.02
  where 85% or more are detected, 1.05-1.2 near 50%, 1.2-1.6 at 15-30%. The
  `K_max_ratio >= 0.5` QC selects the same way: 1.1-1.3 where 15-65% of
  detected windows pass. Report the detected (and QC-passing) fraction with
  any mean near the floor, and read a bin where it is well below 1 as an upper
  limit. The signed values of the non-detections, which an unbiased mean
  needs, are not stored in the products.
- **The noise model.** A noise model wrong by x% moves a signed chi by about
  0.65 x% at 1e-11 and 0.2 x% at 1e-10 (true noise 20% above the model: 1.131
  +- 0.005 and 1.033 +- 0.003; glider, 0.4 m/s, epsilon 1e-8, n = 2000, the
  review's Monte Carlo; half that at epsilon 1e-9). On ten ARCTERX-2025 glider files the
  spectra sit 1.2-1.3x the noise model above 2 kB; the clipped estimator
  integrated that excess as chi over a band a median 5-6 kB wide, which is
  most of why chi recomputed from those files' stored spectra falls to a
  median 0.60 of its old value at 3e-11 to 1e-10 and 0.75 at 1e-10 to 3e-10
  (17,617 probe-windows; 1.00 +- 0.05 above 1e-9). On ten ARCTERX-2025 VMP
  profiles (2,794 probe-windows) the same ratio is 0.93 at 3e-11 to 1e-10,
  0.98 at 1e-10 to 3e-10 and 1.00 above 1e-9.
- **`fom` no longer marks a noise-dominated window.** Under Method 1 it is 1
  by construction now; before, clipping pulled it below the QC band in such
  windows.

### `K_T` and `Gamma` exist only below an epsilon ceiling

perturb's default chi QC (`chi.spectral_qc: true`, with
`chi.mixing_use_qc_fallback: false`) gives a window a `K_T` and a `Gamma` only
if at least one probe has `K_max/kB >= 0.5`. Under Method 1 `kB` is set by the
shear epsilon and `K_max` by the FP07 band, so this is an upper limit on
epsilon: no `K_T` above about 3e-8 W/kg at ~1 m/s. `K_rho` is not gated.
Measured on two default products: ARCTERX-2025 Interior SN142, 39% of 896
windows excluded, their median epsilon 45x that of the retained windows;
SUNRISE 2022 SN194, 25% of 1340, 11x (one `.p` file each).

Any `Gamma` or `K_T` statistic from a default product is therefore conditional
on low epsilon: its mean omits the windows that carry most of the flux, its
median shifts with the fraction of the deployment above the ceiling, and a
bin's `K_T` and `K_rho` are averages over different windows. A paper using
them must say so, or rebuild with `chi.mixing_use_qc_fallback: true` and report
both. The products record the gate (`mixing_flag`, `K_T_n` / `K_rho_n` /
`n_samples`, the `chi_spectral_qc_*` attributes); the mechanism, the full
table and the implications are in
[mixing_efficiency.md](mixing_efficiency.md#k_t-and-gamma-are-conditioned-on-low-epsilon).

### What chi is good for

Relative structure -- vertical profiles, spatial patterns, time series,
ratios between water masses within one deployment -- where the systematic
enters as a common factor and cancels. Cross-deployment absolute comparisons
are the case to avoid, because the FP07 time-constant treatment differs
between them.

Related: the mixing efficiency Gamma derived from chi and epsilon spans 5.5x
across seven campaigns, which is itself evidence that something in the
absolute chain is not yet pinned down. Gamma cannot be used to anchor
absolute chi, and the reverse inference is equally unsafe.


## Suggested wording for a paper

Adapt as needed; the substance is the three claims -- what produced the
numbers, what epsilon was validated against, and what chi's systematic is.

> Dissipation rates were computed with `microstructure-tpw` v0.4.0
> (Welch, 2026; DOI 10.5281/zenodo.22699141). The epsilon estimator was
> validated against the ATOMIX shear-probe benchmark datasets (Fer et al.,
> 2024): over 1416 spectra from six benchmark records spanning 10^-10 to
> 10^-3 W kg^-1, agreement with the published L4 dissipation has a log10
> bias below 0.09 and a log10 RMSD of 0.008-0.096, with 100% of estimates
> within half a decade. Thermal variance dissipation chi is reported as a
> relative field; the absolute level carries an estimated systematic
> uncertainty of order 1.5x arising from the FP07 time-constant correction,
> which is not independently anchored.

(Those are v0.4.0's numbers. For a later version quote the table above:
0.003-0.095 in the reference's convention.)

Cite the **version** DOI, not the concept DOI, when the numbers matter --
the concept DOI resolves to whatever the latest release happens to be, which
is not what produced your figures. Both are listed in
[`CITATION.cff`](../CITATION.cff).


## Reproducing the validation

```bash
pip install -e ".[dev]"
python -m pytest                # 3609 tests; includes the CI ATOMIX gate

# Full benchmark comparison (needs the ~375 MB ATOMIX corpus):
python scripts/compare_atomix.py --download        # opens the DOI landing pages
python scripts/compare_atomix.py --data-dir AtomixData --output-dir AtomixData
```

The benchmark NetCDFs are not redistributed here; each is separately
published with its own DOI, listed in [atomix_benchmark.md](atomix_benchmark.md).
