# Validation and Known Limitations

What this package's outputs have been checked against, what that check does
and does not cover, and what a paper using them should say. Written for
someone deciding whether to trust a number, or reviewing a manuscript that
rests on one.

Short version: **epsilon is validated against the ATOMIX community
benchmark and can be reported as an absolute quantity. Chi should be
reported as a relative field** -- the absolute thermal-variance level is not
anchored, and its systematic has **no single validated figure**. The
components that have been quantified are itemized
[below](#no-single-figure-for-the-absolute-systematic); several are tens of
percent each and they have not been combined.


## Epsilon (TKE dissipation rate)

### What was checked

The [ATOMIX shear-probe benchmark](https://doi.org/10.1038/s41597-024-03323-y)
(Fer et al. 2024) publishes five benchmark datasets in six files (Haro Strait
is distributed twice, with measured and with constant speed) spanning about
seven decades in epsilon (reference L4 values from 1.2e-10 to 2.6e-3 W/kg over
the 1416 spectra compared below), three instrument manufacturers, and both
vertical and moored-horizontal profilers. This package re-processes the benchmark's own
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
- **How much the v0.4.0 table owed to its two fitted constants.** That
  estimator had two constants chosen on these same datasets, `X_ISR = 0.01`
  and the method-switch margin of 1.6 (the item above), so its table was not
  an out-of-sample test of them. Measured at commit 27aeaa1 (2026-12-03, the
  v0.4.0 epsilon estimator: ODAS e/e_10 constant, no high-pass correction;
  reference L3 -> computed L4, the same 1416 spectra): with the margin at 1.0
  the log10 RMSD of the two Haro Strait rows became 0.057 and 0.045 (from
  0.025 and 0.023) and Faroe Bank Channel 0.014 (from 0.012); with `X_ISR =
  0.02` Minas Passage became +0.055 / 0.076 (from +0.031 / 0.031) and the Haro
  Strait rows 0.049 and 0.043. The bias stayed below 0.1 and every estimate
  within half a decade either way. In the current estimator `X_ISR = 0.01`
  is the one constant still chosen on the benchmark; its sensitivity
  rechecked there (Haro Strait RMSD 0.014 at 0.01 against 0.048 at 0.02) is
  in [atomix_benchmark.md](atomix_benchmark.md#x_isr-constant).
- **The table tests the estimator, on the benchmark's own spectra.** The
  steps before it (despiking, high-pass filtering, spectra, Goodman) are
  compared end to end, L1 -> L4, for four of the six files only: Faroe Bank
  Channel, both Haro Strait files and Minas Passage, all Rockland instruments
  ([atomix_benchmark.md](atomix_benchmark.md): pooled log10 bias +0.006 to
  +0.037 in the reference convention; its per-probe tables, of the v0.4.0
  estimator, give a median ratio of 1.02-1.06 for the Haro Strait files and
  Minas Passage and no per-probe statistics for Faroe Bank Channel). The
  Baltic Sea and Rockall Trough files are excluded from L1 -> L4.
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

Nor does the correction reconcile the pair in a current product. Because the
key excludes `fp07_response`, the two beads' fast-response difference stays:
in ARCTERX-2022 Interior chi_01 (built on 92938ae, slow path divided out),
SN194's median ln(chi_T2/chi_T1) is -0.33, a factor 0.72 (7663 windows where
both probes pass QC, from every fourth of the 536 profile files; MAD-scaled
spread 0.24). Ranking those windows by the smaller of the two probes'
`K_max_ratio` (K_max/kB) and taking the median in each quartile, it runs from
-0.40 in the lowest quartile to -0.26 in the highest.

### No single figure for the absolute systematic

Earlier revisions of this page said "report an absolute systematic of order
1.5x". That figure was a judgment recorded in
[issue #179](https://github.com/mousebrains/turbulence/issues/179) for one
campaign, with no sample size behind it: the issue says it is "inferred from
the M1/M2 floor rather than measured directly" (Method 2 over Method 1
plateaus at about 1.4x there). It is also smaller than components this
documentation quantifies itself. It is withdrawn, not
replaced: **the components below have not been combined into one validated
number.** They are not independent (the published shear-anchored time
constants were fitted at `q = 5.26`, so tau and q trade against each other),
some are one-sided, and some apply to a subset of products only.

| Component | Size, as a factor on chi | Applies to | Provenance |
|---|---|---|---|
| Kraichnan constant `q` | Method 1: 0.76-0.84x if the water's `q_K` is 3.4, 1.23-1.45x if it is 9.9. Method 2: chi within 3%, epsilon_T x `(5.26/q)^2` | every product | Simulation, [next section](#the-kraichnan-constant-q-is-a-second-systematic). Re-run 2026-12-03 at commit 27aeaa1 (the clipped noise subtraction; not re-run with the signed default) with truth chi of 1e-9, 1e-8 and 1e-7 K^2/s: 0.74-0.85x and 1.21-1.48x |
| FP07 time-constant prefactor (the default's 10 ms) | If a bead's prefactor is 12 ms (the fleet's single-pole-equivalent median), the default's 10 ms under-corrects its rolloff and Method-1 chi reads 0.79-0.85x the true value. The opposite error, an analysis tau 1.2x the true one, reads 1.18-1.26x. `d ln(chi) / d ln(tau)` over that step is 0.9-1.3, largest at the highest epsilon | every product | Synthetic, at commit 27aeaa1 (the clipped noise subtraction; not re-run with the signed default): scatter-free Kraichnan spectra through a single-pole response, plus the default noise model at 10 degrees C, 0.7 m/s (512 Hz, 256-point FFT), nu 1e-6, tau = prefactor x W^-0.5, 9 cells (epsilon and chi each 1e-9, 1e-8, 1e-7), Method 1 (`_chi_from_epsilon`); the same analysis with the true tau returns 0.998-0.999. The 12 ms and its x1.9 bead-to-bead spread: [fp07_tau_prefactor_PLAN.md](fp07_tau_prefactor_PLAN.md), single-pole family, 1-25 Hz; that plan could not identify the absolute level in situ |
| Per-instrument tau treatment | Dropping ARCTERX-2022's per-bead tau scales moved SN 194's chi by about 1.4x | products that carry or carried `fp07_tau_scale` | [fp07-pair runbook](fp07pair/runbook.md), section 3; not re-measured here |
| A bead's slow response path | Uncorrected: `(1-beta)^-2` low at the plateau, 1.30x at beta 0.124 (1.21-1.32x for beta 0.09-0.13) | T2005 (corrected by `fp07_slow_response`); untested on the bead it is corrected to | Above; arithmetic on the fitted beta |
| Low-wavenumber variance the model does not describe | Dropping FFT bin 1 lowered Method-1 chi by a median ln 0.30 (1.35x) on SUNRISE 2022 Point Sur, 0.17 on SUNRISE 2019, 0.09 on CASPER-West, 0.02 on Taiwan 2017 and 0.01 on ARCTERX-2025 Interior. The excess that made bin 1 matter is still in the band above it, in the direction of chi too high | Method 1 mostly | [chi_mathematics.md](chi_mathematics.md#lowest-usable-bin-first_bin) (2 files per set; not re-measured here); [issue #191](https://github.com/mousebrains/turbulence/issues/191) |
| Bias near the noise floor | Clipped estimator (every product made before issue #284's change, or with `chi.noise_subtraction: clipped`): chi too high, mean estimated/true over windows passing the default QC of 1.02-1.09 at a true chi of 1e-10 K^2/s, 1.12-1.40 at 3e-11 and 1.5-2.3 at 1e-11. Signed estimator (the default now): unbiased per window where kB is known, but a mean over detected windows still reads high where few are detected, and Method 2's kB is not improved; sizes [below](#near-the-noise-floor-unbiased-per-window-censored-in-the-mean) | low-chi windows, every product | Clipped numbers: synthetic, at commit 27aeaa1: VMP geometry (0.7 m/s, 256-point FFTs, 7 segments), Method 1, epsilon 1e-9 and 1e-8, n = 1500 windows per cell. [Issue #284](https://github.com/mousebrains/turbulence/issues/284) (H1) reports larger factors for a glider under Method 2 (not re-run here) |
| Noise-model level | Where an in-situ FP07 fit absorbs a gain error the model floor is too low: observed/model over 60-100 Hz in the quietest decile of windows is 2.25 (T1) and 4.16 (T2, which also reads 2.23 against the earlier model, so about half of it is something else) on Taiwan 2013 husker and 1.19-1.41 on the three Tanaka 2015 deployments, and Method-2 chi near the floor is biased high. At the change that introduced it (#245), husker's combined `chiMean` went x1.89, with 21% of its T2 windows failing the K_max_ratio gate (fitted kB up ~1.56x); Tanaka 2015 `chiMean` went x1.27-1.44 | those deployments | All numbers from [issue #273](https://github.com/mousebrains/turbulence/issues/273) (up to 400 chi files per deployment, the same spectra under both models); not re-measured here. The issue does not say which statistic of `chiMean` the factors are |

What the table leaves out, because no size is established: the FP07 response
family (single against double pole, which a T1/T2 pair cannot tell apart) and
anything common to both beads of an instrument.

**Method-2 epsilon_T is a separate, larger problem.** The only epsilon a
glider product without usable shear has is the one implied by the fitted `kB`.
On VMPs, where it can be compared with shear, Method 2's `kB` sits 0.3-0.8 in
`ln` below the shear `kB`
([issue #256](https://github.com/mousebrains/turbulence/issues/256)), which
is a factor of 3 to 25 in epsilon (`kB^4`), and the iterative fit does not
converge on about half of glider windows
([issue #261](https://github.com/mousebrains/turbulence/issues/261)).
Neither is repaired. Do not report epsilon_T as a dissipation rate without
that statement.

Open issues that bear on the absolute level:
[#179](https://github.com/mousebrains/turbulence/issues/179) (no anchor),
[#191](https://github.com/mousebrains/turbulence/issues/191) (spectral
shape), [#256](https://github.com/mousebrains/turbulence/issues/256) and
[#261](https://github.com/mousebrains/turbulence/issues/261) (Method 2),
[#273](https://github.com/mousebrains/turbulence/issues/273) (noise-model
level) and [#284](https://github.com/mousebrains/turbulence/issues/284) (the
2026-12 review: the noise-floor bias, which the signed estimator removes per
window but not from Method 2's kB or from a mean over detected windows, and a
default chi QC that conditions `K_T` and `Gamma` on resolution, which the
products now record and which is unchanged).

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
systematic ([issue #179](https://github.com/mousebrains/turbulence/issues/179)),
one row of the table above. Its effect depends on the method:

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
the 2504 windows with `K_max_ratio > 1.2` that issue #191 analyzed), the
observed-to-model ratio is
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

The window counts quoted for this selection differ between pages because each
is a sample of a different state of the product: issue #191 analyzed 2504
windows; the `mad_shape` table in
[chi_mathematics.md](chi_mathematics.md#spectral-shape-mad_shape) used 4023
(T1) and 4859 (T2) windows from 348 profile files of the product as it was
before FFT bin 1 was dropped. The current product (rebuilt 2026-11-08 at
commit 92938ae, `first_bin` 2, 2086 profile files, all read 2026-12-03) holds
18,985 (T1) and 19,229 (T2) windows with `K_max_ratio > 1.2`; over them `fom`
has median 1.000 (p10 0.984 / 0.978, p90 1.001) and `mad_shape` a median of
0.257 / 0.256.

Every number in this section is from products of the clipped estimator. With
the signed default (next section) Method-1 `fom` is 1 by construction and
`K_max` is the edge of the band the model sets, so neither the `fom` spread
nor the `K_max_ratio > 1.2` selection carries over to a product made now;
none has been re-measured on one.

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
  A deployment with more low-chi water at high epsilon would lose more. All
  of this paragraph is the `K_max_ratio >= 0.5` criterion, which was every
  product's gate when it was measured and is now Method 2's default and
  Method 1's `chi.spectral_qc_criterion: k_max_ratio`; the Method 1 default
  changed afterwards (next item).
- **Since 2026-12 the Method 1 gate is `var_resolved >= 0.5`, not
  `K_max_ratio >= 0.5`** (`chi.spectral_qc_criterion`; `k_max_ratio`
  reproduces the earlier products' values exactly, and Method 2's are
  unchanged; the files gain variables and attributes either way).
  The epsilon ceiling on `K_T` and `Gamma` moves from about 3e-8 to about
  1e-7 W/kg at ~1 m/s; it does not go away. On 49,145 stored Method 1 windows
  of one VMP campaign the windows with a `K_T` go from 33,559 to 41,720 and
  the median `K_T` rises 2.10x (1.91-2.33, 16-84% of the bootstrap over the
  13 recordings in the gate study of 2026-12-03 (`gate_study_20261203`, kept outside this repository), `results/real_vmp_m1_KT_Gamma.csv`)
  because energetic windows are added. What the gate cannot do: a time
  constant wrong by 20% biases Method 1 chi by +20 to +31% (tau x0.8) or -15
  to -20% (tau x1.2) from the best-resolved windows to the worst, gated or not
  ([chi_mathematics.md](chi_mathematics.md#what-the-resolution-criterion-selects)).
- **On a slow platform the Method 1 default also withholds the quietest
  windows.** `var_resolved` has an upper cap set by the band's low edge, below
  0.5 when `kB` is small (near 1e-11 W/kg at 0.3 m/s, near 1e-12 at 1 m/s). On
  this repository's glider fixture (`tests/data/MR_SL685_climb.p`, ~0.5 m/s,
  74 windows) 6 windows lose their QC pass under the default and none under
  `K_max_ratio >= 0.5`: the six lowest epsilon, 4.7e-13 to 1.3e-12 W/kg, with
  `K_max/kB` 1.98-2.55 and `var_resolved` 0.38-0.50. On the whole osu685
  deployment, Method 1 recomputed with the sh1-excluded epsilon, the study
  measured `var_resolved >= 0.5` keeping 98.6% of the 1e-12 decade (median
  `var_resolved` 0.63 there) and >= 96% of every half-decade up to 1e-6, with
  a coverage of clean windows of 0.805 against Method 2's 0.961, most of that
  difference being missing shear epsilon (`glider_redo/GLIDER_REDO.md`,
  sections 3, 4.5, 5). Method 1 chi is unbiased in the capped cells in the
  matched Monte Carlo (0.97-1.07). `chi.var_resolved_min: 0.3` or
  `chi.spectral_qc_criterion: k_max_ratio` keeps those windows
  ([chi_mathematics.md](chi_mathematics.md#the-low-wavenumber-cap-on-var_resolved)).
  Not measured: any other glider, and a glider deployment actually processed
  end to end with the new default.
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
if at least one probe has enough of its spectrum resolved: under Method 1,
`var_resolved >= 0.5` since 2026-12 and `K_max/kB >= 0.5` before
(`chi.spectral_qc_criterion: k_max_ratio`). Under Method 1 `kB` is set by the
shear epsilon and `K_max` by the FP07 band, so either is an upper limit on
epsilon: at ~1 m/s, at least half the windows are eligible up to about 1e-7
W/kg under the default, and there was no `K_T` above about 3e-8 W/kg under
`K_max/kB >= 0.5`. `K_rho` is not gated.
Measured under the `k_max_ratio` criterion, on two products that were default
ones when made: ARCTERX-2025 Interior SN142, 39% of 896
windows excluded, their median epsilon 45x that of the retained windows;
SUNRISE 2022 SN194, 25% of 1340, 11x (one `.p` file each). Under the present default, on the 49,145 Method 1
windows of that campaign, 15% have no `K_T` (it was 32%), still mostly the
most energetic.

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
numbers, what epsilon was validated against, and what is and is not known
about chi's systematic.

> Dissipation rates were computed with `microstructure-tpw` [the
> `software_version` of your products, e.g. "0.4.0 (git
> v0.4.0-66-g92938ae9b492)"] (Welch, 2026; DOI 10.5281/zenodo.22699141 for
> release 0.4.0). The epsilon estimator was
> validated against the ATOMIX shear-probe benchmark datasets (Fer et al.,
> 2024): over 1416 spectra from six benchmark records spanning 10^-10 to
> 10^-3 W kg^-1, agreement with the published L4 dissipation has a log10
> bias below 0.09 and a log10 RMSD of 0.008-0.096, with 100% of estimates
> within half a decade. Thermal variance dissipation chi is reported as a
> relative field: its absolute level is not independently anchored. The
> known contributions to its systematic uncertainty are the FP07 response
> correction, the Kraichnan constant q (for chi computed from shear
> epsilon, 0.76-1.45x over q = 3.4-9.9), temperature-gradient variance at
> low wavenumber that the model spectrum does not describe, and, near the
> noise floor, a mean over detected windows that reads high [for a product
> of the clipped estimator: a positive bias near the noise floor]; they have
> not been combined into a single figure.

(The epsilon numbers in that paragraph are v0.4.0's. For a later version quote
the table above: 0.003-0.095 in the reference's convention.)

The chi sentence deliberately gives no single factor and does not attribute
the systematic to the FP07 time constant alone: see
[the table above](#no-single-figure-for-the-absolute-systematic), and state
the components that matter for your products (a Method-2 product also needs
the epsilon_T statement there). How to word the headline is the author's
decision; the table is what it has to be consistent with.

### Which code does a version describe?

- **`v0.4.0` and its version DOI (10.5281/zenodo.22699141) describe the code
  at that tag** (commit 789740e, 2026-09-10) and the products built with it.
- **`main` is still versioned 0.4.0 but is not that code.** `pyproject.toml`
  carries the last release's number for every commit after it (70 commits at
  27aeaa1, 2026-12-03). Since the tag, chi has changed: FFT bin 1 is no
  longer used (`chi.first_bin`, default 2: Method-1 chi lower by a median ln
  of 0.30 on SUNRISE 2022 Point Sur, 0.17 on SUNRISE 2019, 0.09 on
  CASPER-West; [chi_mathematics.md](chi_mathematics.md#lowest-usable-bin-first_bin)),
  the noise model uses the FP07 coefficients the data were converted with
  (issue #245), and the fast FP07 channels of per-profile files are float64
  (issue #279). The v0.4.0 epsilon table still reproduced at 27aeaa1. With
  the changes of issue #284 after that commit, both differ further: the chi
  noise subtraction is signed (`chi.noise_subtraction`), and epsilon has the
  high-pass response correction, the e/e_10 model of Lueck et al. (2024,
  eq. 19) with no method-switch margin and the inertial-subrange log-bias
  correction, which is what the epsilon table above is of.
- **Every product names its own code.** The global attribute
  `software_version` reads, for example,
  `microstructure-tpw 0.4.0 (git v0.4.0-66-g92938ae9b492)`: release 0.4.0,
  66 commits after the tag, at commit 92938ae9b492 (and "uncommitted changes"
  when the source tree was modified). `history` carries the same string per
  processing step, and `rsi-tpw --version` prints it for the installed code.
  A product whose string is not exactly a release is not described by that
  release's DOI alone: cite the DOI of the release it is based on **and** the
  commit from `software_version`, and take any chi statement from the
  documentation at that commit.

Cite the **version** DOI, not the concept DOI, when the numbers matter --
the concept DOI resolves to whatever the latest release happens to be, which
is not what produced your figures. Both are listed in
[`CITATION.cff`](../CITATION.cff).


## Reproducing the validation

```bash
pip install -e ".[dev]"
python -m pytest                # over 5000 tests (5278 collected at 27aeaa1); includes the CI ATOMIX gate

# Full benchmark comparison (needs the ~375 MB ATOMIX corpus):
python scripts/compare_atomix.py --download        # opens the DOI landing pages
python scripts/compare_atomix.py --data-dir AtomixData --output-dir AtomixData
```

The benchmark NetCDFs are not redistributed here; each is separately
published with its own DOI, listed in [atomix_benchmark.md](atomix_benchmark.md).
