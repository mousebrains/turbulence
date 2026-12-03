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

Re-run at the v0.4.0 release commit, 1416 spectra pooled across probes:

| Dataset | Spectra | log10 bias | log10 RMSD | r | Within 0.5 decade |
|---------|---------|-----------|-----------|-----|------------------|
| Faroe Bank Channel (VMP2000) | 684 | +0.009 | 0.012 | 1.000 | 100% |
| Haro Strait (VMP250) | 64 | +0.009 | 0.025 | 0.999 | 100% |
| Haro Strait, constant speed | 64 | +0.007 | 0.023 | 0.999 | 100% |
| Rockall Trough (Epsilometer) | 362 | +0.089 | 0.096 | 0.999 | 100% |
| Baltic Sea (MSS90-L) | 122 | +0.006 | 0.008 | 1.000 | 100% |
| Minas Passage (MR1000) | 120 | +0.031 | 0.031 | 1.000 | 100% |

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
- **The two VMP250 entries rest on 64 spectra each.** Their third digit is
  not meaningful.
- **Two estimator constants were chosen on these same datasets.** `X_ISR =
  0.01` and `ISR_MARGIN = 1.6` (the switch between the variance and the
  inertial-subrange method) were selected to maximize agreement with the
  benchmark, as [atomix_benchmark.md](atomix_benchmark.md) says, so the table
  above is not an out-of-sample test of them. Re-run at commit 27aeaa1
  (2026-12-03, reference L3 -> computed L4, the same 1416 spectra): with
  `ISR_MARGIN = 1.0` the log10 RMSD of the two Haro Strait rows becomes 0.057
  and 0.045 (from 0.025 and 0.023) and Faroe Bank Channel 0.014 (from 0.012);
  with `X_ISR = 0.02` Minas Passage becomes +0.055 / 0.076 (from +0.031 /
  0.031) and the Haro Strait rows 0.049 and 0.043. The bias stays below 0.1 and
  every estimate stays within half a decade either way: the headline does not
  depend on the tuning; the RMSD of four rows (both Haro Strait rows, Faroe
  Bank Channel and Minas Passage) and the bias of Minas Passage do.
- **The table tests the estimator, on the benchmark's own spectra.** The
  steps before it (despiking, high-pass filtering, spectra, Goodman) are
  compared end to end, L1 -> L4, for three of the six files only: both Haro
  Strait files and Minas Passage, 248 of the 1416 spectra, all Rockland
  instruments ([atomix_benchmark.md](atomix_benchmark.md) gives a median
  ratio of 1.02-1.06 there). Faroe Bank Channel has no L1 -> L4 statistics,
  and the Baltic Sea and Rockall Trough files are excluded from them.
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
| Kraichnan constant `q` | Method 1: 0.76-0.84x if the water's `q_K` is 3.4, 1.23-1.45x if it is 9.9. Method 2: chi within 3%, epsilon_T x `(5.26/q)^2` | every product | Simulation, [next section](#the-kraichnan-constant-q-is-a-second-systematic). Re-run 2026-12-03 at commit 27aeaa1 with truth chi of 1e-9, 1e-8 and 1e-7 K^2/s: 0.74-0.85x and 1.21-1.48x |
| FP07 time-constant prefactor (the default's 10 ms) | If a bead's prefactor is 12 ms (the fleet's single-pole-equivalent median), the default's 10 ms under-corrects its rolloff and Method-1 chi reads 0.79-0.85x the true value. The opposite error, an analysis tau 1.2x the true one, reads 1.18-1.26x. `d ln(chi) / d ln(tau)` over that step is 0.9-1.3, largest at the highest epsilon | every product | Synthetic, this revision: scatter-free Kraichnan spectra through a single-pole response, plus the default noise model at 10 degrees C, 0.7 m/s (512 Hz, 256-point FFT), nu 1e-6, tau = prefactor x W^-0.5, 9 cells (epsilon and chi each 1e-9, 1e-8, 1e-7), Method 1 (`_chi_from_epsilon`); the same analysis with the true tau returns 0.998-0.999. The 12 ms and its x1.9 bead-to-bead spread: [fp07_tau_prefactor_PLAN.md](fp07_tau_prefactor_PLAN.md), single-pole family, 1-25 Hz; that plan could not identify the absolute level in situ |
| Per-instrument tau treatment | Dropping ARCTERX-2022's per-bead tau scales moved SN 194's chi by about 1.4x | products that carry or carried `fp07_tau_scale` | [fp07-pair runbook](fp07pair/runbook.md), section 3; not re-measured here |
| A bead's slow response path | Uncorrected: `(1-beta)^-2` low at the plateau, 1.30x at beta 0.124 (1.21-1.32x for beta 0.09-0.13) | T2005 (corrected by `fp07_slow_response`); untested on the bead it is corrected to | Above; arithmetic on the fitted beta |
| Low-wavenumber variance the model does not describe | Dropping FFT bin 1 lowered Method-1 chi by a median ln 0.30 (1.35x) on SUNRISE 2022 Point Sur, 0.17 on SUNRISE 2019, 0.09 on CASPER-West, 0.02 on Taiwan 2017 and 0.01 on ARCTERX-2025 Interior. The excess that made bin 1 matter is still in the band above it, in the direction of chi too high | Method 1 mostly | [chi_mathematics.md](chi_mathematics.md#lowest-usable-bin-first_bin) (2 files per set; not re-measured here); [issue #191](https://github.com/mousebrains/turbulence/issues/191) |
| Bias near the noise floor | chi too high: mean estimated/true over windows passing the default QC of 1.02-1.09 at a true chi of 1e-10 K^2/s, 1.12-1.40 at 3e-11 and 1.5-2.3 at 1e-11 | low-chi windows, every product | Synthetic, this revision: VMP geometry (0.7 m/s, 256-point FFTs, 7 segments), Method 1, epsilon 1e-9 and 1e-8, n = 1500 windows per cell. [Issue #284](https://github.com/mousebrains/turbulence/issues/284) (H1) reports larger factors for a glider under Method 2 (not re-run here) |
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
2026-12 review: noise-floor bias, and a default chi QC that conditions
`K_T` and `Gamma` on resolution).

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
> low wavenumber that the model spectrum does not describe, and a positive
> bias near the noise floor; they have not been combined into a single
> figure.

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
  (issue #279). The epsilon table above still reproduces at 27aeaa1.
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
