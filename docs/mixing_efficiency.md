# Mixing Efficiency

## Overview

This package computes and plots (in the `rsi-tpw dl` viewer) the
**dissipation ratio** of the two directly measured dissipation rates:

$$\lambda = \frac{\chi}{\varepsilon}$$

where

| Symbol | Quantity | Units |
|--------|----------|-------|
| $\chi$ | Thermal variance dissipation rate | K$^2$ s$^{-1}$ |
| $\varepsilon$ | TKE dissipation rate | W kg$^{-1}$ = m$^2$ s$^{-3}$ |
| $\lambda = \chi/\varepsilon$ | Dissipation ratio | K$^2$ s$^2$ m$^{-2}$ |

Note that $\chi/\varepsilon$ is **dimensional** (K$^2$ s$^2$ m$^{-2}$),
so it cannot be compared with the canonical dimensionless mixing
coefficient $\Gamma \approx 0.2$ of Osborn (1980).  The dissipation
ratio is a useful diagnostic of the relative strength of thermal
versus mechanical dissipation in a profile, but its magnitude depends
on the background temperature gradient and stratification and has no
universal threshold value.

## The Dimensionless Mixing Coefficient

The proper dimensionless mixing coefficient (flux coefficient) is
obtained by combining the Osborn--Cox and Osborn models below
([Oakey 1982](https://doi.org/10.1175/1520-0485(1982)012%3C0256:DOTROD%3E2.0.CO;2)):

$$\Gamma = \frac{N^2\,\chi}{2\,\varepsilon\,\left(\partial \overline{T}/\partial z\right)^2}$$

where $N^2$ is the squared buoyancy frequency and
$\partial \overline{T}/\partial z$ is the background (mean) vertical
temperature gradient.  This quantity is dimensionless and is the one
for which the canonical value $\Gamma \approx 0.2$ applies.

**The package computes $\Gamma$ in both processing pipelines** — the
`rsi-tpw pipeline` Method-1 chi output (`L4_chi_epsilon.nc`, propagated
into the binned `L5_binned.nc` and combined `L6_combined.nc` products)
and the `perturb` chi stage (`chi.mixing: true`, the default; written
into the per-profile chi NetCDFs).  In the perturb path, the $N^2$
salinity follows `stratification.salinity`: by default practical
salinity from the profile's own conductivity/temperature/pressure via
TEOS-10 when a conductivity channel exists (else 35 PSU), or a fixed
value or hotel-injected channel when configured — the source actually
used is recorded in the `N2` variable's `comment`; the rsi path may
assume 35 PSU (caveat 1 below).  The supporting quantities, all on the
chi window grid:

| Variable | Definition | Units |
|----------|------------|-------|
| `N2` | TEOS-10 buoyancy frequency squared between the shallow- and deep-half means of each window | s$^{-2}$ |
| `dTdz` | Least-squares background conservative-temperature gradient vs depth (`stratification.sort`, `.dTdz_source`) | K m$^{-1}$ |
| `K_T` | Osborn–Cox heat diffusivity $\chi/(2(\partial\overline{T}/\partial z)^2)$ | m$^2$ s$^{-1}$ |
| `Gamma` | Measured mixing coefficient (Oakey 1982) | 1 |
| `K_rho` | Osborn diffusivity $0.2\,\varepsilon/N^2$ with the canonical constant | m$^2$ s$^{-1}$ |
| `epsilon_paired` | The nearest-window `epsilonMean` that entered `Gamma`/`K_rho` (traceability) | W kg$^{-1}$ |

Implementation: [`odas_tpw.processing.mixing`](../src/odas_tpw/processing/mixing.py).
Estimates are masked (NaN) **per variable**, mirroring which gradient each
one divides by: `K_T` where $|\partial\overline{T}/\partial z| < 10^{-4}$ K/m
(well-mixed — the temperature-variance budget no longer constrains a
diffusivity); `K_rho` where $N^2 < 10^{-9}$ s$^{-2}$ (unstratified — the
Osborn scaling does not apply); and `Gamma` where *either* floor is crossed
(it divides by both). So `K_T` survives in unstratified water and `K_rho`
survives in well-mixed water — only their intersection removes both.

Those absolute floors are a secondary bound. They sit inside the noise of a
short window: over a 2-s chi window (128 samples of a JAC_T with 2 mK of white
noise, about 2 m) the fitted slope has a standard error of 2.9e-4 K/m and
$N^2$ one of about 6e-6 s$^{-2}$, so a perfectly mixed layer passed the
$10^{-4}$ K/m floor in 72% of windows and got a `K_T` made of noise. Since
2026-12 each window's `N2` and `dTdz` carry a one-sigma standard error
(`N2_se`, `dTdz_se`: the residual scatter about the fitted line, not less than
the sensor noise measured in the data; on a linear profile with white noise
their z-scores have unit standard deviation), and the coefficients need a
gradient distinguishable from zero: `K_T` and `Gamma` where
$|\partial\overline{T}/\partial z| \ge k\,$`dTdz_se`, `Gamma` and `K_rho`
where $N^2 \ge k\,$`N2_se`, with $k$ = `stratification.significance`
(default 3, recorded in each coefficient's `significance` attribute; 0 turns
the gate off and reproduces earlier products). On 17 ARCTERX-2025 Interior
casts the gate removes 4% of the `K_T` windows, which carried 82% of the
summed `K_T`, 27% of the `K_rho` windows (99% of the summed `K_rho`) and 18%
of the `Gamma` windows: an arithmetic mean of either diffusivity over weakly
stratified water was set by windows whose denominator was noise. In
binned and combo products `N2_se` and `dTdz_se` are the bin mean of the
per-window errors, not the error of the bin-mean gradient.
`K_rho` is additionally masked where it exceeds an upper sanity bound
(`K_rho_max`, default $10$ m$^2$ s$^{-1}$): as $N^2$ approaches the floor
the Osborn diffusivity grows without bound (tens to thousands of
m$^2$ s$^{-1}$), an artifact rather than real mixing. The bound sits above
even the most energetic real mixing — overflows and hydraulic jumps reach
$\sim 0.1$–$1$ m$^2$ s$^{-1}$, and energetic near-surface mixing on ARCTERX
VMP casts reaches a few m$^2$ s$^{-1}$ — so genuine signal is retained and
only physically implausible magnitudes are removed: the unbounded
near-floor-$N^2$ artifact, or contaminated near-surface windows whose
epsilon is itself spurious. The number of masked windows is reported via a
warning.

### What the significance gate does to a mean

The gate tests a noisy estimate of the denominator, so it does not only remove
windows: it selects them. Near the threshold a window passes when noise made
its gradient read large, and a large gradient gives a small `K_T` and `K_rho`.
The values that survive are therefore biased LOW. Without the gate the same
windows give a mean that is heavy-tailed and HIGH, set by the few whose
gradient read near zero. The gate trades the second for the first: a tighter
distribution with a low bias near the threshold.

Monte Carlo, 2,000 windows per row (linear profile, 2 mK of white noise at
64 Hz, 1 m/s, 2-s windows, fixed salinity, default sort; the standard error of
each gated mean is at most 0.01). Each ratio is the estimate over the truth,
$K_T \propto (\partial T/\partial z)^{-2}$ and $K_\rho \propto 1/N^2$:

| True $\lvert\partial T/\partial z\rvert$ / `dTdz_se` | `K_T` windows kept | kept: mean | kept: median | no gate: mean | no gate: median |
|---:|---:|---:|---:|---:|---:|
| 0 (mixed layer) | 0.3% | | | | |
| 1.5 | 6% | 0.20 | 0.21 | 2.2 | 0.88 |
| 2.4 | 29% | 0.49 | 0.49 | 2.2 | 0.99 |
| 3.0 | 51% | 0.69 | 0.67 | 1.7 | 0.99 |
| 3.4 | 64% | 0.80 | 0.77 | 1.5 | 1.00 |
| 3.9 | 79% | 0.93 | 0.87 | 1.3 | 1.00 |
| 4.2 | 86% | 0.99 | 0.92 | 1.3 | 1.00 |
| 4.8 | 97% | 1.08 | 0.98 | 1.15 | 1.00 |
| 6.3 | 100% | 1.07 | 0.99 | 1.08 | 0.99 |
| 8.2 | 100% | 1.04 | 0.99 | 1.04 | 0.99 |
| 12 | 100% | 1.02 | 1.00 | 1.02 | 1.00 |

| True $N^2$ / `N2_se` | `K_rho` windows kept | kept: mean | kept: median | no gate: mean | no gate: median |
|---:|---:|---:|---:|---:|---:|
| 0 (mixed layer) | 0.3% | | | | |
| 1.3 | 4% | 0.39 | 0.40 | 2.7 | 0.93 |
| 2.1 | 21% | 0.63 | 0.63 | 2.1 | 0.98 |
| 2.7 | 38% | 0.75 | 0.76 | 1.3 | 0.99 |
| 3.0 | 48% | 0.82 | 0.81 | 1.4 | 1.00 |
| 3.4 | 63% | 0.88 | 0.87 | 1.4 | 1.00 |
| 3.6 | 72% | 0.93 | 0.92 | 1.1 | 1.01 |
| 4.2 | 87% | 0.98 | 0.97 | 1.06 | 1.00 |
| 5.5 | 99% | 1.02 | 0.99 | 1.03 | 0.99 |
| 7.1 | 100% | 1.02 | 0.99 | 1.02 | 0.99 |
| 10 | 100% | 1.01 | 1.00 | 1.01 | 1.00 |

The "no gate" columns apply only the absolute floors (and no upper bound on
the coefficient); their means are not stable numbers, a longer run moves them.
Above about 5 standard errors the two agree, and the mean is high by the few
percent that the convexity of $1/x^2$ gives any unbiased gradient.

What follows for use:

- A bin or cast mean of `K_T` or `K_rho` in weakly stratified water is a mean
  over the windows that passed, not over the water. It is conditional on
  passing, and where only part of a bin passes it is low by the table's
  factor for those windows.
- Report the retained fraction with any such mean. With
  `binning.diagnostics: true` a depth-binned product carries `n_samples` (the
  windows in the bin) and `K_T_n`, `K_rho_n`, `Gamma_n` (those with a finite
  value), and `chiMean_n` and `dTdz_n` to separate the gate from windows that
  had no chi or no gradient (checked on a binned chi product: `K_T_n` summed
  to the 30 finite `K_T` of its 99 windows, `n_samples` to 99). Time-binned products have no such counts;
  there, and for `rsi-tpw pipeline`, count the finite values in the per-profile
  files (`np.isfinite(ds.K_T)` against `np.isfinite(ds.dTdz)`), or compare each
  window's `abs(dTdz) / dTdz_se` and `N2 / N2_se` with the gate directly: both
  are stored.
- The median of the kept values is biased the same way; only the ungated
  median is unbiased (0.88-1.00 in every row), which is an argument for
  `significance: 0` with medians, and for the default with means.

The standard errors themselves have a scope, given in the
[configuration reference](perturb/configuration.md#what-the-standard-errors-cover):
honest for white sensor noise, too small for red noise and for a window lying
inside one overturn. For a hotel temperature interpolated onto the
instrument's grid (a glider's CTD) they are propagated from its real samples
(attribute `se_basis`), in windows holding at least two of them (a 4-s chi
window needs a CTD at 0.5 Hz or faster), and are too small for structure those
samples do not resolve (staircases; 2-m structure with samples 1.5 m apart). They are NaN, and the gate then passes
nothing, for any other input with no measurable sample noise
([details](perturb/configuration.md#inputs-without-sample-noise)).


`K_T` and `Gamma` carry their **own** upper ceilings for the same reason,
gated per variable rather than wherever `K_rho` is masked (they blow up in
different regimes): `K_T` above `K_T_max` (default $10$ m$^2$ s$^{-1}$; a weak
$\partial\overline{T}/\partial z$ with a contaminated $\chi$ can push the
thermal diffusivity past any real value even where $N^2$ is fine), and `Gamma`
above `Gamma_max` (default $5$; the measured mixing coefficient is $\sim 0.2$
canonically and rarely exceeds $\sim 1$–$2$, so values of tens to hundreds —
produced when a near-zero shear $\varepsilon$ lands in the denominator — are
artifacts). Gating each on its own ceiling keeps a legitimately large `K_T` in
low-$N^2$ water instead of discarding it with `K_rho`.

Which background gradient: $\chi$ is the dissipation of *temperature*
variance, and the gradient it works against is that of the sorted temperature
field ([Winters & D'Asaro 1996](https://doi.org/10.1017/S0022112096000717);
the χpod processing sorts temperature the same way). Sorting temperature by
density is the same thing only when density and temperature orders coincide;
a noisy salinity breaks that, which is why `stratification.sort` defaults to
`temperature` (since 2026-10; `density` before, which flattened dT/dz on our
own unpumped-CTD products; see the `stratification` section of the
[configuration reference](perturb/configuration.md)). A sort also turns
sensor noise into a gradient, so since 2026-12 the temperature sort orders a
key averaged to the sensor's noise-limited vertical resolution
(`stratification.sort_resolution: noise`; `sample` sorts the raw samples as
before). On 17 ARCTERX-2025 Interior casts (2,395 chi windows of 2 s, JAC_T at
2.0 mK per sample; the FP07s read 0.07-0.15 mK in the same water), sorting the
raw samples put N² 1.50x the unsorted value where N² is 1e-5 to 3e-5 s⁻² (19% of
windows) and dT/dz 1.12-1.18x where it is 3e-3 to 1e-2 K/m (22%); the
noise-resolved sort gives 1.03 and 1.00-1.03, and 0.96-0.97 of the FP07's own
sorted gradient where the raw-sample sort gave 1.08-1.10. `K_rho` and `K_T` in
those classes were 0.72-0.81x and 0.70-0.79x of what they are now. Above
1e-4 s⁻² and 3e-2 K/m nothing moves (under 0.5%). With
`stratification.dTdz_source: fp07` the gradient comes from the bead that
measured $\chi$, so a static calibration gain error $g$ enters $\chi$ as $g^2$
and $(\partial\overline{T}/\partial z)^2$ as $g^2$, and cancels in `K_T` and
`Gamma`: exactly per probe, and to first order in the probe-gain difference
for `chiMean`, which can drop a probe in a window. A dynamic error (a wrong
`diff_gain`, bead attenuation) changes $\chi$ alone and does not cancel.

Two caveats for interpretation:

1. When no salinity is supplied to the pipeline, $N^2$ assumes a uniform
   35 PSU and reflects temperature stratification only — it can be badly
   wrong where salinity stratification matters (the `N2` variable's
   `comment` attribute records which case applies).
2. Because $\Gamma$ is *derived from* the measured $\chi$ and
   $\varepsilon$, the identity $\Gamma\,\varepsilon/N^2 \equiv K_T$
   holds by construction.  `K_rho` therefore uses the canonical
   $\Gamma_0 = 0.2$, so comparing `K_rho` with `K_T` (equivalently,
   `Gamma` with 0.2) is a meaningful consistency check rather than a
   tautology.

## Connection to Turbulent Diffusivity

### Osborn--Cox model

The turbulent thermal diffusivity $K_T$ relates the thermal variance
dissipation rate to the mean temperature gradient (Osborn & Cox, 1972):

$$K_T = \frac{\chi}{2\,\left(\partial \overline{T}/\partial z\right)^2}$$

$K_T$ measures the effective diffusivity that turbulence imposes on the
mean temperature field, analogous to the molecular thermal diffusivity
$\kappa_T$ but typically orders of magnitude larger.

### Osborn model

The Osborn (1980) model relates the turbulent (eddy) diffusivity of
density $K_\rho$ to the TKE dissipation rate and the buoyancy
frequency:

$$K_\rho = \Gamma\,\frac{\varepsilon}{N^2}$$

where $N^2 = -(g/\rho)\,\partial\rho/\partial z$ is the squared
buoyancy frequency and $\Gamma$ is the **mixing efficiency** (also
called the flux coefficient).  In steady, homogeneous turbulence the
production of turbulent kinetic energy balances the sum of viscous
dissipation $\varepsilon$ and the buoyancy flux $J_b$:

$$P = \varepsilon + J_b$$

The flux Richardson number is

$$R_f = \frac{J_b}{P} = \frac{J_b}{\varepsilon + J_b}$$

so that

$$\Gamma = \frac{R_f}{1 - R_f}$$

The canonical value $\Gamma = 0.2$ (equivalently $R_f \approx 0.17$)
is widely used as a default, but observational and numerical studies
show that $\Gamma$ varies with turbulence intensity, stratification,
and the nature of the forcing.

Equating $K_T$ (Osborn--Cox) with $K_\rho$ (Osborn) yields the Oakey
(1982) expression for $\Gamma$ given above.

### `K_T` and `Gamma` are conditioned on low epsilon

In perturb's default products `K_T` and `Gamma` do not exist in energetic
water, and `K_rho` does. This is a property of the default chi QC, not of the
ocean, and every statistic of `K_T` or `Gamma` inherits it.

**The mechanism.** `chi.spectral_qc` (default `true`) lets a probe into
`chiMean` only with `fom` in `[1/1.15, 1.15]` and enough of its spectrum
resolved: `var_resolved >= 0.5` under Method 1 since 2026-12
(`chi.spectral_qc_criterion`), `K_max_ratio = K_max/kB >= 0.5` before that and
under `spectral_qc_criterion: k_max_ratio`. The mechanism is the same for
both; it is described and measured here for `K_max_ratio`, and what the new
default changes is in [the next subsection](#the-ceiling-under-var_resolved).
A window in which no probe passes keeps its `chiMean` but is marked
`chiQCFallback = 1`, and with `chi.mixing_use_qc_fallback: false` (default) it
gets no `K_T` and no `Gamma`. Under Method 1 (default) `kB` comes from the
shear epsilon, `kB = (epsilon / (nu kappa_T^2))^(1/4) / 2 pi`, while `K_max` is
capped by the band the FP07 resolves (56-93 cpm at ~1 m/s in the products
below). So `K_max/kB < 0.5` once `kB` exceeds ~160-180 cpm: the gate is a step
function of **epsilon**. `K_rho = 0.2 epsilon / N^2` has no such gate.

**Measured** on two products made with the `K_max_ratio >= 0.5` criterion, the
default when they were made (per-profile chi files; windows with a
finite `chiMean` and epsilon; one `.p` file each, so the sizes are examples and
the mechanism is general):

| | ARCTERX-2025 Interior, VMP SN142 (6 casts) | SUNRISE 2022, VMP SN194 (48 casts) |
|---|---|---|
| windows | 896 | 1340 |
| excluded from `K_T` / `Gamma` (`chiQCFallback = 1`) | 39% | 25% |
| ... of which every probe failed `K_max_ratio` (and none the `fom` band) | 100% | 100% |
| median epsilon, excluded / retained | 45x | 11x |
| median `chiMean`, excluded / retained | 10x | 14x |
| fraction excluded at epsilon 1e-8 to 3e-8 W/kg | 0.22 | 0.04 |
| fraction excluded at 3e-8 to 1e-7 W/kg | 0.99 | 0.87 |
| fraction excluded above 1e-7 W/kg | 1.00 | 1.00 |
| largest epsilon carrying a `Gamma` [W/kg] | 3.7e-8 | 5.4e-8 |
| median `Gamma`, retained / excluded windows | 0.102 / 0.144 | 0.024 / 0.138 |
| mean `K_rho`, all its windows / `K_T`'s windows | 1.85e-2 / 8.6e-5 | 4.1e-5 / 7.5e-6 |

In round numbers, under `K_max_ratio >= 0.5` there is **no `K_T` above ~3e-8
W/kg at ~1 m/s**. The ceiling
moves with `K_max`, so with speed and with each bead's noise-limited band; it
is not the same on a glider as on a VMP. On the one glider deployment studied
(osu685, Method 1 recomputed with the sh1-excluded epsilon) it is not a ceiling
in true epsilon at all: `K_max_ratio >= 0.5` keeps at least half the windows
up to the 1e-6 to 3.2e-6 W/kg bin and `var_resolved >= 0.5` up to 3.2e-6 to
1e-5, where the few windows (256 and 58) are probably single-probe shear events
(the study's `glider_redo/GLIDER_REDO.md`, section 5).

#### The ceiling under `var_resolved`

Since 2026-12 a Method 1 product is gated on `var_resolved >= 0.5`, the
fraction of the model gradient variance inside the band, instead of
`K_max_ratio >= 0.5`, which corresponds to a fraction of 0.77. **The epsilon
ceiling moves up; it does not disappear.** On the stored Method 1 windows of
ARCTERX 2025 Interior (VMP SN142 and SN194, 349 files of 13 recordings, 49,145
chi windows; the gates re-applied to the stored per-probe values). The numbers
are those of the gate study of 2026-12-03 (`gate_study_20261203`, kept outside this repository): its
`results/real_vmp_m1_KT_Gamma.csv` and `results/real_summary.md`, with 16-84%
intervals from its bootstrap over the 13 recordings (60 resamples; 13 is few,
so the intervals are indicative):

| gate | windows with a `K_T` (of 49,145) | highest half-decade of epsilon with >= 50% eligible [W/kg] | median `K_T` (ratio to first row) | mean `K_T` (ratio) |
|---|---|---|---|---|
| `K_max_ratio >= 0.5` | 33,559 (68%) | 3.2e-8 | 3.4e-6 (1) | (1) |
| `var_resolved >= 0.5` (default) | 41,720 (85%) | 1e-7 | 7.1e-6 (2.10, 1.91-2.33) | (5.77, 4.72-6.83) |
| `var_resolved >= 0.3` | 45,948 (93%) | 1e-6 | 1.1e-5 (3.20, 2.63-4.08) | (14.77, 11.80-18.50) |

The medians and means rise because the windows added are the energetic ones
that were missing, not because any window's `K_T` changed. The mean is carried
by a few windows with a weak gradient: with `|dT/dz|` at least 1e-2 K/m its
ratios are 2.6 and 5.1 (the study's `REPORT.md`). `Gamma`'s median barely
moves (0.117, 0.126, 0.126; ratio 1.08, 1.06-1.09, at the default).
On one cast of this repository's test file (`tests/data/SN479_0006.p`, 99 chi
windows) the windows carrying a `K_T` rise from 30 to 54 (84 at 0.3), the 24
gained lie at epsilon 1e-8 to 3e-7 W/kg, none is lost, and the largest epsilon
carrying a `K_T` moves from 3.2e-8 to 3.0e-7 W/kg.

Everything under "What it implies" below still holds, at the higher ceiling:
at the default 15% of that campaign's windows still have no `K_T`, most of
them the most energetic ones. `K_rho_K_T` (`K_rho` over `K_T`'s
windows) is the like-for-like partner of a binned `K_T`.

**A low-epsilon edge on slow platforms.** `var_resolved` also has an upper cap
set by the band's LOW edge (the lowest usable bin), which falls below 0.5 when
`kB` is small: near 1e-11 W/kg at 0.3 m/s, near 1e-12 at 1 m/s. So on a glider
the default withholds some of the quietest windows from `K_T` and `Gamma`,
which `K_max_ratio >= 0.5` kept: 6 of 74 windows of this repository's glider
fixture, exactly its six lowest epsilon (4.7e-13 to 1.3e-12 W/kg); 1.4% of the
1e-12 decade of the whole osu685 deployment under Method 1 (the study's
`glider_redo/GLIDER_REDO.md`, section 3). Method 1 chi is unbiased in those
cells in the matched Monte Carlo (0.97-1.07). `chi.var_resolved_min: 0.3` or
`chi.spectral_qc_criterion: k_max_ratio` keeps them; numbers and mechanism in
[chi_mathematics.md](chi_mathematics.md#the-low-wavenumber-cap-on-var_resolved).

**What it implies.**

- A mean, median or histogram of `K_T`, `Gamma` or the Cox number from a
  default product describes the water with epsilon below the ceiling. Epsilon
  is close to lognormal, so the excluded upper tail carries most of the
  arithmetic-mean flux: the mean `K_T` of the retained windows is 0.01-0.04 of
  the mean over all windows if the excluded windows' Method-1 chi is taken at
  face value.
- "Median `Gamma`" differs between campaigns partly by how much of each lies
  above the ceiling. A `Gamma` against epsilon or `Re_b` relation ends at the
  ceiling by construction.
- `K_T` and `K_rho` in one bin are different samples of windows. A ratio of
  binned means, `<K_T>/<K_rho>`, is not like for like.
- A bottom boundary layer or surface layer with epsilon above 1e-7 W/kg has no
  `K_T` or `Gamma` at all.

The excluded windows' chi is not known to be wrong. At `K_max_ratio = 0.5` the
band still holds 77% of the model gradient variance (half at 0.30;
[chi_mathematics.md](chi_mathematics.md#k_max-ratio)); what grows with epsilon
is the share of the answer supplied by the FP07 response correction.

**What the products record** (per-profile chi files, and the depth- and
altitude-binned products and their combos; there is no time-binned chi product
yet, see the end of this section):

- `mixing_flag`, per window: a bitfield saying why `K_T`, `Gamma` or `K_rho` is
  absent (bit 2 = no probe reached the minimum of the resolution criterion
  applied, `var_resolved` or `K_max_ratio`; 0 = all three present). In a binned product a bit is set when any window in the bin has it.
  `chiQCFallbackReason` carries the chi QC part alone.
- `K_T_n`, `Gamma_n`, `K_rho_n` and `n_samples`, per bin, whatever
  `binning.diagnostics` is: the windows contributing to each coefficient, and
  the chi windows in the bin.
- `epsilon_paired_K_T`: `epsilon_paired` over `K_T`'s windows only, to set
  beside `epsilon_paired`; `K_rho_K_T`: `K_rho` over the same windows, to set
  beside `K_T`.
- Global attributes `chi_spectral_qc`, `chi_spectral_qc_fom_limit`,
  `chi_spectral_qc_criterion`, the limit that applied
  (`chi_spectral_qc_var_resolved_min` or `chi_spectral_qc_K_max_ratio_min`;
  an input gated on the other criterion has no value to state for it) and
  `chi_mixing_use_qc_fallback`. A product without `chi_spectral_qc_criterion`
  was gated on `K_max_ratio`. In a binned
  or combo product each is the inputs' common value, or `"mixed"` when they
  disagree. An input that does not carry an attribute disagrees with one that
  does (a file from before the attributes existed does not say how it was
  gated), except where it has nothing to state: no limits with
  `chi_spectral_qc = "false"`, no `chi_mixing_use_qc_fallback` without a `K_T`
  or `Gamma`.
- The run summary carries a `notice:` line when more than 10% of a run's
  windows lost their `K_T` to the resolution limit, which it names. Under Method 1 it gives
  the largest epsilon still carrying a `Gamma`; under Method 2
  (`chi.use_epsilon: false`) `kB` is fitted to the temperature spectrum, the
  limit selects on that fitted `kB` rather than on the shear epsilon, and the
  line says so instead.

Time binning (`binning.method: time`) writes no chi binned product at present:
the time binner does not read the chi files' time axis (issue #284, M17), so
none of the above reaches a time-binned product until that is fixed. The
counts, flags and attributes are implemented on the time path and will appear
with it.

Products made before these variables existed carry the same conditioning;
`chiQCFallback` is what they have. With mean aggregation
(`binning.chi_aggregation`, else `binning.aggregation`; `mean` is the default)
its per-bin value is the excluded fraction of the bin's windows; with `median`
it is the median of the 0/1 marks, which says only whether most of the bin was
excluded. `chi.mixing_use_qc_fallback: true` builds `K_T` and
`Gamma` from every window instead.

## Ratio of Kinetic to Thermal Energy Dissipation

The dissipation ratio can also be viewed from an energy-budget
perspective.  Turbulence dissipates kinetic energy at rate
$\varepsilon$ through the strain-rate tensor, while it dissipates
thermal variance at rate $\chi$ through molecular thermal diffusion
acting on temperature gradients at the smallest scales:

$$\varepsilon = 2\,\nu\,\langle s_{ij}\,s_{ij}\rangle,
  \qquad
  \chi = 2\,\kappa_T\,\langle |\nabla T'|^2 \rangle$$

where $\nu$ is kinematic viscosity and $\kappa_T$ is molecular thermal
diffusivity.  The dimensional ratio $\chi/\varepsilon$ reflects the
relative importance of thermal vs mechanical dissipation; its
interpretation depends on the Prandtl number $Pr = \nu/\kappa_T$, the
turbulence intensity (buoyancy Reynolds number
$Re_b = \varepsilon/(\nu N^2)$), and the background temperature
gradient.

## References

Key references: Osborn (1980), Osborn & Cox (1972), Oakey (1982),
Gregg et al. (2018), Mater & Venayagamoorthy (2014).
See [Bibliography](bibliography.md) for full citations.
