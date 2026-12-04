# Mathematics of Chi Estimation

This document describes the mathematical foundations for computing chi, the rate of dissipation of thermal variance, as implemented in `microstructure-tpw`. All equation numbers, constants, and algorithmic details correspond to the actual code in [`batchelor.py`](../src/odas_tpw/chi/batchelor.py), [`fp07.py`](../src/odas_tpw/chi/fp07.py), and [`chi.py`](../src/odas_tpw/chi/chi.py).

## Contents

1. [Definition of Chi](#1-definition-of-chi)
2. [Batchelor Temperature Gradient Spectrum](#2-batchelor-temperature-gradient-spectrum)
3. [Kraichnan Temperature Gradient Spectrum](#3-kraichnan-temperature-gradient-spectrum)
4. [FP07 Thermistor Transfer Function](#4-fp07-thermistor-transfer-function)
5. [Electronics Noise Model](#5-electronics-noise-model)
6. [Method 1: Chi from Known Epsilon](#6-method-1-chi-from-known-epsilon)
7. [Method 2a: Maximum Likelihood Estimation](#7-method-2a-maximum-likelihood-estimation)
8. [Method 2b: Iterative Integration](#8-method-2b-iterative-integration)
9. [Quality Control Metrics](#9-quality-control-metrics)
10. [Spectral Processing Details](#10-spectral-processing-details)
11. [Constants and Parameters](#11-constants-and-parameters)
12. [References](#12-references)

---

## 1. Definition of Chi

The rate of dissipation of thermal variance, chi, quantifies how quickly temperature microstructure is smoothed out by molecular thermal diffusion. It is defined as ([Dillon & Caldwell 1980](https://doi.org/10.1029/JC085iC04p01910), eq. 2):

```
chi = 6 * kappa_T * integral_0^inf  Phi_{dT/dz}(k)  dk       [K^2/s]
```

where:

- `Phi_{dT/dz}(k)` is the one-dimensional temperature gradient wavenumber spectrum in `[(K/m)^2 / cpm]`
- `kappa_T` is the molecular thermal diffusivity of seawater, evaluated
  **per window** at the window-mean temperature/salinity/pressure via
  [`scor160.ocean.kappa_T`](../src/odas_tpw/scor160/ocean.py) (Sharqawy 2010 /
  Jamieson–Tudhope 1970 thermal conductivity ÷ gsw density·specific-heat). It
  ranges from ~`1.39e-7` at −1 °C to ~`1.51e-7 m^2/s` at 32 °C. The fixed
  `1.4e-7` (`chi.batchelor.KAPPA_T`) is now only the backward-compatible
  fallback default — see §11.
- `k` is the cyclic wavenumber in cycles per meter (cpm)
- The factor 6 arises from the isotropy assumption: 3 spatial dimensions times a factor of 2 from the definition involving the full gradient tensor

The temperature gradient spectrum is obtained from measurements of fast-response FP07 thermistors sampling at ~512 Hz on a profiling instrument falling at speed `W`. Frequency `f` [Hz] maps to wavenumber via Taylor's frozen-turbulence hypothesis:

```
k = f / W       [cpm]
```

In practice, the integral is truncated at a finite upper wavenumber `k_max` due to the FP07 sensor rolloff and electronic noise, and a correction factor is applied to recover the unresolved variance. The two methods described below differ in how they handle this correction.


## 2. Batchelor Temperature Gradient Spectrum

The [Batchelor (1959)](https://doi.org/10.1017/S002211205900009X) model describes the one-dimensional temperature gradient spectrum in the viscous-convective and viscous-diffusive subranges. Following the formulation of [Dillon & Caldwell (1980)](https://doi.org/10.1029/JC085iC04p01910), eqs. 1 and 3:

### Batchelor wavenumber

The Batchelor wavenumber sets the rolloff scale where molecular diffusion begins to dominate:

```
kB = (1 / (2*pi)) * (epsilon / (nu * kappa_T^2))^(1/4)     [cpm]
```

([`batchelor.py: batchelor_kB`](../src/odas_tpw/chi/batchelor.py))

where `epsilon` is the TKE dissipation rate [W/kg] and `nu` is the kinematic viscosity [m^2/s]. The `1/(2*pi)` converts from rad/m to cpm.

### Non-dimensional shape function

```
f(alpha) = alpha * [ exp(-alpha^2 / 2)  -  alpha * sqrt(pi/2) * erfc(alpha / sqrt(2)) ]
```

([`batchelor.py: batchelor_nondim`](../src/odas_tpw/chi/batchelor.py))

where `alpha = sqrt(2*q) * k / kB` is the non-dimensional wavenumber and `erfc` is the complementary error function. This function:

- Peaks at `alpha = 0.61`, i.e. `k = 0.225 kB` at `q = 3.7` (the viscous-convective to viscous-diffusive transition)
- Rolls off as a **Gaussian** `exp(-alpha^2/2)` at high wavenumbers
- Integrates to exactly `1/3` over `[0, inf)`

### Dimensional gradient spectrum

```
S(k) = sqrt(q/2) * chi / (kB * kappa_T) * f(alpha)     [(K/m)^2 / cpm]
```

([`batchelor.py: batchelor_grad`](../src/odas_tpw/chi/batchelor.py))

**Normalization check.** Substituting `u = alpha`, `dk = kB / sqrt(2*q) * du`:

```
integral_0^inf S(k) dk  =  sqrt(q/2) * chi / (kB * kappa_T) * kB / sqrt(2*q) * integral_0^inf f(u) du
                         =  chi / (2 * kappa_T) * (1/3)
                         =  chi / (6 * kappa_T)
```

This is consistent with the definition `chi = 6 * kappa_T * integral S(k) dk`. Verified numerically in [`tests/test_chi.py::TestBatchelorGrad::test_integral_equals_chi_over_6kT`](../tests/test_chi.py).

### Universal constant q

- `q = 3.7 +/- 1.5` ([Oakey 1982](https://doi.org/10.1175/1520-0485(1982)012%3C0256:DOTROD%3E2.0.CO;2), from field observations)
- `q = 3.9 +/- 0.25` ([Bogucki et al. 1997](https://doi.org/10.1017/S0022112097005727), from DNS)

The code uses `Q_BATCHELOR = 3.7` as default.


## 3. Kraichnan Temperature Gradient Spectrum

The [Kraichnan (1968)](https://doi.org/10.1063/1.1692063) model provides an alternative shape for the viscous-diffusive subrange. [Bogucki et al. (1997)](https://doi.org/10.1017/S0022112097005727) showed via DNS that the Kraichnan form fits simulated data significantly better than the Batchelor form, especially at high wavenumbers near and beyond `kB`, reducing epsilon estimation error from ~25% to ~2.5%.

### Dimensional gradient spectrum

The one-dimensional (along-path) temperature gradient spectrum in cpm:

```
S(k) = q * chi / (kappa_T * kB^2) * k * exp(-sqrt(6*q) * y)
```

([`batchelor.py: kraichnan_grad`](../src/odas_tpw/chi/batchelor.py))

where `y = k / kB` is the non-dimensional wavenumber.

This form is obtained by applying the isotropic transform

```
G1(k1) = k1^2 * integral_{k1}^inf  E(k) / k  dk
```

to the three-dimensional Kraichnan scalar spectrum of [Bogucki et al. (1997)](https://doi.org/10.1017/S0022112097005727), eq. 11. For the Kraichnan form the transform evaluates in closed form to the simple exponential above — the same expression as [Peterson & Fer (2014)](https://doi.org/10.1016/j.mio.2014.05.002), eq. 8. The spectrum peaks at `k = kB / sqrt(6*q)`.

### Key difference from Batchelor

The rolloff is **exponential** `exp(-sqrt(6*q) * y)` rather than **Gaussian** `exp(-alpha^2/2)`. This means:

- The Kraichnan spectrum falls off more gently at high wavenumbers
- More variance resides beyond `kB`: of these one-dimensional gradient spectra, 2.4% lies above `k = kB` for Kraichnan (`q = 5.26`) against 0.6% for Batchelor (`q = 3.7`). (The 6% against 2% of [Bogucki et al. 1997](https://doi.org/10.1017/S0022112097005727) is for their three-dimensional forms, beyond `k*eta_B = 1`.)
- The shape better matches DNS data at all Prandtl numbers

### Normalization check

Substituting `u = k/kB`, `dk = kB * du`, and `a = sqrt(6*q)`:

```
integral_0^inf S(k) dk  =  chi * q / kappa_T * integral_0^inf u * exp(-a*u) du
```

The integral evaluates to:

```
integral_0^inf u * exp(-a*u) du  =  1/a^2  =  1/(6*q)
```

So:

```
integral S dk  =  chi * q / kappa_T * 1/(6*q)  =  chi / (6 * kappa_T)
```

Verified numerically in [`tests/test_chi.py::TestKraichnanGrad::test_integral_equals_chi_over_6kT`](../tests/test_chi.py).

### Universal constant q

- `q_K = 5.26 +/- 0.25` ([Bogucki et al. 1997](https://doi.org/10.1017/S0022112097005727), from forced, unstratified DNS)

The code uses `Q_KRAICHNAN = 5.26` as default. It is not a settled constant: estimates in stratified flow run 7.3-9.9 and decaying DNS gives 3.4. Nor can a temperature spectrum measure it without an independent epsilon, because the Kraichnan spectrum depends on `kB` and `q` only through `kc = kB / sqrt(6*q)`: `S(k) = chi / (6 * kappa_T * kc^2) * k * exp(-k/kc)`. The values, and what a different `q` does to each method's chi and epsilon, are in [validation_and_limitations.md](validation_and_limitations.md#the-kraichnan-constant-q-is-a-second-systematic).


## 4. FP07 Thermistor Transfer Function

The FP07 glass-bead thermistor has a finite thermal response time that attenuates high-frequency (high-wavenumber) temperature fluctuations. This must be corrected when computing chi.

### Single-pole model ([Lueck et al. 1977](https://doi.org/10.1016/0146-6291(77)90565-3))

```
|H(f)|^2 = 1 / (1 + (2*pi*f*tau_0)^2)
```

([`fp07.py: fp07_transfer`](../src/odas_tpw/chi/fp07.py))

### Double-pole model ([Gregg & Meagher 1980](https://doi.org/10.1029/JC085iC05p02779))

Accounts for both the glass bead thermal mass and the thermal boundary layer:

```
|H(f)|^2 = 1 / (1 + (2*pi*f*tau_0)^2)^2
```

([`fp07.py: fp07_double_pole`](../src/odas_tpw/chi/fp07.py))

### Speed-dependent time constant

The FP07 time constant depends on the flow speed past the sensor, which controls the thermal boundary layer thickness. Two exponents are in use. `W^(-1/2)` is Vachon & Lueck's (1984, *Proc. 1984 STD Conference and Workshop*, Marine Technology Society), as Rockland cites it, and [Hill's (1987)](https://doi.org/10.1063/1.1139444), as Goto et al. cite it. `W^(-0.32)` is [Gregg & Meagher's (1980)](https://doi.org/10.1029/JC085iC05p02779): the 3-dB frequency of 0.4-mm glass rods scaled as `U^(1/3)` over 0.08-3.8 m/s. Peterson & Fer and Goto et al. both adopt it.

| Model | Formula | Pole | Reference |
|-------|---------|------|-----------|
| Lueck | `tau_0 = 0.01 * W^(-0.5)` | single | the 10 ms is [Sommer et al. (2013)](https://doi.org/10.1175/JTECH-D-12-00272.1), but as a speed-independent double pole (see below) |
| Peterson | `tau_0 = 0.012 * W^(-0.32)` | single | [Peterson & Fer 2014](https://doi.org/10.1016/j.mio.2014.05.002) |
| Goto | `tau_0 = 0.003 * W^(-0.32)` | double | [Goto et al. 2016](https://doi.org/10.1175/JTECH-D-15-0220.1), sections 2d and 3c |

The 10 ms comes from [Sommer et al. (2013)](https://doi.org/10.1175/JTECH-D-12-00272.1) (Lueck a co-author): from double-diffusive interfaces in Lake Kivu profiled at 0.19, 0.38 and 0.89 m/s, they found `tau = 10 ms` for a **double** pole with **no** velocity scaling (half-power frequency 10.2 Hz), and explicitly rejected a speed-dependent `tau` because the corrected interface thicknesses would then not collapse across speeds. The `lueck` model applies that number as a **single** pole scaled by `W^(-1/2)` (`15.9*sqrt(W)` Hz), which is neither their pole count nor their speed dependence. [Lueck et al. (1977)](https://doi.org/10.1016/0146-6291(77)90565-3) measured 0.15-mm beads whose response was "not very dependent on water speed" at 0.5 and 1.25 m/s. At 1.25 m/s the 3-dB point was 13-15 Hz for a paralene-coated bead and 11-13 Hz for a glass-coated one (single-pole `tau` about 11-14 ms). `U^(-1/2)` appears there only as one candidate boundary-layer scaling. ODAS `quick_look.m` builds the Vachon & Lueck law as a *double* pole with `f_3dB = 25*sqrt(W)` Hz; the `lueck` single pole puts it at `15.9*sqrt(W)` Hz, a response 1.6x slower. (Compare 3-dB points, not taus: a double pole with a given `tau` rolls off sooner than a single pole with the same `tau`.) Nothing in the pipeline fits the prefactor. perturb's `fp07_tau_scale` is an optional per-thermistor multiplier (default 1), and the only shipped recipe that sets it is a sensitivity variant, so this 10 ms prefactor sets the FP07 correction in nearly every chi product.

The Goto model once omitted the `W^(-0.32)` and used a fixed 3 ms: 13% short at Goto's own 0.64 m/s, 2.1x short at 0.1 m/s. No shipped recipe uses `double_pole`.

([`fp07.py: fp07_tau`](../src/odas_tpw/chi/fp07.py))

At a typical profiling speed of `W = 0.7 m/s`, the Lueck model gives `tau_0 ~ 0.012 s`, corresponding to a half-power frequency of `f_{3dB} = 1/(2*pi*tau_0) ~ 13 Hz` or roughly `k_{3dB} ~ 19 cpm`. This means the FP07 attenuates the observed spectrum significantly in the viscous-diffusive subrange where the Batchelor spectrum rolls off — the correction for this attenuation is a central part of chi estimation.

**Shear-anchored time constants are effective values.** [Goto et al. (2016)](https://doi.org/10.1175/JTECH-D-15-0220.1) chose their double-pole 3 ms by comparing temperature-derived epsilon with shear epsilon, fitting the Kraichnan spectrum at `q_K = 5.26`. [Ijichi & St. Laurent (2025)](https://doi.org/10.1175/JTECH-D-24-0087.1) took the ratio of observed spectra to the Kraichnan model (`q = 5.26`, `kB` from shear epsilon, `Re_b > 200`) as the response. A tau fitted that way absorbs any error in `q`, in the spectral model and in the fitting method; Ijichi & St. Laurent state that `q` and the response cannot be determined together (their Fig. 4 shades `q` from 3.2 to 7.9). They also find the response **platform-dependent**: a single pole of `8 ms * (U / 1 m/s)^(-1/2)` fits Slocum gliders carrying MicroRiders (0.2-0.4 m/s), but on a VMP-6000 at 0.67 m/s it attenuates a factor of 2 more at 30 Hz than the best fit there, a speed-independent single pole of about 6 ms. Other comparisons against shear epsilon: on a CTD frame, [Goto et al. (2018)](https://doi.org/10.1175/JTECH-D-17-0069.1) found FP07 epsilon low against a free-fall VMP at fall rates above 0.9 m/s and epsilon above `1e-8 W/kg`, which they attribute to insufficient response correction; on a VMP-6000, [Yasuda et al. (2021)](https://doi.org/10.1007/s10872-020-00574-2) found depth-averaged (> 10 m) FP07 epsilon agreeing with shear epsilon down to `1e-11 W/kg` in two casts. The responses of Goto et al. (2016) and Ijichi & St. Laurent are all faster than `lueck` (comparison table in [fp07_tau_prefactor_PLAN.md](fp07_tau_prefactor_PLAN.md)). None of them is the per-bead tau that `fp07-pair tau` measures and the FP07 calibration sheet carries: that is a property of the bead, from the ratio of the pair's spectra at the pair's own speed, and nothing anchors its absolute level ([fp07pair runbook, section 6](fp07pair/runbook.md#6-each-beads-time-constant-for-the-fp07-sheet-fp07-pair-tau)).

### A bead's slow response path (`fp07_slow_response`)

A bead can also respond through a slow parallel path ([issue #252](https://github.com/mousebrains/turbulence/issues/252)): a fraction `beta` of the signal reaches the sensing element through a time constant `tau_s` of order 0.1 s, far slower than `tau_0`,

```
H_slow(f) = (1 - beta) + beta / (1 + i*2*pi*f*tau_s)

|H_slow(f)|^2 = (1 - beta)^2 + beta*(2 - beta) / (1 + (2*pi*f*tau_s)^2)
```

which is 1 at `f = 0`, falls monotonically, and is `(1 - beta)^2` above the corner `~1/(2*pi*tau_s)`. For bead T2005 (beta 0.124, tau_s 110 ms) the corner is ~1.4 Hz, so over the chi band (from bin 2, 4 Hz at a 0.5-s FFT) the path is a near-flat 0.79 → 0.77 in power (0.85 at bin 1, which chi does not use). A pole model cannot represent it, and the chi spectra cannot see its corner.

([`fp07_slow.py`](../src/odas_tpw/chi/fp07_slow.py)) It is applied by **equalizing the data**, as `fp07_response` is: with `e = |H_slow|^2` the observed spectrum is `S = B*|H|^2*e + N` (the electronics noise `N` is not attenuated by the bead), so

```
S/e = B*|H|^2 + N/e
```

and chi is computed from `S/e` with noise `N/e`, in every bin and without the S/N weighting `fp07_response` uses (here `1/e <= (1-beta)^-2 ~ 1.3` and nearly flat). The model, `|H|^2` and the variance correction stay on the default FP07 model. Every bin keeps its S/N, so the detection gate, the band and `K_max` are unchanged; with `kB` fixed (Method 1), chi rises by the noise-subtracted-variance-weighted mean of `1/e` over the band, between `1/e(f_first)` and `(1-beta)^-2`. Method 2 refits `kB` on the equalized (bluer) spectrum, so its chi, `kB` and `epsilon_T` all move; on synthetic spectra they recover what a bead without the path gives.

`|H_slow(0)| = 1` makes the correction relative to the DC level an in-situ calibration fixes, so it applies to calibrated temperature only. It corrects the bead to its partner's response (the partner is assumed to have no slow path, assumption A1), and it is never combined with `fp07_tau_scale` or `fp07_response`, which were fitted on spectra that already contain the path.


## 5. Electronics Noise Model

The noise model determines the frequency-dependent noise floor of the temperature gradient measurement, which sets the upper integration limit for chi. It is ported from the ODAS MATLAB functions `noise_thermchannel.m` and `gradT_noise_odas.m` ([RSI Technical Note 040](https://rocklandscientific.com/support/technical-notes/)).

([`fp07.py: noise_thermchannel`](../src/odas_tpw/chi/fp07.py))

The noise propagates through four stages of the signal chain:

### Stage 1: First amplifier + thermistor Johnson noise

```
V_1(f) = 2 * E_n^2 * sqrt(1 + (f/f_c)^2) / (f/f_c)       [V^2/Hz]
phi_R  = 4 * K_B * R_actual * T_K                          [V^2/Hz]  (Johnson noise)
Noise_1 = G_1^2 * (V_1 + phi_R)
```

where `E_n = 4e-9 V/sqrt(Hz)` is the amplifier input voltage noise, `f_c = 18.7 Hz` is the flicker-noise knee frequency, `K_B` is Boltzmann's constant, `R_actual = R_ratio * R_0` is the temperature-corrected thermistor resistance (the code uses the in-situ value, not the nominal `R_0`), `T_K` is the operating temperature in Kelvin, and `G_1 = 6` is the first-stage gain.

### Stage 2: Pre-emphasis differentiator + second amplifier

```
G_2(f) = 1 + (2*pi*G_D*f)^2                                (pre-emphasis gain)
V_2(f) = 2 * E_n2^2 * sqrt(1 + (f/f_{c2})^2) / (f/f_{c2})
Noise_2 = G_2 * (Noise_1 + V_2)
```

where `G_D = 0.94 s` is the pre-emphasis differentiator gain, `E_n2 = 8e-9 V/sqrt(Hz)` is the second-stage amplifier noise, and `f_{c2} = 42 Hz` is its flicker-noise knee.

### Stage 3: Anti-aliasing filter

Two cascaded 4th-order Butterworth filters with cutoff `f_AA = 110 Hz`:

```
G_AA(f) = 1 / (1 + (f/f_AA)^8)^2
Noise_3 = Noise_2 * G_AA
```

### Stage 4: ADC sampling

```
delta = V_FS / 2^B                     (ADC step size)
Noise_4 = Noise_3 + gamma * delta^2 / (12 * f_N)
```

where `V_FS = 4.096 V`, `B = 16` bits, `gamma = 3` (RSI sampler excess noise factor), and `f_N = f_s/2` is the Nyquist frequency.

### Conversion to physical units

The noise in ADC counts is converted to temperature *time-derivative* units `[(K/s)^2 / Hz]` via:

1. Convert to counts: `Noise_counts = Noise_4 / delta^2`
2. Apply the high-pass transfer function from pre-emphasis deconvolution:

```
G_HP(f) = (1/G_D)^2 * (2*pi*G_D*f)^2 / (1 + (2*pi*G_D*f)^2)
```

3. Convert to physical gradient units using the Steinhart-Hart scale factor:

```
eta = (b/2) * 2^B * G_1 * E_b / V_FS
scale = T_in_situ^2 * (1 + R/R_0)^2 / (2 * eta * beta_1 * R/R_0)
noise_physical = Noise_counts * G_HP * scale^2
```

where `T_in_situ` is the in-situ temperature in Kelvin (`T_mean + 273.15`), distinct from the fixed `T_K ≈ 295 K` operating temperature used in the Johnson-noise term above.

`R/R_0 = exp(beta_1 (1/T_in_situ - 1/T_0))`, and a finite `beta_2` multiplies `scale` by `1 + 2 (beta_1/beta_2) ln(R/R_0)` (`gradT_noise_odas.m`). `b`, `E_b`, `G_1`, `V_FS` and `B` describe the electronics; `T_0`, `beta_1` and `beta_2` are the bead's R(T), so they must be the coefficients the temperature was converted with (issue #245). Under perturb's `fp07.calibrate: true` that is the per-file in-situ fit for every channel it fitted (an order-1 fit has no `beta_2`, whatever the configuration carries; an order-3 fit adds `beta_3`) and the configuration's values for a channel it refused; the per-profile `T*_dT*` attributes carry the ones used, and `bead_coefficients_source` names an in-situ fit. Before that fix the noise model always took the configuration's: on SUNRISE 2021, whose configurations were rewritten file by file, that put it from 0.001x to 10^33x off.

The ODAS form above inverts R(T) to first order: R from `beta_1` and `T_0` alone, the slope corrected to first order in `beta_2`. That is close for a factory-like curve (0.5% in power at 2 °C with `beta_2` = 2.5e5) but not for a per-file fit over a narrow range, which is often strongly curved (`beta_2` comparable to `beta_1`, `t_0` 165-512 K, `beta_1` < 0): on CASPER 2015 doug the form was off by more than 2x on 126 of 272 fitted channels, and by up to 8x10^5. So for a fitted curve the noise model inverts it exactly ([`fp07.py: bead_inversion`](../src/odas_tpw/chi/fp07.py)): it solves `1/T = 1/T_0 + L/beta_1 + L^2/beta_2 [+ L^3/beta_3]` for `L = ln(R/R_0)` on the bead's NTC branch (`d(1/T)/dL > 0`, where the file's own counts sit), and uses `scale = T^2 (1 + R/R_0)^2 / (2 eta R/R_0) * d(1/T)/dL`, which matches a finite difference of the conversion. Where the curve has no NTC root at the window's temperature (past a quadratic's turning point, or only roots where T rises with R) the noise model is NaN, with a warning and a count in the chi file (`bead_inversion_unsolved_windows_<channel>`), so that window gets no chi; the ODAS form would put back the value the exact inversion replaces. The configuration's coefficients, `fp07-cal` patched or not, keep the ODAS form, so a product without an in-situ fit is unchanged; there `beta_3` is not read.

All seven constants (`e_b`, `b`, `g`, `adc_fs`, `adc_bits`, `beta_1`, `t_0`) are read from the base thermistor's configuration section (`T1` for `T1_dT1`). Any it does not carry takes `FP07NoiseConfig`'s generic default (0.68, 1, 6, 4.096, 16, 3000, 289.3 K). The noise level is then not the instrument's, so chi warns, names the section and the keys, and records them in the chi file (`fp07_noise_defaults_<channel>`); perturb adds a run-summary notice (issue #282). `beta_2` is not required, and `T_0`/`beta_1` from an in-situ fit count as supplied. A section typed other than `therm` carries none of them: the Taiwan 2013 VMP's `poly` FP07s, the only such case on SeaChest. There, the default bridge's 1.70-1.98 mK/count against the beads' 1.15-1.35 puts the model ~2.1x high in power. That partly offsets the unit's own floor, which in quiet windows reads 1.05-2.2x the model across the chi band. Raising the model to that floor moves chi by a median x0.998-0.999 per window.

The conversion from frequency spectrum to wavenumber spectrum is:

```
Phi_noise(k) = Phi_noise(f) / W
```

where `W` is the profiling speed ([`fp07.py: gradT_noise`](../src/odas_tpw/chi/fp07.py), matching ODAS `gradT_noise_odas.m`). The electronics noise model produces a *time-derivative* noise spectrum in `(K/s)^2/Hz`; dividing by `W^2` converts it to a spatial-gradient spectrum in `(K/m)^2/Hz`, and multiplying by `W` converts per-Hz to per-cpm. The net factor is `1/W`.


## 6. Method 1: Chi from Known Epsilon

When shear probes provide an independent estimate of epsilon (from [`get_diss`](../src/odas_tpw/rsi/dissipation.py)), the Batchelor wavenumber is fully determined and chi can be computed by integrating the observed temperature gradient spectrum with corrections for sensor rolloff and unresolved variance.

([`chi.py: _chi_from_epsilon`](../src/odas_tpw/chi/chi.py))

### Algorithm

For each dissipation window:

**Step 1.** Compute the Batchelor wavenumber from the known epsilon:

```
kB = (1/(2*pi)) * (epsilon / (nu * kappa_T^2))^(1/4)     [cpm]
```

**Step 2.** Compute the FP07 transfer function `|H(k)|^2` using the speed-dependent time constant. The tau model is auto-selected based on `fp07_model`: `single_pole` uses the Lueck model; `double_pole` uses the Goto model (see Section 4).

```
|H(f)|^2 = 1 / (1 + (2*pi*f*tau_0)^2)       (single_pole)
|H(f)|^2 = 1 / (1 + (2*pi*f*tau_0)^2)^2     (double_pole)
```

where `f = k * W`.

**Step 3.** Compute the electronics noise spectrum `Phi_noise(k)` (Section 5).

**Step 4.** Reject a non-detection: fewer bins clear `2 * Phi_noise` between the lowest usable bin (bin `first_bin`, [Section 10](#lowest-usable-bin-first_bin)) and `K_AA = 0.9 * f_AA / W` than the window's detection floor, which grows with the number of bins searched and falls with the spectral degrees of freedom ([`chi.py: detection_floor`](../src/odas_tpw/chi/chi.py)). chi is then NaN.

**Step 5.** Set the band `[K_min, K_max]` from the **model**, not from which bins of this window came out high ([Section 10](#noise-subtraction-and-the-band-noise_subtraction)). `K_min` is bin `first_bin` (never bin 1 by default and never DC). `K_max` is the last bin, no higher than `K_AA`, where the model signal `chi_0 * Phi_model(k; kB, chi=1) * |H(k)|^2` is at least one quarter of `Phi_noise(k)`; the band never has fewer than 3 bins. `chi_0` is a matched-filter amplitude over all the bins from `first_bin` to `K_AA`,

```
chi_0 = sum_i w_i (Phi_obs - Phi_noise)_i / sum_i w_i B_i,    w_i = B_i / (chi_0 B_i + N_i)^2,    B = Phi_model(k; kB, chi=1) * |H|^2,  N = Phi_noise
```

started from the noise-only weights `B_i / N_i^2` and re-weighted twice, negative values counting as 0 in the weights. It sets the band edge and nothing else.

**Step 6.** Integrate the observed spectrum over the band, subtracting the noise model **with its sign**:

```
V_obs = integral_{K_min}^{K_max}  ( Phi_obs(k) - Phi_noise(k) )  dk
```

A bin below the noise model contributes a negative area, so `V_obs` is unbiased for the in-band signal variance at any signal-to-noise ratio, and it can be zero or negative.

and compute the correction factor for FP07 rolloff and for the variance outside the band, from the model at unit chi:

```
V_total    = integral over all k        of  Phi_model(k; kB, chi=1)

V_resolved = integral_{K_min}^{K_max}   of  Phi_model(k; kB, chi=1) * |H(k)|^2

C = V_total / V_resolved
```

The correction `C` accounts for three effects simultaneously:
- The FP07 sensor attenuates the observed spectrum (`|H|^2 < 1` at high k)
- The integration is truncated at `k_max < inf`, missing the tail of the spectrum
- It starts at `K_min > 0`: the model supplies the variance in `[0, K_min]`, the unused bin 1 included

`C` is evaluated at unit chi because both the numerator and denominator scale linearly with chi, so the amplitude cancels; the correction depends only on the spectral *shape* (determined by `kB` and `q`).

**Step 7.** Report

```
chi = 6 * kappa_T * V_obs * C       [K^2/s]
```

If `V_obs <= 0` in a window that passed Step 4, chi is NaN (warning `Noise-subtracted variance <= 0 ...`), not a small positive number.

This linear-space (method-of-moments) estimator is unbiased for chi-squared Welch spectra and is the same amplitude form both Method-2 fits use. It replaced a log-space least-squares fit of the model to the observed spectrum, which is biased low by `exp(psi(d/2) - ln(d/2))`: a factor 0.924 (7.6% low) at `d = 13`, 0.938 at `d = 16` (issue #104 U3-C1).


## 7. Method 2a: Maximum Likelihood Estimation

When no independent epsilon is available (e.g., MicroRider deployments without shear probes), the Batchelor wavenumber `kB` is treated as a free parameter and estimated by fitting the theoretical spectrum to the observed spectrum. This simultaneously yields both chi and epsilon from temperature data alone.

([`chi.py: _mle_fit_kB`](../src/odas_tpw/chi/chi.py))

### Theory ([Ruddick et al. 2000](https://doi.org/10.1175/1520-0426(2000)017%3C1541:MLSFTB%3E2.0.CO;2))

Spectral estimates from Welch's method are chi-squared distributed. For `d` degrees of freedom and a model spectrum `Phi_model(k_i)`, the negative log-likelihood is:

```
-ln L = sum_i [ ln Phi_model(k_i)  +  Phi_obs(k_i) / Phi_model(k_i) ]       (for d = 2)
```

The model spectrum at each wavenumber is the theoretical gradient spectrum convolved with the FP07 transfer function, plus the noise floor:

```
Phi_model(k; kB) = Phi_Batchelor(k; kB, chi_obs) * |H(k)|^2  +  Phi_noise(k)
```

The **only free parameter is `kB`**. Given an initial estimate of chi from integrating the observed spectrum (`chi_obs`), the Batchelor/Kraichnan spectrum shape is completely determined by `kB` and `q`.

### Grid search algorithm

The MLE is solved by grid search rather than gradient optimization, following [Ruddick et al. (2000)](https://doi.org/10.1175/1520-0426(2000)017%3C1541:MLSFTB%3E2.0.CO;2). Two passes:

1. **Coarse search:** 100 log-spaced `kB` values over `[1, 10^4.5]` cpm. Evaluate `-ln L` at each and find the minimum.

2. **Fine search:** 100 linearly-spaced `kB` values over `[max(0.5 * kB_coarse, 1.0), 2 * kB_coarse]`. The lower bound is clamped to 1 cpm. Find the refined minimum.

Total: 200 function evaluations.

### Fitting range

- **Low-k cutoff:** first wavenumber bin above the `2 * Phi_noise` criterion, at or above bin `first_bin` (fallback to every bin from `first_bin` to `K_AA` when fewer than 6 bins qualify; [Section 10](#lowest-usable-bin-first_bin))
- **High-k cutoff:** highest `k` where `Phi_obs(k) > 2 * Phi_noise(k)` and `k <= K_AA = 0.9 * f_AA / W`
- Minimum 6 wavenumber points required in the fit range

### Recovering epsilon and chi

From the best-fit `kB`:

```
epsilon = (2*pi * kB)^4 * nu * kappa_T^2       [W/kg]
```

(This is the inverse of the `batchelor_kB` formula.)

Chi is re-estimated from the *observed* spectrum with an unresolved-variance correction, exactly as in Method 1, Steps 5-7, at the fitted `kB`: the band `[K_min, K_max]` runs from bin `first_bin` to the edge the model sets, and the noise is subtracted with its sign:

```
chi = 6 * kappa_T * integral_{K_min}^{K_max}  ( Phi_obs(k) - Phi_noise(k) )  dk  *  (V_total / V_resolved)
```

where the correction ratio is computed from the fitted model at unit chi:

```
V_total    = integral over all k    of  Phi_model(k; kB_fit, chi=1)
V_resolved = integral_{K_min}^{K_max} of  Phi_model(k; kB_fit, chi=1) * |H(k)|^2
```

`V_resolved` includes the FP07 attenuation `|H|^2`, so the ratio simultaneously corrects for the unresolved band edges and for in-band sensor response. A result `<= 0` is NaN. The fitting range above is the likelihood's and is unchanged: `kB` is still fitted on the bins above `2 * Phi_noise` ([Section 10](#noise-subtraction-and-the-band-noise_subtraction)).

### Properties

- MLE bias is < 0.25% (essentially unbiased per Monte Carlo tests in [Ruddick et al. 2000](https://doi.org/10.1175/1520-0426(2000)017%3C1541:MLSFTB%3E2.0.CO;2))
- Error bars can be obtained from the region where `ln L` drops by 0.5 from the maximum (1-sigma confidence)


## 8. Method 2b: Iterative Integration

This is an iterative variant of the chi-constrained MLE of [Peterson & Fer (2014)](https://doi.org/10.1016/j.mio.2014.05.002), sections 5.2-5.3. Theirs is one pass: chi is the integral of the response-corrected observed spectrum up to an upper wavenumber `k_u`, corrected for the unresolved variance above `k_u` (following Peters et al. 1988), and `kB` is then fitted by MLE with chi held at that value. Their `k_u` is the lowest wavenumber where the measured spectrum equals 1.5 times an empirical noise spectrum (averaged over quiescent segments), 200 cpm at most, and they require at least 5 points.

What follows differs from that, and the differences are this package's own: the iteration (up to three passes), the lower limit `k_l` and the correction for the variance below it, an upper limit set against the electronics noise *model* rather than at 1.5 times a measured noise spectrum (by default the last bin where the model signal is at least a quarter of the noise model, step 4 below; 2 times the noise model is the detection gate, selects the bins of the `kB` likelihood and, under `noise_subtraction: clipped`, is the upper limit), and a minimum of 6 points.

([`chi.py: _iterative_fit`](../src/odas_tpw/chi/chi.py))

### Algorithm (3 iterations)

**Initialization:**

```
chi_obs = 6 * kappa_T * integral_{k_1}^{k_u}  max(Phi_obs(k) - Phi_noise(k), 0)  dk
```

where `k_1` and `k_u` are the initial low and high cutoffs (from the noise intersection criterion, at or above bin `first_bin`). This clipped integral over the bins above the noise only seeds the first `kB` fit; no reported chi is formed this way.

**Each iteration:**

1. Perform MLE grid search (Section 7) to find `kB` given `chi_obs`.

2. Compute the characteristic wavenumber `k*` separating the inertial-convective and viscous-convective subranges:

```
k* = 0.04 * kB * sqrt(kappa_T / nu)
```

Since `kB * sqrt(kappa_T / nu) = kB * Pr^(-1/2)` is the Kolmogorov wavenumber `k_K`, this is `k* = 0.04 k_K`: the lowest fitted wavenumber proposed by Steinbuck et al. ([2009](https://doi.org/10.1175/2009JTECHO611.1)), at the top of the 0.03-0.04 `k_K` that Gibson et al. ([1970](https://doi.org/10.2514/3.6001)) measured, both as quoted by [Sanchez et al. (2011)](https://doi.org/10.1175/JPO-D-11-025.1), section 2b. The factor 3 in the next step is not in that account and is unsourced.

3. Refine the lower integration limit:

```
k_l = max(K[first_bin], 3 * k*)
```

where `K[first_bin]` is the lowest usable wavenumber bin, bin 2 by default ([Section 10](#lowest-usable-bin-first_bin)).

This ensures the fit range lies within the viscous-convective and viscous-diffusive subranges where the Batchelor/Kraichnan model is valid, excluding the inertial-convective subrange where the spectrum follows a different power law.

4. Recompute the band-limited chi with the refined limits, the noise subtracted with its sign:

```
chi_band = 6 * kappa_T * integral_{k_l}^{k_u}  ( Phi_obs - Phi_noise )  dk
```

Here `k_u` is no longer the initial cutoff: it is the edge the model sets at this iteration's `kB`, as in Method 1, Step 5, with the matched-filter amplitude taken over the bins from `k_l` to `K_AA`. `K_max` and `K_max_ratio` report the final iteration's `k_u`.

5. Apply a model-based variance-ratio correction for the variance outside `[k_l, k_u]` *and* for in-band FP07 attenuation, computed from the fitted model at unit chi (amplitude cancels in the ratio):

```
V_total    = integral over all k   of  Phi_model(k; kB, chi=1)
V_resolved = integral_{k_l}^{k_u}  of  Phi_model(k; kB, chi=1) * |H(k)|^2

chi_obs = chi_band * (V_total / V_resolved)
```

The observed spectrum is never divided by `|H|^2`, so `V_resolved` carries the `|H|^2` factor instead. [Peterson & Fer (2014)](https://doi.org/10.1016/j.mio.2014.05.002) instead correct the measured spectra by the response function before integrating (their section 5.2); for a model-consistent spectrum the two are the same correction.

6. Re-fit `kB` by MLE with the updated `chi_obs` (a `chi_obs <= 0` is replaced by `1e-14` for that fit only). The loop stops early when `kB` changes by less than 1% between iterations. The reported chi is step 4-5 evaluated at the final `kB`; if that is `<= 0`, chi is NaN.

### Quality control

The following checks are not enforced as hard filters in the code; they are available for post-processing. What the code does enforce by default is a different, soft selection on `fom` and a resolution statistic (`var_resolved` or `K_max_ratio`) when probes are combined: see [Probe selection in `chiMean` / `chi_final`](#probe-selection-in-chimean--chi_final) in Section 9.

- At least 6 wavenumber points in the fit range (this package's number: `_iterative_fit` returns NaN when fewer than 6 bins are available; [Peterson & Fer 2014](https://doi.org/10.1016/j.mio.2014.05.002) require at least 5)
- The model-based correction should not dominate the observed variance: the variance restored by the correction should not exceed the directly observed band-limited variance (correction factor `V_total / V_resolved <~ 2`). This rule is this package's suggestion, not Peterson & Fer's: their text has a high-wavenumber correction only and states no such limit
- Mean absolute deviation `MAD < 2 * sqrt(2/d)` where `d` is the spectral degrees of freedom (goodness of fit; Ruddick et al. 2000, as applied by Peterson & Fer 2014). This is the [Ruddick et al. (2000)](https://doi.org/10.1175/1520-0426(2000)017%3C1541:MLSFTB%3E2.0.CO;2) MAD of the *linear* ratio `Phi_obs/Phi_th` about its mean, and it is **not** computed. What the products store is its log10 analog `mad_shape` ([Section 9](#spectral-shape-mad_shape)), whose perfect-fit floor is tabulated there; `2 * sqrt(2/d)` does not apply to it
- For FP07 thermistors: `epsilon <= ~2e-7 W/kg` for reliable estimates (Peterson & Fer 2014; at higher dissipation rates the Batchelor rolloff moves beyond the sensor's resolved bandwidth)


## 9. Quality Control Metrics

All three chi methods report the same QC metrics ([`chi.py`](../src/odas_tpw/chi/chi.py)):

### Figure of merit (fom)

The ratio of observed variance to *attenuated-model* variance over the fit range:

```
fom = integral Phi_obs(k) dk  /  integral [ Phi_model(k; kB, chi) * |H(k)|^2 + Phi_noise(k) ] dk
```

The denominator is the fitted Batchelor/Kraichnan spectrum convolved with the FP07 transfer function plus the electronics noise floor — i.e., what the sensor *should* observe given the fitted (chi, kB). Values near 1.0 indicate a good fit; values far from 1.0 indicate the model does not explain the observed variance.

Note: this is a simple variance ratio, **not** the MAD-based FM statistic of Lueck (2022a,b) used for the ATOMIX shear-probe QC (see [epsilon_mathematics.md](epsilon_mathematics.md#10-quality-control-metrics)).

Because it is an *integral*, a mid-band deficit cancels against excesses at the band ends, so `fom ~ 1` does not mean the model has the right shape. On CASPER-West a model wrong by roughly a factor of two bin by bin scored `fom = 1.001` ([issue #191](https://github.com/mousebrains/turbulence/issues/191)); on Method 1 and the MLE fit, whose chi *is* the noise-subtracted integral over the same band, `fom` is 1 by construction, up to the difference between the grid's trapezoid sum and the correction's continuous integral. (Before the noise was subtracted with its sign, the clipping of bins below the noise model also moved it, downward: p10-p90 0.999-1.000 on ARCTERX-2025 SN479, 0.987-1.002 on the well-resolved CASPER-West windows. That made a `fom` below the QC band a marker of a noise-dominated window; it no longer is one.) The iterative fit's `fom` runs from bin `first_bin` to `k_u`, wider than its chi integral by the bins below `k_l`, so its `fom` does vary. Read it with `mad_shape`.

### Spectral shape (`mad_shape`)

The per-bin view of the same comparison, over the **same bins** and against the **same model** as `fom` ([`chi._shape_mad`](../src/odas_tpw/chi/chi.py)):

```
r_k       = log10( Phi_obs(k) / [ Phi_model(k; kB, chi) * |H(k)|^2 + Phi_noise(k) ] )
mad_shape = mean_k | r_k - median_k(r) |                                   [dex]
```

It is the epsilon side's `mad` (`mean |log10(obs/Nasmyth)|`, see [epsilon_mathematics.md](epsilon_mathematics.md#10-quality-control-metrics)) with one change: the deviation is taken about the window's own **median** log ratio instead of about zero. The median minimizes a mean absolute deviation, so `mad_shape` is the epsilon-style `mad` after the best constant rescaling of the model: the part of the misfit that no choice of level can remove. It is a diagnostic of **shape, not level**; level is what `fom` reports. Centering also absorbs the bias of a log spectral estimate. A chi-squared estimate with `d` degrees of freedom has its median, and the mean of its log, *below* its mean (`E[ln X] = psi(d/2) - ln(d/2)`, i.e. -0.047 dex at `d = 9.5`), which a statistic taken about zero would count as misfit.

A perfect fit is **not** 0. Spectral scatter alone floors `mad_shape` at the mean absolute deviation of `log10(chi2_d / d)` about its median, with `d` the window's spectral degrees of freedom ([`chi.mad_shape_floor(d)`](../src/odas_tpw/chi/chi.py)):

| `d` | 6 | 9.5 | 13.3 | 19 | 26.6 |
|---|---|---|---|---|---|
| floor [dex] | 0.214 | 0.166 | 0.138 | 0.115 | 0.096 |

(approximately `sqrt(2/pi) * sqrt(2/d) / ln 10` for large `d`, about 4% low at `d = 9.5`). Adjacent Welch bins are correlated, which leaves that expectation alone but widens the window-to-window scatter, and a band of only a few bins reads low.

**Use the window's own `d`, not the file's.** A chi product carries one `dof_spec` attribute, `1.9 * (2 * diss_length // fft_length - 1 - n_v)` with `n_v` the vibration signals Goodman removed, and it describes the `diss_length` windows only. With `bbl_diss_length` set, the near-bed windows average fewer FFT segments, so their `d = 1.9 * (2 * bbl_diss_length // fft_length - 1 - n_v)` is lower and their floor higher; against the file's floor they would read as misfit that is only scatter. (`n_v` is `2 * diss_length // fft_length - 1 - dof_spec / 1.9`.) The products record one window length per file, the same limitation `chiLnSigma` has, so which windows are near-bed has to come from the run's `bbl_extent`. Half the band 2x high and half 2x low reads exactly `log10 2 = 0.30` dex on its own, and `fom` can miss it entirely.

Every bin of the band counts equally on the *linear* wavenumber grid, so most of the weight lies in the upper part of the band; an excess confined to the lowest few bins moves `mad_shape` less than it looks on a log-k plot. Bins with a non-finite or non-positive ratio are dropped (as on the epsilon side), and `mad_shape` is NaN wherever `fom` is. It is a **diagnostic only**: nothing in `chi_final`, `chiMean`, `K_T` or `Gamma` reads it, and there is no config key for it.

Why not the Ruddick et al. (2000) MAD of Section 8? It is centered too, but on the *linear* ratio, so it scales with the level (a model 2x low doubles it) and an excess counts far more than the equal deficit in log (a ratio of 4 deviates by 3, a ratio of 1/4 by 0.75). `mad_shape` keeps the epsilon side's log10 form and units instead.

On real data the structure is pervasive rather than confined to a few bad windows, so `mad_shape` grades the misfit continuously; it has no natural threshold. Numbers below are per probe, with a Welch-noise null (Hann, 50% overlap, `d = 9.5`) for comparison:

| dataset (Method 1, Kraichnan) | windows | `fom` p10-p90 | `mad_shape` median (p10-p90) | null mean (p99) |
|---|---|---|---|---|
| ARCTERX-2025 Wake SN479, repo `VMP/` (28 files) | 22 393 / probe | 0.999-1.000 | T1 0.230 (0.189-0.309), T2 0.225 (0.184-0.306) | 0.163 (0.189) |
| CASPER-West SN194, `K_max_ratio > 1.2` (348 of 2311 production profile files) | 4023 / 4859 | 0.985-1.002 | T1 0.270 (0.192-0.422), T2 0.275 (0.196-0.438) | 0.161 (0.202) |

Of the CASPER-West windows above with `fom` in [0.98, 1.02], 87% exceed the null's p99. Their top third by `mad_shape` carries the issue #191 residual coherently: median `r - median(r)` of +1.5 dex at `k/kB = 0.02`, -0.35 to -0.44 between 0.27 and 0.61 and +0.3 at 1.3, with a lag-8 residual autocorrelation of 0.26 against -0.03 for the null, i.e. smooth structure rather than scatter. The CASPER-West values were rebuilt from the stored spectra of products that predate the variable; the same rebuild reproduces the stored `mad_shape` exactly (44 786 SN479 windows). That CASPER-West row is a sample of an earlier product (348 of its 2311 profile files, FFT bin 1 still in the band), which is why its counts differ from the 2504 windows of issue #191. The current product (rebuilt 2026-11-08 at commit 92938ae, so with the clipped noise subtraction; `first_bin` 2, 2086 profile files, all read 2026-12-03) stores `mad_shape` and holds 18 985 (T1) and 19 229 (T2) windows with `K_max_ratio > 1.2`: `fom` p10-p90 0.984-1.001 and 0.978-1.001, `mad_shape` median 0.257 (0.187-0.379) and 0.256 (0.188-0.384).

Two published treatments of the low-wavenumber end bear on issue #191; they are context, not a decision. [Luketina & Imberger (2001)](https://doi.org/10.1175/1520-0426(2001)018%3C0100:DTKEDF%3E2.0.CO;2) start the band from the data: its lower edge is the lowest wavenumber where the observed spectrum meets the best-fit model, iterated, and the model supplies the variance below it. A candidate band `[k1, k2]` must contain the model's peak and reach well past it: `k1 < k_peak`, `k2 > 3 k_peak` and `log10(k2/k1) > 0.8` (their eq. 16). For the Kraichnan peak at `kB / sqrt(6*q)`, with `k2` the band's top, the second condition amounts to `K_max_ratio > 0.53` at `q = 5.26`. Under that rule a window that cannot meet all three has no admissible band, so it is refused rather than fitted. [Ijichi & St. Laurent (2025)](https://doi.org/10.1175/JTECH-D-24-0087.1) find temperature-gradient spectra at `Re_b > 40` following Kraichnan, while at lower `Re_b` their low-wavenumber part flattens or even falls, below the Ozmidov wavenumber `k_O = (N^3/epsilon)^(1/2) / (2*pi)`; they read it as stable finestructure contaminating the microstructure. Relative to `kB` that wavenumber is `k_O / kB = Re_b^(-3/4) * Pr^(-1/2)`, e.g. 0.07 at `Re_b = 10` and `Pr = 7`, above the `k/kB = 0.02` where the CASPER-West residual above is +1.5 dex (the `Re_b` of those windows is not checked here).

### K_max ratio

```
K_max_ratio = K_max / kB
```

where `K_max` is the upper limit of the fit/integration range and `kB` is the Batchelor wavenumber. At `K_max_ratio = 0.5` the band holds 77% of the model gradient variance (Kraichnan, `q = 5.26`: 0.770 below `0.5 kB`; Batchelor 0.789), and half of it at `K_max_ratio = 0.30`: "most of the variance is extrapolated" is true only below about 0.30. What the sensor actually measured is less than that band fraction, because the FP07 response `|H|^2` attenuates the band's upper part and the correction restores it: with the default 10 ms single pole at ~1 m/s the full correction factor `V_total / V_resolved` is about 5.7 at `K_max_ratio = 0.5` (recomputed from the stored `kB`, `K_max` and speed of two VMP products, 2236 windows; its 1st percentile is 2.3, so the `<~ 2` of Section 8's list is met almost nowhere).

### Probe selection in `chiMean` / `chi_final`

Enforced by default (`perturb`: `chi.spectral_qc: true`; `rsi-tpw pipeline`: always): a probe enters the combined chi of a window only when its `fom` is in the band and enough of its spectrum is resolved,

```
1/1.15 <= fom <= 1.15     and     var_resolved >= 0.5     (Method 1: kB from the shear epsilon)
1/1.15 <= fom <= 1.15     and     K_max_ratio  >= 0.5     (Method 2: fitted kB)
```

The `fom` limit is `_CHI_FOM_LIMIT` in [`l4_chi.py`](../src/odas_tpw/chi/l4_chi.py). The resolution statistic and its minimum are configuration: `chi.spectral_qc_criterion` (`auto`, the default, picks by the method the chi product records; `var_resolved` or `k_max_ratio` forces one), `chi.var_resolved_min` (0.5; 0.3 is the looser option) and `chi.k_max_ratio_min` (0.5; 1.0 is the stricter option), in perturb's `chi:` block and, for `rsi-tpw pipeline`, in `[chi]` or as `--chi-qc-criterion` / `--var-resolved-min` / `--k-max-ratio-min`. `spectral_qc_criterion: k_max_ratio` is the selection every product had before 2026-12 and reproduces the values of a Method 1 product from then exactly (the files gain variables and attributes). A chi file that does not record its method keeps `k_max_ratio`, and says so.

The selection is soft: where no probe passes, all probes are kept, so no window loses its `chiMean`, and the window is marked (`chiQCFallback = 1` in perturb, `chi_qc_fallback` in rsi-tpw; perturb's `chiQCFallbackReason` records which limit no probe met, bit 2 being the resolution criterion that was applied). Per-probe `chi` is never altered. The marked windows do not feed `K_T` and `Gamma` unless `chi.mixing_use_qc_fallback: true`. The products record the criterion and the one limit that applied (`chi_spectral_qc_criterion`, `chi_spectral_qc_var_resolved_min` or `chi_spectral_qc_K_max_ratio_min`); a product without `chi_spectral_qc_criterion` was gated on `K_max_ratio`.

Under Method 1 `fom` is close to 1 by construction ([above](#figure-of-merit-fom)), so the limit that acts is the resolution one. There `kB` comes from the shear epsilon while `K_max` is capped by the FP07 band, so either statistic is an upper limit on epsilon: about 3e-8 W/kg at 1 m/s for `K_max_ratio >= 0.5`, about 1e-7 for `var_resolved >= 0.5`. The consequence for `K_T` and `Gamma` is in [mixing_efficiency.md](mixing_efficiency.md#k_t-and-gamma-are-conditioned-on-low-epsilon), and the reasons for the two defaults in [What the resolution criterion selects](#what-the-resolution-criterion-selects).

### Resolved-variance fraction (`var_resolved`)

Alongside the amplitude correction of Section 6/8, each window also stores `var_resolved` = `V_f`, the fraction of the model temperature-gradient variance that falls **within** the fit band `[K_min, K_max]` relative to the full spectrum:

```
V_f = integral_{K_min}^{K_max} S(k) dk / integral_0^inf S(k) dk
```

for the model (Batchelor/Kraichnan) gradient spectrum `S`, **without** the FP07 `|H|²` (unlike the amplitude correction — including `|H|²` here would double-count the sensor response). This is the chi-side analog of the Nasmyth resolved-variance fraction on the epsilon side. It is *not* used in the per-window chi estimate; it is consumed downstream by `mk_chi_mean`, which derates the dissipation length by `V_f^{3/4}` (Lueck 2022a eq (18)) to widen `chiLnSigma` where the spectrum is truncated at `K_max`. See [perturb/dissipation_length.md](perturb/dissipation_length.md) and [`chi.chi._batchelor_resolved_fraction`](../src/odas_tpw/chi/chi.py). Because the band uses the **same** `[K_min, K_max]` as the amplitude correction (not `[0, K_max]`), `V_f` can be < 1 even for a window fully resolved at `K_max`: the low-wavenumber bound is the lowest valid data wavenumber, bin `first_bin` or above (Method 1), or `k_l ≈ 0.04·kB·√(κ_T/ν)` (the Method-2 iterative fit). On the Method-2 ARCTERX SN479 spectra the median `V_f` was 0.84 (max 0.972).

### Sensor-weighted resolved fraction (`var_resolved_sensor`)

Beside `var_resolved` (`V_k` below) each probe and window stores the fraction of the model variance the estimate actually integrated, with the FP07 response in the band integral:

```
V_s = integral_{K_min}^{K_max} S(k) |H(k)|^2 dk / integral_0^inf S(k) dk  =  1 / (the variance correction applied)
```

so `chi = 6 kappa_T x (noise-subtracted band variance) / V_s`, `V_s <= V_k`, and `V_k / V_s` is the FP07 part of the correction; with a flat response the two are equal. `|H|^2` is the model response at the configured time constant; a measured response correction (`fp07_response`, `fp07_slow_response`) is divided out of the data beforehand and is not in it. [`chi.chi._sensor_resolved_fraction`](../src/odas_tpw/chi/chi.py). **It is reported, not gated** (next section for why). It is on every chi product: perturb's and `rsi-tpw chi`'s per-probe files and `rsi-tpw pipeline`'s `L4_chi_*.nc`, which now carries `var_resolved` too.

### What the resolution criterion selects

The defaults follow a study of the gate made for this change (2026-12): a Monte Carlo of model-consistent two-probe windows through the package's estimators, and the stored per-window products of one VMP campaign (ARCTERX 2025 Interior, 349 files of 13 recordings, 49,145 chi windows, Method 1) and one glider deployment (osu685, 797 files, 871,174 windows, Method 2). Its numbers:

- **Method 1 is unbiased at every resolved fraction when the response model is right.** With the time constant the spectra were drawn with, mean chi / truth is 1.00-1.01 down to `V_k` = 0.1. A resolution gate therefore does not protect against estimator bias; it limits how much of the answer the model supplies.
- **A time-constant error is not something the gate controls.** With tau x0.8 the mean chi / truth is 1.20 at `V_k` 0.9-1 and 1.31 at 0.1-0.2 (+20 to +31%); with tau x1.2 it is 0.85 and 0.80 (-15 to -20%) (the study's `REPORT.md`, bias table; its summary line rounds this to "17-25%"). Most of the error is there in the best-resolved windows and it grows only modestly as the fraction falls. This is why `var_resolved_sensor` is not gated: a `V_s` minimum would remove windows without removing the error. Nor could it be set at a familiar value: `V_s >= 0.7` occurs in none of 98,290 VMP and 1.74 million glider probe-windows (median `V_s` 0.27 on the VMP, 0.52-0.56 on the glider).
- **`K_max_ratio >= 0.5` under Method 1 is stricter than what it was meant to say.** At 0.5 the band holds 77% of the model variance, so the old gate was `V_k` of roughly 0.77 or more. `var_resolved >= 0.5` asks that half the model variance be inside the band, the level of the published resolved-fraction criteria (0.5-0.6). On the VMP set it raises the windows carrying a `K_T` from 33,559 to 41,720 of 49,145 (45,948 at 0.3), and the highest half-decade of epsilon in which at least half the windows are eligible from 3.2e-8 to 1e-7 W/kg (1e-6 at 0.3); in the Monte Carlo at VMP speed, from 1.8e-8 to 1.8e-7 (at least 1e-6 at 0.3, where the grid ends).
- **Method 2 keeps `K_max_ratio`.** There `kB` is fitted, and the fit's failure is a `kB` that comes out too low, with the model peak above about 0.35 `K_max`: such a window has a large `V_k` by construction, so a `V_k` gate passes exactly the windows it should stop. On the glider set the `K_max_ratio >= 0.5` gate admits 96% of windows with a predicted bias of 1-2% (robust scatter 0.16 in ln chi), and the low-`kB` failure is about 1% of them. At glider speeds `V_k` at the fitted `kB` also has an upper cap set by the band's low edge `K_min` ([below](#the-low-wavenumber-cap-on-var_resolved)), so a `V_k` minimum removes quiet water (0.80 eligible at 0.7, 0.37 at 0.9). `k_max_ratio_min: 1.0` is the stricter option; on that deployment it costs 14.5 points of coverage and 26% of the mean `K_T`.

What the Method 1 default does not do: it does not remove the epsilon ceiling on `K_T` and `Gamma` (it moves it), and the windows it admits carry more model-supplied variance, so their chi leans harder on the time constant (the +20 to +31% and -15 to -20% above).

#### The low-wavenumber cap on `var_resolved`

`var_resolved` is the model variance between `K_min` and `K_max` over the whole, and `K_min` is the lowest usable bin (`first_bin`, default 2: `2 fs / (n_fft W)`, 4 cpm at 1 m/s with `fft_length` 256, 6.7 cpm at 0.3 m/s with 512, 10 cpm at 0.2 m/s). The Kraichnan gradient spectrum peaks at 0.178 `kB`. When `kB` is small enough that the peak sits at or below `K_min`, the variance below the band is lost to `V_k` however far `K_max` reaches: **the band's low edge puts an upper cap on `var_resolved`**, and at low epsilon that cap is below 0.5. `K_max_ratio` does not see it. So under Method 1 the default `var_resolved >= 0.5` withholds the QUIETEST windows of a slow platform from `K_T` and `Gamma`, which the `K_max_ratio >= 0.5` gate kept. This is a second, low-epsilon edge of the gate, beside the high-epsilon ceiling.

Where it acts:

- **Noise-free Kraichnan spectra through `_chi_from_epsilon` (signed)**, chi 1e-9 K^2/s: at 0.3 m/s, `fft_length` 512, epsilon 3e-12 W/kg: chi / truth 1.047, `K_max/kB` 2.56, `V_k` 0.351 (passes `K_max_ratio`, fails `var_resolved`); at 1e-11 `V_k` is 0.512. At 0.2 m/s, `fft_length` 512, epsilon 3e-11: `V_k` 0.443 (0.597 at 1e-10). At 1 m/s, `fft_length` 256, epsilon 1e-12: `V_k` 0.478 (0.617 at 3e-12). So the edge is near 1e-11 W/kg at 0.3 m/s, a few 1e-11 at 0.2 m/s, and near 1e-12 at 1 m/s, where a VMP seldom measures.
- **This repository's glider fixture** (`tests/data/MR_SL685_climb.p`, osu685, perturb Method 1, EM speed ~0.5 m/s, `fft_length` 512, 74 chi windows): under the default 6 windows lose their QC pass, none under `K_max_ratio >= 0.5`. They are exactly the six lowest epsilon (4.7e-13 to 1.3e-12 W/kg), with `K_max/kB` 1.98-2.55 and `V_k` 0.38-0.50; the next window up has `V_k` 0.53. A test pins them.
- **The whole osu685 deployment, Method 1 recomputed with the sh1-excluded epsilon** (the study's `glider_redo/GLIDER_REDO.md`, sections 3, 4.5 and 5; 797 files): in the 1e-12 decade of epsilon the real `V_k` has median 0.63 and maximum 0.785, and `V_k >= 0.5` keeps 98.6% of windows there (4% under `V_k >= 0.7`): "safe on this glider with little margin at the lowest epsilon", in the study's words. Where epsilon is credible (<= 1e-6) it keeps >= 96% of windows in every half-decade from 1e-12 up. Coverage of clean windows is 0.805 (0.801-0.808) for Method 1 with `V_k >= 0.5` against 0.961 for Method 2 with its gate (n = 805,081); most of that difference is shear epsilon missing in quiet water (it exists in 81.0% of clean windows), not the gate.
- **The estimate is not biased there.** In the study's matched Monte Carlo at 0.3 m/s `V_k` is 0.25-0.55 at true epsilon 1e-12 to 1e-11 and chi / truth is 0.97-1.07 in those cells. The windows are withheld for a geometric reason, not because their chi is wrong.

To keep them: `chi.var_resolved_min: 0.3` (which also raises the high-epsilon ceiling), or `chi.spectral_qc_criterion: k_max_ratio` (the gate of before 2026-12, with its lower ceiling). The fixture and the deployment differ in how often the cap bites (6 of 74 windows in one quiet climb; 1.4% of the deployment's 1e-12 decade), so check `chiQCFallback` against epsilon on a slow platform before reading a `K_T` statistic of its quiet water.


### FP07 validity caveat

As noted in Section 8, [Peterson & Fer (2014)](https://doi.org/10.1016/j.mio.2014.05.002) recommend trusting FP07-derived estimates only for `epsilon <= ~2e-7 W/kg`; at higher dissipation rates the Batchelor rolloff moves beyond the sensor's resolved bandwidth (low `K_max_ratio`).


## 10. Spectral Processing Details

### Welch's method

Temperature gradient spectra are computed using [`csd_odas`](../src/odas_tpw/scor160/spectral.py) (ported from ODAS `csd_odas.m`):

- Window: Hann (cosine) window normalized to RMS = 1
- Overlap: 50% (default `fft_length // 2`)
- Detrending: linear
- Normalization: one-sided power spectral density in `[units^2 / Hz]`

### Lowest usable bin (`first_bin`)

No chi estimate uses a bin below `first_bin` (default **2**, counting DC as bin 0): not the detection gate, the band, the MLE likelihood, the chi integral, `K_min` of the variance correction, `fom`, `mad_shape`, `var_resolved`, `K_max_ratio`, or the S/N running mean that weights an `fp07_response` factor, on Method 1 and both Method-2 fits ([`chi.py: FIRST_BIN, _usable_bins`](../src/odas_tpw/chi/chi.py)). The spectra themselves are stored whole. The reason is the per-segment linear detrend: a straight line is not orthogonal to bin 1's one-cycle sinusoid, so the detrend removes part of bin 1's own variance, while leakage from neighboring bins adds some back. What bin 1 reads therefore depends on the spectral *slope* around it as much as on its level. Through `csd_matrix_batch` (as the chi path calls it, `fft_length` 512; one synthetic record of 2^21 samples per row, about ±0.02 Monte-Carlo error per bin), `ln(estimate / truth)` is:

| spectrum near bin 1 | bin 1 | bins 2-8 |
|---|---|---|
| flat | -0.33 | within 0.02 |
| rising as `k` | +0.22 | within 0.01 |
| falling as `1/k` | -0.59 | +0.07 at bin 2, then within 0.04 |
| falling as `1/k`, no detrend | +0.57 | +0.10 at bin 2, then within 0.04 |

At real window geometry (60-63 windows per FFT length drawn from 18 VMP and glider sets, with a `1/k` low-wavenumber term added), bin 1 is low by a median `ln` 0.36, 0.38 and 0.31 at `fft_length` 256, 512 and 1024, and bins 2-8 are within 3%; with the Kraichnan spectrum and noise alone it is 2-5% low ([issue #191](https://github.com/mousebrains/turbulence/issues/191), step 2). So bin 1 is not an estimate of the spectrum at its own wavenumber, and real temperature-gradient spectra carry low-wavenumber variance (the same issue). On synthetic spectra of that kind, at `fft_length` 256, the bin-1 error moved chi by `ln` -0.032 (Method 1), +0.034 (iterative) and -0.017 (MLE) relative to chi computed from the exact spectrum by the same estimator; from bin 2 up by at most 0.001 ([`tests/test_chi_first_bin.py`](../tests/test_chi_first_bin.py)).

On real data the change is mostly something else: the `[bin 1, bin 2]` interval sits where the low-wavenumber excess of issue #191 is largest, so dropping bin 1 removes that interval's observed variance while the variance correction restores only the model's share of it. With perturb and each campaign's configuration on 2 files per set, the interval held a median 29% of the observed band variance on SUNRISE 2022 PointSur against about 1% of the Kraichnan model's, and Method-1 chi fell by a median `ln` 0.30 there; 0.17 on SUNRISE 2019, 0.09 on CASPER-West, 0.02 on Taiwan 2017 and 0.01 on ARCTERX-2025 Interior. A Method-2 glider fit (Taiwan 2017 MicroRider) moved `kB` and chi up by a median `ln` 0.01, measured through an iterative fit that is ill-conditioned there (half its windows end unconverged; CHANGELOG has the full table).

The epsilon (shear) path is unchanged: its variance integral starts at DC, and its inertial-subrange fit and QC at bin 1, on spectra detrended the same way. Whether bin 1 matters there is not measured.

`chi.first_bin` (perturb and `rsi-tpw`; `chi_first_bin` in `run_pipeline`) changes it; `1` reproduces a product made before bin 1 was dropped, bit for bit. It must leave at least 3 bins up to Nyquist (checked at load against an explicit `fft_length`, and when chi runs); a window with too few bins from `first_bin` up to the anti-alias limit warns naming `first_bin`. A value other than 1 is recorded in the chi file's `first_bin` attribute and hashed into the chi stage signature; at 1 the key is left out of both, as before it existed (the written `config.yaml` keeps it).

### Noise subtraction and the band (`noise_subtraction`)

Until [issue #284](https://github.com/mousebrains/turbulence/issues/284) every chi path integrated `max(Phi_obs - Phi_noise, 0)` over the span of the bins **of the same window** that exceeded `2 * Phi_noise`. Both choices select on the window's own upward fluctuations: a bin that fluctuates below the noise is set to zero while one that fluctuates above keeps its excess, and the band reaches out to whichever far bin happened to come out high. chi therefore read high wherever noise mattered. On spectra drawn from the model the estimator assumes (Kraichnan x FP07 + the noise model, 9.5 degrees of freedom, n = 1000-2000 per cell), the mean of `chi_hat / chi` over detected windows was:

| true chi [K^2/s] | glider, Method 2, 0.3-0.4 m/s, fft 512 | VMP, Method 1, 0.7 m/s, fft 256 | VMP, 1.05 m/s |
|---|---|---|---|
| 3e-10 | 1.06-1.30 | 1.02-1.04 | 1.00-1.02 |
| 1e-10 | 1.19-2.2 | 1.05-1.15 | 1.02-1.09 |
| 3e-11 | 1.8-5.0 | 1.16-1.51 | 1.06-1.30 |

(ranges over epsilon 1e-10 to 1e-8 W/kg for the glider, to 1e-7 for the VMP; cells with more than half the windows detected). About half was the clip and the rest the band.

`noise_subtraction: signed` (the default) subtracts the noise with its sign and takes the band from the model ([Section 6](#6-method-1-chi-from-known-epsilon), Steps 5-6; [`chi.py: _signed_amplitude`](../src/odas_tpw/chi/chi.py)). Why the band is chosen from the matched-filter amplitude `chi_0`: a band that depends on the data can still bias a signed integral (a band iterated to a fixed point on its own integral read 5-10% low in the weakest cells of a 300-draw trial), but `chi_0` is the minimum-variance linear estimate, and such an estimate is uncorrelated with the difference between itself and any other unbiased estimate, so to first order the band integral's error does not depend on which band `chi_0` picked. Near the floor its weights `B/N^2` do not depend on the data at all. The reported chi is still the variance integral, which uses the model only for the unresolved part; `chi_0` itself, which weights every bin by the model's shape, is not reported.

The band's edge, model signal = one quarter of the noise, does not affect the bias (edges from 0.1 to 1 all gave 1.00). It is within 2% of the smallest rms error of the edges tried in every cell, and keeps the sensitivity to the noise model small: with the true noise 20% above the model, chi reads 1.131 +- 0.005 at chi = 1e-11 and 1.033 +- 0.003 at 1e-10 (glider, 0.4 m/s, epsilon 1e-8, Method 1, n = 2000; the review's Monte Carlo), i.e. a noise model wrong by x% moves chi by about 0.65 x% at 1e-11 and 0.2 x% at 1e-10 there, and by half that at epsilon 1e-9 (1.062 and 1.014).

What it achieves, same Monte Carlo:

- **Given kB (Method 1, or the amplitude step of Method 2 at the true kB)**, the estimate with no gate applied has mean `chi_hat / chi` = 0.991 to 1.008 in every cell where more than half the windows are detected (118 cells, four geometries, n = 2000, standard error 0.3-1%), and mean 0 for a window of noise (16 cells, every |mean| below 3e-14 K^2/s). Its rms error is never larger than the clipped estimator's, and equal to it from chi = 1e-9 up, where the two means agree to 1% on a VMP.
- **Through the real spectral estimator** (time series through `process_l3_chi`: cosine window, 50% overlap, linear detrend, Goodman against two accelerometers; n = 1200 windows per cell): 0.96 to 1.00 ungated, against 1.14-1.95 clipped at chi = 1e-11 to 3e-11 on a VMP at 0.7 m/s. The 1-2% deficit is the spectral estimate itself (it reads 0.989 of its target with Goodman on) and is there at every chi, in both estimators.
- **Method 2** inherits the bias of its `kB` fit, which this change does not touch: the likelihood still sums over the bins above `2 * Phi_noise`, and the fitted `kB` reads 1.05-1.15 times the truth at chi = 3e-11 to 1e-10 (it read 1.2-2.9 times when the chi fed to it was biased). How close Method-2 chi then comes depends on the geometry, on the degrees of freedom and on where `kB` sits against `K_AA`; it is NOT "within 7%" in general. The table is the mean of `chi_hat / chi` over detected windows for the iterative fit, signed (clipped in parentheses), from the draws of an independent review of this change (model-consistent spectra, 9.5 degrees of freedom, n = 4000 probe-windows per cell, standard error 0.002-0.006; every cell at least 99.7% detected):

  | geometry | epsilon [W/kg] | `kB` / `K_AA` [cpm] | chi 3e-11 | 1e-10 | 3e-10 | 1e-9 | 1e-8 |
  |---|---|---|---|---|---|---|---|
  | glider, 0.4 m/s, fft 512 | 1e-10 | 41 / 220 | 1.03 (1.93) | 1.01 (1.18) | 1.01 (1.06) | 1.00 (1.02) | 1.00 (1.00) |
  | | 1e-9 | 72 / 220 | 1.06 (2.98) | 1.06 (1.40) | 1.04 (1.11) | 1.03 (1.04) | 1.01 (1.01) |
  | | 1e-8 | 129 / 220 | 0.94 (5.03) | 0.96 (1.55) | 1.02 (1.12) | 1.06 (1.04) | 1.04 (1.00) |
  | | 1e-7 | 229 / 220 | 0.67 (15.1) | 0.65 (1.84) | 0.72 (0.99) | 0.84 (0.87) | 1.03 (1.00) |
  | VMP, 0.7 m/s, fft 256 | 1e-10 | 41 / 126 | 1.04 (1.27) | 1.03 (1.07) | 1.01 (1.03) | 1.01 (1.01) | 1.00 (1.00) |
  | | 1e-9 | 72 / 126 | 1.03 (1.43) | 1.05 (1.14) | 1.06 (1.08) | 1.04 (1.05) | 1.02 (1.02) |
  | | 1e-8 | 129 / 126 | 0.74 (1.46) | 0.83 (0.99) | 0.93 (0.97) | 1.01 (1.01) | 1.06 (1.02) |
  | | 1e-7 | 229 / 126 | 0.40 (2.14) | 0.46 (0.75) | 0.55 (0.63) | 0.68 (0.65) | 0.91 (0.86) |

  So: 0.94-1.07 on a glider from chi = 3e-11 to 1e-8 with `kB` well below `K_AA` (epsilon 1e-10 to 1e-8), which is the "within 7%"; but with `kB` at or beyond `K_AA` the fitted `kB` reads low and takes chi with it, 0.74-0.93 on a VMP at epsilon 1e-8 and 0.40-0.91 at 1e-7. There the signed estimate is FURTHER from the truth than the clipped one was at chi = 1e-10 and 3e-10 on a VMP at epsilon 1e-8 (0.83 and 0.93 against 0.99 and 0.97): the clipped estimator's high bias offset the low `kB`. Fewer degrees of freedom raise it: on a glider at epsilon 1e-9 the review found 1.12, 1.09 and 1.04 at chi = 3e-11, 1e-10 and 1e-9 with 5.7 degrees of freedom and 1.22, 1.13 and 1.07 with 3.8 (n = 2000, 71-100% detected), against 1.06, 1.06, 1.03 at 9.5. The rms error of Method-2 chi is larger signed than clipped in 12 of the 56 cells of that Monte Carlo by the review's count (14 by the rms of `chi_hat / chi - 1` over detected windows on the same draws), all at chi >= 1e-9 or with `kB` at or beyond `K_AA`, by 0.01-0.04 on the glider and by up to 0.10 on the VMP at epsilon 1e-7 (0.55 against 0.45 at chi = 1e-10); in the other cells it is equal or smaller, by factors of 1.7 to 3000 at chi <= 1e-10 on a glider. At chi = 1e-11 the mean is 1.05-1.25 where most windows are detected, against 5-12 before.

**What is left near the floor is censoring, not the estimator.** A window is reported only if it passes the detection gate (Step 4), and the gate passes the windows whose noise came out high. The mean over DETECTED windows of an unbiased estimate is therefore high where not all are detected: 1.00-1.02 with 85% or more detected, 1.05-1.2 near 50%, 1.2-1.6 at 15-30% (Method 1; the clipped estimator read 3-6 at 50%). The `K_max_ratio >= 0.5` QC acts the same way now that `K_max` follows `chi_0`: where only 15-65% of detected windows pass it, the passing ones average 1.1-1.3. So for a mean over a depth bin or a chi class, carry the fraction of windows detected (and passing QC) with it, and treat a bin where that fraction is well below 1 as an upper limit, not a measurement. An unbiased mean there needs the non-detections included at their signed values, zero and negative ones too; the products do not store those yet.

#### What the `K_max_ratio` floor selects

This section describes the `k_max_ratio` criterion: Method 2's default, and Method 1's before 2026-12 (`chi.spectral_qc_criterion: k_max_ratio`). The Method 1 default is now `var_resolved >= 0.5` ([What the resolution criterion selects](#what-the-resolution-criterion-selects)); it cuts on chi at a given epsilon in the same way, since `var_resolved` is computed over the same model-set band, at a higher epsilon. The eligibility tables below were measured under `K_max_ratio >= 0.5` and have not been repeated under `var_resolved`.

`K_T`, `Gamma` and the two-probe `chiMean` / `chi_final` prefer probes with `fom` inside [1/1.15, 1.15] and `K_max_ratio = K_max / kB >= 0.5`, and a window where no probe passes is kept out of `K_T` and `Gamma` (`chiQCFallback`, [Section 9](#9-quality-control-metrics)). The floor's value and that rule are unchanged, but what it measures is not. Under `clipped`, `K_max` was the last bin of the window that came out above `2 * Phi_noise`, so one high bin far out could carry a weak window over the floor. Under `signed`, `K_max` is where the model signal at the window's own amplitude falls to a quarter of the noise, so `K_max / kB` is a function of chi relative to epsilon (through `kB`), speed and the noise level. **The floor is now a cut on chi at a given epsilon, and it removes low-chi windows at moderate-to-high epsilon from `K_T` and `Gamma`, nearly all of them at once.** Under Method 1 nothing else can admit them: `fom` is 1 by construction.

On model-consistent spectra (the review's draws, 2000 two-probe windows per cell, 9.5 degrees of freedom), the percentage of windows eligible for `K_T` / `Gamma` under Method 1, clipped -> signed:

| geometry | epsilon [W/kg] (`kB` [cpm]) | chi 1e-11 | 3e-11 | 1e-10 | 3e-10 | 1e-9 | 1e-8 |
|---|---|---|---|---|---|---|---|
| glider, 0.4 m/s, fft 512 (`K_AA` 220) | 1e-10 (41) | 80 -> 100 | 96 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 |
| | 1e-9 (72) | 79 -> 100 | 95 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 |
| | 1e-8 (129) | 70 -> 0 | 86 -> 0.4 | 100 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 |
| | 1e-7 (229) | 47 -> 0 | 68 -> 0 | 88 -> 0 | 96 -> 0 | 99 -> 100 | 100 -> 100 |
| VMP, 0.7 m/s, fft 256 (`K_AA` 126) | 1e-10 (41) | 96 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 |
| | 1e-9 (72) | 83 -> 93 | 97 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 | 100 -> 100 |
| | 1e-8 (129) | 58 -> 0 | 74 -> 0 | 86 -> 17 | 97 -> 100 | 100 -> 100 | 100 -> 100 |
| | 1e-7 (229) | 11 -> 0 | 19 -> 0 | 29 -> 0 | 36 -> 0 | 50 -> 0 | 100 -> 100 |

Under Method 2 the fitted `kB` follows the data and the edge is softer (glider, epsilon 1e-8: 25 -> 9, 80 -> 74, 100 -> 100 at chi = 1e-11, 3e-11, 1e-10; epsilon 1e-7: 18 -> 2 and 93 -> 33 at 3e-11 and 1e-10).

On real data it is there in the same cells, but those cells hold few windows in the two sets measured, so the totals barely move. Method: every chi window's stored spectra, through the production L4 loop (`process_l4_chi_fit` / `process_l4_chi_epsilon`), `mk_chi_mean` with the production limits, and perturb's fallback exclusion and `mixing_coefficients` with the product's own `N2`, `dTdz` and paired epsilon, once per mode. The clipped pass reproduces the stored per-probe chi (ratio 1.0000, 0.5-99.5% within 0.9997-1.0001), `chiQCFallback` (all but 1 of 134,261 windows) and the stored `K_T` and `Gamma` (glider: identical; VMP: the same windows finite but for 1 of 33,775). "Eligible" is a finite `chiMean` not marked `chiQCFallback`; the intervals are 16-84% of a bootstrap over files.

| set (products of 92938ae) | windows | eligible, clipped | eligible, signed | change [points] |
|---|---|---|---|---|
| ARCTERX-2025 Interior VMP, SN142 + SN194, Method 1, all 349 profiles | 49,145 | 69.4% | 68.8% | -0.6 [-0.7, -0.4] |
| ARCTERX-2025 glider osu685 (MR SN435), Method 2 as processed, every 10th of 797 chi files (80) | 85,116 | 87.9% | 95.1% | +7.2 [+6.9, +7.5] |

Percent eligible, clipped -> signed, by decade of the paired shear epsilon and of the signed `chiMean` (n = windows with a finite signed `chiMean` in the cell; cells under 50 windows omitted):

| set | epsilon [W/kg] | chi < 1e-11 | 1e-11 to 1e-10 | 1e-10 to 1e-9 | 1e-9 to 1e-8 | >= 1e-8 |
|---|---|---|---|---|---|---|
| VMP, Method 1 | 1e-10 to 1e-9 | 95 -> 24 (322) | 98 -> 98 (1,980) | 100 -> 100 (4,746) | 100 -> 100 (2,967) | 100 -> 100 (248) |
| | 1e-9 to 1e-8 | 90 -> 0 (82) | 93 -> 69 (916) | 98 -> 99 (4,612) | 100 -> 100 (8,841) | 100 -> 100 (5,703) |
| | 1e-8 to 1e-7 | | 23 -> 0 (125) | 20 -> 24 (1,298) | 33 -> 37 (3,308) | 47 -> 47 (5,513) |
| | >= 1e-7 | | | 0 -> 0 (458) | 0 -> 0 (2,228) | 0 -> 0 (5,783) |
| glider, Method 2 (as processed) | < 1e-10 | 78 -> 85 (2,446) | 95 -> 96 (10,057) | 99 -> 100 (12,762) | 100 -> 100 (4,683) | 100 -> 100 (433) |
| | 1e-10 to 1e-9 | 77 -> 86 (1,209) | 94 -> 95 (4,878) | 99 -> 99 (7,695) | 100 -> 100 (8,188) | 100 -> 100 (3,569) |
| | 1e-9 to 1e-8 | 76 -> 80 (489) | 92 -> 91 (1,883) | 98 -> 96 (2,786) | 100 -> 100 (3,662) | 99 -> 100 (4,445) |
| | 1e-8 to 1e-7 | 85 -> 77 (142) | 88 -> 87 (486) | 97 -> 91 (817) | 100 -> 100 (1,088) | 99 -> 100 (1,860) |
| | 1e-7 to 1e-6 | | 96 -> 97 (104) | 95 -> 96 (105) | 95 -> 95 (197) | 98 -> 99 (460) |

(The clipped percentage of a cell is over the windows of the cell with a finite clipped `chiMean`, which under Method 2 are fewer: 3,899 of the glider's newly eligible windows had no clipped detection. The VMP's 0% at epsilon >= 1e-7 is not new: at its 0.94-1.16 m/s (5-95% of windows) `K_AA` is 76-94 cpm, below `kB / 2`, so no band can reach the floor under either mode.)

What the totals did, among eligible windows, signed over clipped: VMP `chiMean` mean 1.007 [1.006, 1.009] and median 1.021 [1.018, 1.029], `K_T` mean 1.017 [1.000, 1.034] and median 0.993 [0.987, 0.997], `Gamma` mean 0.998 and median 0.997 (n = 33,559 `K_T`, 32,313 `Gamma`); the median rises because low-chi windows left the set. Glider as processed: `chiMean` mean 0.926 [0.915, 0.937] and median 0.571 [0.557, 0.585], `K_T` mean 0.912 and median 0.550 [0.536, 0.567], `Gamma` mean 0.830 [0.823, 0.837] and median 0.626 [0.610, 0.640] (n = 75,056 and 55,374). That is the estimator, not the floor: over the 74,800 windows eligible in both modes the median `chiMean` is 0.745 of the clipped one, and the rest is the 6,161 newly eligible windows, which are low.

The glider set is the deployment's product with both shear probes. One of them (sh1) is faulty in 420 of its 797 files, so that product's paired shear epsilon is wrong there (a median 2.8x high in those files, per a later check against the product that excludes the probe). The glider's `chiMean` and `K_T` come from Method 2 and do not use epsilon, so their numbers above stand. Its epsilon axis in the table and its `Gamma` do use it: read the glider rows of the table as binned by an unreliable epsilon, and the glider `Gamma` ratio as not established (the same epsilon divides both modes, so the ratio is probably little affected, but it was not re-measured). A Method 1 recomputation of this glider set, which took `kB` from that epsilon, was withdrawn for the same reason.

Not measured: a glider deployment actually processed with Method 1, any campaign other than ARCTERX-2025, and the binned and combo products. The measurement reuses each product's stored spectra and stratification, with `kappa_T` from the window temperature alone, and does not rerun the `.p` files. A deployment with more low-chi water at epsilon above 1e-8 than these two would lose a larger share (a weakly stratified, energetic layer is the likely case; that is a conjecture, not a measurement). Until the floor is revisited, read a `K_T` or `Gamma` average as conditioned on chi being large enough for its epsilon: carry the eligible fraction with it, and at Method-1 epsilon above ~1e-8 W/kg expect little or no `K_T` below chi of ~1e-10 (VMP) or ~3e-11 (glider), and a higher threshold at higher epsilon.

A `noise_subtraction: signed` estimate is only as good as the noise model: the old band hid a noise model that is too low (it integrated the excess as chi over a band several `kB` wide), the new one mostly excludes it. On ten ARCTERX-2025 glider files the observed spectrum sits 1.2-1.3 times the noise model from 2 to 14 `kB` in every chi class.

`chi.noise_subtraction` (perturb and `rsi-tpw`; `chi_noise_subtraction` in `run_pipeline`) selects it; `clipped` reproduces a product made before the change, bit for bit (with `first_bin: 1` for one from before that key, too). `signed` is recorded in the chi file's `noise_subtraction` attribute and hashed; `clipped` is left out of both, so a product without the attribute was clipped (made before the change, or with `clipped`). The binned and combined products carry the same attribute, merged over their inputs: perturb's `chi_binned` and `chi_combo`, and the `rsi-tpw pipeline` L5 and L6 files, hold the inputs' common value, `mixed` where signed and clipped inputs (or an input that is already `mixed`) were aggregated, and no attribute where every input is clipped. perturb's profile `combo` holds no chi and carries none. The interactive viewers (`rsi-tpw ql`, `dl`) recompute chi from the `.p` file with the default, `signed`, whatever a product on disk was made with, and say so in the chi panel's title.

### Frequency to wavenumber conversion

```
Phi(k) = Phi(f) * W       [units^2/Hz * m/s = units^2/cpm]
k = f / W                 [cpm]
```

where `W` is the mean profiling speed for the dissipation window.

### First-difference correction

When the temperature gradient is obtained by first-differencing the deconvolved temperature signal (`T[n+1] - T[n]`), the resulting spectrum must be corrected for the frequency response of the first-difference operator:

```
C_FD(f) = ( pi*f / (f_s * sin(pi*f/f_s)) )^2       for f > 0
```

([`l3_chi.py: process_l3_chi`](../src/odas_tpw/chi/l3_chi.py), see the `fd_correction` array built around L254)

This correction approaches 1 at low frequencies and diverges at the Nyquist frequency. The corrected spectrum is:

```
Phi_corrected(k) = Phi_raw(k) * C_FD(f)
```

### Dissipation windows

The profile is divided into overlapping windows of length `diss_length` samples (default `4 * fft_length = 4096` samples at 512 Hz = 8 seconds of data). Adjacent windows overlap by `overlap` samples (default `diss_length // 2 = 2048`). Within each window:

- Mean pressure, temperature, speed, and time are computed
- Kinematic viscosity `nu` is computed from [`visc(T_mean, S, P_mean)`](../src/odas_tpw/scor160/ocean.py) when salinity is available (measured JAC C/T on the pipeline path, or user-supplied), falling back to `visc35(T_mean)` otherwise
- The spectral estimate uses `2 * (diss_length // fft_length) - 1` overlapping FFT segments
- Degrees of freedom: `d = 1.9 * num_ffts` (Nuttall 1971)


## 11. Constants and Parameters

### Physical constants

| Symbol | Value | Description | Source |
|--------|-------|-------------|--------|
| `kappa_T(T,S,P)` | `1.39e-7`–`1.51e-7 m^2/s` | Molecular thermal diffusivity of seawater, **per-window** temperature-dependent | [`scor160.ocean.kappa_T`](../src/odas_tpw/scor160/ocean.py); Sharqawy 2010 / Jamieson–Tudhope 1970 + gsw |
| `KAPPA_T` | `1.4e-7 m^2/s` | Fixed ~15 °C fallback default only (used when no per-window value is supplied) | Standard value |
| `q_B` | `3.7` | Batchelor universal constant | [Oakey 1982](https://doi.org/10.1175/1520-0485(1982)012%3C0256:DOTROD%3E2.0.CO;2) |
| `q_K` | `5.26` | Kraichnan universal constant | [Bogucki et al. 1997](https://doi.org/10.1017/S0022112097005727) |

> **Temperature-dependent `kappa_T` (audit 2026-07-01, fixed 2026-07-03).** The
> molecular thermal diffusivity `kappa_T = k/(ρ·c_p)` is temperature-dependent:
> ≈`1.39e-7` at −1 °C, ≈`1.45e-7` at 15 °C, ≈`1.50e-7` at 28 °C, ≈`1.51e-7` at
> 32 °C. It is now evaluated **per window** at the window-mean T/S/P (the same
> T/S/P already used for `ν`) in the L3 stage and threaded through every chi
> integration in `chi.py`/`l4_chi.py`. Because `chi = 6·kappa_T·∫…` and
> `epsilon_T = (2π·kB)⁴·ν·kappa_T²`, this removed a chi bias that ran from
> **≈ −1 % at −1 °C to ≈ +8 % at 32 °C** (epsilon_T twice that in log-space)
> against the old fixed `1.4e-7` — e.g. ARCTERX warm (~28 °C) surface chi rises
> ≈ +7 %. The fixed `KAPPA_T` constant survives only as the fallback default for
> the `chi.py` functions' `kappa_T=` argument. Verified in
> [`tests/test_audit_2026_07_robustness.py::TestChiKappaTemperatureDependence`](../tests/test_audit_2026_07_robustness.py).

### Default instrument parameters

| Symbol | Value | Description |
|--------|-------|-------------|
| `f_s` | `512 Hz` | Fast sampling rate |
| `f_AA` | `98 Hz` | Anti-aliasing filter cutoff (input). Chi integration uses the effective `0.9 * f_AA = 88.2 Hz`; the electronics-noise model uses a separate `110 Hz` Butterworth cutoff |
| `G_D` | `0.94 s` | Pre-emphasis differentiator gain |
| `G_1` | `6` | First-stage amplifier gain |
| `R_0` | `3000 Ohm` | Nominal thermistor resistance |
| `E_n` | `4e-9 V/sqrt(Hz)` | First-stage amplifier voltage noise |
| `f_c` | `18.7 Hz` | First-stage flicker noise knee |
| `E_n2` | `8e-9 V/sqrt(Hz)` | Second-stage amplifier voltage noise |
| `f_{c2}` | `42 Hz` | Second-stage flicker noise knee |
| `V_FS` | `4.096 V` | ADC full-scale voltage |
| `B` | `16` | ADC bits |
| `gamma` | `3` | RSI sampler excess noise factor |

### Default processing parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fft_length` | `1024` | FFT segment length [samples] |
| `diss_length` | `4096` | Dissipation window length (4 * fft_length) [samples] |
| `overlap` | `2048` | Window overlap (diss_length // 2) [samples] |
| `fp07_model` | `single_pole` | FP07 transfer function model |
| `spectrum_model` | `kraichnan` | Theoretical spectrum (batchelor or kraichnan) |
| `fit_method` | `iterative` | Method 2 fitting algorithm (mle or iterative) |
| `first_bin` | `2` | Lowest FFT bin any chi estimate uses, DC = bin 0 ([Section 10](#lowest-usable-bin-first_bin)) |
| `noise_subtraction` | `signed` | Noise subtracted with its sign over a model-set band, or `clipped` ([Section 10](#noise-subtraction-and-the-band-noise_subtraction)) |
| `goodman` | `True` | Goodman coherent noise removal using accelerometers |

These are the `rsi-tpw` defaults ([`rsi/chi_io.py`](../src/odas_tpw/rsi/chi_io.py), [`rsi/config.py`](../src/odas_tpw/rsi/config.py)). The `perturb` campaign pipeline uses different, duration-based defaults — `fft_sec = 1.0` for both chi and epsilon, resolved to samples at each instrument's sampling rate (512 samples on a 512-Hz VMP-250; numerically identical to the old 512-sample chi default at that rate), see [`perturb/config.py`](../src/odas_tpw/perturb/config.py) and [perturb/dissipation_length.md](perturb/dissipation_length.md).


## 12. References

### Batchelor spectrum and chi theory

- Batchelor, G.K., 1959: [Small-scale variation of convected quantities like temperature in turbulent fluid.](https://doi.org/10.1017/S002211205900009X) *J. Fluid Mech.*, **5**, 113-133.
- Kraichnan, R.H., 1968: [Small-scale structure of a scalar field convected by turbulence.](https://doi.org/10.1063/1.1692063) *Phys. Fluids*, **11**, 945-953.
- Dillon, T.M. and D.R. Caldwell, 1980: [The Batchelor spectrum and dissipation in the upper ocean.](https://doi.org/10.1029/JC085iC04p01910) *J. Geophys. Res.*, **85**, 1910-1916.
- Oakey, N.S., 1982: [Determination of the rate of dissipation of turbulent energy from simultaneous temperature and velocity shear microstructure measurements.](https://doi.org/10.1175/1520-0485(1982)012%3C0256:DOTROD%3E2.0.CO;2) *J. Phys. Oceanogr.*, **12**, 256-271.

### Chi estimation methods

- Ruddick, B., A. Anis, and K. Thompson, 2000: [Maximum likelihood spectral fitting: The Batchelor spectrum.](https://doi.org/10.1175/1520-0426(2000)017%3C1541:MLSFTB%3E2.0.CO;2) *J. Atmos. Oceanic Technol.*, **17**, 1541-1555.
- Peterson, A.K. and I. Fer, 2014: [Dissipation measurements using temperature microstructure from an underwater glider.](https://doi.org/10.1016/j.mio.2014.05.002) *Methods in Oceanography*, **10**, 44-69.
- Osborn, T.R. and C.S. Cox, 1972: [Oceanic fine structure.](https://doi.org/10.1080/03091927208236085) *Geophys. Fluid Dyn.*, **3**, 321-345.
- Gibson, C.H., R.R. Lyon, and I. Hirschsohn, 1970: [Reaction product fluctuations in a sphere wake.](https://doi.org/10.2514/3.6001) *AIAA J.*, **8**, 1859-1863.
- Luketina, D.A. and J. Imberger, 2001: [Determining turbulent kinetic energy dissipation from Batchelor curve fitting.](https://doi.org/10.1175/1520-0426(2001)018%3C0100:DTKEDF%3E2.0.CO;2) *J. Atmos. Oceanic Technol.*, **18**, 100-113.
- Steinbuck, J.V., M.T. Stacey, and S.G. Monismith, 2009: [An evaluation of chi_T estimation techniques: Implications for Batchelor fitting and epsilon.](https://doi.org/10.1175/2009JTECHO611.1) *J. Atmos. Oceanic Technol.*, **26**, 1652-1662.
- Ijichi, T. and L. St. Laurent, 2025: [Revisiting issues in estimating spectra of ocean temperature microstructure.](https://doi.org/10.1175/JTECH-D-24-0087.1) *J. Atmos. Oceanic Technol.*, **42**, 1137-1148.

### FP07 thermistor response

- Lueck, R.G., O. Hertzman, and T.R. Osborn, 1977: [The spectral response of thermistors.](https://doi.org/10.1016/0146-6291(77)90565-3) *Deep-Sea Res.*, **24**, 951-970.
- Gregg, M.C. and T.B. Meagher, 1980: [The dynamic response of glass rod thermistors.](https://doi.org/10.1029/JC085iC05p02779) *J. Geophys. Res.*, **85**, 2779-2786.
- Goto, Y., I. Yasuda, and M. Nagasawa, 2016: [Turbulence estimation using fast-response thermistors attached to a free-fall vertical microstructure profiler.](https://doi.org/10.1175/JTECH-D-15-0220.1) *J. Atmos. Oceanic Technol.*, **33**(10), 2065-2078.
- Vachon, P. and R.G. Lueck, 1984: A small combined temperature-conductivity probe. *Proceedings of the 1984 STD Conference and Workshop*, San Diego, Marine Technology Society.
- Hill, K.D., 1987: [Observations on the velocity scaling of thermistor dynamic response functions.](https://doi.org/10.1063/1.1139444) *Rev. Sci. Instrum.*, **58**, 1235-1238.
- Nash, J.D., T.B. Caldwell, M.J. Zelman, and J.N. Moum, 1999: [A thermocouple probe for high-speed temperature measurement in the ocean.](https://doi.org/10.1175/1520-0426(1999)016%3C1474:ATPFHS%3E2.0.CO;2) *J. Atmos. Oceanic Technol.*, **16**, 1474-1482.
- Goto, Y., I. Yasuda, and M. Nagasawa, 2018: [Comparison of turbulence intensity from CTD-attached and free-fall microstructure profilers.](https://doi.org/10.1175/JTECH-D-17-0069.1) *J. Atmos. Oceanic Technol.*, **35**, 147-162.
- Yasuda, I., and 11 coauthors, 2021: [Estimate of turbulent energy dissipation rate using free-fall and CTD-attached fast-response thermistors in weak ocean turbulence.](https://doi.org/10.1007/s10872-020-00574-2) *J. Oceanogr.*, **77**, 17-28.

### Noise model

- Rockland Scientific, [Technical Note 040](https://rocklandscientific.com/support/technical-notes/): Noise in Temperature Gradient Measurements.

### DNS and empirical validation

- Bogucki, D., J.A. Domaradzki, and P.K. Yeung, 1997: [Direct numerical simulations of passive scalars with Pr > 1 advected by turbulent flow.](https://doi.org/10.1017/S0022112097005727) *J. Fluid Mech.*, **343**, 111-130.
- Smyth, W.D., 1999: [Dissipation-range geometry and scalar spectra in sheared stratified turbulence.](https://doi.org/10.1017/S0022112099006734) *J. Fluid Mech.*, **401**, 209-242.
- Nash, J.D. and J.N. Moum, 2002: [Microstructure estimates of turbulent salinity flux and the dissipation spectrum of salinity.](https://doi.org/10.1175/1520-0485(2002)032%3C2312:MEOTSF%3E2.0.CO;2) *J. Phys. Oceanogr.*, **32**, 2312-2333.
- Antonia, R.A. and P. Orlandi, 2003: [On the Batchelor constant in decaying isotropic turbulence.](https://doi.org/10.1063/1.1577346) *Phys. Fluids*, **15**, 2084-2086.
- Sanchez, X., E. Roget, J. Planella, and F. Forcat, 2011: [Small-scale spectrum of a scalar field in water: The Batchelor and Kraichnan models.](https://doi.org/10.1175/JPO-D-11-025.1) *J. Phys. Oceanogr.*, **41**, 2155-2167.
- Bogucki, D., H. Luo, and J.A. Domaradzki, 2012: [Experimental evidence of the Kraichnan scalar spectrum at high Reynolds numbers.](https://doi.org/10.1175/JPO-D-11-0214.1) *J. Phys. Oceanogr.*, **42**, 1717-1728.

### Software

- Rockland Scientific [ODAS MATLAB Library](https://rocklandscientific.com/support/software/) (v4.5.1).
