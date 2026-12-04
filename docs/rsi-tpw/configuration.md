# Configuration Reference

Processing parameters can be set via a YAML configuration file, CLI flags, or both. The three-way merge order is:

```
defaults ← config file ← CLI flags
```

CLI flags always take precedence over the config file, which takes precedence over built-in defaults.

## Quick Start

Generate a template configuration file with all defaults:

```bash
rsi-tpw init                        # writes config.yaml in current directory
rsi-tpw init my_settings.yaml       # custom filename
rsi-tpw init --force config.yaml    # overwrite existing file
```

Use a configuration file:

```bash
rsi-tpw eps VMP/*.p -c config.yaml -o results/
rsi-tpw eps VMP/*.p -c config.yaml -o results/ --fft-length 512  # CLI overrides config
```

## Configuration Sections

The configuration file has four sections: `profiles`, `epsilon`, `chi`, and `stratification` (read by `rsi-tpw pipeline` only). Each parameter is optional — unset values fall back to defaults.

---

### `profiles` — Profile Detection

Controls how profiling segments are identified from pressure data.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `P_min` | float | `0.5` | Minimum pressure threshold [dbar]. Data below this pressure is excluded from profiles. |
| `W_min` | float | `null` | Minimum fall rate [dbar/s]. Segments with fall rate below this are not considered part of a profile. `null` = auto: 0.3 for a free-falling profiler, 0.05 for glide/horizontal platforms (a glider's vertical rate never reaches the VMP-tuned 0.3). |
| `direction` | string | `"auto"` | Profile direction: `"auto"`, `"up"`, `"down"`, `"glide"`, or `"horizontal"`. `"auto"` infers from the vehicle. |
| `vehicle` | string | `null` | Vehicle type override (e.g. `"slocum_glider"`, `"vmp"`). If `null`, the vehicle is read from the `.p` file. |
| `min_duration` | float | `7.0` | Minimum profile duration [seconds]. Profiles shorter than this are discarded. |

---

### `epsilon` — TKE Dissipation Rate

Controls computation of the turbulent kinetic energy dissipation rate (epsilon) from shear probe spectra.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fft_length` | int | `1024` | FFT segment length in samples. At 512 Hz sampling, 1024 samples = 2.0 s. Determines the spectral resolution (df = fs / fft_length). |
| `diss_length` | int | `null` | Dissipation estimate window length in samples. Each epsilon estimate uses this many samples. Default: `4 * fft_length`. |
| `overlap` | int | `null` | Overlap between successive dissipation windows in samples. Default: `diss_length // 2` (50% overlap). |
| `speed` | float | `null` | Fixed profiling speed [m/s]. If `null`, speed follows `speed_method`. Use a fixed value when pressure data is unreliable. Mutually exclusive with `speed_method: em`/`flight`. |
| `speed_method` | string | `null` | Through-water speed model: `null`/`"pressure"` = \|dP/dt\| (the historical default; correct for a free-falling profiler, biased for gliders); `"em"` = the `U_EM` flowmeter channel; `"flight"` = the inviscid glider flight model \|W\|/sin(\|pitch\|−aoa) from the inclinometers. An explicit `"pressure"` forces \|dP/dt\| even when the source carries a precomputed `speed_fast` channel; `null` prefers that channel. The resolved provenance is recorded in the products as `speed_source`. (The `hotel` speed method is perturb-only — its result arrives here as the precomputed `speed_fast` channel.) |
| `aoa_deg` | float | `3.0` | Angle of attack [deg] for `speed_method: flight`. |
| `direction` | string | `"auto"` | Profile direction: `"auto"`, `"up"`, `"down"`, `"glide"`, or `"horizontal"`. |
| `vehicle` | string | `null` | Vehicle type override (e.g. `"slocum_glider"`, `"vmp"`). If `null`, the vehicle is read from the `.p` file. |
| `W_min` | float | `null` | Profile-detection fall-rate floor [dbar/s]. `null` = auto (0.3 free-fall, 0.05 glide/horizontal). |
| `goodman` | bool | `true` | Enable Goodman coherent noise removal using accelerometer cross-spectra. Removes vibration-coherent contamination from shear spectra. Disable with `--no-goodman` on the CLI. |
| `f_AA` | float | `98.0` | Anti-aliasing filter cutoff frequency [Hz]. Spectral estimates above this frequency are excluded from variance integration. |
| `f_limit` | float | `null` | Upper frequency limit [Hz] for spectral integration. The limit used is the smaller of `f_limit` and `0.9 * f_AA`, so `null` means `0.9 * f_AA` (88.2 Hz at the default) and a value between that and `f_AA` changes nothing. Set lower to exclude high-frequency noise. |
| `fit_order` | int | `3` | Polynomial order for the log-log fit used to determine the upper integration limit in the Nasmyth spectrum fitting. |
| `hp_correction` | bool | `true` | Divide the shear spectra by the response of the high-pass filter (Lueck et al. 2024, Sec. 3.3.3). `false` reproduces products made before 2026-12. |
| `e10_model` | string | `lueck2024` | Model for the first estimate from the variance to 10 cpm: `lueck2024` (eq. 19, with the window's viscosity) or `odas` (one constant at every viscosity, before 2026-12). Decides which method a window is reported with. |
| `isr_margin` | float | `1.0` | The inertial-subrange fit is reported when the first estimate is at least `isr_margin` x 1.5e-5 W/kg. `1.6` before 2026-12. |
| `isr_log_bias_correction` | bool | `true` | Remove the log bias of the inertial-subrange fit, which otherwise reads low by 15% at 9.5 degrees of freedom. `false` is the ODAS fit. |
| `despike_thresh` | float | `8` | Spike detection threshold. Ratio of the instantaneous rectified high-pass signal to its smoothed envelope. Higher values are less aggressive. |
| `despike_smooth` | float | `0.5` | Low-pass cutoff frequency [Hz] for the spike detection envelope smoother. |
| `despike_half_width` | float | `0.04` | Shear spike removal half-width [s], in (0, 0.5]. The despiker replaces half of it before each detected spike and all of it after (as ODAS `despike.m`), so `0.04` (the ODAS default) replaces ~60 ms per spike (31 samples at 512 Hz) and `0.01` ~14 ms (7 samples). A narrow electrical pulse needs less than a probe strike: for a ~16 ms pulse injected at 20× the record rms into clean shear, `0.04` biased epsilon by −0.05 dex, `0.02` by −0.01 to −0.02 and `0.01` by +0.02 to +0.05 (median over windows; two pulse shapes and host files). No half-width helps a pulse below `despike_thresh`, which is never detected (see `record_locked_shear`). The accelerometers are not despiked. |
| `record_locked_shear` | bool | `false` | Subtract shear interference that sits at fixed sample positions in every `.p` data record (electrical pickup from the instrument's own data system), which Goodman cannot remove when the accelerometers are clean and the despiker misses below `despike_thresh`. Per profile and shear channel: the mean of the high-passed shear over the profile's quiet complete records (rms ≤ 3× the median, at least 60) decides **where** -- the samples departing from its median by ≥ 5 standard errors, grown through ≥ 2 and dilated 2 samples -- and each record's leave-one-out mean over the 16 records on either side decides **what** is subtracted there, because the interference drifts within a cast (several-fold, on the instrument it was built for); this repeats, up to 3 passes, while anything stays significant. Every other sample is left bit-identical; on clean shear nothing is corrected. A sample's place in its record comes from its index and the header's samples per record, never from time. Needs a `.p` file or a per-profile NetCDF written by `rsi-tpw prof` (which records the framing, as `rsi-tpw nc` files now do too); other sources raise. Each product records `record_locked_<channel>_records/_samples/_peak/_snr/_peak_range/_phase_power_ratio/_phase_power_ratio_loud` and `record_locked_comment`. What it cannot remove: a part that varies in shape from record to record (the phase power ratios, above 1, measure it -- those windows stay biased high), and a slow tail below significance at every sample, which still shows at the record's ~1 Hz fundamental. Every estimate is per profile, so the corrected samples follow the profile bounds (one cast, sh1/sh2: 365/80 samples per record here, 258/120 on perturb's top-trimmed profile). `rsi-tpw pipeline` refuses it. See `odas_tpw.rsi.record_locked`. |
| `salinity` | float \| `"measured"` | `null` | Salinity for computing kinematic viscosity via TEOS-10 (gsw): a fixed PSU value, or `"measured"` = per-sample practical salinity from the resolved conductivity/temperature channels and pressure (falls back to fixed S with a warning when no conductivity exists). If `null`, uses a simplified viscosity formula assuming S = 35. |
| `temperature` | string \| float | `"auto"` | Reference-temperature source for viscosity and `T_mean`. `"auto"` = first plausible of `T1`..`Tn`, `T`, `JAC_T` — implausible channels (railed, drifting, mostly non-finite) are skipped with a warning, and QC evaluates in-water samples (P > 0.5 dbar) when pressure is available; a channel name is honored even when it fails QC (with a warning); a number = constant reference temperature [°C] (ODAS `constant_temp` parity). Recorded in the products as `temperature_source`/`temperature_qc`. (ODAS divergence, deliberate: ODAS uses T1 with no plausibility check and silently substitutes 10 °C when temperature is missing; here a file with no plausible reference temperature errors instead of publishing wrong-viscosity products.) |
| `conductivity` | string | `"auto"` | Conductivity channel behind `salinity: "measured"`. `"auto"` = `JAC_C` when present (no error otherwise); an explicit name must exist as a slow channel. Recorded as `conductivity_source`. |

`hp_correction`, `e10_model`, `isr_margin` and `isr_log_bias_correction` are recorded as attributes of the same names on every dissipation file, with `HP_cut`; a file without them was made before 2026-12, with the "before 2026-12" values above. `rsi-tpw pipeline` does not take them: it runs on the defaults, refuses a config that sets any of them to another value (exit 2, naming the keys), and records the same attributes on its `L4_epsilon.nc` and `L4_chi_epsilon.nc` (not on `L5_binned.nc` or `L6_combined.nc`, which carry no upstream processing attributes).

---

### `chi` — Thermal Variance Dissipation Rate

Controls computation of the thermal variance dissipation rate (chi) from FP07 thermistor spectra.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fft_length` | int | `1024` | FFT segment length in samples. At 512 Hz, 1024 samples = 2.0 s. |
| `diss_length` | int | `null` | Dissipation estimate window length in samples. Default: `4 * fft_length`. |
| `overlap` | int | `null` | Overlap between successive dissipation windows in samples. Default: `diss_length // 2`. |
| `speed` | float | `null` | Fixed profiling speed [m/s]. If `null`, speed follows `speed_method`. Mutually exclusive with `speed_method: em`/`flight`. |
| `speed_method` | string | `null` | Through-water speed model (same semantics as the `epsilon` section). |
| `aoa_deg` | float | `3.0` | Angle of attack [deg] for `speed_method: flight`. |
| `direction` | string | `"auto"` | Profile direction: `"auto"`, `"up"`, `"down"`, `"glide"`, or `"horizontal"`. |
| `vehicle` | string | `null` | Vehicle type override (e.g. `"slocum_glider"`, `"vmp"`). If `null`, the vehicle is read from the `.p` file. |
| `W_min` | float | `null` | Profile-detection fall-rate floor [dbar/s]. `null` = auto (0.3 free-fall, 0.05 glide/horizontal). |
| `fp07_model` | string | `"single_pole"` | FP07 thermistor transfer function model. `"single_pole"`: Lueck et al. 1977. `"double_pole"`: Gregg & Meagher 1980 (accounts for thermal boundary layer). |
| `goodman` | bool | `true` | Enable Goodman coherent noise removal for temperature spectra. Disable with `--no-goodman` on the CLI. |
| `f_AA` | float | `98.0` | Anti-aliasing filter cutoff frequency [Hz]. |
| `fit_method` | string | `"iterative"` | Method 2 spectral fitting algorithm. `"iterative"`: an iterative variant of the chi-constrained MLE of Peterson & Fer (2014); the iteration and the lower integration limit are this package's ([chi_mathematics.md](../chi_mathematics.md#8-method-2b-iterative-integration)). `"mle"`: Maximum Likelihood Estimation (Ruddick et al. 2000). Only used when epsilon is not provided. |
| `spectrum_model` | string | `"kraichnan"` | Theoretical temperature gradient spectrum model. `"batchelor"`: Gaussian rolloff (Batchelor 1959). `"kraichnan"`: Exponential rolloff (Bogucki et al. 1997). |
| `first_bin` | int | `2` | Lowest FFT bin any chi estimate uses (DC = 0; must be >= 1). The per-segment linear detrend leaves bin 1 off the spectrum at its own wavenumber, ~30% low on the red spectra real data carry (issue #191; [chi_mathematics.md](../chi_mathematics.md#lowest-usable-bin-first_bin)). `1` reproduces a chi product made before bin 1 was dropped and keeps that run's output-directory hash; any other value is hashed and recorded in the chi file's `first_bin` attribute. Also honored by `rsi-tpw pipeline`. |
| `noise_subtraction` | str | `signed` | How the noise model is subtracted in the chi amplitude (issue #284; [chi_mathematics.md](../chi_mathematics.md#noise-subtraction-and-the-band-noise_subtraction)). `signed`: with its sign, over a band the model sets, so the estimate is unbiased near the noise floor and a window whose result is <= 0 is NaN. `clipped`: negative differences set to zero over the bins of each window above 2x noise, which reads high near the floor (1.2-2.2x at chi = 1e-10 K^2/s on a glider, 1.02-1.15x on a VMP); it reproduces a chi product made before the change and keeps that run's output-directory hash. `signed` is hashed and recorded in the chi file's `noise_subtraction` attribute; no attribute means clipped. Also honored by `rsi-tpw pipeline`, whose L4 chi, L5 and L6 files carry the attribute (L6: `mixed` if its profiles differ). Under `signed` the `K_max_ratio >= 0.5` gate on `K_T` / `Gamma` becomes a cut on chi at a given epsilon ([chi_mathematics.md](../chi_mathematics.md#what-the-k_max_ratio-floor-selects)). The viewers (`ql`, `dl`) always show `signed`. |
| `spectral_qc_criterion` | str | `auto` | **`rsi-tpw pipeline` only** (`rsi-tpw chi` writes per-probe chi and combines nothing, so the key is ignored there and left out of its output-directory hash). The resolution statistic that `chi_final`'s soft probe selection uses beside the `fom` band `[1/1.15, 1.15]`. `var_resolved`: the fraction of the model gradient variance inside the band, `>= var_resolved_min`. `k_max_ratio`: `K_max/kB >= k_max_ratio_min`. `auto`: `var_resolved` under Method 1 (kB from the shear epsilon), `k_max_ratio` under Method 2 (fitted kB). `k_max_ratio` reproduces a Method 1 `chi_final`, `K_T` and `Gamma` from before 2026-12 exactly (the files gain variables and attributes); Method 2 is unchanged by default. Why the two methods differ: [chi_mathematics.md](../chi_mathematics.md#what-the-resolution-criterion-selects). Recorded on `L4_chi_*.nc`, `L5_binned.nc` and `L6_combined.nc` as `chi_spectral_qc_criterion` with the limit that applied (`chi_spectral_qc_var_resolved_min` or `chi_spectral_qc_K_max_ratio_min`). L6 merges them with perturb's rule: `chi_spectral_qc_criterion = mixed` if its profiles' criteria differ, each limit as applied where it applied, a limit `mixed` only if profiles under the same criterion differ in it. An L5 file with chi and none of these attributes predates 2026-12, when the pipeline always applied the `fom` band with `K_max_ratio >= 0.5`, and merges as that statement; an L6 of such files alone carries no attribute. CLI: `--chi-qc-criterion`. |
| `var_resolved_min` | float | `0.5` | Minimum `var_resolved` under the `var_resolved` criterion (0 < value <= 1). `0.3` is the looser documented option. Inert under `k_max_ratio`. CLI: `--var-resolved-min`. |
| `k_max_ratio_min` | float | `0.5` | Minimum `K_max/kB` under the `k_max_ratio` criterion (> 0). `1.0` is the stricter documented option for Method 2. Inert under `var_resolved`. CLI: `--k-max-ratio-min`. |
| `salinity` | float \| `"measured"` | `null` | Salinity for computing kinematic viscosity: a fixed PSU value, or `"measured"` (see the `epsilon` section). If `null`, uses simplified S = 35 formula. |
| `temperature` | string \| float | `"auto"` | Reference-temperature source for viscosity/κ_T and `T_mean` (same semantics as the `epsilon` section). |
| `conductivity` | string | `"auto"` | Conductivity channel behind `salinity: "measured"` (same semantics as the `epsilon` section). |
| `fp07_response` | list of paths | `null` | Per-bead FP07 response corrections written by `fp07-pair fit` ([runbook](../fp07pair/runbook.md)); the CLI form is `--fp07-response FILE`, repeatable. `rsi-tpw chi` only: `rsi-tpw pipeline` refuses it. Left unset it is dropped from the output-directory hash. |
| `fp07_slow_response` | mapping | `null` | A bead's slow parallel response path, divided out of its spectra: keyed by bead serial, each entry `{beta, tau_s_ms, first, last}` (or a list of such spans) with a mandatory UTC span, as in the example block below. Calibrated temperature only; never with `fp07_response`; `rsi-tpw chi` only (`rsi-tpw pipeline` refuses it). See [the fp07-pair runbook](../fp07pair/runbook.md) and `chi/fp07_slow.py`. |

---

### `stratification` — Background Stratification (pipeline only)

Read by `rsi-tpw pipeline`, the only `rsi-tpw` command that computes `N2`,
`dTdz` and the mixing coefficients (`K_T`, `Gamma`, `K_rho`, in
`L4_chi_epsilon.nc` and the binned products). It is not part of any epsilon or
chi output-directory hash.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sort_resolution` | `"noise"` \| `"sample"` | `"noise"` | What the temperature sort orders. `noise`: a key box-car averaged to the sensor's noise-limited vertical resolution, on the instrument's own slow-rate temperature, salinity and pressure samples, so sensor noise is not sorted into a gradient and `N2_se`/`dTdz_se` count each sample once. `sample`: the raw samples of the slow channels as interpolated onto the fast grid, which is what the pipeline did before 2026-12. That grid has no sample noise to measure and holds each slow sample `fs_fast/fs_slow` times, so under `sample` the standard errors are NaN (attribute `se_void`) and a WARNING is logged once per file. CLI: `--sort-resolution`. |
| `significance` | float | `3.0` | `K_T` and `Gamma` are NaN where `\|dTdz\|` < this x `dTdz_se`, `Gamma` and `K_rho` where `N2` < this x `N2_se`; `0` = no gate, as before 2026-12. NaN standard errors pass nothing, so `sort_resolution: sample` needs `significance: 0`. The values that survive the gate are biased low near the threshold ([table](../mixing_efficiency.md#what-the-significance-gate-does-to-a-mean)). CLI: `--significance`. |

Both are recorded on the product: `sort_resolution` on `N2`, `dTdz` and their
standard errors, `significance` on the three coefficients. Before 2026-12-03
the pipeline computed its stratification on the fast-grid interpolation
whatever was requested: the `noise` sort was inert there (`N2` and `dTdz`
identical to the `sample` sort's in 49 of 49 windows of
`tests/data/SN479_0006.p`) and the standard errors were too small by the
square root of the interpolation factor (`dTdz_se` 2.84x, range 2.72-3.06, and
`N2_se` 2.87x, 2.84-3.35, over those windows; 8 fast samples per slow one),
while the product was stamped `sort_resolution = noise` (issue #284). From the
slow samples that file's `N2` is 0.982-1.009 and its `dTdz` 0.996-1.004 of the
earlier values: the cast is strongly stratified, so the sort had little noise
to order.

---

## Example Configuration File

```yaml
# rsi-tpw configuration
# Values shown are the defaults. Uncomment and edit to customize.
# CLI flags override values in this file.

profiles:
  P_min: 0.5            # minimum pressure [dbar]
  W_min: null           # minimum fall rate [dbar/s] (null = auto: 0.3
                        # free-fall, 0.05 glide/horizontal)
  direction: auto       # profile direction: auto, up, down, glide, horizontal
  vehicle: null         # vehicle override (null = from .p file)
  min_duration: 7.0     # minimum profile duration [s]

epsilon:
  fft_length: 1024      # FFT segment length [samples]
  diss_length: null     # dissipation window [samples] (null = 4 * fft_length)
  overlap: null         # window overlap [samples] (null = diss_length // 2)
  speed: null           # fixed profiling speed [m/s] (null = speed_method)
  speed_method: null    # through-water speed model: null = pressure |dP/dt|;
                        # em (U_EM flowmeter); flight (|W|/sin(|pitch|-aoa))
  aoa_deg: 3.0          # angle of attack [deg] for speed_method: flight
  direction: auto       # profile direction: auto, up, down, glide, horizontal
  vehicle: null         # vehicle override (null = from .p file)
  W_min: null           # minimum fall rate [dbar/s] (null = auto: 0.3
                        # free-fall, 0.05 glide/horizontal)
  goodman: true         # Goodman coherent noise removal
  f_AA: 98.0            # anti-aliasing filter cutoff [Hz]
  f_limit: null         # upper frequency limit [Hz] (null = 0.9 * f_AA)
  fit_order: 3          # polynomial fit order for Nasmyth integration
  despike_thresh: 8     # despike threshold (rectified-HP / LP-envelope ratio, not MAD)
  despike_smooth: 0.5   # despike envelope low-pass cutoff [Hz]
  despike_half_width: 0.04  # despike removal half-width [s]: blanks half of it
                        # before each spike and all of it after (0.04 = ~60 ms
                        # per spike, 0.01 = ~14 ms); in (0, 0.5]
  record_locked_shear: false  # subtract shear interference that sits at fixed
                        # positions in every .p data record (an electrical
                        # pulse the despiker misses below its threshold);
                        # corrects only samples where the per-profile record
                        # mean is significant. Needs a .p file or a profile
                        # NetCDF from rsi-tpw prof
  hp_correction: true   # divide the shear spectra by the response of the
                        # shear high-pass (Lueck et al. 2024, Sec. 3.3.3);
                        # false = before 2026-12, and ODAS
  e10_model: lueck2024  # first estimate e_1: lueck2024 = Lueck et al. 2024
                        # eq. 19 with each window's viscosity; odas = one
                        # constant for every viscosity (before 2026-12)
  isr_margin: 1.0       # e_1 >= isr_margin * 1.5e-5 W/kg selects the
                        # inertial-subrange fit (1.6 before 2026-12)
  isr_log_bias_correction: true  # remove the log bias of the inertial-subrange
                        # fit, exp(1.5 (psi(d/2) - ln(d/2))) for d = dof_spec
                        # (0.85 at 9.5); false = ODAS and the ATOMIX reference
  salinity: null        # PSU value, or "measured" (JAC/selected C+T) (null = 35, fixed S)
  temperature: auto     # reference temperature for viscosity: auto = first
                        # plausible of T1..Tn, T, JAC_T; a channel name (QC
                        # failure warns but proceeds); or a number = constant
                        # reference temperature [degC]
  conductivity: auto    # conductivity channel for salinity "measured"
                        # (auto = JAC_C when present)

chi:
  fft_length: 1024      # FFT segment length [samples]
  diss_length: null     # dissipation window [samples] (null = 4 * fft_length)
  overlap: null         # window overlap [samples] (null = diss_length // 2)
  speed: null           # fixed profiling speed [m/s] (null = speed_method)
  speed_method: null    # through-water speed model: null = pressure |dP/dt|;
                        # em (U_EM flowmeter); flight (|W|/sin(|pitch|-aoa))
  aoa_deg: 3.0          # angle of attack [deg] for speed_method: flight
  direction: auto       # profile direction: auto, up, down, glide, horizontal
  vehicle: null         # vehicle override (null = from .p file)
  W_min: null           # minimum fall rate [dbar/s] (null = auto: 0.3
                        # free-fall, 0.05 glide/horizontal)
  fp07_model: single_pole  # FP07 transfer function: single_pole or double_pole
  goodman: true         # Goodman coherent noise removal
  f_AA: 98.0            # anti-aliasing filter cutoff [Hz]
  fit_method: iterative # Method 2 fitting: iterative or mle
  spectrum_model: kraichnan  # theoretical spectrum: batchelor or kraichnan
  first_bin: 2          # lowest FFT bin chi uses (DC = 0). The per-segment
                        # linear detrend leaves bin 1 ~30% low on a red
                        # spectrum (issue #191); 1 reproduces a product
                        # made before bin 1 was dropped
  noise_subtraction: signed  # chi amplitude: signed = noise subtracted with
                        # its sign over a band the model sets; clipped =
                        # negative differences zeroed over the bins above 2x
                        # noise, which reads high near the noise floor
                        # (issue #284) and reproduces a product made
                        # before the change
  spectral_qc_criterion: auto  # rsi-tpw pipeline only: the resolution
                        # statistic chi_final's probe selection uses beside
                        # the fom band. auto = var_resolved under Method 1
                        # (kB from epsilon), k_max_ratio under Method 2;
                        # k_max_ratio reproduces a Method 1 product made
                        # before 2026-12
  var_resolved_min: 0.5 # var_resolved criterion (0.3 = the looser option)
  k_max_ratio_min: 0.5  # k_max_ratio criterion (1.0 = the stricter option)
  salinity: null        # PSU value, or "measured" (JAC/selected C+T) (null = 35, fixed S)
  temperature: auto     # reference temperature for viscosity/kappa_T: auto =
                        # first plausible of T1..Tn, T, JAC_T; a channel name
                        # (QC failure warns but proceeds); or a number =
                        # constant reference temperature [degC]
  conductivity: auto    # conductivity channel for salinity "measured"
                        # (auto = JAC_C when present)
  fp07_response: null   # per-bead FP07 corrections from `fp07-pair fit` (a
                        # list of files; rsi-tpw chi only -- pipeline refuses
                        # it). See docs/fp07pair/runbook.md
  fp07_slow_response: null  # a bead's slow response path divided out of its
                        # spectra, keyed by bead serial with a mandatory UTC
                        # span (rsi-tpw chi only; never with fp07_response):
                        #   T2005: {beta: 0.124, tau_s_ms: 110,
                        #           first: "2021-06-29T18:00:00Z",
                        #           last: "2022-06-20T08:30:00Z"}
                        # Calibrated temperature only. See chi/fp07_slow.py

stratification:         # rsi-tpw pipeline only
  sort_resolution: noise  # noise = sort a key averaged to the sensor's
                        # noise-limited resolution; sample = the raw samples
                        # (products made before 2026-12)
  significance: 3.0     # K_T/Gamma need |dTdz| >= this x dTdz_se, Gamma/K_rho
                        # N2 >= this x N2_se; 0 = no gate
```

## `null` Values

In YAML, `null` means "not set." When a parameter is `null`:
- **`diss_length`**: Computed as `4 * fft_length` for both epsilon and chi.
- **`overlap`**: Computed as `diss_length // 2`.
- **`speed`**: Derived per `speed_method` (default: the pressure time series, dP/dt).
- **`speed_method`**: The pressure method (\|dP/dt\|).
- **`W_min`**: Resolved from the vehicle direction: 0.3 dbar/s for a free-falling profiler, 0.05 for glide/horizontal platforms.
- **`f_limit`**: No extra limit: the upper frequency is `0.9 * f_AA` (88.2 Hz at the default).
- **`salinity`**: Uses a simplified viscosity formula assuming S = 35 PSU (visc35). Set an explicit salinity — or `"measured"` to derive it per sample from the conductivity/temperature channels — to use the full TEOS-10 equation of state via gsw.

## Chi Computation Methods

The chi command supports two methods, selected automatically based on whether epsilon data is provided:

**Method 1** (with `--epsilon-dir`): Uses shear-probe epsilon to compute the Batchelor wavenumber kB. Chi is then the noise-subtracted temperature gradient spectrum integrated over the measured band only, `[K_min, K_max]`: from bin `first_bin` up to the last bin, at or below `0.9 f_AA / W`, where the model signal at that kB is at least a quarter of the noise model (`noise_subtraction: signed`, the default; under `clipped` the band is the contiguous span of the bins where the spectrum exceeds twice the noise model). That integral is multiplied by a model ratio (total variance of the Batchelor or Kraichnan spectrum at that kB over its variance inside the band after FP07 attenuation), which restores the variance outside the band and the sensor's in-band attenuation. Nothing is integrated to kB; `K_max / kB` is reported as `K_max_ratio`. This is the preferred method when shear probe data is available.

> **Note:** `rsi-tpw eps -o epsilon/` writes into a hash-tracked
> subdirectory (`epsilon/eps_00/`); `--epsilon-dir` searches the given
> directory and its `eps_*` subdirectories (most recently modified first),
> matching both `{stem}_eps.nc` and per-profile `{stem}_prof001_eps.nc`
> names (concatenated along time). Only when no matching epsilon files
> exist does chi fall back to Method 2 for that file, with a console
> warning.

**Method 2** (without `--epsilon-dir`): Fits a theoretical spectrum (Batchelor or Kraichnan) to the observed temperature gradient spectrum to simultaneously estimate kB and chi. Two fitting algorithms are available:
- `iterative` (default): an iterative variant of the chi-constrained MLE of Peterson & Fer (2014). Chi is the noise-subtracted integral over the fitted band times a model correction, `kB` is fitted by MLE with chi held, and the lower integration limit is refined over up to three passes. The iteration and the lower limit are this package's, not the paper's ([chi_mathematics.md](../chi_mathematics.md#8-method-2b-iterative-integration)).
- `mle`: Maximum Likelihood Estimation grid search over kB (Ruddick et al. 2000).

## Output Directory Management

Output directories use a sequential, hash-tracked naming scheme. See [output_directories.md](output_directories.md) for details.
