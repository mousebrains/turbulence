# Perturb Configuration Reference

Processing parameters can be set via a YAML configuration file, CLI flags, or both. The merge order is:

```
defaults <- config file <- CLI flags
```

## Quick Start

```bash
perturb init                        # writes config.yaml with all defaults
perturb init my_settings.yaml       # custom filename
perturb run -c config.yaml -o results/ VMP/*.p
```

## Configuration Sections

The perturb configuration has 18 sections (`files`, `gps`, `hotel`, `profiles`, `fp07`, `ct`, `bottom`, `top_trim`, `epsilon`, `chi`, `ctd`, `speed`, `qc`, `binning`, `netcdf`, `stratification`, `parallel`, `instruments`). Each parameter is optional — unset values fall back to defaults.

---

### `files` — File Discovery

Controls where `.p` files are found and where output goes.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `p_file_root` | string | `"VMP/"` | Root directory for .p file discovery |
| `p_file_pattern` | string | `"**/*.p"` | Glob pattern for .p files |
| `output_root` | string | `"results/"` | Base output directory |
| `trim` | bool | `true` | Enable trimming of corrupt final records (complete files are referenced in place, not copied) |
| `force_trim` | bool | `false` | Re-trim even when an up-to-date trimmed output already exists |
| `force` | bool | `false` | Reprocess every file, ignoring the per-file cache (bin and combo stages included). `perturb run --force` sets this and `force_trim`. Not part of the output-directory hash |
| `config_dir` | string | `null` | **Not a setting.** The directory of the loaded YAML, stamped at load so `<CONFIG_DIR>` can be resolved (below); a value written in the file is overwritten. Not part of the output-directory hash |
| `merge` | bool | `false` | Enable merging of split .p files |

#### Config-relative paths (`<CONFIG_DIR>`)

`p_file_root`, `output_root`, `gps.file`, and `hotel.file` may begin with the
token `<CONFIG_DIR>`, which expands to the **directory of the config file
itself** at the moment a path is used. This lets a config and its data tree live
together and be run from any working directory (or mounted at a different point
on another machine):

```yaml
files:
  p_file_root: <CONFIG_DIR>/VMP      # the VMP/ folder next to this YAML
  output_root: <CONFIG_DIR>/results
```

Paths **without** the token keep their existing meaning — relative to the
current working directory. Crucially, the `<CONFIG_DIR>` *token* (not the
resolved absolute path) is what feeds the stage-directory cache signatures, so
moving or remounting the config + data tree does **not** invalidate previously
computed outputs. `<CONFIG_DIR>` is only meaningful for a config loaded from a
file; using it in a config assembled in memory raises an error.

This applies to the versioned `{stage}_NN` output *directories*. The finer-grained
per-file skip markers additionally key on each input's size and modification time,
so a copy/remount that does **not** preserve mtimes will re-process the individual
`.p` files — into the same, correctly matched output directory (no orphans), just
not for free.

---

### `gps` — GPS Providers

Controls how GPS positions are assigned to measurements.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `source` | string | `"nan"` | GPS source: `"nan"`, `"fixed"`, `"csv"`, `"netcdf"` |
| `lat` | float | `null` | Fixed latitude (for source="fixed") |
| `lon` | float | `null` | Fixed longitude (for source="fixed") |
| `file` | string | `null` | Path to CSV or NetCDF GPS file |
| `time_col` | string | `null` | Time column/variable name. `null` = the source's default: `"t"` for `csv`, `"time"` for `netcdf` |
| `lat_col` | string | `"lat"` | Latitude column/variable name |
| `lon_col` | string | `"lon"` | Longitude column/variable name |
| `max_time_diff` | float | `60` | Warn when positions are extrapolated more than this [s] outside GPS coverage |

---

### `hotel` — Hotel File (External Telemetry)

Injects external vehicle telemetry (speed, pitch, roll, heading, CTD) from gliders, AUVs, or Remus into the instrument channels. Data is interpolated onto the instrument's fast or slow time axes.

Merged channels become plain instrument channels: they are written into the per-profile NetCDFs, can drive [QC rules](#qc--per-segment-qc-gate), and feed salinity (`epsilon`/`chi`/`stratification` `salinity: "hotel[:<var>]"`). A merged **speed** channel drives the through-water speed only when [`speed.method: "hotel"`](#speed--through-water-speed-source) selects it — merging alone does not change the speed used by epsilon/chi.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `false` | Enable hotel file loading |
| `file` | string | `null` | Path to hotel file (CSV, NetCDF, or .mat) |
| `time_column` | string | `"time"` | Time column/variable name in hotel file |
| `time_format` | string | `"auto"` | Time format: `"auto"`, `"seconds"`, `"epoch"`, `"iso"` |
| `channels` | dict | `{}` | Column name mapping (hotel → output). Empty = load all |
| `fast_channels` | list | `["speed", "P"]` | Channels interpolated onto the fast time axis |
| `interpolation` | string | `"pchip"` | Interpolation method: `"pchip"` or `"linear"` |
| `max_gap` | float or `"unlimited"` | — (**required**) | [s] NaN the merged channel where the two bracketing source samples are farther apart than this, instead of ruling a straight line across the hole. No default: the right limit is the sensor's own rate (~30 s for a 1 Hz CTD, minutes for a flight-state variable), so omitting it raises. `"unlimited"` deliberately keeps the old interpolate-across-anything behaviour. Per-channel override wins; a per-channel `null` inherits this value |
| `extrapolate` | bool | `false` | Hold the first/last source value outside the source's own time range instead of NaN. Per-channel override wins; a per-channel `null` inherits this value |
| `time_offset` | float | `0.0` | [s] **Added** to the hotel file's timestamps to put them on the instrument's clock. A MicroRider takes its time from the science computer once, at file open, and then free-runs, so two unsynchronised clocks is the normal case rather than the exception. `fp07-cal fit` measures the offset from pressure against pressure — `clock_offset_s` in `coefficients.json` — with no thermal physics involved. **Sign:** `clock_offset_s` is positive when the hotel timestamps run *ahead* of the instrument's, so set `time_offset = -clock_offset_s` — but only a measured one: when the record's `clock_source` says the 0 was asserted (`fp07-cal`'s `reference.same_clock: true`), nothing was measured. Per-channel override wins (the CTD and the flight computer are different clocks). Leaving it `0.0` asserts the two clocks agree: on osu684 the offset was +5.06 s, which at a 0.27 dbar/s climb misregisters every merged CTD sample by 1.4 dbar — more than the 1 m bin it lands in |

---

### `profiles` — Profile Detection

Controls how profiling segments are identified from pressure data.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `P_min` | float | `0.5` | Minimum pressure threshold [dbar] |
| `W_min` | float | `null` | Minimum fall rate [dbar/s]. `null` = auto: 0.3 for a free-falling profiler, 0.05 for glide/horizontal platforms (the VMP-tuned 0.3 rejects every glider cast) |
| `direction` | string | `"auto"` | Profile direction: `"auto"`, `"up"`, `"down"`, `"glide"` (up + down), or `"horizontal"`. `"auto"` resolves from the instrument's `vehicle` (e.g. `slocum_glider` → `glide`); instruments without a `vehicle` in their config default to `down` — set `direction: glide` explicitly for such glider corpora |
| `min_duration` | float | `7.0` | Minimum profile duration [seconds] |
| `diagnostics` | bool | `false` | Include diagnostic variables in output |

---

### `fp07` — FP07 In-Situ Calibration

Controls calibration of FP07 thermistors against a reference sensor.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `calibrate` | bool | `true` | Enable FP07 calibration. A fitted channel's chi noise model uses the fit too (its bead coefficients `T_0`, `beta_1`, `beta_2` and, for order 3, `beta_3`), inverting the fitted curve exactly (issue #245) |
| `order` | int | `2` | Steinhart-Hart polynomial order. The fitted curve must be an FP07's over every detected cast it is applied to, by three rules: NTC (no fold-back); a local beta `1/(d(1/T_K)/dL)` within 1498-6210 K, twice the FP07 sheet's 2995-3105 K either way (a gross check: a per-file fit also corrects whatever scales the configured L, and Taiwan 2013 husker fits ~4300-4600 K in every file, cause unverified); and a local beta changing by at most 2%/K across those casts (1,056 of the 1,062 per-file fits of eight other deployments stay under 1.6%/K, and the other six are fits over 0.7-2.1 K; an order-2 fit over a fraction of a kelvin curves at ~12%/K, and chi converts the gradient through that slope squared). An order > 1 curve that is not falls back to order 1; a channel with no such curve at either order keeps the factory coefficients. The run summary names both (issue #257: an order-2 fit over a fraction of a kelvin folded the temperature back in 88 of 272 CASPER 2015 East doug fits). The 8 K range warning stays a warning |
| `max_lag_seconds` | float | `10` | Max cross-correlation lag [seconds] |
| `reference` | string | `"JAC_T"` | Reference temperature channel name |
| `must_be_negative` | bool | `true` | Restrict lag to negative values (FP07 leads reference) |
| `min_corr` | float | `0.5` | Minimum \|r\| of a profile segment's lag cross-correlation for it to count; a channel with none above it keeps the factory calibration |
| `reference_interval` | float | `null` | Native sample interval [s] of a non-JAC reference; sets the FP07 low-pass to its Nyquist. `null` = taken from the hotel merge, else inferred |
| `allow_hotel_reference` | bool | `false` | A reference that comes from the hotel file (a glider CTD) is refused unless this is true. The fit is per `.p` file, so a file the reference does not cover keeps the factory coefficients while its neighbors are fitted; the run summary's FP07 notice lists them. Prefer [`fp07-cal`](../fp07cal/runbook.md) (one calibration per deployment, then `calibrate: false`). Not part of the output-directory hash |

---

### `ct` — CT Sensor Alignment

Controls cross-correlation alignment of conductivity and temperature sensors.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `align` | bool | `true` | Enable CT alignment |
| `T_name` | string | `"JAC_T"` | Temperature channel name |
| `C_name` | string | `"JAC_C"` | Conductivity channel name |

---

### `bottom` — Bottom Crash Detection

Controls detection and removal of bottom-crash contaminated data.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `false` | Enable bottom crash detection |
| `method` | string | `"vibration"` | `vibration` = the binned-vibration detector (the keys below). `fallrate` = the depth at which free fall ends, from the pressure record. `both` = fall-rate for the datum, vibration as a cross-check (a disagreement larger than `depth_window` is logged and fall-rate is used). The vibration detector reports the mean depth of a `depth_window`-wide bin, so its datum sits above the stop; the comments beside this key in `perturb/config.py` give the measured comparison on SUNRISE 2022 Point Sur |
| `depth_window` | float | `4.0` | Depth window for detection [m] |
| `depth_minimum` | float | `10.0` | Minimum depth for detection [m] |
| `speed_factor` | float | `0.3` | Currently unused (reserved; tuning has no effect) |
| `median_factor` | float | `1.0` | Currently unused (reserved; tuning has no effect) |
| `vibration_frequency` | int | `16` | Currently unused (reserved; tuning has no effect) |
| `vibration_factor` | float | `4.0` | Vibration standard-deviation acceptance factor |
| `proximity_bins` | int | `2` | Vibration detector: a crash is accepted only within this many `depth_window` bins of the deepest sampled bin (>= 0); a spike higher up is mid-column vibration, not a strike |
| `height` | float | `0.15` | Clearance above the detected bottom [m]: the profile ends at `bottom - height`, above the deceleration and before the impact. The per-profile `bottom_depth` (the altitude datum, a pressure in dbar) is the detected bottom, before this back-off |
| `fallrate_fraction` | float | `0.9` | Fall-rate detector: free fall ends where the fall rate drops below this fraction of its terminal value |
| `fallrate_smooth_s` | float | `0.05` | Fall-rate detector: boxcar [s] applied before differencing the pressure |

---

### `top_trim` — Surface Trimming

Controls removal of initial surface instabilities from profiles.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `false` | Enable top trimming |
| `dz` | float | `0.5` | Depth bin width for variance calculation [m] |
| `min_depth` | float | `1.0` | Minimum trim depth [m] |
| `max_depth` | float | `50.0` | Maximum trim depth [m] |
| `quantile` | float | `0.6` | Quantile of per-bin std taken as the settled background; trimming is robust while the prop wash spans less than `1 − quantile` of the search range |
| `noise_factor` | float | `2.0` | A bin is still in the prop wash when its std exceeds `noise_factor` × background; trimming clears the deepest such bin |
| `combine` | string | `"max"` | How the voters' trim depths are combined: `max` (the deepest) or `median`. Under `median` the two vibration channels outvote the fall-rate residual |
| `use_fall_rate_residual` | bool | `true` | Add a third voter beside Ax and Ay: the fall rate from the slow pressure, minus its own running mean over `residual_smooth_m`. **On by default** once `enable` is true |
| `residual_smooth_m` | float | `6.0` | Running-mean window [m of descent] the residual is taken about, converted to samples with the cast's median fall rate. A run warns once per file when it exceeds 30% of a cast's pressure span: how the trim depth depends on the window at that ratio has not been re-measured with the edge-normalized moving mean (issue #284). With that mean, 2-10 m windows trimmed alike on 18-230 m casts ([top_trim_and_validation.md](../top_trim_and_validation.md)); the earlier advice to keep the window near 10% of the span came from the zero-padded mean |
| `use_inclinometer` | bool | `false` | Add an attitude voter for tow-yo casts, which start near-horizontal: trim until the instrument is vertical. **VMP only**: it relies on `Incl_Y` = +90° for nose down, which is not a MicroRider convention. Always combined as the deeper of it and the other voters' result |
| `incl_channel` | string | `"Incl_Y"` | Inclinometer channel the attitude voter reads (slow rate) |
| `incl_threshold_deg` | float | `85.0` | The instrument counts as vertical once the channel reaches this [deg] |
| `incl_relax_deg` | float | `5.0` | During the hold the channel may dip this far below the threshold [deg] |
| `incl_hold_m` | float | `1.0` | The channel must stay vertical over this much further descent [m] |
| `incl_margin_m` | float | `2.0` | Added below the depth at which the instrument came vertical [m] |

> Ax and Ay are vibration sensors: they mark the instrument's mechanical settling, which damps out within a few meters, and do not see prop wash. That is why the fall-rate residual votes by default and why the default `combine` is `max`. The residual is about a smooth descent, not the raw fall rate, which stays elevated at depth in ocean turbulence. Shear probes are not voters. VMP only; MicroRiders use a separate operation. Measurements and tuning: [top_trim_and_validation.md](../top_trim_and_validation.md).

---

### `epsilon` — TKE Dissipation Rate

Controls computation of epsilon from shear probe spectra.

Note that perturb and `rsi-tpw` use different spectral defaults (perturb: `fft_sec` 1.0 — one second, resolved per instrument sampling rate — for both epsilon and chi; `rsi-tpw`: 1024 samples with a 4096-sample dissipation window), so their outputs can differ in vertical resolution and noise behavior.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fft_sec` | float | `1.0` | FFT segment duration [s], converted per instrument via its sampling rate (512 Hz VMP-250 → 512 samples; 1–2 kHz coastal units scale automatically) |
| `diss_sec` | float | `null` | Dissipation window [s] (null = 4 × fft_sec). See [dissipation_length.md](dissipation_length.md) for how to choose these (the optimum is ε-dependent) |
| `overlap_sec` | float | `null` | Window overlap [s] (null = half the window) |
| `fft_length` | int | `null` | EXPERT override [samples]; wins over `fft_sec` (legacy configs keep bit-identical behavior and signatures) |
| `diss_length` | int | `null` | EXPERT override [samples]; wins over `diss_sec` (null = 4 x fft) |
| `overlap` | int | `null` | Window overlap [samples] (null = diss_length // 2) |
| `anchor` | string | `"top"` | Window layout. `top` = the first window starts at the top of the section and windows march down, discarding the remainder at the bottom. `bottom` = the deepest window's lower edge is pinned to the end of the section and windows march up, so the remainder is at the top |
| `bbl_diss_sec` | float | `null` | A shorter dissipation window [s] for the zone nearest the seabed (null = none). At least two FFT segments, at most `diss_sec`; `fft_sec` is shared. Takes effect only with `anchor: bottom` (a warning otherwise) |
| `bbl_overlap_sec` | float | `null` | Overlap of those windows [s] (null = half the BBL window) |
| `bbl_extent_sec` | float | `null` | How far above the end of the section the short windows apply [s of record] (null = one BBL window) |
| `bbl_diss_length` | int | `null` | EXPERT override [samples]; wins over `bbl_diss_sec` |
| `bbl_overlap` | int | `null` | EXPERT override [samples]; wins over `bbl_overlap_sec` |
| `bbl_extent` | int | `null` | EXPERT override [samples]; wins over `bbl_extent_sec` |
| `goodman` | bool | `true` | Enable Goodman coherent noise removal |
| `f_AA` | float | `98.0` | Anti-aliasing filter cutoff [Hz] |
| `f_limit` | float | `null` | Upper frequency limit [Hz]. The limit used is the smaller of `f_limit` and `0.9 * f_AA`, so `null` means `0.9 * f_AA` and a value between that and `f_AA` changes nothing |
| `fit_order` | int | `3` | Polynomial fit order for Nasmyth integration |
| `hp_correction` | bool | `true` | Divide the shear spectra by the response of the high-pass filter (Lueck et al. 2024, Sec. 3.3.3); `false` reproduces products made before 2026-12 |
| `e10_model` | str | `"lueck2024"` | First estimate from the variance to 10 cpm: `lueck2024` (eq. 19, with the window's viscosity) or `odas` (one constant, before 2026-12) |
| `isr_margin` | float | `1.0` | Inertial-subrange fit reported when the first estimate >= `isr_margin` x 1.5e-5 W/kg (`1.6` before 2026-12) |
| `isr_log_bias_correction` | bool | `true` | Remove the log bias of the inertial-subrange fit (reads 15% low at 9.5 degrees of freedom otherwise); `false` is the ODAS fit |
| `despike_thresh` | float | `8` | Despike threshold: ratio of the rectified high-passed signal to its low-passed envelope |
| `despike_smooth` | float | `0.5` | Low-pass cutoff [Hz] for the despike envelope smoother |
| `despike_half_width` | float | `0.04` | Shear spike removal half-width [s], in (0, 0.5]. The despiker replaces half of it before each detected spike and all of it after, so `0.04` (the ODAS default) replaces ~60 ms per spike and `0.01` ~14 ms. Narrow it for a narrow electrical pulse (a ~16 ms pulse at 20× the record rms: `0.04` → −0.05 dex, `0.02` → −0.01 to −0.02, `0.01` → +0.02 to +0.05 dex in epsilon); a pulse below `despike_thresh` is never detected at any half-width. At `0.04` the key leaves the stage signatures unchanged |
| `record_locked_shear` | bool | `false` | Subtract shear interference at fixed sample positions in every `.p` data record (electrical pickup the despiker misses below `despike_thresh`; the accelerometers do not see it, so Goodman cannot remove it). Per profile and channel, in the diss stage: where the quiet-record mean of the high-passed shear departs from its median by ≥ 5 standard errors (grown through ≥ 2, dilated 2 samples), each record's leave-one-out mean over ±16 records is subtracted (the interference drifts within a cast), repeated while anything stays significant (up to 3 passes); every other sample is untouched, and clean shear is untouched entirely. The position in the record comes from the profile NetCDF's `record_offset_fast` / `samples_per_record_fast` attributes, which `profiles` always writes. `true` re-versions diss and chi (through Method 1's epsilon) and their binned/combo products, not profiles. The diss files carry `record_locked_<channel>_records/_samples/_peak/_snr/_peak_range/_phase_power_ratio/_phase_power_ratio_loud`; the run log has one line per profile and channel. A part that varies in shape from record to record cannot be removed (phase power ratios above 1 measure it; those windows stay biased high). The estimate is per profile, so the corrected samples depend on the profile bounds, and perturb's top-trimmed profiles differ from `rsi-tpw eps` on the `.p` (one cast, sh1/sh2: 258/120 against 365/80 samples per record). See `odas_tpw.rsi.record_locked` |
| `salinity` | float \| `"measured"` \| `"hotel"` \| `null` | `null` | Salinity [PSU] for viscosity. `null` = fixed 35; a number = that fixed value; `"measured"` = per-profile from C/T/P (TEOS-10, needs conductivity); `"hotel"` (or `"hotel:<var>"`) = a [hotel](#hotel--hotel-file-external-telemetry)-injected salinity channel (default variable `salinity`) — for gliders/MicroRiders without onboard conductivity |
| `epsilon_minimum` | float | `1e-13` | Floor: values below this are set to NaN |
| `T_source` | string \| float \| `null` | `null` | Reference temperature for seawater properties (viscosity for ε; viscosity and κ_T for χ — one knob serves both stages). `null`/`"auto"` = first plausible of `T1`, `T2`, …, `T`, `JAC_T` (implausible channels — railed, drifting, mostly non-finite — are skipped with a warning; QC evaluates in-water samples, P > 0.5 dbar, when pressure is available); a channel name (e.g. `"T2"`, `"JAC_T"`, or a hotel temperature channel) = use that channel (a QC failure warns but proceeds); a number = constant reference temperature [°C] (ODAS `constant_temp` parity). The resolved source is recorded in the diss/chi products as `temperature_source`/`temperature_qc` attributes. |
| `spectral_qc` | bool | `false` | ATOMIX-style per-probe cut (bits 1 and 16 only — see below). Default `false` while `chi.spectral_qc` defaults `true`; deliberate, documented asymmetry |
| `FM_max` | float | `1.15` | Bit 1: cut where `FM > FM_max`. The **MAD-based `FM`**, not the variance-ratio `fom` |
| `var_resolved_min` | float | `0.5` | Bit 16: cut where `var_resolved < min` **and `method == 0`**. Skipped entirely when no `method` variable exists |
| `pair_policy` | string | `"keep_both"` | Bit 4, windows with **exactly two finite probes**: `keep_both` \| `drop_high` \| `flag_only` |
| `pair_limit` | float | `2.7718…` | Full coefficient of mean(σ_ln); equals `scor160.l4.DEFAULT_DISS_RATIO_LIMIT` (1.96·√2) exactly, so a value moves between the two settings unchanged |
| `fom_max` | float | `null` | Per-probe figure-of-merit cut (null = no cut). E.g. `2.0` NaNs each per-probe cell (`e_N`, `epsilon[probe,:]`) whose `fom[probe,seg]` >= `fom_max`, applied **before** `mk_epsilon_mean` so bad probes drop out of the geometric mean individually. **Caveat:** on a corpus containing ISR estimates a low value cuts them *as a class* — the variance-ratio `fom` compares observed variance against a model integral an ISR fit never uses, so a poor ratio there is expected, not diagnostic. On ARCTERX-2022 every window with `fom >= 1.15` was an ISR estimate. Prefer `spectral_qc` |
| `diagnostics` | bool | `false` | Include diagnostic variables |


#### `epsilon.spectral_qc` — what it does and does not implement

`scor160.l4._compute_flags` (the rsi path) has five criteria. perturb's diss
product carries the inputs for two of them:

| bit | criterion | here |
|---|---|---|
| 1 | `FM > limit` | **implemented** (`FM_max`) |
| 2 | despike fraction > limit | not implementable — no `despike_fraction` in the product |
| 4 | inter-probe consistency | `pair_policy`, two-probe windows only (see below) |
| 8 | despike passes > limit | not implementable — no `despike_passes` |
| 16 | `var_resolved < limit`, `method == 0` only | **implemented** (`var_resolved_min`) |

That is why it is called `spectral_qc`, mirroring the shipped
`chi.spectral_qc`, and **not** `atomix_qc`: it cannot be the full flag set, and
naming it after the standard would claim a conformance it does not have.

**The `method` gate on bit 16 is not optional.** An ISR fit never integrates the
dissipation range, so a low resolved fraction is expected rather than
diagnostic, and ATOMIX exempts those estimates. Ungated on ARCTERX-2022 the
criterion rejects 3.51% of probe-windows instead of 0.18%. If the dataset has no
`method` variable the criterion is **skipped with a warning**, never guessed.

**Failing every probe drops the window.** With no clean probe the window becomes
NaN, matching rsi's `_compute_epsi_final` and deliberately unlike
`chi.spectral_qc`, which falls back to all probes. The reason is the Method-1
coupling: a finite-but-wrong epsilon rescales chi roughly linearly while the chi
`fom` stays ≈1, so nothing downstream can reject it, whereas NaN self-excludes.

#### `epsilon.pair_policy` — the two-probe case the other rules decline

`mk_epsilon_mean`'s outlier rule needs `n_probes >= 3`. With two probes neither
is identifiable as the outlier, and always dropping the maximum would
systematically retain the lower probe and bias `epsilonMean` low, so it keeps
both. ATOMIX bit 4 *does* act on a pair, and keeps the minimum. Both positions
are defensible, so the choice is exposed rather than made:

- **`keep_both`** (default) — perturb's existing behaviour, bit-identical.
- **`drop_high`** — ATOMIX's action. Opt in knowing it makes a low junk probe
  authoritative: on a three-probe fixture that costs a factor of 50.
- **`flag_only`** — count the disagreement, mask nothing.

Windows with three or more **finite** probes are left to `mk_epsilon_mean`, so
the two rules are exhaustive and never contest the same window. The gate is on
the per-window finite count, not the instrument's probe count: `mk_epsilon_mean`
declines `finite_count > 2`, so a three-probe instrument with one probe NaN in a
window falls into exactly the same gap as a two-probe one. The threshold and σ_ln come from
`processing.probe_consistency`, shared with the cross-probe consistency log, so
the gate and the diagnostic always describe the same statistic.

`tests/test_interprobe_consistency_forms.py` pins both rules and their
disagreement. On ARCTERX-2022, 6.40% of epsilon windows exceed the threshold, so
the policy is not academic.

#### Provenance

An applied `spectral_qc` writes onto the diss product: `spectral_qc_applied`,
`spectral_qc_FM_max`, `spectral_qc_var_resolved_min`, `spectral_qc_pair_policy`,
`spectral_qc_pair_limit`, the per-criterion counts `spectral_qc_n_cut_FM` /
`_n_cut_var_resolved` / `_n_cut_pair`, and `spectral_qc_rejected_fraction`
(over finite cells). The cut is **not** epsilon-neutral — on ARCTERX-2022 it
rejects ~20% of probe-windows, 47% of the top epsilon decile, and shifts the
median epsilon by 1.14× — so the size of it belongs in the file, not only in
this document.

---

### `chi` — Thermal Variance Dissipation Rate

Controls computation of chi from FP07 thermistor spectra. The reference
temperature for the χ viscosity/κ_T comes from `epsilon.T_source` — one knob
serves both stages (there is no `chi.T_source`).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `false` | Enable chi computation |
| `fft_sec` | float | `1.0` | FFT segment duration [s] (same duration-first interface as `[epsilon]`) |
| `diss_sec` | float | `null` | Dissipation window [s] (null = 4 x fft_sec) |
| `overlap_sec` | float | `null` | Window overlap [s] (null = half the window) |
| `fft_length` | int | `null` | EXPERT override [samples]; wins over `fft_sec` |
| `diss_length` | int | `null` | EXPERT override [samples]; wins over `diss_sec` (null = 4 x fft) |
| `overlap` | int | `null` | Window overlap [samples] (null = diss_length // 2) |
| `anchor` | string | `"top"` | Window layout, `top` or `bottom`, as `epsilon.anchor`. Chi lays out its own windows, so a bottom-up product needs both set |
| `bbl_diss_sec` | float | `null` | Shorter near-bottom chi window [s], as `epsilon.bbl_diss_sec` (only with `anchor: bottom`) |
| `bbl_overlap_sec` | float | `null` | As `epsilon.bbl_overlap_sec` |
| `bbl_extent_sec` | float | `null` | As `epsilon.bbl_extent_sec` |
| `bbl_diss_length` | int | `null` | EXPERT override [samples]; wins over `bbl_diss_sec` |
| `bbl_overlap` | int | `null` | EXPERT override [samples]; wins over `bbl_overlap_sec` |
| `bbl_extent` | int | `null` | EXPERT override [samples]; wins over `bbl_extent_sec` |
| `fp07_model` | string | `"single_pole"` | FP07 transfer function: `single_pole` or `double_pole` |
| `goodman` | bool | `true` | Enable Goodman coherent noise removal |
| `f_AA` | float | `98.0` | Anti-aliasing filter cutoff [Hz] |
| `use_epsilon` | bool | `true` | Method selector. `true` = Method 1 (chi from shear-probe epsilon); `false` = Method 2 spectral fit (uses `fit_method`). Set `false` for instruments where shear epsilon is unreliable, e.g. a MicroRider on a vibrating glider |
| `fit_method` | string | `"iterative"` | Method 2 fitting: `iterative` or `mle` (ignored when `use_epsilon: true`) |
| `spectrum_model` | string | `"kraichnan"` | Theoretical spectrum: `batchelor` or `kraichnan` |
| `first_bin` | int | `2` | Lowest FFT bin any chi estimate uses (DC = 0; must be >= 1). The per-segment linear detrend leaves bin 1 off the spectrum at its own wavenumber, ~30% low on the red spectra real data carry (issue #191; [chi_mathematics.md](../chi_mathematics.md#lowest-usable-bin-first_bin)). `1` reproduces a chi product made before bin 1 was dropped, and is left out of the stage signature; any other value is hashed and recorded in the chi file's `first_bin` attribute |
| `noise_subtraction` | str | `"signed"` | How the noise model is subtracted in the chi amplitude (issue #284; [chi_mathematics.md](../chi_mathematics.md#noise-subtraction-and-the-band-noise_subtraction)). `signed`: with its sign, over a band the model sets, so the estimate is unbiased near the noise floor and a window whose result is <= 0 is NaN. `clipped`: negative differences set to zero over the bins of each window above 2x noise, which reads high near the floor (1.2-2.2x at chi = 1e-10 K^2/s on a glider, 1.02-1.15x on a VMP); it reproduces a chi product made before the change, and the key is left out of the configuration part of the stage signature, as before it existed (the other part, the engine fingerprint, changes with any edit to the engine's source, this one included, so a `clipped` rerun still lands in a new `chi_NN` unless `$ODAS_TPW_ENGINE_FINGERPRINT` is pinned). `signed` is hashed and recorded in the `noise_subtraction` attribute of the chi files and of `chi_binned` / `chi_combo` (`mixed` where signed and clipped inputs were aggregated; no attribute means clipped). Under `signed` the `K_max_ratio >= 0.5` gate on `K_T` / `Gamma` becomes a cut on chi at a given epsilon ([chi_mathematics.md](../chi_mathematics.md#what-the-k_max_ratio-floor-selects)). |
| `salinity` | float \| `"measured"` \| `"hotel"` \| `null` | `null` | Salinity [PSU] for the viscosity in the chi spectral fit. `null` = fixed 35; a number = that fixed value; `"measured"` = per-profile practical salinity from the profile's own `JAC_C`/`JAC_T`/`P` (TEOS-10); `"hotel"` (or `"hotel:<var>"`) = a [hotel](#hotel--hotel-file-external-telemetry)-injected salinity channel |
| `mixing` | bool | `true` | Append derived mixing quantities (`N2`, `dTdz`, `K_T`, `Gamma`, `K_rho`, plus the paired `epsilon_paired` for traceability) to the chi NetCDFs, on the chi window grid. The `N2` salinity follows the `stratification.salinity` setting (conductivity by default, or a hotel channel); see [mixing_efficiency.md](../mixing_efficiency.md) for definitions and masking |
| `chi_minimum` | float | `1e-13` | Floor for `mk_chi_mean`: values <= this go to NaN |
| `spectral_qc` | bool | `true` | Soft spectral QC on `chiMean`: a probe enters only with `fom` in `[1/1.15, 1.15]` **and** enough of its spectrum resolved, by the statistic `spectral_qc_criterion` names: `var_resolved >= 0.5` under Method 1, `K_max_ratio >= 0.5` under Method 2 (the defaults; the `fom` limit is fixed in code, `chi/l4_chi.py`, and is the one `rsi-tpw`'s `chi_final` uses). The products record what was applied: `chi_spectral_qc_fom_limit`, `chi_spectral_qc_criterion`, and the applied limit alone, `chi_spectral_qc_var_resolved_min` or `chi_spectral_qc_K_max_ratio_min`. Where no probe passes, all are kept and the window is marked `chiQCFallback = 1`, with `chiQCFallbackReason` naming the limit. Under Method 1 either resolution limit is an upper limit on epsilon: see [the conditioning of `K_T` and `Gamma`](../mixing_efficiency.md#k_t-and-gamma-are-conditioned-on-low-epsilon). `false` = unfiltered `chiMean`, and nothing is withheld from `K_T` / `Gamma` |
| `spectral_qc_criterion` | str | `"auto"` | Which resolution statistic the soft QC uses. `var_resolved`: the wavenumber-only fraction of the model gradient variance inside the band `[K_min, K_max]`, `>= var_resolved_min`. `k_max_ratio`: `K_max/kB >= k_max_ratio_min`. `auto`: by the method the chi file itself records (`chi_method`): `var_resolved` for Method 1 (`use_epsilon: true`, kB from the shear epsilon), `k_max_ratio` for Method 2 (fitted kB). A file that does not record its method keeps `k_max_ratio`, with a warning and a note on `chiMean`. **`k_max_ratio` reproduces the values of a Method 1 product made before 2026-12 exactly** (every variable the two share; the file gains variables and attributes, so it is not byte-identical), and keeps that run's config hash; Method 2 products are unchanged by default and keep theirs. Under Method 1 the default moves the epsilon ceiling on `K_T` / `Gamma` up, it does not remove it; on a slow platform it also withholds the quietest windows (the band's low edge caps `var_resolved` below 0.5 near epsilon 1e-11 W/kg at 0.3 m/s; `var_resolved_min: 0.3` or `k_max_ratio` keeps them: [chi_mathematics.md](../chi_mathematics.md#the-low-wavenumber-cap-on-var_resolved)). Why Method 2 is not gated on `var_resolved`: [chi_mathematics.md](../chi_mathematics.md#what-the-resolution-criterion-selects). Bit 2 of `chiQCFallbackReason` and `mixing_flag` means "no probe reached the minimum of the criterion applied" |
| `var_resolved_min` | float | `0.5` | Minimum `var_resolved` under the `var_resolved` criterion (0 < value <= 1). `0.3` is the looser documented option: more high-epsilon windows, each with more of its chi supplied by the model. Inert, and left out of the hash, under `k_max_ratio`. (Not `epsilon.spectral_qc.var_resolved_min`, which is the shear side's cut) |
| `k_max_ratio_min` | float | `0.5` | Minimum `K_max/kB` under the `k_max_ratio` criterion (> 0). `1.0` is the stricter documented option for Method 2 (on the one glider deployment studied it cost 14.5 points of coverage and 26% of the mean `K_T`). Inert, and left out of the hash, under `var_resolved`; `0.5` is left out too, being the value that was fixed in code |
| `mixing_use_qc_fallback` | bool | `false` | May a window with `chiQCFallback = 1` feed `K_T` and `Gamma`? `false`: `chiMean` is still reported there, `K_T` and `Gamma` are NaN, and `mixing_flag` says why. `K_rho` is not gated either way, so with `false` one bin's `K_T` and `K_rho` average different windows (`K_T_n`, `K_rho_n`, `n_samples` in the depth- and altitude-binned products and their combos, with or without `binning.diagnostics`, and in the time-binned chi product, which `binning.method: time` writes since the time-binning fix of issue #284). `true` builds them from every window (the behavior before issue #180 F04) |
| `fom_max` | float | `null` | Per-probe figure-of-merit cut (null = no cut). Same mechanism as `epsilon.fom_max` but on the chi NetCDFs: NaNs `chi[probe,seg]` / `chi_N` where `fom[probe,seg]` >= `fom_max` |
| `diagnostics` | bool | `false` | Include diagnostic variables |

---

### `ctd` — CTD Time-Binning

Controls time-binning of CTD channels per file.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `true` | Enable CTD binning |
| `bin_width` | float | `0.5` | Time bin width [seconds] |
| `T_name` | string | `"JAC_T"` | Temperature channel name |
| `C_name` | string | `"JAC_C"` | Conductivity channel name |
| `variables` | list | `null` | Explicit list of channels to bin (null = auto-detect) |
| `method` | string | `"mean"` | Aggregation method: `"mean"` or `"median"` |
| `diagnostics` | bool | `false` | Include diagnostic variables (`n_samples`, `*_std`, `*_n`) |

---

### `speed` — Through-Water Speed Source

Controls how the through-water (profiling) speed is computed. Speed is computed after the [hotel merge](#hotel--hotel-file-external-telemetry): `method: "hotel"` consumes a hotel-merged channel (named by `hotel_var`), while the other methods read the instrument's own channels. The selected source is recorded on the products as `speed_source` (`"pressure"`, `"em"`, `"em[k=<em_scale>]"`, `"flight"`, `"constant:<v>"`, or `"hotel:<var>"`). If an explicitly selected non-pressure method fails (an unusable hotel channel; a missing or all-NaN `U_EM`; a flight model with zero finite samples — pitch never clearing `min_pitch_deg`; a non-finite `value`), the file is **aborted with a recorded error** — it never silently falls back to \|dP/dt\| (which has ~U⁴ leverage on ε) or publishes the `speed_cutout` floor as data.

**`method: pressure` on a glider is an error.** On a glider \|dP/dt\| is the vertical rate, a fraction of the flow past the sensors, so ε (~U⁻⁴) and χ (~U⁻²) come out biased high. The file is aborted with a recorded error, and the message names the method to use: `em` (with `em_scale` for a published U_EM factor) when the file has a `U_EM` channel, `flight` (or `hotel` with an external flight-model speed, as the no-EM glider recipes in `examples/` do) when it has not. It is checked before the rest of the `speed:` block is read, so a malformed `tau` or `speed_cutout` cannot turn it into the default method's warn-and-fall-back. That includes a glider config with no `speed:` block, because `pressure` is the default. A file is a glider when any of these holds: its `.p` file's `vehicle` is `slocum_glider`, `sea_glider` or `sea_explorer` (a climb-only recipe with `direction: up` is still refused by its vehicle); the configured `profiles.direction` is `glide`, which is how the recipes for glider files with an empty `instrument_info` (Taiwan 2013 husker, Tanaka unit211 SN058) say so; or the file has no `vehicle` and a MicroRider `model` (`MR1000EM`, ...). A file with an empty `instrument_info` and `direction: up` cannot be detected. Any refused file makes the run a stage failure, so `perturb` exits 1. On the RIOT 2026 shakedown, two MicroRider gliders were processed this way with only a worker-log warning: against 0.93 × U_EM, the median epsilon came out ~6× high and chi ~3×. Another horizontal platform (`auv`, `stand`, ...) still only warns.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `method` | string | `"pressure"` | Speed source: `"pressure"` (ODAS smoothed \|dP/dt\|; correct for VMP; an error on a glider, see above), `"em"` (the `U_EM` channel from a MicroRider EM flowmeter; errors out if missing), `"flight"` (glider flight model: \|W\| / sin(\|pitch\|+aoa), the ODAS convention — the glide path is steeper than pitch by the angle of attack; roll does not enter; pitch axis auto-picked from `Incl_X`/`Incl_Y` by amplitude), `"constant"` (the scalar in `value`), or `"hotel"` (the hotel-merged channel named by `hotel_var`; errors out when the channel is missing, matches neither time grid, or is less than 50% finite — the file is aborted with a recorded error, never silently floored to `speed_cutout` or substituted with \|dP/dt\|) |
| `value` | float | `null` | Fixed speed [m/s], only for `method: constant` |
| `hotel_var` | string | `"speed"` | Merged channel name, only for `method: hotel`. Map a hotel source variable onto it via `hotel.channels` (e.g. `m_speed: "speed"`); the default `hotel.fast_channels` puts `"speed"` on the fast grid, and slow-grid channels are interpolated/smoothed to fast rate like the other methods |
| `aoa_deg` | float | `3.0` | Angle of attack [deg], only for `method: flight` |
| `min_pitch_deg` | float | `5.0` | Flight method: drop samples with \|pitch\| below this [deg] (steady-glide flight is invalid near dive/climb inflections) |
| `speed_cutout` | float | `0.05` | Floor [m/s] applied to the fast-rate speed |
| `tau` | float | `null` | Smoothing time constant [s]; null = vehicle default (vmp/xmp 1.5, slocum_glider 3.0, ...) |
| `amplitude_quantile` | list | `[1.0, 99.0]` | Flight method: percentile spread used to auto-pick the pitch axis from `Incl_X`/`Incl_Y`; 1..99 strips outliers (surface tumbles, sensor saturation spikes) |
| `em_scale` | float | `1.0` | `em` method: speed = `em_scale` × \|U_EM\|. 1 uses U_EM as recorded. See [Scaling U_EM](#scaling-u_em-em_scale) |
| `em_correction_note` | string | `null` | Where `em_scale` came from. Required when `em_scale` is not 1 |

#### Scaling U_EM (`em_scale`)

A MicroRider's AEM1-G flowmeter has been found to read high on gliders. The published factors that multiply U_EM are:

- **0.93**: Merckelbach et al. (2019, [doi:10.1175/JTECH-D-18-0168.1](https://doi.org/10.1175/JTECH-D-18-0168.1)), from pressure and pitch with a modeled angle of attack.
- **0.85**: Tanaka et al. (2022, [doi:10.1175/JTECH-D-21-0074.1](https://doi.org/10.1175/JTECH-D-21-0074.1)), measured against an ADCP on Slocum descents. The same paper gives 0.90 on a SeaExplorer, and 0.90 again on the Slocum descents when Merckelbach's recipe is used. Its Appendix E adds that the Slocum's factor on ascents was about 0.91 against about 0.85 on descents, cause not identified: a climb-only product is not covered by the descent value.

Each factor was measured on another unit and another glider. A factor from pressure and pitch depends on the angle of attack assumed, and Tanaka et al. state that the scale and the flight coefficients "cannot be determined uniquely without having another source of velocity measurement". So `em_correction_note` is required: say where the number came from.

```yaml
speed:
  method: "em"
  em_scale: 0.93
  em_correction_note: "Merckelbach et al. 2019 factor; a different unit and glider"
```

- **How it is applied.** The factor multiplies \|U_EM\| before the coverage and gap checks, interpolation, smoothing and the `speed_cutout` floor. Away from the floor the product speed is therefore exactly `em_scale` times the unscaled one, which moves epsilon by about `em_scale`⁻⁴ and chi by about `em_scale`⁻² (×1.52 and ×1.23 at 0.9). If the factor pushes more than 1% of the finite U_EM samples below `speed_cutout`, the file warns.
- **Same result as patching the file.** For the `aem1g_d` converter (`U = a/100 + b/100·counts`, linear in both; the only EM type seen in our files) it gives the same speed as multiplying the U_EM channel's `a` and `b` by `em_scale` in the `.p` configuration (`rsi-tpw patch-config`). That shortcut does not hold for `aem1g_a` with a nonzero `bias` or for `alec_emc`; `em_scale` scales the converted speed whatever the type. The in-pipeline route is the one to use, because the factor stays visible in the config and on the products.
- **perturb only.** `rsi-tpw` has no `em_scale`.
- **The note is part of the signature.** With a factor other than 1, `em_correction_note` is hashed with it, so editing the note re-versions every stage downstream of speed. It is the factor's only durable record.
- **Provenance.** `speed_source` reads `em[k=<em_scale>]`, plus `(cov=…,gap=…s)` when part of the record was interpolated. At 1 it is plain `em`, and the stage signature is the one from before the key existed, so existing products are not re-versioned.
- **Errors.** `em_scale` other than 1 is an error with any `method` other than `em`, because there it would silently do nothing. It is also an error without `em_correction_note`, and when it is not a finite number > 0. A value outside [0.7, 1.3] warns.
- **Not implemented yet.** A zero offset, the axial cos α projection and per-installation correction records are planned in `docs/uem_correction_PLAN.md` (branch `plan/uem-correction`). They wait on the AEM1-G tank analysis, which decides between gain and zero.

---

### `qc` — Per-Segment QC Gate

Flags (and optionally NaNs) dissipation/chi segments based on QC channels. Each `*_drop_from` entry names a hotel-injected channel (uint8 bitfield or boolean) sampled by time over the segment's window; if any sample is nonzero, the segment is flagged. The `qc_drop_epsilon` / `qc_drop_chi` variables are always written to the diss / chi NetCDFs.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `true` | Enable the QC gate |
| `drop_action` | string | `"nan"` | `"nan"` NaNs `e_*`/`epsilonMean` (and `chi_*`/`chiMean`) for flagged segments; `"flag_only"` leaves the values untouched (the `qc_drop_*` bitfield is still written) |
| `epsilon_drop_from` | list | `[]` | Channel names OR'd over each diss segment's time window, e.g. `["q_drop_epsilon"]` |
| `chi_drop_from` | list | `[]` | Same, for chi segments |
| `rules` | dict | `{}` | Internal QC rules. Each named entry produces a synthetic uint8 channel that can be referenced by `*_drop_from`. See below |

Each `rules` entry has a `type` (default `range`) and a `bit` to set in the synthetic channel:

- **`range`** — flags samples where a channel is out of range. Keys: `channel` (a `pf.channels` name, or pseudo-names `pitch`/`roll` auto-picked from `Incl_X`/`Incl_Y`), and any of `min`, `max`, `abs_max`.
- **`pitch_w_consistency`** — flags samples where pitch direction and dP/dt sign disagree (e.g. a stalled glider pitched up while sinking). Keys: `pitch_min_deg`, `W_min_dbar_per_s` (dead bands around level/stationary), and `pitch_positive` resolving the inclinometer mounting polarity: `"auto"` (default; infer from the deployment-wide majority sign of pitch·W), `"nose_down"` (positive pitch = nose-down), or `"nose_up"` (positive pitch = nose-up).

See `odas_tpw.perturb.qc_rules` for the full per-entry schema.

---

### `binning` — Depth/Time Binning

Controls binning of per-profile and per-diss NetCDFs.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `method` | string | `"depth"` | Binning method: `"depth"`, `"time"`, or `"altitude"` (height above the detected seabed; needs `bottom.enable: true`). The per-profile datum `bottom_depth` is a **pressure in dbar**, so the height is `z(bottom_depth) - z(P)` with both converted to meters at the profile's latitude (`gsw.z_from_p`). Before issue #284 the datum was subtracted in dbar from a depth in meters, which put every window high by ~0.7% of the water depth (+0.13 m in 19 m of water): altitude-binned products made before that fix need `perturb bin` + `perturb combo` (or `perturb run`) again; the per-profile files are unchanged. The zero is the pressure port where the bottom stage detected the seabed, not the probes at the sediment. |
| `width` | float | `1.0` | Bin width [m for depth, s for time] |
| `aggregation` | string | `"mean"` | Aggregation: `"mean"` or `"median"` |
| `diss_width` | float | `null` | Override bin width for diss (null = use `width`) |
| `diss_aggregation` | string | `null` | Override aggregation for diss |
| `chi_width` | float | `null` | Override bin width for chi |
| `chi_aggregation` | string | `null` | Override aggregation for chi |
| `diagnostics` | bool | `false` | Depth and altitude binning: add `n_samples` (samples in the bin) and, per variable, `*_std` and `*_n` (finite samples averaged). Not implemented for time binning (a warning says so). A chi binned product with the mixing quantities carries `n_samples`, `K_T_n`, `Gamma_n` and `K_rho_n` **whatever this is** (see [`chi.mixing_use_qc_fallback`](#chi--thermal-variance-dissipation-rate)); only there does `n_samples` have `units` and a `long_name` ("number of chi windows in the bin") |

---

### `netcdf` — NetCDF Global Attributes

CF-1.13 / ACDD-1.3 global attributes applied to combo output files. All default to `null` (not set) except the three defaults given below.

| Parameter | Type | Description |
|-----------|------|-------------|
| `title` | string | Dataset title |
| `summary` | string | Dataset summary |
| `institution` | string | Data-producing institution |
| `creator_name` | string | Creator name |
| `creator_email` | string | Creator email |
| `project` | string | Project name |
| `Conventions` | string | Default: `"CF-1.13, ACDD-1.3"` |
| `creator_url`, `creator_type`, `creator_institution` | string | ACDD creator attributes |
| `contributor_name`, `contributor_role` | string | ACDD contributor attributes |
| `publisher_name`, `publisher_email`, `publisher_url`, `publisher_type`, `publisher_institution` | string | ACDD publisher attributes |
| `program`, `id`, `naming_authority`, `source`, `processing_level`, `license`, `references`, `comment`, `acknowledgement` | string | ACDD attributes of the same names |
| `platform`, `platform_vocabulary`, `instrument`, `instrument_vocabulary` | string | ACDD platform and instrument attributes |
| `keywords`, `keywords_vocabulary` | string | ACDD keyword attributes |
| `standard_name_vocabulary` | string | Default: `"CF Standard Name Table v89"` |
| `date_created`, `date_modified`, `date_issued` | string | ACDD dates. `date_created` left `null` is the time the combo was written |
| `geospatial_lat_min`, `geospatial_lat_max`, `geospatial_lon_min`, `geospatial_lon_max`, `geospatial_vertical_min`, `geospatial_vertical_max` | float | Left `null`, each is filled from the combo's own data where the data allow |
| `geospatial_vertical_positive` | string | Default: `"down"` |
| `time_coverage_start`, `time_coverage_end`, `time_coverage_duration`, `time_coverage_resolution` | string | Left `null`, each is filled from the combo's own data where the data allow |
| `history` | string | A configured value is kept, and the combo step is appended to it |

Every key of the section is written as a global attribute of the same name when it is not `null`.

See [CF Conventions](https://cfconventions.org/) and [ACDD](https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3) for the full attribute list.

---

### `stratification` — Background N²/dT/dz

Background buoyancy frequency (`N2`) and temperature gradient (`dTdz`), computed
per window after reordering the window's parcels (`sort`; by default by
conservative temperature) and written to the profile and
dissipation products independent of epsilon/chi (the chi product's `N2`/`dTdz`
are governed by `chi.mixing`). The profile product uses the configurable
background `window`; the diss product uses its own dissipation window. These
are **profile-only** (down-cast) quantities and are **not** written to the CTD
product, which spans the whole up/down trajectory. Each variable's
`stratification` attribute records the sort and the dT/dz source, and its
`comment` the details.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable` | bool | `true` | Write `N2`/`dTdz` to the profile and diss products (not the CTD product) |
| `window` | float | `2.0` | Background vertical window [dbar] for the profile product |
| `sort` | `"temperature"` \| `"density"` \| `"none"` | `"temperature"` | How each window's parcels are reordered before its gradients are taken. `temperature` (the default since 2026-10; `density` before, see [the default changed](#the-default-changed-in-2026-10)): by conservative temperature (at the window's median salinity), monotonic along the trend of a fit over five windows; where that fit has an extremum inside the window, a gradient under 1e-4 K/m, or a change across the window under twice the scatter about it, the measured order is kept. What is sorted is set by `sort_resolution`. Immune to salinity noise in dT/dz, but its N² still carries the salinity, and it removes real density-compensated inversions. `density`: Thorpe-sorted to static stability (adiabatic leveling). `none`: as measured. See [salinity noise](#salinity-noise-and-the-sort) |
| `dTdz_source` | `"ct"` \| `"fp07"` | `"ct"` | `ct`: the `ct.T_name` channel. `fp07`: the FP07 thermistors (in-situ calibrated when `fp07.calibrate` ran), slow-rate, temperature-sorted (unsorted with `sort: none`), mean of the per-probe slopes. A probe that does not track `ct.T_name` (slope outside 0.5-2 or r < 0.9 over the casts) is dropped and named; with none usable, dT/dz falls back to `ct.T_name`, and the comment, the log and the run summary say so. `N2` stays on the CT pair |
| `sort_resolution` | `"noise"` \| `"sample"` | `"noise"` | What the temperature sort orders (the CT and the FP07 gradient alike; no effect on `density` or `none`). `noise` (the default since 2026-12): the temperature box-car averaged over the smallest number of samples m at which the trend's change across them reaches twice the noise of their mean, m = ceil((2 sigma / (\|trend\| dz))^(2/3)), with sigma the per-sample noise measured in the data from second differences; the measured samples are placed in that key's order. An overturn larger than m samples is still sorted out; a smaller one stays as measured; fewer than two such lengths in the window keep the measured order. `sample`: the raw samples, as before. Recorded in the `sort_resolution` attribute of `N2`, `dTdz` and their standard errors, on those whose gradient was temperature-sorted only (not under `sort: density` or `none`, where it has no effect; an FP07 `dTdz` is temperature-sorted under `density` too). See [sensor noise and the sort](#sensor-noise-the-sort-and-the-significance-gate) |
| `significance` | float | `3.0` | `K_T` and `Gamma` are NaN where `\|dTdz\|` < this x `dTdz_se`, `Gamma` and `K_rho` where `N2` < this x `N2_se`. `0`: no such gate, as before 2026-12 (the 1e-4 K/m and 1e-9 s⁻² floors always apply). Recorded in the `significance` attribute of the three coefficients. The gate selects on a noisy denominator, so the values that survive it are biased LOW near the threshold: where the true gradient is 3 standard errors, half the windows pass and their mean `K_T` is 0.69 of the truth (`K_rho` 0.82 with 48% passing); the bias is under 10% from about 4 standard errors up. Without the gate the mean is heavy-tailed and 1.3-2.2x HIGH there. A bin mean in weakly stratified water is therefore a mean over the windows that passed, not over the water: see [the table](../mixing_efficiency.md#what-the-significance-gate-does-to-a-mean) and compare `K_T_n` with `n_samples` (`binning.diagnostics: true`). NaN standard errors (`se_void`, [below](#inputs-without-sample-noise)) pass nothing |
| `salinity` | float \| `"measured"` \| `"hotel"` \| `null` | `null` | Salinity source for `N2`. `null` = the profile's own conductivity via TEOS-10 (else 35 PSU); a number = that fixed PSU; `"measured"` = C/T/P (TEOS-10); `"hotel"` (or `"hotel:<var>"`) = a [hotel](#hotel--hotel-file-external-telemetry)-injected salinity channel (default variable `salinity`). Use `"hotel"` for gliders/MicroRiders with no onboard conductivity but an external CTD feed |

#### Salinity noise and the sort

A salinity whose noise is large against its gradient scrambles the density
order: the sorted temperature profile comes out flatter than the measured one
(dT/dz low) and the sorted density profile steeper (N² high), so `K_T` and
`Gamma` come out high. With a measured or hotel salinity, under any `sort`,
the diss and chi `N2` carry `sort_kappa`, the median over windows of the
density-sorted over the temperature-sorted dT/dz (also per 50-dbar band, as
`sort_kappa_worst_band`). Under the default temperature sort the products'
dT/dz is spared, but a low κ still says the salinity is noisy (or the water
density-compensated), and N², `Gamma` and `K_rho` carry that salinity. Only windows whose measured-order gradient is at least
1e-3 K/m vote, so mixed layers stay out. A warning fires below 0.8 over the
cast, or below 0.6 in the worst band (the lowest of several noisy band medians
runs low by chance, so a band gets a stricter threshold). The profile product
records the median in its `N2` comment, and the run summary lists the files.

On stored products from the (unpumped) JAC CTDs of VMP-250s (2026-10,
30-40 casts per campaign), the chi-window dT/dz was 0.70-0.97 of the
temperature-sorted value (shorter windows worse), putting `K_T` 1.06-2.0x high;
the chi-window κ over the cast ran 0.80-0.97 by campaign, and the warning fired
on 0-3 of 30 casts where `K_T` is 1.06-1.18x high and on 13-20 of 30 where it is
about 2x high. On an unpumped SBE4 (VMP-5500) κ was 0.46-0.52. (These ratios
are against the raw-sample temperature sort, which sensor noise itself inflated
where the gradient is weak; they overstate the density sort's bias there. See
[below](#sensor-noise-the-sort-and-the-significance-gate).)
`sort: temperature` or `dTdz_source: fp07` fixes dT/dz; N² needs a better
salinity (a fixed value, or a hotel channel built from a T-S relation).

#### Sensor noise, the sort and the significance gate

A sort turns white sensor noise into a monotonic ramp. Sorting the raw 64 Hz
samples of a JAC_T (2.0-2.2 mK per sample on four instruments) over a 2-s
window inflated dT/dz on a linear synthetic profile with 2 mK of noise by
1.11x at 1e-2 K/m and 1.73x at 3e-3 K/m at a fall speed of 0.67 m/s, and by
1.05x and 1.45x at 1.0 m/s (mean of 600 windows each, standard error at most
0.013; a faster profiler takes a larger temperature step per sample against
the same noise); with `sort_resolution: noise` the median is within 3% of
the noise-free sorted field in 346 of 348 resolved cells of a Monte Carlo
(noise 0.1-2 mK, 1e-4 to 3e-2 K/m, 2- and 4-s windows at 0.3-1 m/s, with and
without overturns of Thorpe scale 0.1-1 m, 500 windows each; the other two
read up to +4.5%, where the raw-sample sort reads +43% to +75%). On 17 ARCTERX-2025 Interior casts (2,395 chi windows of 2 s, JAC_T at
2.0 mK per sample; the FP07s read 0.07-0.15 mK in the same water), sorting the
raw samples put N² 1.50x the unsorted value where N² is 1e-5 to 3e-5 s⁻² (19% of
windows) and dT/dz 1.12-1.18x where it is 3e-3 to 1e-2 K/m (22%); the
noise-resolved sort gives 1.03 and 1.00-1.03, and 0.96-0.97 of the FP07's own
sorted gradient where the raw-sample sort gave 1.08-1.10. `K_rho` and `K_T` in
those classes were 0.72-0.81x and 0.70-0.79x of what they are now. Above
1e-4 s⁻² and 3e-2 K/m nothing moves (under 0.5%).

`N2_se` and `dTdz_se` are stored beside `N2` and `dTdz` in every product that
carries them (in binned and combo products as the bin mean of the per-window
errors, not the error of the bin mean). They are the residual scatter about the
fitted line, not less than the sensor noise, so they hold sensor noise and
whatever a line does not fit, and no calibration or salinity bias. The
`significance` gate uses them: on the same casts it removes 4% of the `K_T`
windows (82% of the summed `K_T`), 27% of the `K_rho` windows (99% of the summed
`K_rho`; a 2-s window of this CTD cannot tell N² below about 2e-5 s⁻² from
zero) and 18% of the `Gamma` windows.

What is left of the sort's bias is low, never high. In a Monte Carlo of
sinusoidal overturns in a linear gradient (white noise 0.5-5 mK, 0.15-1 m/s,
1- to 4-s windows, 3e-4 to 3e-2 K/m, 400 windows per configuration), of the
116 configurations where at least 95% of windows pass the gate the median
dT/dz is within 3% of the noise-free sorted field in 108, high in none and low
in 8. In 7 of the 8 the sort did not run, because the trend was unresolved or
the window lay inside the overturn, so the value is the measured-order one
(0.77-0.95), exactly as with the raw-sample sort. In the other the box-car
length approaches the Thorpe scale, and the overturn is only partly sorted
out: at 0.6 m/s, a 2-s window, 1e-2 K/m and 5 mK the box-car is 22 samples
(0.21 m) against a Thorpe scale of 0.33 m, and dT/dz reads 0.88 ± 0.01 (the
raw-sample sort 0.92, the measured order 0.77). On the same 116 the raw-sample
sort is within 3% in 48 and high in 60, by up to 1.75x.

##### What the standard errors cover

They are the sensor-noise error of the window's own fitted line. From the same
Monte Carlo (z = error / reported standard error; its standard deviation is 1
for an honest error):

| Case | z standard deviation | Reading |
|------|----------------------|---------|
| White noise, linear profile (100 configurations) | 0.89-1.06 (`dTdz`), 0.90-1.08 (`N2`) | honest |
| White noise on a staircase or on overturns smaller than the window | 0.24-1.08 | honest to too large; the low end at 1e-2 K/m and above, where the misfit dwarfs the noise |
| Red noise, AR(1) with φ = 0.9 (linear profile, 100 configurations) | 4.2-8.5, median 5.4 | too small by that factor; nothing detects it, and the sort's inflation mostly survives too (1.18-1.55x where the raw-sample sort read 1.25-1.67x) |
| Window inside one overturn (0.6-m windows, 1-m wavelength; 1e-3 K/m and above at 0.5 mK) | 3.6-26 | too small, the same for `sample` and `sort: none`: the line fits the overturn's limb, and the background gradient is not in the window |

An FP07 `dTdz_se` is the mean of the per-probe errors. The probes sit in the
same water, so the misfit of a line to it is common to them and does not
average down; only their sensor noise does, and where that is all there is the
mean overstates the error by up to √2 for two probes (the safe side for the
gate). On the test cast the per-probe FP07 errors are 1.02-1.03 of the JAC_T's
(median over 99 windows): the misfit of the water, not the sensors.

##### Inputs without sample noise

The noise-resolved sort and both standard errors read the sensor noise from the
sample-to-sample differences and count each sample as an independent draw. A
channel interpolated onto the instrument's grid has no such noise and far
fewer independent samples than points: a **hotel** temperature (`ct.T_name:
sci_water_temp` on a glider) is a 0.2-1 Hz CTD record interpolated to 64 Hz.
There the sort finds nothing to resolve at 64 Hz and a standard error computed
as usual would be several times too small.

**A hotel channel gets its errors from its real samples.** The hotel merge
marks the samples that stand for a real source sample (the per-profile files
carry them as the variable's `hotel_measured_index` attribute), and the errors
are propagated from those through the interpolation: `dTdz_se = s * sqrt(sum
w²)` with `w` the weight of each real sample in the window's slope (those
inside the window and the nearest one on each side), `sqrt(2) s / D` between
two real samples a depth `D` apart, and the same for the two half-means of
`N2_se`. `s` is the larger of the second-difference scatter of the cast's real
samples (sensor noise plus whatever structure there is at their spacing) and
the rms residual of the line through the real samples setting the window.
`N2_se` and `dTdz_se` then carry a `se_basis` attribute (how many real
samples, the median per window, the scatter, the windows left without an
error) instead of `se_void`, the file logs one INFO line and the run summary
names the count of such files. Nothing needs configuring, and
`significance: 3` then keeps `K_T`, `Gamma` and `K_rho` wherever the CTD
resolves the gradient. The marks, not a statistic, say a channel is
interpolated: a merged channel takes this path even where its stored samples
would pass for a sensor's (float32 rounding does that to a derived salinity).

**A window needs two real samples inside it** (four then set its values: those
two and the nearest one on each side). With fewer, its `N2_se` and `dTdz_se`
are NaN, which fails the gate; `se_basis`, the INFO line and a run-summary
notice count those windows. For the 4-s chi and diss windows of the defaults:

| reference | real samples in a 4-s window | chi/diss-window errors |
|---|---|---|
| 1 Hz | 4 (3 with one dropped) | yes |
| 0.5 Hz | 2 or 3 (1 or 2 with one dropped) | yes, unless a sample is missing |
| 0.2 Hz | 0 or 1 | none: no `K_T`, `Gamma` or `K_rho` with `significance` above 0 |

The profile product's 2-dbar windows have errors where the instrument takes two
real samples to cross 2 dbar (slower than 0.2 dbar/s at 0.2 Hz), and a sample
of that product has one only where the windows its value is interpolated
between both do. `significance: 0` keeps the ungated values; longer windows
(`chi.fft_length` and `diss_length`) are the other way. Two is where the
synthetic casts below stop finding errors that are too small on profiles the
real samples resolve; it does not make them honest where they do not.

**The temperature sort is noise-resolved in real samples.** The noise of an
interpolated series sits in its real samples, and the interpolant carries it
from one to the next, so sorting the 64 Hz samples as they are orders that
noise into a gradient. Under `sort_resolution: noise` the key is therefore the
real samples' temperature averaged over `m = ceil((2 sigma / (|trend|
dz))^(2/3))` of them (made odd; sigma their scatter, dz their spacing in
depth), interpolated to the 64 Hz samples; a window holding fewer than two
such lengths keeps the measured order. The measured values are placed in that
order, and the errors follow the order used. `sort_resolution: sample` sorts
the raw samples, as before, and is biased where the real samples' noise rivals
the gradient across their spacing (below).

What these errors are: the scatter and misfit of the real samples' own line,
given the order. On synthetic casts (2-dbar windows at 0.1 and 0.3 m/s, real
samples at 0.2-1 Hz with 0.5-5 mK of noise, 3e-4 to 3e-2 K/m, 180
configurations per case; z = error / reported error, standard deviation 1 and
mean 0 when honest), by the number of real samples inside a window, on a
linear profile under the temperature sort: 0.90 with two (0.78-1.01 over the
configurations; `N2` 0.88, 0.78-0.97), 0.93 with three, 0.95 with five or
more, mean z within 0.08; 1.22 (1.01-1.42; `N2` 1.32, 1.11-1.53) with one,
which is refused. The fraction of windows 3 errors from zero is within 0.05 of
that under `sort: none` in every configuration with four or more inside. Under
`sort_resolution: sample` the mean z reached -1.5 to -1.8 and up to 96-98% of
windows passed the gate where 49% do unsorted. What they are not:

- **conservative for structure the real samples do not resolve.** Smooth 1.5
  mK structure at 2-10 m reads 0.93 (0.78-1.03; `N2` 0.97, 0.84-1.13) with
  three real samples in a window but 1.25 (0.89-1.56; `N2` 1.31, 0.91-1.65)
  with two, 1.5 m apart: too small in 14 and 20 of 30 configurations. An
  under-sampled staircase (3-m steps, 0.3-m interfaces) is too small at every
  count: 2.35 with two (to 6.5), 1.21 with five or more (to 4.9). The scatter
  is a MAD, which keeps sheets out of it;
- **exact for the interpolation used.** The weights assume a linear
  interpolation in sample number whatever `hotel.interpolation` is. For
  `pchip` (the default) and `cubic` the true weights have a norm 0.96 and 0.90
  of these (z sd 0.93-1.01 in a review Monte Carlo); `quadratic` and `slinear`
  are treated the same. The held kinds (`nearest`, `previous`, `next`, `zero`)
  are treated as linear too, though the series is stepped: untested;
- the error against a larger-scale background, as [above](#what-the-standard-errors-cover).

**Salinity.** A salinity derived from a merged conductivity uses that
channel's real samples; `stratification.salinity: hotel` its own channel's (a
sample perturb refilled is not real). `ct.align: true` (the default) shifts a
merged conductivity by whole samples, and its marks move with it, off the
temperature's: `N2_se` is then the larger of the error propagated from the
temperature's real samples and from the salinity's. A real temperature sensor
beside an interpolated salinity keeps its own `dTdz_se`, and `N2_se` comes
from the salinity's real samples (`se_basis` then starts "interpolated
salinity"). An interpolated salinity with no marks leaves `N2_se` void while
`dTdz_se` stands.

**Several casts, several profiles.** A cast with fewer than ten real samples,
or with no window holding two, has NaN errors. The file is void (`se_void`,
the WARNING) only when every cast is; otherwise `se_basis` says in how many
casts the errors were propagated and how many have none, and why. Each profile
file carries its own cast's text, and an FP07 `dTdz_se` (`dTdz_source: fp07`)
is judged per cast the same way. Binned and combo products, depth- and
time-binned, pool their profiles' texts the same way, a profile without text
counting where it holds a value; a time-binned product records that count as
`se_profiles` on `N2`, `N2_se`, `dTdz` and `dTdz_se` where they have no text.

**Everything else without sample noise is void.** When `ct.T_name` (or an FP07
series, or a per-sample salinity for `N2_se`) is low-passed, held, quantized
more coarsely than its noise, or interpolated by anything but the hotel merge,
the standard error is NaN throughout, the variables carry the reason in a
`se_void` attribute, the file logs one WARNING and the run summary lists it.
With `significance` above 0 the coefficients that need that error are then NaN
too: for such a deployment either set `significance: 0`, which gives the
ungated coefficients of earlier products, or use `dTdz_source: fp07` for the
temperature gradient (`K_T`; `Gamma` and `K_rho` still need `N2_se`). The test
(`processing.mixing.sample_independence`) and what it measured on real
channels are in that module: on 465 VMP-250 casts it refuses the JAC_T in
none, a slow FP07 channel in 8 of 930 and a fast one averaged to 64 Hz in 24
of 930 (casts where the bead resolves real structure at 64 Hz), and every
interpolated, pchip, held or 0.25-Nyquist low-passed copy of the JAC_T in 29
of 29 files. It does not catch a mild low-pass (0.5 Nyquist and above of a
JAC_T, 0.25 and above of ideal white noise; errors low by up to about √2) or
red noise.

##### Canonical form

Both keys follow the canonical-form rule below: `sort_resolution: sample` and
`significance: 0` are what the code did before they existed, so only those
values leave the CONFIG part of a stage signature as it was. The signature
also holds the engine fingerprint, which changes with any edit to the source,
so products made by an earlier release are recomputed either way unless
`$ODAS_TPW_ENGINE_FINGERPRINT` is pinned.

#### The default changed in 2026-10

`sort` defaulted to `density` until 2026-10 and now defaults to `temperature`,
because a temperature sensor is a steadier observation than a salinity derived
from a conductivity cell (the evidence is above). Every code release changes the
engine fingerprint in each stage signature, so a rerun after upgrading
recomputes products whatever `sort` says. The canonical form matters where the
fingerprint does not: with `$ODAS_TPW_ENGINE_FINGERPRINT` pinned, and when the
plot tools resolve a stage directory. There, a config that leaves `sort` unset
(or `null`) resolves to `temperature` and gets a new signature, so it never
picks up a density-sorted product; `sort: density` keeps the old one (since
2026-12 only together with `sort_resolution: sample` and `significance: 0`).

What changes in the products. N²: each parcel keeps its own salinity, so N² is
not forced positive the way a density sort forces it. On SN479_0006 (ARCTERX
2025, 263 windows of 2 dbar), 9% of windows had N² ≤ 0 under the temperature
sort, 0% under the density sort and 13% unsorted, and the negative windows sit
throughout the thermocline, not only in mixed layers. They are the noise tail
of an estimate that is unbiased in the mean: at 60-400 dbar the mean 2-dbar N²
was within 10% of a 10-20-dbar unsorted fit (and of a temperature-only N²),
while the density sort's ran 1.3x high (and 10-47x high on casts whose
conductivity was not aligned to the temperature). Downstream, `Gamma` and
`K_rho` are masked where N² is below the 1e-9 s⁻² floor, which drops that tail; average
N² over a bin before forming ratios if that matters. Chi windows are longer and
were barely affected (1 of 99 on the same cast). The effect on
existing campaigns, from the fleet comparison above: chi-window dT/dz steeper by
up to 1/0.70, so `K_T` lower by about 2x on the 2-s-window campaigns and by a
factor 1.06-1.18 on the 4-s ones; profile-scale N² goes from 1.12-1.48x the
unsorted value to 0.95-1.08x, so `Gamma`, which falls with both, drops further.
`sort_kappa` is still reported (above). Where the water column holds real
density-compensated inversions (a salinity-stabilized temperature inversion is
kept, since the sort follows the local temperature trend; a compensated
intrusion smaller than five windows is not), set `sort: density`.

---

### `parallel` — Parallel Processing

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `jobs` | int | `1` | Number of parallel workers (0 = auto-detect cores) |

---

### `instruments` — Per-Instrument Overrides

Overrides keyed by serial-number identifier, matched against the parent directory of each `.p` file (e.g. `ARCTERX/VMP/SN465` → `SN465`). Default: `{}` (no overrides).

**The key is the raw directory name, and it must match exactly.** It is not the
serial number from the file's config: `.p` files in `VMP/` take the key `VMP`,
and fp07-cal output in `patched/` takes `patched`. Two checks keep a mismatch
from passing silently:

- **A key must be a string.** YAML loads `465:` as an integer and
  `2017-10-24:` as a date, neither of which can ever equal a directory name,
  so the config is refused at load with a message to quote it (`'465':`).
- **A key that matches no input file of the run is reported** at run start (at
  WARNING) and as a `notice:` line in the run summary, whichever settings it
  holds: its settings were not applied anywhere. It is a notice, not an error,
  because a shared config may carry keys for instruments a given run does not
  include.

**Each key versions only the stages it reaches.** The block feeds the stage
signature so a change re-versions the affected output, but `fp07_tau_scale` is
consumed only by the chi computation, so it versions **chi** and not **diss** —
setting it does not force an epsilon recompute that could not change a value
(verified bit-identical over 34 820 `epsilon`/`FM`/`fom`/`var_resolved` values).
`exclude_shear_probes` reaches diss directly and chi transitively through
Method 1's `epsilonMean`, so it versions both. `exclude` is split entry by
entry: a shear entry versions both, a thermistor entry versions chi only. An
instrument whose settings are all irrelevant to a stage is dropped from that
stage's hash entirely, so a config carrying only a chi-side knob hashes
identically to one with no `instruments` at all.

| Inner key | Type | Description |
|-----------|------|-------------|
| `exclude_shear_probes` | list of strings | Probe names (e.g. `["sh2"]`) to suppress for this instrument. The named probe is NaN'd before `mk_epsilon_mean`, so it is excluded from the multi-probe `epsilonMean` and from chi Method 1 (which uses `epsilonMean`). Whole deployment only; an unknown name is warned about and ignored |
| `exclude` | list of mappings | One probe (shear **or** thermistor) masked over a pressure and/or time window, the same way. Each entry is `{probe, P_min, P_max, start, stop, reason}`. An unknown probe is an error wherever the entry selects a window. See [`exclude`](#exclude--a-probe-bad-over-a-depth-or-time-window) below |
| `fp07_tau_scale` | dict | Per-thermistor multiplier on the FP07 time constant, e.g. `{T1: 0.30, T2: 0.75}`. Keys accept the bead name (`T1`) or the gradient channel (`T1_dT1`); values must be finite and > 0. Default `{}` = every probe on the tau model, bit-identical to before |
| `fp07_response` | path or list of paths | Measured per-bead response corrections from `fp07-pair fit` (`<CONFIG_DIR>/...` or relative to the working directory, like other paths). Hashed by content; versions chi only. **Mutually exclusive with `fp07_tau_scale`.** See [`fp07_response`](#fp07_response--a-measured-per-bead-correction) below |
| `fp07_slow_response` | dict | A bead's slow parallel response path, keyed by **bead serial**: `{T2005: {beta, tau_s_ms, first, last}}` or a list of spans per bead. Hashed by value (spans as epoch seconds); versions chi only. **Mutually exclusive with `fp07_tau_scale` and `fp07_response`.** See [`fp07_slow_response`](#fp07_slow_response--a-beads-slow-response-path) below |

```yaml
instruments:
  SN465:
    exclude_shear_probes: ["sh2"]
  SN194:
    fp07_tau_scale: {T1: 0.30, T2: 0.75}
```

#### `exclude` — a probe bad over a depth or time window

A shear probe can develop a **pressure-related fault**: bad inside a depth
window, fine above and below it. `exclude_shear_probes` can only drop it for
the whole deployment. CASPER-West 2017, VMP-250IR SN 194, is the case that
needed this: `e_2/e_1` reached 15-18x in a 20 m window from 10-16 while
65-130 m stayed at 1.01-1.02, then on 10-24 the probe failed at every depth.
`epsilonMean` was biased up to 4.25x in the window, and **no QC caught any of
it** (sh2's Lueck `FM` peaked near 0.92, under the ATOMIX 1.15 reject threshold).
That is what a declarative exclusion is for:

```yaml
instruments:
  SN194:
    exclude:
      # sh2 develops a pressure-related fault; bad in a window, good below it
      - probe: sh2
        P_min: 30            # dbar, inclusive; omit for no lower bound
        P_max: 70            # dbar, exclusive; omit for no upper bound
        start: "2017-10-09T00:00:00Z"    # inclusive; omit for no start bound
        stop:  "2017-10-24T00:00:00Z"    # exclusive; omit for no stop bound
        reason: "pressure-related fault, window opens ~10-09"
      # ...then it fails outright at every depth
      - probe: sh2
        start: "2017-10-24T00:00:00Z"
        reason: "probe failed; e_2/e_1 = 0.37-0.82 at all depths"
```

| Key | Required | Meaning |
|-----|----------|---------|
| `probe` | yes | A shear probe (`sh1`, `sh2`, ...) or a thermistor (`T1`, `T2`, ...; the gradient-channel spelling `T1_dT1` also works, as for `fp07_tau_scale`, and is treated as `T1` everywhere) |
| `reason` | yes | Why. Written into the product next to the windows it masked |
| `P_min`, `P_max` | no | Pressure window `P_min <= P_mean < P_max` [dbar] |
| `start`, `stop` | no | Time window `start <= t < stop`, ISO-8601 (`"2017-10-09T00:00:00Z"`, or a bare date). A time without a zone is UTC |

- **A window is masked when every bound the entry gives holds**; an omitted
  bound is unbounded, so an entry with no bounds is the whole deployment.
  Entries are independent (their union is masked), so a window that moves can
  be several entries.
- **What is tested** is what the product stores for each estimation window:
  `P_mean` (mean pressure over the window) and `t` (its center time). A
  window with a NaN `P_mean` cannot be placed and is not masked by a pressure
  bound.
- **The masking is exactly `exclude_shear_probes`'s, restricted to the
  window.** The probe's own estimates are set NaN there before
  `mk_epsilon_mean` / `mk_chi_mean`: `epsilon` and `e_N` for a shear probe,
  `chi`, `chi_N` and `epsilon_T` for a thermistor. So a shear entry removes the
  probe from `epsilonMean`, and through it changes chi Method 1 (every
  thermistor's kB, so `chi`, `chiMean`, ...), `epsilon_paired`, `K_rho` and
  `Gamma`. A thermistor entry removes the bead from `chiMean` and
  `chiLnSigma`, and so changes `K_T` and `Gamma`; it never touches epsilon.
  Outside the window the probe is untouched. Per-probe metadata (`fom`, `FM`,
  `K_max`, the spectra) is kept, as by every per-probe cut, since it is what
  showed the fault.
- **Validation at load:** an unknown key, a missing `probe` or `reason`, a
  probe name that is neither `sh<N>` nor `T<N>`, `P_min >= P_max`,
  `start >= stop`, or a time that is not ISO-8601 is an error naming the
  instrument and the entry (`instruments.SN194.exclude entry 2 (probe 'sh2')`).
- **At run time** a probe the instrument's data does not carry is an error,
  naming it, like an unmatched `fp07_tau_scale` key -- but only for a profile
  in which the entry's window selects at least one window. Probes are
  removable: an entry for a probe that was taken off the instrument after its
  window (sh2 above, had it been pulled on 10-24) must not fail every later
  profile, while a typo still fails each profile the entry reaches. A
  thermistor entry is checked only when chi runs.
- **Recorded in every product it changed.** Each entry is written to the
  global attributes of the per-profile files it reaches as
  `probe_exclusion_<n>_probe`, `_reason`, the bounds it gives (`_P_min`,
  `_P_max`, `_start`, `_stop`; an absent one is unbounded), `_masked_in`
  (`diss` or `chi`, the product whose probe it masks) and `_n_windows`, the
  number of that product's windows it masked in the profile (zero included).
  `<n>` is the entry's 1-based position in the list. A shear entry is
  recorded on the diss file and again on the chi file, where `_masked_in` is
  `diss` and a `_comment` says it reaches the file through `epsilonMean`; a
  thermistor entry is recorded on the chi file only. The binned and combo
  products carry no per-profile attributes; the entries that reach them are
  recorded in their stage directory's `.params_sha256_*` signature file (the
  canonical config the directory was made from), as in every diss and chi
  stage directory.
- **The run summary** gets one `notice:` line per entry with the windows it
  masked in the files processed by that run, worded as a warning when it
  masked none (a wrong year, a depth in meters where dbar was meant), and a
  thermistor entry that was not applied because chi did not run (its probe
  name was then not checked either). An instrument key that matches no input
  file is reported once for all its settings (see
  [`instruments`](#instruments--per-instrument-overrides) above).
- **Versioning.** Diss (and `diss_binned`, `diss_combo`) hashes only the shear
  entries; chi (and `chi_binned`, `chi_combo`) hashes every entry, since a
  shear entry reaches it through `epsilonMean`. Each entry keeps its number in
  the hash, because the number names its attributes, so a thermistor-only
  entry leaves the epsilon output reusable but removing an entry ahead of a
  shear entry does not. Values are normalized (`30` = `30.0`, a quoted
  timestamp = an unquoted one, `T1_dT1` = `T1`); `reason` is hashed because it
  is written into the products. An empty list hashes as absent. `exclude` and
  `exclude_shear_probes` can be combined.

#### `fp07_tau_scale` — when two beads do not agree

Chi is computed by fitting a Batchelor/Kraichnan spectrum, attenuated by the
FP07 transfer function `|H(f)|² = 1/(1 + (2πf·τ)²)`, to the observed gradient
spectrum. Until now `τ` came from a single model
([`fp07_tau`](../../src/odas_tpw/chi/fp07.py) — `lueck` for `single_pole`,
`goto` for `double_pole`) and was shared by every thermistor on the
instrument. Two beads on one probe head can have materially different
response, and that assumption then biases them apart.

The symptom is a **large, persistent chi disagreement between the two
thermistors that varies with `K_max_ratio`** (= `K_max/kB`, how much of the
Batchelor rolloff is resolved rather than extrapolated). On ARCTERX-2022:

| unit | `chi(T1)/chi(T2)` | across `K_max/kB` quartiles |
|---|---|---|
| SN 194 | 1.77x | 2.27 → 1.83 → 1.67 → 1.54 |
| SN 428 | 0.72x | 0.59 → 0.71 → 0.77 → 0.80 |

Both trend toward 1 as more of the spectrum is resolved. That slope is the
diagnostic: a **flat gain** error (wrong `diff_gain`, bridge gain, `E_B`) is
`K_max_ratio`-independent, whereas a **response** error is amplified exactly
where the extrapolation carries the most weight. Note also that chi goes as the
gradient *squared*, so a 1.77x chi ratio is only a 1.33x response difference —
easy to under-rate.

Fitting one τ per bead collapsed both units to 1.03x with the quartile spread
falling from 1.47x/1.37x to 1.13x/1.11x.

The applied multipliers are recorded on the chi product as
`fp07_tau_scale_<channel>` (only for probes actually scaled, so an untouched
file carries no misleading `1.0`) alongside `fp07_tau_model`, so a chi file is
traceable to the τ that produced it without the config.

The value is a **multiplier on the model**, not an absolute τ, so the model's
speed dependence survives — a scale factor on `τ(U)` is what the data
constrain. A typo'd probe name **raises** rather than being ignored: a
silently-uncorrected probe would bias chi by the square of the response error
with no downstream symptom.

Caveats before reaching for it:

- **`fom` will not tell you which bead to trust.** On ARCTERX-2022 it was
  ~1.000 for *both* beads on both units — the fit is formally excellent for
  each, they simply fit to chi values a factor apart. `chi.fom_max` is blind
  to this.
- **It makes the beads agree with each other; it does not make either
  right.** Anchor the absolute level separately — e.g. restrict to
  `K_max_ratio > 1.2`, where extrapolation is smallest, and test the
  Osborn-Cox balance against the shear-probe epsilon.
- **Fit it per method.** The τ that unifies the beads under Method 1
  (`use_epsilon: true`, kB fixed by the shear epsilon) is not identical to the
  Method 2 value, because the two methods weight the spectrum differently.
- **Check it is stable in time.** A τ that drifts over a deployment is
  fouling or damage, not a probe constant, and a single value is then wrong.

#### `fp07_response` — a measured per-bead correction

`fp07_tau_scale` is one number per bead, fitted so integrated chi agrees. It
cannot follow a shape difference, and it absorbs any flat gain between the
beads into the response. `fp07_response` measures each bead's response
relative to its partner from the ratio of their gradient spectra (no
turbulence model involved), segmented in time, and checks every file against
it before applying it:

```yaml
instruments:
  SN194:
    fp07_response:
      - <CONFIG_DIR>/fp07pair/fp07pair_SN194_T1592-T2005_20220321T0359Z.nc
      - <CONFIG_DIR>/fp07pair/fp07pair_SN194_T1592-T2005_20220328T2114Z.nc
```

On the ARCTERX-2022 SN 194 / SN 428 example above, it took the
`K_max_ratio` quartile spread of `ln(chi2/chi1)` from -0.37 / +0.24 to
-0.04 / +0.03 (190-profile subset, Method 1) and more than halved the
per-window scatter. The pair's geometric-mean chi stays on the tau model, and the
residual ratio sits at the flat gain `ln G`, which is not a response and is
not removed.

- A file that matches no listed correction is an **error**. List every file
  the fit wrote for the instrument, including any `*_notapplied.nc` records,
  which cover the spans of refused segments.
- The chi product records `fp07_response_applied`, `fp07_response_reason`
  and the factor itself (`fp07_response_f`, `fp07_response_ln_e`).
- Workflow, report fields and caveats: [`docs/fp07pair/runbook.md`](../fp07pair/runbook.md).

#### `fp07_slow_response` — a bead's slow response path

Some beads respond through a slow parallel path as well as the usual fast
pole. Bead T2005 (SN 194 T2, 2021-06-29 to 2022-06-20) loses ~12% of its
amplitude through a ~110 ms path (issue #252):

```
|H_slow(f)|^2 = |(1 - beta) + beta / (1 + i 2 pi f tau_s)|^2
```

It is 1 at f → 0 and `(1-beta)^2` above its ~1-1.5 Hz corner, so across the
chi band (from bin 2, 4 Hz at a 0.5-s FFT) it is a nearly flat 0.77-0.79 in
power, and the bead's chi reads ~20-25% low. Neither the chi spectra (first bin 2 Hz at a 0.5-s FFT) nor
`fp07-pair` (which calls it `ln G`) can see the corner; it was measured from
8-s spectra of the time series.

```yaml
instruments:
  SN194:
    fp07_slow_response:
      T2005: {beta: 0.124, tau_s_ms: 110,
              first: "2021-06-29T18:00:00Z", last: "2022-06-20T08:30:00Z"}
```

| Field | Meaning |
|---|---|
| key | The bead serial as the `.p` configuration names it (`T` + digits), matched on each file's thermistors as `fp07-pair` matches them. Not the channel: the correction follows the bead wherever it is mounted |
| `beta` | Fraction of the response through the slow path, `0 <= beta < 1`. T2005: 0.124 (0.122-0.128 per deployment; 0.09-0.13 across single-pole model choices) |
| `tau_s_ms` | Its time constant [ms], > 0. Held fixed in frequency (not scaled with speed). T2005: 110 (105-112) |
| `first`, `last` | Mandatory span, UTC, inclusive, tested against each file's `start_time`. Quoted or unquoted ISO-8601; a bare date is 00:00 UTC. A list of spans per bead is allowed; they may not overlap |

- chi divides the bead's observed **and** noise spectra by `|H_slow|^2` in
  every bin, unweighted, before anything else uses them (both methods, the
  detection gate, band, fom, K_max_ratio). Each bin keeps its S/N: under
  Method 1 the detection gate is unchanged, K_max is unchanged or one bin
  lower (the band's edge is set by the model against the divided noise,
  issue #284), and where the band is the same chi rises by a weighted mean
  of 1/e over it (1.18-1.30x for T2005); under Method 2 chi rises by about
  the same factor and the fitted kB hardly moves (1/e is nearly flat in band;
  on synthetics under the clipped estimator the kB ratio was 1.000-1.015).
  The stored spectra stay raw.
- **Calibrated temperature only** (`fp07.calibrate: true`, or `fp07-cal`
  patched files): `|H_slow(0)| = 1` is relative to the DC level that
  calibration fixes.
- **Assumption A1:** the bead is corrected to its partner's norm. T1592 reads
  like T1593 on the same port and every other pair checked is flat; whether
  the norm itself has a slow path is untested (JAC_T cannot test it, its own
  response time sits on tau_s). If it had one, T2005 would be under-corrected,
  never over-corrected.
- **Refused beside `fp07_tau_scale` or `fp07_response`** on the same key: both
  were fitted on spectra that already contain the path (ARCTERX-2022's tau
  scales; an `fp07-pair` correction's `ln e`), so stacking corrects the bead
  twice.
- A file without the bead keeps its chi and records only the beads it carries
  (`fp07_slow_response_serials`). A file with it outside every span is
  computed uncorrected and says so (`fp07_slow_response_applied = 0`,
  `..._reason`); the run summary names such files, and any bead key that
  matched no thermistor, with the beads it was compared against. A bead on two
  channels of one file inside its span, or a file whose configuration cannot
  be read, is an error; outside every span the doubled serial is a
  placeholder, recorded and otherwise ignored.
- **Guard.** Each chi file records its own change in median
  ln(S_bead/S_partner) from 0.25 to 2 Hz (32-s windows, 8-s Hann segments of
  the gradient) as `fp07_slow_response_delta_measured_<channel>`, beside the
  prediction `..._delta_predicted_<channel>`, and the per-window values
  (`..._guard_lnr_lo/hi_<channel>`). A verdict needs 40 windows, so perturb
  pools each `.p` file's profiles and warns (log and run summary) when the
  file's change is more than 0.10 from the prediction: on 85 healthy T2005
  files the difference was -0.08..+0.01 (5-95%), while a swapped probe flips
  its sign and a faded path sits ~+0.18 off. It never refuses. Files with too
  few windows for a verdict are named too. Each file's outcome is kept as
  `chi_NN/<stem>.fp07_slow_response.json` (measured, predicted, windows,
  verdict, software version), so a rerun that skips the file from its cache
  repeats its notices; the cache itself ignores the file.
- Also recorded: `..._bead_`, `..._beta_`, `..._tau_s_ms_`, `..._span_` and
  `..._guard_<channel>` (the verdict), with `fp07_slow_response_model` stating
  the convention. perturb-diag draws the factor into the bead's model curve.

---

## Diagnostics

Several sections include a `diagnostics` flag. When set to `true`, additional diagnostic variables (standard deviations, sample counts, etc.) are included in the output. The chi binned and combo products' `n_samples`, `K_T_n`, `Gamma_n` and `K_rho_n` are not diagnostics in this sense: they are always written. Toggling diagnostics does **not** create a new output directory — the hash excludes the `diagnostics` key.
