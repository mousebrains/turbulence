# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Standard errors of the background stratification, and what they gate
  (`N2_se`, `dTdz_se`; `stratification.sort_resolution`,
  `stratification.significance`; issue #284).** Every stratification window
  now reports one-sigma standard errors beside `N2` and `dTdz`, in the
  profile, diss, chi, binned and combo products of perturb and in
  `L4_chi_epsilon.nc` and the binned products of `rsi-tpw pipeline`:
  `dTdz_se = s / sqrt(Sxx)` of the fitted line and `N2_se` the same for the
  two half-means of the buoyancy variable, with `s` the residual scatter, not
  less than the sensor noise measured in the data from second differences. In
  binned and combo products each is the bin mean of the per-window errors, not
  the error of the bin mean. Two new keys, in perturb's `stratification:`
  block and, for `rsi-tpw pipeline`, in a new `stratification:` section of the
  rsi-tpw config and as `--sort-resolution` / `--significance`
  (`run_pipeline(sort_resolution=, significance=)`):
  `sort_resolution` (`noise`, the default, or `sample`) and `significance`
  (default 3; 0 = no gate). `sort_resolution: sample` with `significance: 0`
  is what the code did before, and reproduces earlier `N2`, `dTdz`, `K_T`,
  `Gamma` and `K_rho` bit for bit on both paths (the library functions perturb
  calls: 7,560 arrays, 186,078 values, of a 540-case fuzz against main; `rsi-tpw pipeline`: 49 chi windows of
  `tests/data/SN479_0006.p`). In perturb those two values also leave the
  config part of the stage signature as it was; the defaults do not, so
  earlier products are recomputed. New attributes: `sort_resolution` on `N2`,
  `dTdz` and their errors where the gradient was temperature-sorted (not under
  `sort: density` or `none`), `significance` on `K_T`, `Gamma` and `K_rho`,
  and `se_void` where a standard error is NaN throughout (below). Scope of the
  errors, from a Monte Carlo (400 windows per configuration): honest for white
  sensor noise on a linear profile (z-score standard deviation 0.89-1.06 over
  100 configurations), honest to too large on a staircase or on overturns
  smaller than the window (0.24-1.08), too SMALL by 4.2-8.5x for AR(1) red
  noise with phi = 0.9, and too small (z sd 3.6-26) for a window lying inside
  one overturn. An FP07 `dTdz_se` is the mean of the per-probe errors, not
  their quadrature sum over n: the probes share the water's misfit to a line.
- **`processing.mixing.sample_independence`: no standard error from a series
  that has no sample noise (issue #284).** The noise-resolved sort and the
  standard errors read the sensor noise from sample-to-sample differences and
  count each sample once. A slow channel interpolated onto a faster grid, a
  low-passed, held or coarsely quantized one has neither property: 8x linear
  interpolation of a 2 mK JAC_T reads 1e-15 K of noise and claims 8 times the
  data. The stratification functions now return NaN standard errors for such
  an input (temperature: both; a per-sample salinity: `N2_se`), which fail the
  significance gate; the products carry the reason in `se_void`, each file
  logs one WARNING, and perturb's run summary lists the files. A perturb
  hotel channel (`ct.T_name: sci_water_temp` on a glider, a CTD record
  interpolated onto the MicroRider's 64 Hz grid) is such a series, and gets
  its errors from its real samples instead (next entry); what is still void
  is an interpolated series whose real samples nobody marked (`rsi-tpw
  pipeline` under `sort_resolution: sample`, a low-passed or held channel, a
  direct call without `T_measured`), for which `significance: 0` gives the
  ungated coefficients of earlier products. On 465 VMP-250 casts the test refuses the
  JAC_T in none, a slow FP07 channel in 8 of 930 and a fast one averaged to
  64 Hz in 24 of 930, and every interpolated, pchip, held or 0.25-Nyquist
  low-passed copy of the JAC_T in 29 of 29 files. It does not catch a
  low-pass at 0.5 Nyquist or above (0.25 for ideal white noise), nor red
  noise.
- **Standard errors for a hotel (interpolated) stratification reference, from
  its real samples (`se_basis`; issue #284).** perturb's hotel merge now
  records which samples of a merged channel stand for a real source sample
  (`pf.hotel_measured[<output name>]`, a boolean array on the channel's axis:
  the target sample nearest each finite source sample inside the file, or,
  where the merge blanked that one at a gap edge or the start of coverage,
  the finite target on its other side; `interpolate_hotel(..., measured={})`
  returns the same by source name), and the per-profile NetCDF carries it as
  the variable's `hotel_measured_index` attribute (profile-local indices), so
  the diss and chi stages, which read that file, have it too.
  `sorted_stratification` and `profile_stratification_full` take `T_measured`
  / `S_measured`. A mask is provenance: a series that has one takes the
  real-sample path whatever `sample_independence` says of it (stored as
  float32, a salinity derived from a merged conductivity and temperature
  passes that statistic on rounding noise, and its chi-window `N2_se` was then
  a sensor's, several times too small, while the profile product's was void).
  perturb passes a mask only for merged channels, so a real sensor's result
  is what it was.
  The errors are propagated from the real samples through the interpolation
  and the estimator: a window's slope is a linear combination of its 64 Hz
  samples, each a linear interpolation of the two real samples around it, so
  `dTdz_se = s_T * sqrt(sum w_j^2)` over the real samples that set the
  interpolant in the window (those inside and the nearest on each side), and
  `N2_se = g * s_b * sqrt(sum w_j^2) / dz` for the two half-means; between
  two real samples a depth D apart that is `sqrt(2) * s_T / D`. `s_T` is the
  larger of the MAD-based second-difference scatter of the cast's real samples
  (sensor noise plus structure at their spacing) and the rms residual of the
  line through the real samples setting the window. `N2_se` and `dTdz_se`
  then carry `se_basis` (the count of real samples, the median per window,
  the scatter, the windows without an error) and no `se_void`, the file logs
  one INFO line instead of the WARNING, and the run summary says which files.
  So a glider product keeps `K_T`, `Gamma` and `K_rho` at the default
  `significance: 3` wherever its CTD resolves the gradient. No new
  configuration key.
  - **Salinity.** A salinity derived from a merged conductivity uses that
    channel's real samples, a hotel salinity channel its own (samples perturb
    refilled are not real). `ct.align: true` (the default) shifts a merged
    conductivity by whole samples and its marks move with it, so they no
    longer coincide with the temperature's: `N2_se` is then the larger of the
    propagation from the temperature's real samples and from the salinity's
    (z sd 0.88-1.04 on synthetic casts with the two 0, 11 and 32 samples
    apart, n = 2,440 windows each). A real temperature sensor beside an
    interpolated salinity (`salinity: hotel` with a JAC_T) keeps its own
    `dTdz_se` and gets `N2_se` from the salinity's real samples (its
    `se_basis` starts "interpolated salinity"); that counts the temperature's
    noise at one sample in 64 as if it were all, so it is slightly large. A
    refused salinity with no marks leaves `N2_se` void while `dTdz_se` stands.
  - **A window needs two real samples inside it**
    (`mixing.SE_MIN_REAL_SAMPLES`; four then set its values); with fewer its
    errors are NaN, which fails the gate. `se_basis`, the INFO line and a
    run-summary notice count such windows. A 4-s chi or diss window keeps its
    errors on a 1 Hz CTD (four inside; a single dropped sample does not void
    it) and on a 0.5 Hz CTD (two or three inside); on a 0.2 Hz CTD it holds
    none or one and has no `N2_se`/`dTdz_se`, so no `K_T`, `Gamma` or `K_rho`
    at `significance > 0` (the profile product's 2-dbar windows have them
    where the vehicle is slower than 0.2 dbar/s; `significance: 0` keeps the
    ungated values).
  - **In the profile product a sample has an error only where the windows its
    value is interpolated between both have one**, so a window without an
    error does not borrow its neighbor's.
  - **A file is void only when every cast is.** One void cast (a real sensor
    refused by `sample_independence`, or a hotel cast with too few real
    samples) used to make its note the file's `se_void`, drop `se_basis` and
    fire the WARNING while the other casts carried finite errors. The casts
    are now pooled (`mixing.pool_se_basis`): in how many the errors were
    propagated, the range of the scatter, the windows without an error summed,
    and how many casts have none and why. Binned and combo products pool their
    profiles' `se_basis` / `se_void` the same way instead of taking the first
    profile's text and counts.
  - **The temperature sort of a hotel reference is now noise-resolved too,
    in real samples, which changes its `N2` and `dTdz`.** With no 64 Hz noise
    to measure, the sort ordered the interpolated samples as they were, and
    the real samples' noise, carried by the interpolant, was ordered into a
    gradient. The key is now the real samples' temperature averaged over
    `m = ceil((2 sigma / (|trend| dz))^(2/3))` (made odd) of them, with sigma
    their scatter and dz their spacing in depth, carried to the 64 Hz grid by
    linear interpolation in sample number; a window with fewer than two such
    lengths keeps the measured order, as for a real sensor. The measured
    values are placed in that order (sorting the real samples and
    re-interpolating would change the values between them, which no other
    sort here does). The error follows the order actually used: each
    sample's weight is that of the position it was put in. The order's own
    dependence on the noise is not propagated; the Monte Carlo shows it need
    not be. `sort_resolution: sample` and the other sorts order as before.
  - **Other interpolations.** The weights assume a linear interpolation in
    sample number whatever `hotel.interpolation` is. For `pchip` (the
    default) and `cubic` the true weights have a norm 0.96x and 0.90x of
    these (brute force, one 4-s window each) with z sd 0.93-1.01 in a review
    Monte Carlo; `quadratic` and `slinear` are treated the same; the held
    kinds (`nearest`, `previous`, `next`, `zero`) are treated as linear too
    and are untested.
  - Monte Carlo (2-dbar windows, 0.1 and 0.3 m/s, real samples at 0.2, 0.5
    and 1 Hz with 0.5, 1 and 5 mK of white noise, pchip and linear to 64 Hz,
    3e-4 to 3e-2 K/m; 180 configurations per case; z = error / reported error
    against the unsorted noise-free estimate, standard deviation 1 and mean 0
    when honest), temperature sort, by the number of real samples INSIDE a
    window: pooled z sd, and its range over the configurations with 300 or
    more such windows:

    | case | inside | windows | `dTdz` z sd | `N2` z sd |
    |---|---|---|---|---|
    | linear | 1 (refused) | 34,509 | 1.22 (1.01-1.42) | 1.32 (1.11-1.53) |
    | linear | 2 | 62,559 | 0.90 (0.78-1.01) | 0.88 (0.78-0.97) |
    | linear | 3 | 34,523 | 0.93 (0.84-1.01) | 0.92 (0.83-1.00) |
    | linear | 4 | 64,178 | 0.93 (0.84-1.01) | 0.92 (0.83-1.02) |
    | linear | 5 or more | 202,315 | 0.95 (0.88-1.09) | 0.94 (0.86-1.09) |
    | smooth 1.5 mK at 2, 4.5, 10 m | 2 | 62,559 | 1.25 (0.89-1.56) | 1.31 (0.91-1.65) |
    | same | 3 | 34,523 | 0.93 (0.78-1.03) | 0.97 (0.84-1.13) |
    | same | 4 | 64,178 | 0.94 (0.74-1.15) | 0.99 (0.80-1.22) |
    | same | 5 or more | 202,315 | 0.94 (0.61-1.21) | 0.98 (0.64-1.38) |
    | staircase (3-m steps) | 2 | 62,480 | 2.35 (0.78-6.48) | 1.58 (0.77-2.47) |
    | same | 3 | 34,206 | 1.58 (0.87-3.27) | 1.42 (0.87-2.69) |
    | same | 4 | 65,238 | 1.88 (0.88-6.29) | 1.57 (0.86-4.75) |
    | same | 5 or more | 201,565 | 1.21 (0.75-4.88) | 1.06 (0.73-3.61) |
    | linear, salinity noise 2e-3 | 2 | 62,340 | 0.91 (0.81-1.06) | 0.92 (0.80-1.15) |
    | same | 3 | 35,003 | 0.93 (0.87-1.00) | 0.91 (0.85-0.96) |
    | same | 4 | 62,668 | 0.93 (0.82-1.01) | 0.92 (0.85-1.00) |
    | same | 5 or more | 203,386 | 0.95 (0.85-1.03) | 0.95 (0.84-1.07) |

    The minimum of two rests on the linear rows and on a review Monte Carlo
    that grouped the same way (1 mK, pchip, 2-9k windows a group: 3 inside
    0.58-0.99, 2 inside 0.51-1.01, 1 inside 1.72-1.77). The errors are NOT conservative for
    structure the real samples do not resolve. With two inside, the smooth
    2-m structure is such structure (samples 1.5 m apart): above 1.3 in 14
    (`dTdz`) and 20 (`N2`) of 30 configurations. The staircase is too small
    at every count, above 1.3 in 52 and 48 of 240 groups: the MAD keeps
    sheets out of the scatter, so under-sampled steps are not in the error.
    Mean z stays within 0.08 on the linear profiles at every count.
  - Sort against no sort (same grid, windows with four or more inside, 150
    configurations of 2,000 windows): on linear profiles z sd is 0.86-1.02
    for both, mean z -0.08 to +0.06 sorted and -0.04 to +0.06 unsorted, and
    the fraction of windows 3 errors from zero is within -0.01 to +0.04
    (`dTdz`) and 0 to +0.05 (`N2`) of the unsorted one in every
    configuration. Under the plain sample sort the mean z reached -1.5 and up
    to 0.96 of windows passed where 0.49 do unsorted (-1.76 and 0.98 in the
    review's runs on the same grid). With smooth structure the sorted mean z
    leaves +-0.3 in 8 of 150 configurations (all at 3e-3 K/m and 0.1 m/s,
    where a 1.5 mK, 2-m wave inverts the gradient; read as the sort removing
    real inversions against an unsorted truth, not verified separately). With
    a salinity gradient the sorted `dTdz` sits up to +0.32 errors from the
    unsorted truth: the sort fits CT at the window's median SA, the unsorted
    estimate CT at each sample's, 6e-5 K/m apart on the noise-free field (as
    for a real sensor).
  - On two files of a 72-day glider deployment (a run on files outside this
    repository; 1,849 chi windows of 4 s, CTD at 1.0 Hz, four real samples
    inside every window, none voided), with the deployment's `ct.align:
    false`: both errors finite in every window, scatter 1.3-1.4 mK, median
    `|dTdz|/dTdz_se` 5.3 and 5.5, median `N2/N2_se` 2.0 and 1.9; against
    `significance: 0`, `K_T` is kept in 71% and 75% of windows, `Gamma` in
    42% and 39%, `K_rho` in 41% and 38% (all three were NaN throughout
    before). Against the plain sample sort, `dTdz` changed in 58 of the 1,849
    windows, toward zero in all of them, as it must by construction (a key
    averaged over more samples sorts less); median 0.965 of the old
    value, 5th percentile 0.43; all between 1e-3 and 2.6e-2 K/m. `N2` changed
    in 50, smaller in 74% of them: nothing forces its direction. The median
    ratio is 1.000 in every decade of gradient. With `ct.align: true` (the
    default) the merged conductivity is shifted 11 and 12 samples on these
    files, the errors stay finite in every window, median `N2/N2_se` is 2.4
    and 2.3, and `Gamma` is kept in 48% and 44%, `K_rho` in 47% and 43%
    (`N2` itself moves with the shift: median 0.94-0.99 of the unaligned
    value by decade above 1e-6 s^-2).
- **The chi spectral-QC gate on `K_T` and `Gamma` is now visible in the perturb
  products (issue #284, H2 and M29).** By default (`chi.spectral_qc: true`,
  `chi.mixing_use_qc_fallback: false`) a chi window in which no probe has `fom`
  in [1/1.15, 1.15] and `K_max_ratio >= 0.5` keeps its `chiMean` but gets no
  `K_T` or `Gamma`, while `K_rho` is not gated. Under Method 1 `kB` comes from
  the shear epsilon and `K_max` is capped by the FP07 band, so the limit is an
  upper limit on epsilon (~3e-8 W/kg at 1 m/s) and every `K_T` / `Gamma`
  statistic is conditioned on low epsilon. **The gate is unchanged and no
  existing variable changes value**; what is new says what it did:
  - Per chi window: `chiQCFallbackReason` (uint8 bitfield, nonzero exactly
    where `chiQCFallback` is 1: 1 = no probe inside the `fom` band, 2 = no
    probe reached the `K_max_ratio` minimum, both may be set; 4 = each limit
    was met by some probe but by no single probe), `mixing_flag` (uint8
    bitfield, why `K_T`, `Gamma` or `K_rho` is absent; 0 = all three present),
    and `epsilon_paired_K_T` (`epsilon_paired` in the windows that carry a
    `K_T`).
  - `mixing_flag` bits: 1, 2, 4 = `chiQCFallbackReason`'s, set only where the
    gate withheld `chiMean` from the coefficients (no `K_T`, no `Gamma`);
    8 = `chiMean` is not a positive number; 16 = |dT/dz| below its floor;
    32 = N2 below its floor (no `Gamma`, no `K_rho`); 64 = no epsilon paired;
    128 = a coefficient exceeded its sanity ceiling. A window the gate withheld
    with no recorded reason (a chi dataset from before `chiQCFallbackReason`)
    gets bit 4 alone: no single probe passed both limits, which limit not
    recorded. The binners OR-pool both bitfields: a bit is set in a bin when
    any of its windows has it.
  - Per bin, in the depth- and altitude-binned chi products and their combos,
    with or without `binning.diagnostics`: `K_T_n`, `Gamma_n`, `K_rho_n` (the
    windows contributing to each coefficient) and `n_samples` (the chi windows
    in the bin). Products without these coefficients are as they were, with
    diagnostics on or off. (`binning.method: time` writes no chi binned product
    until the time-binning fix of issue #284, M17.)
  - Global attributes `chi_spectral_qc` ("true"/"false"),
    `chi_spectral_qc_fom_limit`, `chi_spectral_qc_K_max_ratio_min` and
    `chi_mixing_use_qc_fallback`, on the per-profile chi files and merged onto
    the binned and combo products: the inputs' common value, or "mixed" when
    they disagree. An input without the attribute counts as disagreeing, unless
    it has nothing to state (no limits when its `chi_spectral_qc` is "false";
    no `chi_mixing_use_qc_fallback` when it has no `K_T` or `Gamma`).
  - The `comment` of `K_T` and `Gamma` names the gate and its limits, and
    `K_rho`'s says it is not gated.
  - A run-summary `notice:` when more than 10% of the run's chi windows (finite
    `chiMean` and epsilon) have no `K_T` because no probe reached the
    `K_max_ratio` minimum. Under Method 1 it gives the largest epsilon still
    carrying a `Gamma`; under Method 2 (`chi.use_epsilon: false`, `kB` fitted
    to the temperature spectrum) it says the selection is on the fitted `kB`,
    not on the shear epsilon. Only files processed in the run are counted.
  - Docs: `chi.spectral_qc` and `chi.mixing_use_qc_fallback` in the perturb
    configuration reference and the `perturb init` template; the probe
    selection in `docs/chi_mathematics.md`; the conditioning, with its measured
    size on two products, in `docs/mixing_efficiency.md` and
    `docs/validation_and_limitations.md`. "`K_max_ratio` < 0.5 means most of the
    variance is extrapolated" is corrected: the band holds 77% of the model
    variance at 0.5 and half at 0.30.
- **`speed.em_scale`: a gain factor on the EM flowmeter speed (perturb,
  `speed.method: em`).** Speed = `em_scale * |U_EM|`, applied before the
  coverage and gap checks, interpolation, smoothing and the `speed_cutout`
  floor, so a glider's EM over-read can be corrected in the config instead of
  by patching every `.p` file's U_EM calibration. A factor other than 1 needs a
  non-blank `speed.em_correction_note` (hashed with it), and it is an error with
  any other method, at load and again per file (`process_file` takes configs
  that never went through `load_config`). Non-numbers, booleans, non-finite and
  <= 0 values are errors; outside [0.7, 1.3] warns; a file warns when the
  factor pushes more than 1% of its finite samples below `speed_cutout`.
  Products record `speed_source` `em[k=<em_scale>]`. At 1 (the default) both
  keys drop out of the stage signature: 424 signatures from 106 real configs
  are unchanged. On 6 glider files `em_scale: 0.9` gives the same products as
  `rsi-tpw patch-config` with U_EM `a` and `b` x 0.9 (`aem1g_d` is linear in
  both). Published factors: Merckelbach et al. 2019, 0.93; Tanaka et al. 2022,
  0.85 against an ADCP and 0.90 by Merckelbach's method.
- **A bead's slow response path, divided out of its chi
  (`instruments.<key>.fp07_slow_response`, rsi-tpw `[chi] fp07_slow_response`;
  issue #252).** FP07 bead T2005 (VMP SN194 T2, 2021-06-29 to 2022-06-20) loses
  ~12% of its amplitude through a ~110 ms parallel path,
  `|H_slow|^2 = |(1-beta) + beta/(1 + i 2 pi f tau_s)|^2` (beta 0.124, tau_s
  110 ms common to its deployments; beta 0.09-0.13 across single-pole model
  choices). Above its ~1-1.5 Hz corner that is a near-flat 0.77-0.85 in power,
  so its chi read ~20-25% low. The new module `chi/fp07_slow.py` holds the
  response, the configuration parser and a per-file guard. Keyed by BEAD
  SERIAL, read from each file's configuration exactly as `fp07-pair` reads it,
  with a mandatory UTC span tested against the file's `start_time` (several
  spans per bead allowed, never overlapping). `l4_chi` divides the bead's
  observed AND noise spectra by `|H_slow|^2` in every bin, unweighted, before
  the `fp07_response` step, for Method 1, Method 2 (iterative and MLE), the
  detection gate, band, fom and K_max_ratio alike; stored spectra stay raw.
  Dividing S and N by one factor keeps each bin's S/N: under Method 1 the
  gates, band, K_max and K_max_ratio are unchanged and chi rises by a weighted
  mean of 1/e over the band. On one SUNRISE 2021 WaltonSmith file (136
  profiles, Method 1) T1's chi, K_max_ratio and chiQCFallback were identical,
  fom moved by at most 0.14%, and T2's chi rose by a median ln 0.252
  (per-window 1.20-1.30x). Under Method 2 the fitted kB moves too, by design:
  on synthetics the corrected chi, kB and epsilon_T recover what a bead
  without the path gives. A file whose bead is outside every span is left
  uncorrected and says so; a file without the bead keeps its chi and records
  only the beads it carries (`fp07_slow_response_serials`); a bead on two
  channels inside its span, or an unreadable configuration, is an error
  (outside every span a doubled serial is only recorded: it is a copy-paste
  placeholder there, and nothing would be applied). The guard measures the
  file's own change in median ln(S_bead/S_partner) from 0.25 to 2 Hz (32-s
  windows of 8-s Hann segments of the gradient), which the chi spectra cannot
  see, and warns when it differs from the configured path's prediction by more
  than 0.10 (set from 85 healthy T2005 files) with at least 40 windows; perturb
  pools a `.p` file's profiles for that verdict, since one SUNRISE cast is one
  window, and records it beside the chi products
  (`<stem>.fp07_slow_response.json`), so a rerun that skips the file repeats
  its notices. It catches a probe swap without a config update and a faded
  path. `rsi-tpw chi` ends with WARNING lines for unmatched bead keys, inputs
  outside every span, and inputs the guard flagged or could not judge, and one
  when the inputs are per-profile NetCDFs, which never reach 40 windows.
  Refused beside `fp07_tau_scale` and `fp07_response` (both fitted on spectra
  that already contain the path) and by `rsi-tpw pipeline`. Valid on
  calibrated temperature only: the path is relative to the DC level an in-situ
  calibration fixes. Products record `fp07_slow_response_*` attributes
  (applied, bead, beta, `tau_s_ms`, span, the guard's measured and predicted
  change, its verdict and windows); perturb-diag draws the factor into the
  model; the run summary names bead keys that matched nothing, files outside
  every span, and files the guard flagged or could not judge, keyed by output
  stem. Spans keep fractions of a second as hashed. Unset, every product and
  every hash is unchanged.
- **Each FP07 bead's time constant, measured and carried in the calibration
  sheet (`fp07-pair tau`, `fp07-cal registry response`; closes the last open
  question of issue #189).** `fp07-pair tau` fits one single pole per bead to
  the pair's median ln(S2/S1) (the `fp07-pair fit` machinery) over 1-25 Hz of
  reduced frequency at the pair's median speed, over an explicit time span on
  one instrument, with 16-84% intervals from a bootstrap over recordings
  (`.p` files; their profiles are not independent); it also records the
  model-free power ratio at 10 and 20 Hz and fits each time half, so a bead
  that slowed within a deployment shows. A rule set on synthetics decides
  whether a pair identifies a tau at all (>= 16 chi files from >= 5
  recordings, the beads differing at 20 Hz by >= 3 bootstrap sigma and 16% in
  power, each interval bounded and within a factor 1.5, flat gain below a
  factor 2, no bead dead in any file, neither probe's 60-100 Hz floor above
  1.25x its noise model); matched beads, a failing or dead bead, and
  unmodelled content on a probe give no tau, only ratios. The thresholds used
  (and `n_boot`) are recorded in the record and the sheet, and the loader
  refuses an identified block that breaks its own. One JSON record per pair;
  `fp07-cal registry response` inserts it into an entry as a strictly
  validated `response:` block (text insertion, as `registry add`), and the
  `.md`/`.csv` views render it at the pair's own speed `W_ref` only (W^-1/2
  across gliders and VMPs is not established, so no tau at 1 m/s). It is a single-pole-equivalent value: the pole form is not
  determined and no external reference anchors the absolute level. Nothing in
  chi processing reads it yet. `fp07-pair fit` is unchanged (pinned by a golden
  test against its pre-change output). The sheet now carries a response on 19
  of its 23 entries (10 identified; the four ARCTERX-2023 MicroRider entries
  have no chi products). The run found T1593 on the ADC rail (spectrum
  identically zero) through the last SUNRISE 2021 Pelican file before its
  replacement, a noise model 2-5x above the
  observed floor on SN194 from that swap through WaltonSmith, and excess
  high-frequency content on SN194 T2 in SUNRISE 2022 PointSur that makes T2005
  read 4.9 ms. That last case prompted rule 7 (the floor refusal), a
  tightening made after the real results were seen and set on synthetics; it
  leaves SUNRISE 2022 PointSur without a tau for either bead. T1593's SUNRISE
  2021 Pelican entry now ends with its own last file (SR1P_515), not the run's.
- **FP07 calibration sheet (`fp07-cal registry`)**:
  `microstructure_sensors/fp07_calibrations.yaml` records the in-situ
  calibrations of individual FP07 beads. An entry is one bead in one deployment:
  the instrument, serial, channel and dates; the reference thermometer with
  its serial and calibration date; the fit settings and software version; the
  coefficients in `.p` config form (`t_0`, `beta_1..n`); the six bridge
  constants that define L; and the fit's rms, held-out error, block scatter
  and fitted range, in mK and °C. It is the single source of truth.
  `fp07_calibrations.md` (one section per bead, readable without this code)
  and `fp07_calibrations.csv` (one row per fit) are generated from it by
  `fp07-cal registry render`. `fp07-cal registry check` (exit 1) and a test
  fail when either view is stale. The loader refuses unknown or missing keys,
  bad serials, dates out of order, a bead or channel in two places at once, an
  order that disagrees with its `beta` terms or held-out errors, duplicate
  entries, and coefficients that cannot describe an FP07 over the stated range
  (`t_0` not in kelvin, `beta_1` <= 0, |L| beyond the bridge clip, T not
  falling with L). Each defect has its own error class.
  `Registry.prior_for` (and `fp07-cal registry show <serial>`) gives a prior
  for a fresh deployment. Its source is the bead's widest-range calibration
  not flagged `short`, `fast-descent` or `episode`, preferring the target
  instrument and channel. It carries the sheet's transfer uncertainties from
  the cross-deployment comparisons in issue #189 (sizes and evidence are in the
  generated sheet), and reports how far the most recent calibration sits from
  it. It returns what a `t_0`-only refit needs; `fp07-cal fit` makes that
  refit with `fit.prior` (next entry). Seeded with 23 pooled fits of 12
  beads: T1592, T1593 and T2005 on
  VMP SN194 from SUNRISE 2019-2022 and ARCTERX-2022; T1592 and T2007 on VMP
  SN142 in ARCTERX-2025; and eight MicroRider beads on two Slocums from
  ARCTERX-2023 and 2025 Interior.
- **`fp07-cal fit` with a bead's prior (`fit.prior`)**: for a bead that is
  already in the calibration sheet, the fit is made two ways. One is the full
  fit (orders 1-3, as before). The other holds the prior's shape (`beta`
  terms) fixed and fits only `t_0`, with the same robust iteration, and
  jointly with `dz` and `tau` when `fit.geometry` is on. Every candidate is
  scored by the temperature-split held-out error that picks the order, on the
  same folds. In `mode: auto` the prior's shape is kept in three cases:
  - no full order is a plausible curve for this bead (T falling as L rises,
    dT/dL within 10% of the prior's; the sheet's 12 beads differ by at most
    1.65%);
  - the deployment spans less than the sheet's 5 K shape span;
  - its held-out error is within `tie_fraction` (default 5%) of the full
    fit's, so ties go to the prior.

  `mode: offset` and `mode: full` force the choice. Either way the result is
  checked against the prior at the same L over the overlap of their fitted
  ranges. The limit is 2σ of `t_0` at the center, and 2√(σ_t0² + σ_shape²)
  across the overlap, where σ_t0 is ±15 mK, or ±18 mK when the bridge
  constants or the instrument differ. Without an overlap the prior is
  compared over this deployment's range as an extrapolation. Beyond a limit,
  or with an implausible exported fit, a `WARNING` goes to the log and the
  report: a possible unrecorded bead swap, reference problem or failing bead.
  A warning also fires when the offset-only fit's robust clip drops markedly
  more pairs than the full fit's. The bead comes from the `.p` configs and is
  refused when it is a placeholder or differs between the files of a run;
  `fit.prior.beads` overrides it per channel. Sheet entries of the bead whose
  dates overlap the fitted span are excluded from its prior.
  `coefficients.json` and `<ch>_report.md` record:
  - the source entry, the sheet's path and SHA-256, and the bridge comparison;
  - every candidate's held-out error, rms over all pairs and over its kept
    pairs, dropped fraction and plausibility;
  - the margin, the choice and why, and the comparison and verdict.

  The coefficients stay in config form, so `patch` is unchanged. A channel
  whose forced offset-only fit fails is recorded as a channel error instead
  of stopping the run. Without the block, every output is byte-identical to
  before; checked on ARCTERX-2022 Wake (geometry on and off) and Interior.

  On bead T1592's SUNRISE 2021 WaltonSmith (27.2-29.2 degC, narrow) the
  prior's shape is kept, and its held-out error is also 5.4% better.
  Extrapolated to 18 degC, the order-1 fit is 30 mK off ARCTERX-2022 Wake's
  curve, where the prior's shape stays within 4-7 mK. That is the
  independent comparison: the prior comes from ARCTERX-2022 Interior, so
  agreement with Interior is circular. On ARCTERX-2022 Wake (18.4-28.2 degC)
  the full fit wins by 10.3%. With another bead's prior applied deliberately,
  the check flags -2.5 K.
- **`fp07-cal registry add`**: records one channel of a fit in the sheet, from
  its `coefficients.json` and the block table of its report. Options supply
  only what the record lacks: the deployment label, the instrument model, the
  method, the reference's identity, and the reference pole. The entry is
  inserted as text in the sheet's own layout, so every existing line and
  comment is kept. The whole sheet must then validate, and the views are
  re-rendered. `add` refuses a duplicate bead and deployment, a placeholder
  serial, an untrusted lag without `--flag lag-gate-overridden`, and a fit
  flagged against its prior without `--allow-qc-flag`. A fit that kept the
  prior's shape is recorded as `order_choice: prior`, with `fit.shape_from`
  naming its source. The loader checks that its `beta` terms are the
  source's, and such an entry never supplies a prior itself. `fit_rms_mK` is
  the rms over the pairs the robust fit kept, as for every entry; fits made
  with `fit.prior` also record `uncertainty.rms_all_mK`, the rms over every
  pair. The sheet's file mode and line endings (LF or CRLF) are kept, an
  indented comment after the last entry stays with it, an empty
  `calibrations:` is accepted, and a lock file serializes concurrent adds.
- **`epsilon.despike_half_width` (rsi-tpw and perturb)**: the shear
  despiker's removal half-width [s], hard-wired at 0.04 s until now. The
  despiker replaces `N//2` samples before each detected spike and `2(N//2)`
  after (`N = round(hw * fs)`), so 0.04 s replaces ~60 ms per spike and 0.01 s
  ~14 ms. A VMP-5500 from an outside user carries a ~16 ms electrical pulse on
  both shear channels; injected at 20x the record rms into clean VMP shear,
  it biased epsilon by -0.05 dex at 0.04 s, -0.01 to -0.02 at 0.02 s and
  +0.02 to +0.05 at 0.01 s (median over windows; two pulse shapes and host
  files). A pulse below `despike_thresh` is never
  detected, at any half-width. Validated at load to (0, 0.5] s; at 0.04 the
  key is left out of the stage signatures, so existing outputs keep their
  hashes. No CLI flag, like the other despike keys.
- **`epsilon.record_locked_shear` (rsi-tpw and perturb; off by default)**:
  removes shear interference locked to the `.p` data record. That VMP-5500
  carries two ~16 ms pulses at fixed samples (6 and 81-82 of 512) of every
  record on both shear channels, each with an undershoot and a slow recovery;
  its accelerometers carry it only weakly, so Goodman cannot remove it, and
  the despiker caught it in every record in only 21 of 88 cast-channels
  (replacing < 1% of the shear in 36). Per profile and channel, the mean of
  the high-passed shear over quiet complete records (rms <= 3x the median)
  decides where -- samples >= 5 standard errors from its median, grown
  through >= 2, dilated 2 -- and each record's leave-one-out mean over the 16
  records on either side decides what is subtracted there, repeated (up to 3
  passes) while anything stays significant. That mean is taken with the
  high-pass at 1/10 of the L2 cut, because it is subtracted before L2's own
  high-pass (at the L2 cut it left H(1 - H) of the pulse at its low
  harmonics: at 1 Hz, perturb `fft_sec: 0.5`, the median bias of a 20x
  synthetic pulse was +0.031 dex, now +0.014). The local mean is needed
  because the interference is not stationary: on those casts it drifts
  several-fold within a cast, and one whole-profile mean left 1.5-75 standard
  errors of it in an eighth of a cast (median over eighths), the local mean
  2-6 fitted out of sample. Every other sample is left bit-identical, and
  nothing is corrected on clean shear (no sample of 924 VMP-250
  profile-channels reached 5 standard errors). A sample's place in its record
  is its index modulo the new `PFile.samples_per_record`, never time
  (`fs_fast` was 512.03 Hz). In synthetic pulses injected into clean VMP-250
  shear at 2/5/20x the record rms, drifting 6x with 5% jitter, the median
  epsilon bias went from +0.05/+0.10/-0.06 dex to +0.002/+0.003/+0.012 (90th
  percentile of |bias| 0.01/0.02/0.11). On the 44 real casts: detected in all
  88 cast-channels; the record-locked SNR at the corrected samples fell from a
  median 67 to 1.1 (no sample above 5.0 left); the despiked fraction from 2.3%
  to 0.19%; epsilon moved -0.05 dex (median of cast-channel medians; range
  -0.51 to +0.09: down where the pulse sat below the despike threshold, up
  where the despiker had been cutting it out); the sh1/sh2 disagreement fell
  in 27 of 44 casts (median |log10 ratio| 0.20 to 0.18). What a mean cannot
  remove is measured, not hidden: `record_locked_<channel>_phase_power_ratio`
  (and `_loud`, over the turbulent records the detection never sees) is the
  power left at the corrected samples over that at the others, ~1 when
  nothing is left; it exceeded 1.2 in 9 of 88 cast-channels (27 over loud
  records, up to 4.8), mostly where the pulse was strong, and those windows
  stay biased high. A slow tail below significance at every sample is left
  too, and still shows at the ~1 Hz fundamental. Per-profile NetCDFs, and
  `rsi-tpw nc` files, now always carry `samples_per_record_fast` and
  `record_offset_fast` (global attrs, data unchanged), so perturb's diss stage
  and `rsi-tpw eps` on a profile NetCDF can use it; a source without them is
  refused when it is on. The diss products also carry
  `record_locked_<channel>_records/_samples/_peak/_snr/_peak_range`. The
  estimate is per profile, so the corrected samples follow the profile bounds
  (rsi-tpw and perturb's top-trimmed profiles differ). True re-versions diss,
  chi and their binned/combo stages, not profiles. `rsi-tpw pipeline` refuses
  it, and a `despike_half_width` other than 0.04, rather than ignore them. See
  `odas_tpw.rsi.record_locked`.
- **`perturb-diag`: temperature, delta-T, conductivity and fall-rate panels,
  and a raw row for casts with no product file** (issue #210). The raw
  diagnostics row (`--diag`, the default) now leads with T1/T2 against the CT
  temperature, FP07 minus CT (on a robust x-range, so a few surface spikes
  cannot flatten a millikelvin offset), the CT conductivity, and W_slow with
  the speed used for epsilon, ahead of the inclinometer, accelerometer, shear
  and temperature-gradient panels. The CT is the first of these (temperature,
  conductivity) pairs the cast's file holds: the run's own
  `ct.T_name`/`ct.C_name` (read from the profiles directory's signature), then
  JAC_T/JAC_C, a glider's hotel `sci_water_temp`/`sci_water_cond`, and
  SBT1/SBC1. The conductivity comes from the same CT as the temperature when
  the file has it. A `ct.T_name` naming an FP07 channel (T1/T2) or the TEOS-10
  `CT` is never used; those runs fall back to the platform pairs, and the
  legends name whichever channel is plotted. Each channel is read on the clock
  its own dimension names, and a panel whose channels a cast lacks reads
  "n/a". A cast with a profiles file but no usable diss (or chi) file now
  draws this row, with the spectra panel naming the missing file, instead of
  a bare "no per-profile file" placeholder; in `perturb-diag mixing` a cast
  with no usable chi file still shows its shear spectrum on a K_rho click.
- **chi `mad_shape`: a spectral SHAPE statistic beside `fom` (issue #191).**
  `fom` integrates observed and model variance over the fit band, so a
  mid-band deficit cancels against excesses at the band ends; on Method 1 and
  the MLE fit, whose chi is that band integral, it is pinned near 1 by
  construction. Every chi product that carries `fom` (`rsi-tpw chi`, the rsi
  pipeline's `L4_chi_*`, perturb's per-profile `chi_NN`) now also carries
  `mad_shape(probe, time)`: `mean |r - median(r)|` in dex, with
  `r = log10(observed/model)` per bin over the same bins and against the same
  model (Batchelor/Kraichnan x FP07 `|H|^2` + noise) as `fom`. It is the
  epsilon `mad` taken about the window's own median instead of 0, so neither a
  constant level error nor the chi-squared bias of a log estimate (median
  below mean) counts. A perfect fit sits at a spectral-scatter floor (0.166
  dex at the usual 9.5 degrees of freedom), not 0;
  `odas_tpw.chi.chi.mad_shape_floor(dof)` gives it for any window. Use the
  window's own DOF: near-bed windows laid out with `bbl_diss_length` average
  fewer FFT segments than the file's `dof_spec` attribute assumes, so their
  floor is higher. On the CASPER-West windows of the issue
  (`K_max_ratio > 1.2`, `fom` 0.985-1.002) it reads 0.27 (p10 0.19, p90 0.43)
  against a Welch-noise null of 0.16, and the top third carries the #191
  residual coherently (+1.5 dex at k/kB = 0.02, -0.35 to -0.44 at 0.27-0.61).
  A diagnostic only: no gate and no config key, and the binned and combo
  products carry neither it nor `fom`. Every pre-existing variable is
  bit-identical (rsi-tpw `eps`/`chi` Methods 1, 2, MLE, Batchelor, `pipeline`,
  and a perturb run, on SN479 0006 and 0008). See `docs/chi_mathematics.md`
  §9. The §8 note that the Ruddick et al. (2000) MAD was "available for
  post-processing" was wrong -- it was never computed; it is the linear-ratio
  cousin of `mad_shape`, and its `2*sqrt(2/d)` limit does not apply here.
  **API change:** `chi.chi.ChiEpsilonResult` grows from 7 to 8 fields and
  `ChiFitResult` from 8 to 9 (`mad_shape`, last), and a `chi_func` passed to
  `chi.l4_chi._process_l4_chi` must now return 8 values. Code that unpacks
  either result positionally now raises `ValueError: too many values to
  unpack`; bind by attribute (`res.chi`, `res.fom`, ...) instead.
- **`instruments.<key>.exclude`: one probe masked over a pressure and/or time
  window** (issue #190). A shear probe with a pressure-related fault is bad
  inside a depth window and fine above and below it; `exclude_shear_probes`
  could only drop it for the whole deployment, and could not name a
  thermistor at all. On CASPER-West 2017 SN 194, sh2 read 15-18x high in a
  20 m window (from 10-16) while 65-130 m stayed at 1.01-1.02, biasing
  `epsilonMean` up to 4.25x, and no QC dropped any of it. Each entry is
  `{probe, P_min, P_max, start, stop, reason}`: `P_min <= P_mean < P_max`
  [dbar] and `start <= t < stop` [ISO-8601, UTC], tested against each window's
  own stored `P_mean` and center time, with an omitted bound unbounded and
  `reason` required. The masking is exactly `exclude_shear_probes`'s,
  restricted to the window: the probe's own estimates are set NaN before
  `mk_epsilon_mean` / `mk_chi_mean` (`epsilon`/`e_N` for `sh<N>`;
  `chi`/`chi_N`/`epsilon_T` for `T<N>`), so a shear entry reaches
  `epsilonMean`, chi Method 1, `epsilon_paired`, `K_rho` and `Gamma`, a
  thermistor entry `chiMean`, `chiLnSigma`, `K_T` and `Gamma` (never
  epsilon), and per-probe metadata is kept. A malformed entry fails at config
  load naming the instrument and entry; a probe the data does not carry fails
  each profile where the entry's window selects a window, naming it (an
  entry for a probe removed later in the deployment does not fail the
  profiles after it). Every per-profile file an entry changed records it
  (`probe_exclusion_<n>_*`, with the windows masked; a chi file also records
  the shear entries it inherits through `epsilonMean`), and the run summary
  reports what each entry masked, including none, an instrument key carrying
  `exclude` that matches no input file, and a thermistor entry not applied
  because chi did not run. A shear entry versions diss and chi, a thermistor
  entry chi only. Products of a config without `exclude` are unchanged.
  `exclude_shear_probes` is unchanged. See `docs/perturb/configuration.md`.
- **`PFile` refuses or repairs a mis-framed `.p` file instead of
  mis-assembling it.** Every reader, ODAS included, cuts a v6 file at a fixed
  record size, so one record of the wrong length puts every later header in
  the data and vice versa. MicroRider SN 156 (2022) wrote 28 of 29 files that
  way (one record of 33-98 matrices instead of 64); PFile returned channels
  mis-assembled under three misleading warnings, and ODAS 4.5.1 flags ~98% of
  the records as bad buffers and then stops in `patch_odas`. Each record's
  header must now repeat record 0's sizes, clock and matrix shape (not the
  version, which ODAS `patch_setupstr` rewrites in record 0 only -- 94 of 308
  sampled SeaChest files differ there). On a mismatch, `framing="repair"`
  (default) places every intact record at its own slot by record number,
  rebuilds the damaged slots by interpolation and reports them as bad-buffer
  spans on every channel, so epsilon/chi drop the windows they touch
  (`PFile.framing_report`); it refuses when the damage cannot be placed in
  time, and `framing="refuse"` always refuses. Correctly framed files take the
  unchanged fast path. On the 28 real files, every kept sample equals a copy
  re-framed independently (which ODAS reads the same way), and the 3-73
  lead-in records that copy dropped are kept. **One production file had it
  too:** VMP SN 194's `ARC1A046.P` (ARCTERX-2022 Wake), set aside during the
  cruise for "bad buffers" that were this misread. Its products used the
  mis-framed read (1/64 of every channel's samples were header words, and
  everything after record #13 was 0.48 s early) and need a rerun. Each rebuilt
  record costs about 70 s of epsilon/chi: the P_dP span is dilated by three
  deconvolution time constants. See `docs/rsi-tpw/odas_file_format.md`,
  "Record framing".

### Changed
- **Method 1 chi is gated on the resolved-variance fraction, not on
  `K_max_ratio` (`chi.spectral_qc_criterion`, `chi.var_resolved_min`,
  `chi.k_max_ratio_min`). This changes default products: more windows carry a
  `K_T` and `Gamma`, at higher epsilon.** The soft spectral QC that chooses
  the probes of `chiMean` / `chi_final`, and so the windows that get a `K_T`
  and `Gamma`, asked for `fom` in [1/1.15, 1.15] and `K_max_ratio >= 0.5`,
  both fixed in code. The resolution half is now configuration, in perturb's
  `chi:` block and, for `rsi-tpw pipeline`, in `[chi]`, as
  `--chi-qc-criterion` / `--var-resolved-min` / `--k-max-ratio-min`, or as
  `run_pipeline(chi_qc_criterion=, chi_var_resolved_min=,
  chi_k_max_ratio_min=)`:
  - `spectral_qc_criterion: auto` (default) picks by the method the chi
    product itself records (`chi_method`): **Method 1 (kB from the shear
    epsilon): `var_resolved >= var_resolved_min` (0.5)**, the wavenumber-only
    fraction of the model gradient variance inside the band. **Method 2
    (fitted kB): `K_max_ratio >= k_max_ratio_min` (0.5), as before**; Method 2
    products are unchanged apart from the added variables and attributes. A
    chi file that records no method keeps `K_max_ratio`, with a warning and a
    note on `chiMean`. `var_resolved` or `k_max_ratio` forces one criterion.
  - **To reproduce a Method 1 product made before this change: `chi:
    spectral_qc_criterion: k_max_ratio`** (rsi-tpw: `--chi-qc-criterion
    k_max_ratio`). On `tests/data/SN479_0006.p` that setting against the
    previous main, through perturb and through `rsi-tpw pipeline`: 13 product
    files, 315 variables in common, none differing in value (the files
    gain variables and attributes, so they are not byte-identical); the default
    Method 2 run the same (315 of 315). In perturb that setting, and Method 2
    at its defaults, leave the config part of the chi stage signature as it
    was; the Method 1 default does not.
  - Why: `K_max_ratio >= 0.5` is a band holding 77% of the model variance, a
    stricter demand than the resolved-fraction criteria in the literature
    (0.5-0.6), and under Method 1 it was a ceiling on epsilon near 3e-8 W/kg
    at 1 m/s. In a Monte Carlo of the package's own estimators Method 1 is
    unbiased (1.00-1.01) down to a resolved fraction of 0.1 when the FP07
    response model is right, so the stricter gate bought no accuracy. Method
    2 keeps `K_max_ratio` because its failure is a fitted kB that is too low,
    which has a large `var_resolved` by construction
    (`docs/chi_mathematics.md`, "What the resolution criterion selects").
  - Measured effect, Method 1, VMP (ARCTERX 2025 Interior, SN142 and SN194,
    349 files of 13 recordings, 49,145 stored chi windows, the gates
    re-applied to the stored per-probe values; numbers and 16-84% intervals
    from the gate study of 2026-12-03, `results/real_vmp_m1_KT_Gamma.csv`, a
    bootstrap over the 13 recordings, 60 resamples): windows with a `K_T`
    33,559 -> 41,720 (45,948 at `var_resolved_min: 0.3`); median `K_T` x2.10
    (1.91-2.33; x3.20, 2.63-4.08 at 0.3) and mean x5.77 (4.72-6.83; x14.77,
    11.80-18.50 at 0.3), because the
    added windows are the energetic ones, not because any window's value
    changed; the highest half-decade of epsilon with at least half its
    windows eligible moves from 3.2e-8 to 1e-7 W/kg (1e-6 at 0.3). On
    `tests/data/SN479_0006.p` (99 chi windows): 30 -> 54 with a `K_T` (84 at
    0.3), 24 gained between 1e-8 and 3e-7 W/kg, none lost, `K_rho` identical.
    **The epsilon ceiling moves; it does not disappear**
    (`docs/mixing_efficiency.md`). On the 2026-12-04 rebuild (see the epsilon
    entry) the VMPs' combined `K_T` medians rise x1.1 to x3.0 (ARCTERX-2025
    Wake x2.99, 2023 Wake x2.02, 2022 Wake x1.94).
  - **On a slow platform the default also withholds the quietest Method 1
    windows.** The band's low edge (the lowest usable bin) caps
    `var_resolved` from above, below 0.5 when kB is small: near epsilon 1e-11
    W/kg at 0.3 m/s, near 1e-12 at 1 m/s (noise-free Kraichnan spectra: 0.3
    m/s, `fft_length` 512, epsilon 3e-12: chi/truth 1.047, `K_max/kB` 2.56,
    `var_resolved` 0.351). On `tests/data/MR_SL685_climb.p` (glider, ~0.5
    m/s, 74 chi windows) 6 windows lose their QC pass, none before: the six
    lowest epsilon (4.7e-13 to 1.3e-12 W/kg), `K_max/kB` 1.98-2.55,
    `var_resolved` 0.38-0.50. On the whole osu685 deployment (Method 1
    recomputed with the sh1-excluded epsilon; the study's
    `glider_redo/GLIDER_REDO.md`, sections 3 and 4.5) `var_resolved >= 0.5`
    keeps 98.6% of the 1e-12 decade. Method 1 chi is unbiased in those cells
    in the matched Monte Carlo (0.97-1.07), so the windows are withheld for a
    geometric reason. `var_resolved_min: 0.3` or `spectral_qc_criterion:
    k_max_ratio` keeps them (`docs/chi_mathematics.md`, "The low-wavenumber
    cap on `var_resolved`"). Not measured: another glider, or a glider
    deployment processed end to end with the new default.
  - What no gate does: an FP07 time constant wrong by 20% biases Method 1
    chi by +20 to +31% (tau x0.8) or -15 to -20% (tau x1.2), from the
    best-resolved windows to the worst.
  - New per-probe variable **`var_resolved_sensor`** on every chi product:
    the same fraction with the FP07 `|H|^2` in the band integral, which is 1 /
    the variance correction the estimate applied. Reported, never gated (it
    never reached 0.7 in 98,290 VMP and 1.74 million glider probe-windows).
    `rsi-tpw pipeline`'s `L4_chi_*.nc` now also carries `var_resolved`, which
    it lacked. `ChiEpsilonResult` / `ChiFitResult` gain a last field,
    `var_resolved_sensor`.
  - New variable **`K_rho_K_T`**: `K_rho` over the windows that carry a
    `K_T`, the like-for-like partner of a binned `K_T`.
  - New global attributes `chi_spectral_qc_criterion` and
    `chi_spectral_qc_var_resolved_min`; only the limit that applied is
    written (`..._var_resolved_min` or `..._K_max_ratio_min`). Binned, combo
    and L6 products merge them as the other gate attributes (`mixed` where
    inputs differ); a product without `chi_spectral_qc_criterion` was gated
    on `K_max_ratio` and merges as such. Bit 2 of `chiQCFallbackReason` and
    `mixing_flag` keeps its value and now means "no probe reached the minimum
    of the criterion applied"; the flag meanings, comments and the run
    summary's notice name it. Where a binned or combo product's inputs were
    gated differently (criterion or `chi_spectral_qc` `mixed`) bit 2's
    `flag_meanings` name is the neutral `no_probe_with_resolution_criterion`,
    not the first input's.
  - `rsi-tpw pipeline`'s L6 merges the gate attributes with perturb's rule
    (two criteria: `chi_spectral_qc_criterion = mixed`, each limit as applied
    where it applied). An L5 file with chi and none of the attributes was
    written before 2026-12, when the pipeline always applied fom in
    [1/1.15, 1.15] with `K_max_ratio >= 0.5`, and merges as that; an L6 of
    such files alone gains no attribute.
  - With `chi.spectral_qc: false` no criterion is recorded:
    `chiQCFallbackReason` has `criterion = "none"` and neutral
    `flag_meanings`, and its comment, `chiQCFallback`'s and `mixing_flag`'s
    say the QC was not applied.
  - perturb's chi-stage log: the soft-QC fallback WARNING is now perturb's
    own, one per profile, with the criterion and limit its `mk_chi_mean`
    applied, the count the product holds and the name `chiQCFallback`. The
    L4 code's warning about its own `chi_final` (which no perturb or `rsi-tpw
    chi` product contains) is no longer logged on those paths.
- **Every epsilon changes: high-pass correction of the shear spectra, the
  e/e_10 model of Lueck et al. (2024) eq. 19 with no margin on the method
  switch, and the log bias of the inertial-subrange fit removed (issue #284
  M1, M2, H5).** (1) L3 divides the shear spectra by the power response of the
  L2 high-pass, `[1 + (HP_cut/f)^2]^-2` (their Sec. 3.3.3; the equation there
  carries no number), which had left the first FFT bins at 0.640, 0.886,
  0.947, 0.970 and 0.981 of the ATOMIX reference; raw and Goodman-cleaned
  spectra take the same factor. (2) The first estimate `e_1` uses eq. 19 with
  the window's viscosity instead of the ODAS constant 1.0774e9, which is
  eq. 19's `a` at `nu` = 1.05e-6 m^2/s only, and the method switches at
  1.5e-5 W/kg with no margin (it was 1.6, fitted to the benchmark while it
  absorbed that error). (3) The inertial-subrange fit averages the log of
  chi-squared spectral estimates and read low by
  `exp(1.5 (psi(d/2) - ln(d/2)))`, 15% at `d` = 9.5; the expectation is now
  subtracted inside the fit with `d = 1.9 * (num_ffts - n_v)` of the window
  itself. On three VMP-250 files (SN479, 30 profiles, 5988 probe-windows,
  median speed 1.02 m/s, 1 s FFT and 4 s windows) the new epsilon over the
  old, by decade of the old value (median; 5-95%): 1e-10 to 1e-9 W/kg 1.068
  (1.034-1.114, n = 117); 1e-9 to 1e-8 1.047 (1.022-1.101, n = 1795); 1e-8 to
  1e-7 1.018 (1.007-1.044, n = 2227); 1e-7 to 1e-6 1.008 (1.004-1.019,
  n = 1402); 1e-6 to 1e-5 1.005 (1.003-1.010, n = 282); 1e-5 to 1e-4 1.060
  (0.860-1.683, n = 72); above 1e-4 1.165 (1.018-1.304, n = 86). The 127
  windows on the inertial-subrange fit both ways rose by a median 1.159; 27
  moved from the variance method to the fit. New keys in perturb's `epsilon:`
  block and rsi-tpw's `[epsilon]`, all in the stage hash, with the values
  that reproduce earlier products: `hp_correction` (`true`; before, `false`),
  `e10_model` (`lueck2024`; `odas`), `isr_margin` (`1.0`; `1.6`),
  `isr_log_bias_correction` (`true`; `false`). With all four at the old
  values the estimator gives origin/main 27aeaa1's numbers (a stored
  reference of that commit's output, synthetic spectra and one `.p` file
  through the whole chain, is a test). Dissipation products record
  `hp_correction`, `e10_model`, `isr_margin`, `isr_log_bias_correction` and
  `HP_cut` as attributes; a product without them predates the change.
  `rsi-tpw pipeline` runs on the new defaults, refuses a config that sets any
  of the four keys to another value (exit 2, naming them; use `rsi-tpw eps`
  or perturb), and writes the same attributes to its `L4_epsilon.nc` and
  `L4_chi_epsilon.nc` (`L5_binned.nc` and `L6_combined.nc` carry no upstream
  processing attributes, and still do not). A near-bed (`bbl_diss_length`)
  window is corrected with its own segment count, not the long window's; the
  `dof_spec` attribute still describes the regular window. L3 logs one
  WARNING per call when the high-pass factor at the first non-zero bin
  exceeds 2 (1.5625 at the recommended `HP_cut`, which `rsi-tpw eps` and
  perturb always use; 4 for an API or benchmark-file `HP_cut` at that bin);
  nothing is capped. The `scor160-tpw` benchmark CLI compares in the
  reference's convention (log-bias correction off, which ODAS and the ATOMIX
  reference values share) unless `--isr-log-bias-correction`. The CI ATOMIX
  gate reads a log10 RMSD of 0.0144 (was 0.0246) and its bound goes from 0.04
  to 0.02. Known residuals, measured and documented in
  `docs/epsilon_mathematics.md`, not corrected: the per-segment detrend and
  resolution loss at low epsilon; a bump of 1.02-1.04 in the geometric mean
  (medians 0.99-1.00) between 1.5e-5 and 2.4e-5 W/kg where the 0.97 -> 0.80
  step used to be (synthetic, n = 600 per cell); and a 3-segment near-bed
  window with two accelerometers (`d` = 1.9), whose inertial-subrange estimate
  is still 35-40% low (0.30 of the truth uncorrected).
  **Campaign-wide, measured on the 2026-12-04 rebuild.** The example
  campaigns were rebuilt on 98108a0 (2026-12-04/05) with the same configs
  (not the two sets of record kept on 98b4206, Taiwan 2013 husker and Tanaka
  unit211 2015), and
  each old product was paired with its rebuild window by window; the example
  READMEs give each tree's numbers. With every #284 default switched back
  (the four keys above, `chi.noise_subtraction: clipped`,
  `chi.spectral_qc_criterion: k_max_ratio`, `stratification.sort_resolution:
  sample`, `significance: 0`) and the old zero-padded top-trim mean, the new
  engine reproduces the 92938ae per-profile and binned products bit for bit
  in every shared variable on seven sets: ARCTERX-2025 Wake VMP (43
  profiles), SUNRISE 2022 Point Sur top-down and bottom-up (385 each), osu685
  glider (10), RIOT sl685 glider (3), CASPER-West doug (37) and Tanaka unit095
  (6). The only differences are documented ones (#295: `fom` and `mad_shape`
  NaN where clipped Method 2 chi was already NaN; #290 M3: near-bed windows'
  `epsilonLnSigma`, `chiLnSigma` and `FM`), so the measured changes are the
  intended ones. One switch at a time on the same files (median new/old per
  probe-window), the high-pass correction is almost all of the epsilon change:
  x1.051 on that VMP (16,770; x1.143 at 1e-10 W/kg, x1.013 at 1e-6), x1.232
  on osu685 (5,896; x1.292 at 1e-12, x1.095 at 1e-8) and x1.162 on Tanaka
  unit095 (17,892). It is larger on the gliders and at low epsilon (the
  decades above), because both put the integration range at low frequencies,
  where the correction is largest. Per tree it does not order strictly by
  platform: the per-window `epsilonMean` medians, all four switches together,
  are x1.121 on the Taiwan 2017 VMP and x1.090 on its doug glider. The e/e_10
  model and margin move the median
  only at high epsilon
  (VMP: 1.000 except above 1e-5; unit095: 1.000 below 1e-9, 0.79 at 1e-6,
  0.52 at 1e-5), and the log-bias correction leaves all three at 1.000; all
  four together give x1.053, x1.232 and x1.155. Beyond x2 either way: 0.09%
  (ARCTERX-2025 Interior VMP) to 0.30% (Tanaka unit095) of probe-windows, at
  slower speeds than typical (Tanaka: median 0.25 against 0.31 m/s). One was
  traced: a glider window at 0.12 m/s with a vibration-dominated (non-Nasmyth)
  spectrum, where raising one low bin by 1.56 flips the method (variance to
  inertial subrange, K_max 146 -> 16 cpm) and epsilon goes 0.0195 -> 3.7e-6
  W/kg. Neither value is a measurement: these are low-speed and maneuvering
  windows that glider QC does not yet remove.
- **The temperature sort no longer orders sensor noise, and `K_T`, `Gamma`
  and `K_rho` need a gradient distinguishable from zero (issue #284).** A sort
  turns white noise into a monotonic ramp: sorting the raw 64 Hz samples of a
  2 mK JAC_T over a 2-s window inflated dT/dz, and N2 with it, by 1.11x at
  1e-2 K/m and 1.73x at 3e-3 K/m at a fall speed of 0.67 m/s, and by 1.05x and
  1.45x at 1.0 m/s (linear synthetic profile, 600 windows each). The sort now
  orders a key box-car averaged over the smallest number of samples m at which
  the trend's change reaches twice the noise of their mean,
  m = ceil((2 sigma / (|trend| dz))^(2/3)), with sigma measured in the data,
  and places the measured samples in that key's order. On 17 ARCTERX-2025
  Interior casts (2,395 chi windows of 2 s) the raw-sample sort had put N2
  1.50x the unsorted value where N2 is 1e-5 to 3e-5 s-2 (19% of windows) and
  dT/dz 1.12-1.18x where it is 3e-3 to 1e-2 K/m (22%); the new sort gives
  1.03 and 1.00-1.03, and `K_rho` and `K_T` in those classes were 0.72-0.81x
  and 0.70-0.79x of what they are now. Above 1e-4 s-2 and 3e-2 K/m nothing
  moves (under 0.5%). What is left is low, never high: where the box-car
  approaches the Thorpe scale an overturn is only partly sorted out (0.88 of
  the noise-free sorted gradient at 0.6 m/s, 2 s, 1e-2 K/m, 5 mK, with a
  0.21-m box-car against a 0.33-m Thorpe scale; within 3% in 108 of 116
  overturn configurations of a Monte Carlo, high in none). The 1e-4 K/m and
  1e-9 s-2 floors are below the noise of a 2-s window's slope (2.9e-4 K/m) and
  N2 (6e-6 s-2), so mixed layers had been given diffusivities made of noise;
  the coefficients are now NaN where `|dTdz| < significance x dTdz_se`
  (`K_T`, `Gamma`) or `N2 < significance x N2_se` (`Gamma`, `K_rho`). On the
  same casts that removes 4% of the `K_T` windows (82% of the summed `K_T`),
  27% of the `K_rho` windows (99% of the summed `K_rho`) and 18% of the
  `Gamma` windows. The gate selects on a noisy denominator, so the values that
  survive it are biased LOW near the threshold: at a true gradient of 3
  standard errors 51% of `K_T` windows pass with a mean 0.69 of the truth
  (`K_rho`: 48% and 0.82), under 10% low from about 4 standard errors up,
  while the ungated mean is heavy-tailed and 1.3-2.2x HIGH there (2,000
  windows per row; table in `docs/mixing_efficiency.md`). A bin mean in weakly
  stratified water is a mean over the windows that passed: compare `K_T_n`
  with `n_samples` (`binning.diagnostics: true`).
  **Measured on the 2026-12-04 rebuild** (see the epsilon entry; from the new
  products' `mixing_flag`, the windows that lost a coefficient as a share of
  those that had it): the losses are this gate's. ARCTERX-2025 Interior VMP
  `K_T` 5.9%, `Gamma` 19.3%, `K_rho` 29.8%, against the 4, 18 and 27%
  predicted above from 17 of its casts; osu685 glider (every 4th profile)
  24.9, 59.6 and 61.2%; CASPER-West doug 65.4, 78.0 and 75.8%, of which 17.8,
  17.9 and 17.6 points are windows with no standard error at all (fewer than
  2 hotel CTD samples in the window). On the Tanaka sea025 glider, whose
  stratification is the MicroRider's own JAC_T, the standard errors are void
  in every profile (`se_void`: its samples repeat the one before; see
  `processing.mixing.sample_independence` above), so no window keeps a `K_T`,
  `Gamma` or `K_rho`.
- **`rsi-tpw pipeline` computes its background stratification from the
  instrument's slow-rate samples (issue #284).** It used the slow temperature,
  salinity and pressure as interpolated onto the 512 Hz grid, on which the new
  sort is inert and a fitted line counts each slow sample 8 times. `N2`,
  `dTdz` and the three coefficients now come from the slow samples themselves
  (on `tests/data/SN479_0006.p`, a strongly stratified cast: `N2` 0.982-1.009
  and `dTdz` 0.996-1.004 of the earlier values over 49 windows, every window
  changed). `--sort-resolution sample` keeps the interpolated grid, to
  reproduce an earlier product; that grid gives no standard errors, so it
  needs `--significance 0`.
- **Standalone `perturb bin` and `perturb combo` read only the given
  configuration's own directories, and exit 1 when there are none (issue #284
  H7).** Both used to glob every `{stage}_NN` directory under the output root
  into the one directory the current configuration resolves to, the highest NN
  winning, and printed "complete" with exit status 0 on an empty root.
  - **Now:** each upstream directory is found by the signature `perturb run`
    gives it, without creating anything. The configuration is read as given
    (what `perturb run` writes) and with `files.trim`/`files.merge` false (what
    `perturb profiles|diss|chi|ctd` write). A reading is used only when every
    stage the configuration runs resolves under it, one reading serves all
    stages, and of two usable readings the one with the better worst match
    wins: the exact signature, then the one directory of the same
    configuration and code under another output root text (INFO), then the one
    written by another code version (WARNING, once per directory).
  - **Refusal:** when no reading is complete the command lists what each
    reading found for each stage, once, on stderr, exits 1, and writes
    nothing: not `logs/`, not a missing output root.
  - **Same options as the run:** `bin` and `combo` take `--p-file-root` and
    `--hotel-file`, applied by the function `perturb run` uses. Both rewrite
    hashed configuration, so without them the directories of a run that was
    given either could not be found.
  - **A stage disabled in the YAML:** `perturb chi` and `perturb ctd` force
    their stage on. With `chi.enable` (or `ctd.enable`) false, the directory is
    looked up with the same forcing; an exact match is binned/combined with an
    INFO line saying so, and no match is skipped silently. A chi directory of
    another configuration is no longer binned because it is there.
  - **Not done:** the output root text is still hashed verbatim. Normalizing
    it (`results/` to `results`) would change the signature of every directory
    already on disk, so `-o root/` against `-o root` is recognized and named
    in the log instead of being called another code version.
  - Docs: `docs/perturb/cli.md`.
- **`speed.method: pressure` on a glider is an error (perturb).** On a glider,
  \|dP/dt\| is the vertical rate, not the flow past the sensors, and it used
  to be accepted with a warning that only the worker logs showed. The RIOT 2026
  shakedown MicroRiders were processed that way: against 0.93 x U_EM, the
  median epsilon came out ~6x high and chi ~3x. `compute_speed_for_pfile` now
  raises `PressureSpeedOnGliderError` (a `ValueError`), and `process_file`
  aborts the file with it even under the default method, whose other speed
  failures still only warn and fall back. Because `pressure` is the default, a
  glider config with no `speed:` block is refused too. A file is a glider
  (`glider_basis`) when its `vehicle` is `slocum_glider`, `sea_glider` or
  `sea_explorer`; when the configured `profiles.direction` is `glide`, which
  catches glider files with an empty `instrument_info` (Taiwan 2013 husker,
  Tanaka unit211 SN058); or when it has no `vehicle` and a MicroRider `model`
  (raw Rutgers RU33 originals). Any refused file also makes the run a stage
  failure, so the CLI exits 1: a run that refused every file used to exit 0
  with no products. The message names both remedies first, so the run
  summary's 200-character line keeps them: `em` (and `em_scale`) when the
  file has `U_EM`, else `flight` or a `hotel` flight-model speed. Other
  horizontal platforms still warn, and `rsi-tpw` is unchanged (it still only
  warns).

### Fixed
- **Standard-error texts (`se_basis` / `se_void`) per cast, and their counts
  through binning (#284 follow-up).**
  - **Profile files of a multi-cast `.p` describe their own cast.** With a
    hotel (interpolated) reference or a void cast, every profile file carried
    the file's pooled text ("in 3 of 4 profiles"), so binning four profiles
    said "in 12 of 16". Each profile now takes the text of the detected cast
    it lies in; a profile in no cast or in two is an error, not another cast's
    text. Under `dTdz_source: fp07` the FP07 `dTdz_se` is per cast too: a
    file is void (and WARNs) only when every cast is, and a partial void is
    stated with its counts on the basis line ("FP07 dTdz_se: ...").
  - **Binned and combo counts.** A profile without text counts only where its
    binned column holds a value, so a combo says what binning all its profiles
    at once says (it counted every profile column of a binned file).
  - **Time-binned products carry `se_basis` / `se_void`**, pooled over their
    input profiles as depth binning does (they had none, so a hotel
    reference's `N2_se` read as a sensor's). Where `N2`, `N2_se`, `dTdz` or
    `dTdz_se` has no text, a time-binned product records `se_profiles`, its
    count of profiles, which the time combo pools with.
  - `extract_profiles`: a profile dropped over a long pressure gap takes its
    `bottom_depth` with it (the next profile got the dropped one's).
- **Clipped iterative chi (`chi.noise_subtraction: clipped`) is NaN where the
  band at the returned kB holds no above-noise variance**, with `fom`,
  `mad_shape` and `var_resolved_sensor` (was 1e-14, or the chi of an earlier
  kB's band). The default `signed` estimator is unchanged.
- **`scor160.l4.isr_log_bias`**: where the flyer band holds too little mass
  to divide by, the kept expectation is 0 below dof 2 and the overall one
  above (it was the overall one, -8.7e12 decades at dof 1e-13). Products use
  dof >= 1.9 and do not change.
- **`rsi-tpw -c`**: a missing or unreadable config file, a YAML syntax error,
  or a key or value the configuration refuses is reported as `Error: <file>:
  ...` with exit status 2, not a traceback.
- **Near-bed (BBL) windows carry their own segment count, degrees of freedom
  and length (issue #284).** With `bbl_diss_length` set, the near-bed windows
  are shorter than `diss_length` and average fewer FFT segments (3 instead of
  7 with a 0.5 s FFT, 2 s regular and 1 s near-bed windows), but every window
  was given the regular window's count and length.
  - **FM in BBL windows changes.** It was `((7-2)/(3-2))^(7/18)` = 1.870x too
    large in that layout (two vibration signals removed); on
    `tests/data/SN479_0006.p` it is x0.5348 in the 5 BBL windows of each
    probe. An FM-based QC cut therefore keeps more near-bed windows.
  - **`epsilonLnSigma` and `chiLnSigma` in BBL windows change**, about x1.30
    in that layout: the `sigma_ln` model's `L` is now the window's own length,
    for the epsilon and chi products, `mk_epsilon_mean`/`mk_chi_mean` and
    every probe-pair consistency test (`probe_ratio_*`, `chi_probe_ratio_*`).
    The CI-based probe removal uses those sigmas, so `epsilonMean`/`chiMean`
    can change in a BBL window where it now decides differently; on the sample
    file neither did.
  - **A window with no estimate is NaN, not the 1e-15 W/kg floor.** When a
    window has no more FFT segments than the vibration signals Goodman removes
    (3 segments, 3 accelerometers) the cleaned spectrum is identically zero.
    That window, and any spectrum with no positive value, now gives NaN
    epsilon (and FM, fom, K_max, mad, K_max_ratio, var_resolved) with a
    warning that names the remedy.
  - **New variables:** `diss_length_window` and `dof_spec_window` (per
    window) in the epsilon product, `diss_length_window` in the chi product.
    The `diss_length` and `dof_spec` attributes remain the regular window's
    values and the epsilon product says so (`window_metadata`). They are
    per-window metadata and are in no binned or combo product.
  - Epsilon and chi themselves, and every regular window, are bit-identical
    (compared on the sample file before and after, with and without a
    near-bed group). A product without the new variables is read as before.
- **`binning.method: time` writes the diss and chi products (perturb; issue
  #284).** It wrote neither, with exit status 0 and no message:
  `bin_by_time` looked for a time variable named `t_slow`, `t_fast` or
  `time`, and perturb's per-profile diss and chi files carry their window time
  as the coordinate `t` on the dimension `time`. The time axis is now taken
  from `t_slow`, `t_fast`, `time`, `t`, or a 1-D CF-time variable, preferring
  one that some data variable shares. A file that cannot be placed (no time
  coordinate, no finite time, or no variable on the axis) is logged at ERROR
  and named in a run-summary `notice:` line; the binned product records the
  names in its `time_bin_skipped_inputs` attribute, so a rerun that finds it
  up to date repeats the notice. A binning stage (any method) that had
  per-profile files and wrote no `binned.nc` is now a stage failure: the run
  exits non-zero instead of reporting success without the product.
- **The top-trim fall-rate-residual voter's moving mean is no longer
  zero-padded (perturb; issue #284). Trim depths change.** The residual is
  `w - movmean(w, window)`, and the zero padding pulled the baseline toward
  half the fall rate within half a window of both ends of a cast: a ramp of
  bin standard deviation `w*dz/(window*sqrt(12))`, 3x the background at the
  6 m default and 9x at 2 m. A steady synthetic cast with no wash was trimmed
  at 4.0 dbar; it is now left at `min_depth`. The mean is now taken over the
  samples inside the window (`top_trim.edge_normalized_mean`; exact for a
  constant, not for a trend). On 1,074 real casts (SUNRISE 2019/2021/2022,
  ARCTERX 2025) the residual voter's trim depth at the 6 m default changes in
  26% (median 0.00 dbar, 5-95% -1.0 to +1.5; both signs); the combined effect
  with a recipe's floor and attitude voter has not been measured. On the
  2026-12-04 rebuild (see the epsilon entry) the window grid changed in 7 of
  183 ASTRAL profiles, 14 of 100 Taiwan 2017 VMP profiles and 1,415 of 2,086
  CASPER-West VMP profiles; on SUNRISE in 64-1,072 of the profiles compared in
  each SN412 tree (1,072 of 1,837 in 2021 Pelican's top-down tree) and at most
  38 in any other; in no ARCTERX tree and no glider's. The
  documented window sensitivity ("6.1x at a 2 m window, 2.3x at 6 m", "~10% of
  the cast span") carried the artifact's 1/window signature and is withdrawn
  (`docs/top_trim_and_validation.md` section 2). The warning for a window
  above 30% of the cast span no longer says the window "absorbs the wash" or
  advises shortening it; it states the ratio and that the sensitivity there
  has not been re-measured. The 27 SUNRISE example configs keep their
  `residual_smooth_m` values, with the comment corrected.
- **`mr-clocksync` times a file from `PFile.start_time` (issue #284).
  Offsets against a non-`.p` reference change by one record.** It read the
  raw header stamp, which is `recsize` (1.0000 s on every file checked) later
  than `PFile.start_time` and ignores the header's timezone word, so
  `offset_s` was not "seconds to add to PFile time". Against a `.p` reference
  with the same `recsize` the difference cancels.
  - `clock_offsets.csv` has a new `time_base` column (`PFile.start_time`); a
    CSV without it was written on the old base. `clock_report.txt` opens with
    what `offset_s` is relative to, its sign, and `hotel.time_offset =
    -offset_s`.
  - Cache version 2. `extract` rebuilds older entries, and `solve` refuses a
    cache that holds any entry of another version (or an unreadable one):
    it names the files, says to rerun `mr-clocksync extract`, and writes
    nothing, so one solution never mixes time bases.
  - Cache reuse compares the requested rate and channel; it compared the
    stored decimated rate (15.998 Hz) with 16.0, so every entry was rewritten
    on every run.
  - Unknown sections and keys in the config are refused, as perturb's are: a
    mistyped setting used to keep its default silently.
- **chi read high near the noise floor (`chi.noise_subtraction`, default
  `signed`; issue #284 H1).** Method 1 and both Method-2 fits integrated
  `max(Phi_obs - Phi_noise, 0)` over the span of the bins of the same window
  that exceeded 2x noise. Both select on the window's own upward fluctuations.
  On spectra drawn from the model itself (9.5 degrees of freedom) the mean of
  estimated/true chi was 1.19-2.2 at chi = 1e-10 K^2/s and 1.8-5.0 at 3e-11 on
  a glider (Method 2, 0.3-0.4 m/s), 1.02-1.15 and 1.06-1.51 on a VMP (Method
  1, 0.7-1.05 m/s). The amplitude is now the noise-subtracted integral WITH
  ITS SIGN over a band the model sets: bin `first_bin` up to the last bin
  where the model signal is at least 1/4 of the noise model, that edge chosen
  from a matched-filter amplitude so the choice does not bias the integral
  (`chi.chi._signed_amplitude`). Given kB the estimate has mean 0.991-1.008 of
  the truth wherever more than half the windows are detected (118 cells, n =
  2000) and mean 0 on noise; through the real spectral estimator with Goodman
  on, 0.96-1.00 (n = 1200). Its rms error is never above the old one's and
  equal to it from chi = 1e-9 up. A signed result <= 0 in a detected window
  is NaN with its own warning, never a clipped positive number. `K_max`,
  `K_max_ratio`, `var_resolved`, the variance correction, `fom` and
  `mad_shape` are that band's. NOT changed: the detection gate and the
  Method-2 kB likelihood, which still use the bins above 2x noise. So a mean
  over DETECTED windows is still censored high (1.05-1.2 at 50% detected),
  and Method-2 chi keeps its kB fit's bias: 0.94-1.07 from 3e-11 to 1e-8 on a
  glider at 0.4 m/s with 9.5 degrees of freedom and kB well below K_AA
  (epsilon 1e-10 to 1e-8), 1.05-1.25 at 1e-11, but 0.74 / 0.83 / 0.93 at chi
  3e-11 / 1e-10 / 3e-10 on a VMP at 0.7 m/s and epsilon 1e-8 (kB 129 against
  K_AA 126 cpm; clipped read 1.46 / 0.99 / 0.97, closer at the last two),
  0.40-0.91 at epsilon 1e-7, and 1.12 / 1.22 at 3e-11 with 5.7 / 3.8 degrees
  of freedom (an independent review's Monte Carlo, n = 2000-4000 per cell,
  s.e. 0.002-0.006; table in docs/chi_mathematics.md). Its rms error exceeds
  the clipped estimator's in 12 of that Monte Carlo's 56 cells, all at chi >=
  1e-9 or with kB at or beyond K_AA. Under Method 1 `fom` is now 1 by
  construction (the clip was all that moved it), so it no longer flags
  noise-dominated windows.
  **The `K_max_ratio >= 0.5` gate on `K_T` / `Gamma` is unchanged in value but
  now cuts on chi at a given epsilon**, because K_max is the model band's
  edge: under Method 1 it removes low-chi windows at moderate-to-high epsilon
  from `K_T` / `Gamma` (not from `chiMean`, where they are marked
  `chiQCFallback`). Review Monte Carlo, glider 0.4 m/s, eligible clipped ->
  signed: epsilon 1e-8, chi 1e-11 / 3e-11: 70 -> 0% / 86 -> 0.4%; epsilon
  1e-7, chi 3e-11 to 3e-10: 68-96 -> 0% (n = 2000). Measured on ARCTERX-2025
  products recomputed both ways from their stored spectra through the
  production combine and mixing steps (the clipped pass reproduces the stored
  chi, flags, K_T and Gamma): all 349 Interior VMP profiles (Method 1, 49,145
  windows) 69.4 -> 68.8% eligible (-0.6 points; 16-84% over files -0.7 to
  -0.4), e.g. 95 -> 24% at chi < 1e-11 and epsilon 1e-10 to 1e-9 (n = 322) and
  93 -> 69% at chi 1e-11 to 1e-10 and epsilon 1e-9 to 1e-8 (n = 916), K_T and
  Gamma medians x0.993 and x0.997; every 10th chi file of glider osu685
  (Method 2 as processed, 85,116 windows) 87.9 -> 95.1% (+7.2 points; 3,899
  windows newly detected), median chiMean x0.57, K_T x0.55, Gamma x0.63 among
  eligible windows (x0.75 for chiMean over the 74,800 eligible in both). That
  glider product's shear epsilon includes a probe that is faulty in 420 of its
  797 files, so its Gamma factor is not established; its chiMean and K_T are
  Method 2 and do not use epsilon. The cells that empty hold few windows in
  these two sets; a deployment with more low-chi water at high epsilon would
  lose more. No glider deployment processed with Method 1 was measured. The
  gate itself is left for a separate change.
  Recomputed from the stored spectra of 10 ARCTERX-2025 VMP profiles (2,794
  probe-windows), new/old chi is 0.75 at 1e-11 to 3e-11, 0.93 at 3e-11 to
  1e-10, 0.98 at 1e-10 to 3e-10 and 1.00 above 1e-9; on 10 osu685 glider files
  (17,617) 0.60 at 3e-11 to 1e-10, 0.75 at 1e-10 to 3e-10, 0.90 at 3e-10 to
  1e-9 and 0.99-1.02 above. The glider's change is larger than the
  statistical bias because its spectra sit 1.2-1.3x the noise model above 2
  kB, which the old band integrated as chi. `noise_subtraction: clipped`
  (perturb `chi.`, rsi-tpw `[chi]`, `chi_noise_subtraction` in `run_pipeline`)
  reproduces a product made before the change bit for bit and is left out of
  the configuration hash, as before the key existed; `signed` is hashed and
  recorded in the `noise_subtraction` attribute of the chi files and of the
  products aggregated from them: perturb `chi_binned` / `chi_combo` and the
  `rsi-tpw pipeline` L5 / L6 files carry the inputs' common value, `mixed`
  where signed and clipped inputs were aggregated, and nothing where all are
  clipped. A chi product with no such attribute is clipped. A noise model
  wrong by x% moves a signed chi by about 0.65 x% at chi 1e-11 and 0.2 x% at
  1e-10 (glider, epsilon 1e-8). Under `signed` the iterative fit's
  `var_resolved` is over the bins its amplitude and correction use (it used
  the unrounded `k_l`; clipped is as it was). The viewers (`rsi-tpw ql`,
  `dl`) recompute chi with the default whatever a product was made with, and
  now say so in the chi panel's title.
  **Campaign-wide, measured on the 2026-12-04 rebuild** (see the epsilon
  entry): on the gliders (Method 2) chi drops near the noise floor. Combined
  `chiMean` medians: x0.21 (RIOT sl684), x0.33 (RIOT sl685), x0.47-0.53
  (osu684), x0.59 (osu685), x0.70 (CASPER-West doug), x0.92 (CASPER-East doug,
  Taiwan 2017 doug), x0.95 (Tanaka sea025 and unit211; x0.40 on unit095's
  6-profile T1 set) and x0.99 (Rutgers RU33). At the same old chi (1e-10 to
  1e-9) the drop is larger on the slower glider: RIOT sl684 at 0.33 m/s x0.42,
  sl685 at 0.38 m/s x0.71, osu685 at 0.41 m/s x0.79, all three with the same
  MicroRider. That is consistent with a lower S/N at a lower speed (gradient
  noise ~ 1/U^2), with moderate confidence; it is not proven. The noise model
  is within ~10% of the floor measured at 40-100 Hz in the quietest 10% of
  windows on all three (RIOT 0.87-1.09, osu685 0.96-1.06), which rules out a
  grossly wrong model; a 5-13% model excess at 70-100 Hz on RIOT could bias
  signed chi low near the floor (not quantified). On VMPs (Method 1) the
  per-window `chiMean` medians are x1.006-x1.023: chi follows epsilon through
  kB.
- **Altitude-binned heights were high by ~0.7% of the water depth (perturb,
  `binning.method: altitude`; issue #284 H4).** The per-profile `bottom_depth`
  is a pressure in dbar and the bin coordinate a depth in meters; the height
  was formed as `bottom_depth[dbar] - depth[m]`. On the SUNRISE
  height-above-bottom combos the difference is a median 0.167 m (5-95%
  0.127-0.326 m, n = 46,369 profiles), against 0.25 m bins.
  - **Now:** the datum is converted where it is used, with the same
    `gsw.z_from_p` and latitude as the depth axis: height = z(bottom_depth) -
    z(P). A datum whose `units` say meters is used as is; any other unit is
    refused. Altitude-binned and altitude combo products change by that
    amount when rebuilt.
  - **Existing per-profile files bin correctly without a rebuild** (the stored
    value was always dbar), but keep the old `bottom_depth` metadata until
    they are rebuilt. New files no longer give it the CF name
    `sea_floor_depth_below_sea_surface` over units of dbar; the `long_name` and
    `comment` say it is a pressure and give the height formula, and the
    altitude `bin` coordinate's `comment` states the datum and conversion.
- **Standalone `perturb bin` sent `binning.method: altitude` profiles down the
  time branch (issue #284 H7).** It tested `bin_method == "depth"`; it now
  routes on `VERTICAL_BIN_METHODS`, as the pipeline does.
- **`perturb bin -c A` and `perturb combo -c A` after runs of A and B filed
  B's numbers under A (issue #284 H7).** See "Changed" above: only A's own
  directories are read.
- **chi's FP07 noise model on generic defaults is no longer silent (issue
  #282).** The noise model takes `e_b`, `b`, `g`, `adc_fs`, `adc_bits`,
  `beta_1` and `t_0` from the thermistor's configuration section and replaced
  any it did not find by `FP07NoiseConfig`'s defaults (0.68, 1, 6, 4.096, 16,
  3000, 289.3 K) without a word; only a per-profile file written before the
  calibration attributes warned. A section typed other than `therm` carries
  none of them.
  - **Now:** chi warns, naming the keys in the configuration's spelling and
    the section they are read from (the base thermistor's: `T1` for `T1_dT1`).
    The chi product records each channel's defaulted keys in
    `fp07_noise_defaults_<channel>`, written only when there are any, so every
    other product is unchanged. perturb's run summary has a `notice:` line
    naming the files by output stem. Like the FP07
    factory-coefficient notice, it names the files processed in that run; a
    file the cache skips keeps the mark on its products. `beta_2` is not
    required (without one the curve is linear), and `T_0`/`beta_1` from
    perturb's in-situ fit count as given. No number changes: the Taiwan 2013
    VMP rebuilt with it is bit-identical in all 249 files and 6,795 variables.
  - **Scope:** 158 FP07 channel sections on SeaChest (one `.p` from each of 117
    directories, plus the repo's `VMP/`) carry all seven. Only the Taiwan 2013
    VMP's `poly` channels carry none, and no section has a partial set.
  - **What it does there:** the default bridge converts counts at 1.70-1.98
    mK/count where the beads' calibration gives 1.15-1.35, so the model is
    ~2.1x too high in power on sensitivity alone. The unit's electronics are
    noisier than the defaults, which partly offsets that: in the quietest tenth
    of windows (shear epsilon <= 1.6e-10, 1,352 windows) the observed floor is
    1.05-1.4x the model at 40-80 Hz and 1.8-2.2x at 98 Hz, the top of the chi
    band. So giving the model the beads' slope alone would make it worse
    (2.2-4.5x too low). Scaled to that floor in two scratch reruns, per-window
    `chiMean` moves by a median x0.998-0.999 (5th percentile x0.91), 7-76 of
    13,518 windows lose a chi, the combined median moves by 0 to +1.2%, and
    Gamma goes from 0.247 to 0.245-0.246. These are upper bounds, since that
    floor may still hold some signal. The products stand. The broad 130-190 Hz
    hump above the chi band (peak ~240-280x at 166-170 Hz in quiet windows) is
    not a line, and a shifted anti-alias corner does not fit it. Cause unknown.
  - **Not covered:** the interactive viewers (`rsi/window.py`) build their noise
    model from defaults whatever the configuration, as before. A `diff_gain`
    missing from a `T*_dT*` section also still defaults silently (0.94); it is
    always 0.94 on the first-difference route.
- **A fast FP07 channel is float64 by its name, whatever its stated type
  (#278, follow-up to #279).** #279 judged a channel by its `sensor_type` and
  fell back on the names only when the type was missing, but chi selects its
  FP07 channels by name alone (`T<n>_dT<n>`, else `T<n>`). The Taiwan 2013
  VMP's files state `poly` for theirs (their in-situ calibration against the
  VMP's own SBE3), so those channels stayed float32.
  - **The rule now:** a fast channel named `T<n>` or `T<n>_dT<n>` is float64
    whatever its type, and so is a fast `therm`/`thermistor` channel whatever
    its name. The L1 writer stores such a channel, which its `TEMP` (`therm`
    only) leaves out, as a float64 supplementary variable, so the `.p` and L1
    routes stay bit-identical. An L1 file written before this change still
    holds such a channel as float32, and profiles cut from it carry that
    rounding: rewrite it with `rsi-tpw nc` first.
  - **The Taiwan 2013 VMP, measured on the branch (a73c1b3) against its
    8748b90 products** (57 profiles, 13,518 windows):
    - epsilon, N2, dT/dz and K_rho are identical;
    - per-window `chiMean` 5-95% is within 0.9994-1.0004, and 0.75% of
      windows move by more than 1% and 0.13% by more than 5% (x0.48-x1.30);
    - the combined `chiMean` median (1.707e-08 K^2/s) and Gamma (0.247) are
      unchanged.
  - **Its spectra over 240-250 Hz fall from 96x the noise model to 3.4x**
    (median over windows and probes; 200-210 Hz: 8.0x to 4.6x). What is left
    was there before and is not rounding: 2-7x the model from 60 to 130 Hz
    (median 7.3x over 100-130 Hz) and a peak of ~265x at 160-170 Hz, the same
    on both. Investigated in #282 (the entry above): the noise model there runs
    on generic defaults, but they are not the cause. In the quietest windows the
    spectra sit 1.05-2.2x the model across the chi band, the unit's own floor;
    the larger all-window medians presumably add signal.
- **Per-profile NetCDFs store the fast FP07 channels as float64 (issue
  #278).** `extract_profiles` (perturb's `profiles_NN/`, `rsi-tpw prof`) wrote
  every channel as float32.
  - **Why it mattered:** a float32 temperature near 25 C has a step of
    1.9e-6 C. Differentiated, that white rounding noise rises as f^2.
  - **The symptom:** every chi spectrum computed from these files climbed
    above ~160 Hz, to 67-79x the noise model at 240-250 Hz. Chi from the `.p`
    stayed at 0.7-1.0 there.
  - **The rule (#279; widened by the entry above):** fast channels of sensor
    type `therm` (or its alias `thermistor`, in any case; without a
    `sensor_type`, or with an empty one, the names `T<n>` and `T<n>_dT<n>`)
    are now float64.
    Every other channel stays float32, where it is harmless (shear's rounding
    noise is <= ~1e-13 of its spectrum, and the piezos are integer counts).
    The L1 writer's `TEMP` already holds the same channels as float64, so
    profiles cut from an L1 file stay bit-identical to profiles cut from the
    `.p`.
  - **A stated sensor type won over the name**, so a fast FP07 channel
    typed `poly` stayed float32. The Taiwan 2013 VMP's files type theirs so,
    for an in-situ quadratic calibration; found in the rebuild below. The
    name now decides (the entry above).
  - **Measured on Taiwan 2017 `DAT_160` and ARCTERX 2025
    `AIOP2_VMP194_0006`** (rsi-tpw `prof` then `chi`, 2,351 windows): the
    stored spectra now equal the `.p` route's in every band. Chi's paired
    median ratio is 1.00000 (5-95% within +-0.1%). 73 near-floor windows in
    ~29 C water (3.1%; median chi 2e-10) move by more than 1%, and 5 by more
    than 5% (at most x1.19). Those two files are VMPs, and the rebuild below
    shows they understate the effect on gliders.
  - **Cost:** the per-profile files grow x1.48 (50.4 -> 74.4 MB for those
    two `.p` files).
  - **Every campaign was rebuilt on 92938ae (2026-11-08/09)**, with the
    same configs. It covered the 2026-11-05 reprocess, plus RIOT 2026's two
    gliders and CASPER-East doug. Each old product was paired with its rebuild
    window by window:
    - **Exactly equal in every window of every tree:** epsilon, dT/dz, N2 and
      K_rho, over the same profiles and window grids.
    - **VMPs** (the 54 SUNRISE trees, Method 1, and nine other deployments):
      per-window `chiMean` 5-95% within +-0.2%; 0.2-3.2% of windows move by
      more than 1%.
    - **Gliders and MicroRiders** (18 trees; iterative Method 2, band S/N ~1):
      5-95% within +-0.15-1.9%; 1.6-15% of windows move by more than 1%, and
      up to 3.5% by more than 5%. Our reading, not tested separately: at band
      S/N ~1 the fit is ill-conditioned, so a ~0.3% change per bin moves it.
      A single probe moves by up to x0.04-x64 (CASPER-West doug's T2).
    - **Combined `chiMean` medians** move by at most 0.3% anywhere.
    - **The largest `chiMean` moves are selection flips:** x0.08-x14 on VMPs,
      and from below x0.001 to x9089 on gliders. A probe crosses the soft-QC
      limits (fom, K_max_ratio), so `chiMean` changes between one probe and
      the geometric mean of both, or a window enters or leaves the
      `chiQCFallback` set. On SUNRISE a single probe's chi moves x0.47-x1.60
      at most.
    - **Not rebuilt:** Taiwan 2013 husker MR046 and Tanaka unit211 2015,
      whose product of record stays on 98b4206 (#273).
    - **The Taiwan 2013 VMP** was rebuilt, but it was unchanged (its `poly`
      channels, above), so it kept its 8748b90 products until the name rule
      (the entry above).
  - Like any source change, this one changes perturb's engine fingerprint, so
    a rerun writes new stage directories rather than reusing the float32 ones.
- **The chi noise model now uses the FP07 coefficients the data were
  converted with, and inverts a fitted curve exactly (issue #245).** Under
  perturb's `fp07.calibrate: true` the channel data were on the per-file
  in-situ fit while the noise model converted its counts to kelvin with the
  `.p` file's embedded `T_0`, `beta_1` and `beta_2`. Those are the bead's
  R(T); the code comments (and the #131 m8 entry below) had called them the
  electronics. The fit's coefficients now ride on the base channel's
  `PFile.channel_info` (`in_situ_coefficients`, the configuration's form) into
  the `T*_dT*` attributes of the per-profile files, which chi reads, `beta_3`
  included for an order-3 fit. An order-1 fit has no quadratic term, so an
  embedded `beta_2` no longer survives under it. A channel the fit refused
  keeps the embedded values, consistent with its data.
  *Exact inversion.* The ODAS noise model takes R from the order-1 inversion
  `exp(beta_1 (1/T - 1/T_0))` and corrects the slope to first order in
  `beta_2`. A per-file fit over a narrow temperature range is often strongly
  curved (`beta_2` comparable to `beta_1`, `t_0` 165-512 K, `beta_1` < 0),
  and there that form was off by up to 8x10^5 in power against perturb's own
  conversion: on CASPER 2015 doug, 126 of 272 fitted channels by more than
  2x. For a fitted curve the noise model now solves the polynomial for
  L = ln(R/R_0) (`chi.fp07.bead_inversion`) on the bead's NTC branch
  (`d(1/T)/dL > 0`, where each file's own counts sit; the root nearest the
  order-1 estimate was the other one on CASPER 2015 CAS_024 and CAS_035 and
  Taiwan 2017 CAS_006) and takes the exact slope. It matches a finite
  difference of the conversion to within 2% on all 1386 curved fitted
  channels of the scanned deployments (1e-3 in the tests). Where the curve
  has no NTC root at the window's temperature (past a quadratic's turning
  point, or only roots where T rises with R) the noise model is NaN, so the
  window gets no chi (every chi estimator returns NaN on it, as for a window
  without a temperature), with a WARNING, and the chi file counts those
  windows (`bead_inversion_unsolved_windows_<channel>`). The ODAS form is not
  a fallback there: it is the value the exact inversion replaces, far off on
  such curves (6x on DAT_048 T1 where it has a root), and it would jump at the
  turning point, where the exact noise goes to zero. Only 2 of the 6930
  temperatures checked (five per fitted channel) have no NTC root, but on that
  channel they are a fifth of the file: Tanaka 2017-07 DAT_048 T1 (`beta_1`
  −5034, `beta_2` −987) turns over at 1.65 °C inside its own 1.4-10.4 °C
  data, and 562 of its 2779 T1 chi windows get no chi.
  The exact inversion is gated on the fit: an embedded configuration,
  `fp07-cal` patched or not, keeps the ODAS form and never reads `beta_3`, and
  an order-1 curve is inverted exactly by the ODAS form already.
  *Provenance.* The per-profile variable carries `bead_coefficients_source`
  (the fit's `calibration` tag) and the chi file
  `bead_coefficients_source_<channel>` when the fit supplied them; neither is
  written otherwise. Reading a per-profile file whose data were fitted in
  situ but whose coefficients are the embedded ones (written before this fix)
  logs a WARNING. `pf.config` is left as read: it still matches the
  `configuration_string` the products carry, and editing it would have had
  to reproduce `fp07-cal patch`'s handling of a stale `beta_2` and of the
  legacy `beta` key that `convert_therm` reads before `beta_1`. With
  `calibrate: false`, including `fp07-cal` patched input, every product is
  unchanged: on the SN479 fixture, a config-patched copy of it and two
  SUNRISE 2021 Pelican files, every variable and attribute matched `main`
  except the provenance stamps and `_input_manifest` (which hashes the engine).
  *SUNRISE 2021 Pelican SN194, SR1P_518 and SR1P_520 (order 1; 1511 and 1530
  chi windows):* the observed/model floor over 60-100 Hz in the quietest decile
  (the `fp07-pair tau` rule-7 statistic) went from 0.25 and 0.20 to 1.21 and
  1.50 on T2 (bead T2005), and from 1.11 and 0.76 to 1.22 and 1.45 on T1
  (T1592), whose embedded coefficients are wrong in some files too
  (SR1P_520: `beta_1` −1413.8). The excess left falls with frequency in
  every case (SR1P_520 T2: 1.93, 1.53, 1.39, 1.25 over 60-70 ... 90-100 Hz),
  as resolved signal does in these energetic casts (conjecture: not tested
  against a quieter record). Chi itself barely moved (Method 1): median
  ln(chi_new/chi_old) +0.0002 to +0.0055 per probe and file, 5-95% within
  −0.10 and +0.21; 26 T2 windows gained a finite chi. *Curved glider fits,
  against `main`:* CASPER 2015 CAS_035, noise model 1.47x and 1.36x, median
  ln chi +0.10 and +0.07, finite windows 147 to 123 and 150 to 123 of 301;
  Taiwan 2013 husker FSA_011, noise 0.51x and 0.73x, median ln chi +0.59 and
  +0.27, finite windows 315 to 203 and 294 to 235 of 463 (in 18 sampled lost
  windows the fitted kB rose 1.7-2.7x and K_max/kB fell to 0.32-0.61); CASPER
  2015 CAS_063 unchanged (median ln chi 0.00).
  *Which products move.* In 2021 the SUNRISE `.p` configurations were
  rewritten FILE BY FILE, and many of the coefficients are not an FP07's
  (WaltonSmith SN194 alone: `beta_1` from −230435 to 95481). Read from every
  file's configuration against one or two scanned files' fit per bead
  (approximate: a VMP bead's order-1 fits differ by a few percent), the noise
  model was off by more than 1.25x in T1/T2 of 5/4 of Pelican SN194's 17 files
  (T2: 4 of the 5 after the swap), 18/14 of Pelican SN412's 78, 14/15 of
  WaltonSmith SN142's 47 and 18/17 of WaltonSmith SN194's 39, from 0.001x to
  10^33x. The same estimate puts every file of SUNRISE 2019 and 2022 and
  ARCTERX 2022-2025 (order 1) within 0.8-1.25x. Every file of the order-2
  deployments, each on its own fit (branch over `main`, at the file's median
  temperature): Taiwan 2013 husker all 76 fitted channels beyond 1.25x
  (median 0.53x, 19 beyond 2x), Tanaka 2015-03 50 of 68 (0.76-0.81x), CASPER
  2015 doug 24 of 272 (0.74-1.82x), Tanaka 2017-07 2 of 6 (one 0.36x; the
  other 82 of the 88 files scanned had no fit), Tanaka 2015-11-19 1 of 22;
  within 1.25x everywhere: CASPER 2017 doug (0.99-1.10x), Taiwan 2017 doug
  (1.02-1.16x), Tanaka 2015-11-13 (0.82-1.11x), Tanaka 2017 sea025
  (0.99-1.00x), ASTRAL 2023 (0.99-1.07x), CASPER 2017 VMP (1.06-1.12x) and
  Taiwan 2017 VMP (1.01-1.08x). Not covered: beads no scanned file carried (ARCTERX 2023 Wake
  SN409, part of SN465), and deployments whose configurations were not found
  on SeaChest (RIOT, the ARCTERX 2025 gliders). A fit like husker FSA_011's
  (`beta_1` 115, `beta_2` 145; the curve turns over at 27.08 °C, just above
  its data) is one perturb's per-file fit should refuse; that is a separate
  issue.
- **`fp07-cal`'s robust loops judged residuals about zero, not about their
  median (#246).** Both loops (the calibration's and the joint geometry
  fit's) kept a pair when `|resid| <= 4 sigma`, with sigma itself measured
  about the median. Least squares puts zero at the MEAN residual, which a
  minority population offset by many sigma drags off the majority: every pair
  then lay beyond 4 sigma, nothing was rejected, and the channel was refused at
  the 1 K gate (a synthetic with 15% of the reference 2 K off: refused at
  1.80 K). The test is now `|resid - median| <= 4 sigma`: that minority is
  rejected and reported by the 1 K gate's `WARNING`, and the channel exports
  with `t_0` within 0.1 mK of the truth. The same rule takes out WHOLE any
  minority offset by more than 4 sigma, however small the offset: 40% of a
  reference 50 mK off is now left out of the fit and of the stability blocks,
  where before it was averaged in (rms 24 mK) and its step showed in the block
  table. So a new `WARNING`, and the record's `robust_rejection`, say when the
  loop rejected a population rather than a tail: more than 15% of the pairs,
  or at least half of the rejections in profiles that lost more than half
  their pairs, when those hold at least 0.5% of the pairs judged (one
  rejected pair in a one-pair profile is not a population), with those
  profiles' time span and the files. On 11 real deployments (SUNRISE
  2019-2022, ARCTERX-2022 Interior and Wake, ARCTERX-2025 Interior SN142, and
  the glider fits of osu684 2023/2025 and osu685 2023/2025; 30 fitted channels
  with their geometry and raw-reference variants) the loops rejected 0.1-7.5%
  of the pairs, and such profiles held at most 12.7% of the rejections and
  0.44% of the pairs, so it fires on none. Their
  orders, lags, pair counts and fitted ranges are unchanged and every curve
  moves by at most 0.16 mK (osu684 2025 T1 at the range end; 0.10 mK on the
  VMPs; median 0.008 mK); the chosen order's held-out score moves by
  −2.6..+5.3% (median |0.2|%; +5.3% is ARCTERX-2022 Wake T2). Every
  channel's console log has a new line with the rejection counts. The joint
  geometry fit (`fit.geometry: true`, the template default) also judges the
  pairs it leaves out of its fit set for want of a reference gradient, by the
  calibration's residual (their geometry columns are zero): unjudged, they
  were neither kept nor outliers, the 1 K gate counted them, and the bimodal
  synthetic was still refused through them (2.01 K, at 15% and 30%). That is
  coefficient-neutral inside `joint_fit` (its fit set is unchanged), but NOT
  end to end: the wider outlier mask feeds `outlier_screen` and so the
  held-out folds that choose the order and weigh a prior, and the export
  gate. On the five glider fits (all with geometry) every coefficient and
  order is unchanged, while the recorded held-out scores move: the chosen
  order's by −8.6..−0.3% (osu684 2025 T2: 17.52 → 16.02 mK), another order's
  by up to +4.7% (osu685 2023 T1, order 3: 31.86 → 33.36 mK). A close call
  between orders, or between a full fit and a prior's shape inside the 5% tie
  band, can therefore flip. Unscreened osu685 2023 T1, refused at 32.7 K
  before, now exports with the 2248 pairs of its failed files beyond 1 K
  flagged (worst 35.4 K, A685_0620), within ±0.055 mK of the screened fit the
  sheet's T2244 entry came from; its dead T2 is still refused.
- **`fp07-cal fit` without a prior exported a fit to isothermal noise with a
  slope no FP07 has (#247).** #238 refuses a curve that is not NTC over its own
  range; that is necessary, not sufficient. Over isothermal synthetic water 18
  of 40 noise fits came out NTC, with a local beta (`1/(d(1/T_K)/dL)`, which is
  dT/dL with the `T_K²` every thermistor shares divided out) 14-42 times an
  FP07's, and exported. A fit is now also refused, `error: "not an FP07
  curve"` with `beta_range_K` in the record, when its local beta leaves
  2723-3416 K anywhere over its fitted range: the 2995-3105 K that all 23
  calibrations of the sheet's 12 beads span (`prior.FP07_BETA_K`, 3.6% wide)
  with the 10% the prior's check allows one bead. A constant, because a fit
  without `fit.prior` has no sheet (it is in the repository, not the installed
  package); a test fails when a calibration in the sheet leaves it, so it is
  widened on purpose. Refused rather than flagged, like a non-NTC curve: a
  refused channel can be refitted with `fit.prior` or looked into, while an
  exported one is patched into the files. With a prior nothing changes
  unless `mode: full` keeps a full fit outside the bound, which is now
  refused too. Every calibration in the sheet, refitted without its prior
  from the deployment its entry names (30 fitted channels with their variants,
  above), still exports, its local beta at least 10% inside the bound.
- **`fp07-cal` paired thermistor counts PFile had reported as bad buffers
  (#248).** PFile reports RDL bad-buffer runs, and the record slots a framing
  repair rebuilds by interpolation, and leaves the values in place; they
  reached the calibration as measurements. `load_probe_series` now sets them
  to NaN, so #238's gap path drops every pair they touch. The mask is not a
  second definition: it is chi's per-thermistor one
  (`rsi.bad_buffer.probe_masks` over `T1` and `T1_dT1`, every thermistor run
  DROPPED, widened over the 3 `diff_gain` the deconvolution smears a dropout
  forward), without the pressure channels, which do not enter a pair's value.
  `ProbeSeries.bad_buffer` counts them per channel; the record carries
  `bad_buffer_samples` (samples, files) and the report a note, and the
  streaming pass's `per_profile` its own count. On ARCTERX-2022 Wake (one
  rebuilt record in ARC1A046) 250 and 244 counts were blanked, 16 and 15
  kernels touched them, all outside the descents already, and the fit is the
  same pairs and the same curve to 1e-8 mK. The runbook's VMP reference
  recipe (§8) blanks `JAC_T` and `P` the same way, through
  `fp07cal.series.bad_buffer_mask`, which folds `P_dP`'s dilated mask into
  `P`'s as chi does, and drops a file's `P` whole when a marker run on `P` or
  `P_dP` smears its deconvolution (`fp07cal.series.smeared_file_wide`). A rebuilt record slot stays local because PFile
  interpolates it before deconvolving; an RDL marker run (the sentinel, left
  in place) on a thermistor or its pre-emphasised partner moves the
  deconvolution's two whole-file regressions (issue #259, PFile's to fix): 64
  sentinels injected into SN479_0006 moved `T1` by -8..+57 mK (in `T1_dT1`)
  and -234..-64 mK (in `T1`), 5-95%, more than 20 s away and linearly in T,
  where the local mask had reported them blanked. Such a channel is now left
  out of that file whole rather than repaired a second way in fp07cal (one
  file of a pooled fit), named in `ProbeSeries.bad_buffer_dropped`, the
  record's `n_files_dropped`/`files_dropped`, the note and the streaming
  pass's `bad_buffer_files_dropped`. None of 2248 glider and ARCTERX-2022
  Wake files has a thermistor marker run (osu685 2023: U_EM in 22), so no
  fit here changes. Not covered: a v6.0 file's records flagged in header
  word 16, which PFile only warns about and does not report, are still
  paired.
- **`fp07-cal registry add` gave a bead the run's time span (#249).** A
  record carried one span, the run's, so a bead that stopped giving pairs
  before the run ended was entered with the run's `last` and file count:
  SUNRISE 2021 Pelican's T1593 (on the ADC rail through SR1P_516) got
  2021-06-29T10:33Z and 12 files, corrected by hand in #243 to
  2021-06-28T02:58:43Z and 11. The record is now `schema: fp07-cal/2`: each
  exported channel carries a `span`, and `registry add` uses it. A bead's
  `first`/`last`/`n_files` are the TIME IT WAS ALIVE (the PI's decision,
  2026-10-29), not the files that gave it pairs: the files of the run in which
  its thermistor recorded live data, first sample of the first to last of the
  last (`time_start`, `time_end`, `n_files`, `n_files_dead`). A file is dead
  for a bead by fp07-pair's dead-bead rule on the counts
  (`series.thermistor_alive`): half or more of its 4 s windows have counts that do not
  move or touch the ADC rail (`clipped_counts`; SUNRISE 2021 Pelican's T2
  through SR1P_516, SN465's open test port at -17.087 degC), or the whole
  file spans less than ~10 mK of an FP07 (4e-4 in L: a test probe reading
  its `T_0`, 0.6-1.0 mK). Judged on the counts as recorded, before any
  bad-buffer blanking. `fp07-cal fit` measures it over EVERY file of the run in
  its streaming pass, not the `max_fit_files` subsample, whose stride could
  end a dying bead a file early; with `--no-stream` on a subsample `from`
  says so and `registry add` prints a NOTE. A bead that died is dead even
  where later files pass the rule now and then: the span ends at the last
  live file before the first run of 3 consecutive dead files
  (`series.DEATH_RUN_FILES`; one or two dead files between live ones are a
  glitch, and none of the deployments here has such a gap), and the record
  keeps `first_dead` and how many of the files after it still passed
  (`n_files_alive_after_death` of `n_files_after_death`), which `fit` and
  `registry add` print as a NOTE. Unscreened osu685 2023's T2245 died at
  A685_0158 (2023-06-12T17:17Z), yet 77 of the 483 files after it pass the
  rule, scattered between dead runs of up to 222; its span now ends with
  A685_0157 (2023-06-12T15:03:12Z, the screened entry's end) where it had
  run to 2023-08-07. `first_kept_pair`/`last_kept_pair` keep the extent of
  the pairs the fit kept, the calibration's support. Nothing else in the
  record changed: `patch` and
  `registry add` still read an `fp07-cal/1` record, and `registry add` takes
  the run's span from it, as before, with a NOTE. Refitting SUNRISE 2021
  Pelican's first 12 files and adding T2 reproduces #243's corrected entry:
  first 2021-06-22T01:39:05Z, last 2021-06-28T02:58:43Z, `n_files` 11 (one
  file dead), and T1592's and T2005's spans there match the sheet. On the
  glider runs, over every file (the sheet is not edited): osu684 2023 and the
  screened osu685 2023 T2 match the sheet; osu685 2023 T1 (screened) has the
  sheet's span in 592 files, not the 154 fitted; osu684 2025 is alive
  2025-02-04T00:42:20Z .. 02-10T02:54:58Z in 119 files (sheet: 01:06:01 ..
  01:21:19, 45) and osu685 2025 2025-02-04T01:19:54Z .. 04-10T22:50:50Z in
  797 (sheet: 07:42:26 .. 15:36:58, 103): the sheet's glider entries carry
  the fitted subsample's span and count. None of these beads died within its
  run (unscreened osu685 2023 T1, whose failed files follow file 0618, ends
  2023-08-06T10:41:14Z, 14 h after its screened entry: files 0619-0622 and
  0624 still pass the rule).
- **chi no longer uses FFT bin 1 (`chi.first_bin`, default 2; issue #191
  step 2).** Every FFT segment is linearly detrended, and a straight line is
  not orthogonal to bin 1's one-cycle sinusoid: the detrend removes part of
  bin 1's own variance and leakage adds some back, so bin 1 reads the local
  spectral slope as much as the level (through `csd_matrix_batch` at
  `fft_length` 512: ln -0.33 on a flat spectrum, +0.22 on one rising as k,
  -0.59 on one falling as 1/k). At real window geometry with a low-wavenumber
  term (60-63 windows per FFT length from 18 sets) it reads low by a median
  ln 0.36 / 0.38 / 0.31 at `fft_length` 256 / 512 / 1024, bins 2-8 within 3%.
  Bin 1 is now out of every chi path: the detection gate, the band and its
  fallback, the MLE likelihood and its seed chi, the chi integral, `K_min` of
  the variance correction (which now models `[0, K_bin2]`), the iterative
  fit's `k_l = max(K[first_bin], 3 k*)`, `fom`, `mad_shape`, `var_resolved`
  and `K_max_ratio`, and the S/N running mean that weights an
  `fp07_response` factor (a +/-3-bin mean that reached bin 1 and DC; with a
  flat e = 0.8 a poisoned bin 1 moved chi by up to ln 0.03), on Method 1 and
  both Method-2 fits, in perturb, `rsi-tpw chi`, `rsi-tpw pipeline` and the
  viewers. The stored spectra are unchanged. Measured with perturb and each campaign's own configuration on
  2 `.p` files per set, main vs this change (medians over probe-windows, with
  their 16-84% spread; windows of one file are not independent, so this is
  not an error bar on the set's median):

  | set (method, `fft_length`) | probe-windows | ln(chi_new/chi_old) | finite -> NaN |
  |---|---|---|---|
  | SUNRISE 2022 PointSur SN194 (M1, 256) | 9620 | -0.30 [-0.66, -0.08] | 0 |
  | SUNRISE 2019 Pelican SN142 (M1, 256) | 6128 | -0.17 [-0.43, -0.04] | 1 |
  | CASPER-West 2017 VMP SN194 (M1, 512) | 1000 | -0.09 [-0.32, -0.01] | 0 |
  | Taiwan 2017 VMP SN142 (M1, 256) | 9198 | -0.02 [-0.20, +0.02] | 1 |
  | ARCTERX-2025 Interior SN194 (M1, 256) | 15660 | -0.01 [-0.14, +0.01] | 7 |
  | Taiwan 2017 doug MicroRider (M2 iterative, 1024) | 6436 | +0.01 [0.00, +0.06] | 82 |

  `chiMean` moves the same way. Under Method 1 `kB` and `K_max_ratio` are
  unchanged, `fom` moves by about -0.1%, and 3 of the 41,606 probe-windows
  change fom/K_max_ratio QC state. The Method-1 drop is mostly the
  low-wavenumber excess of issue #191 leaving the band, not the detrend bias
  (which makes bin 1 read LOW): the `[bin 1, bin 2]` interval held a median 29% (SUNRISE 2022), 19%
  (SUNRISE 2019), 11% (CASPER-West), 9% (Taiwan) and 4% (ARCTERX) of the
  observed band variance against 1-3% of the Kraichnan model's, and the
  variance correction restores only the model's share. The glider numbers
  are measured through the iterative Method-2 fit, which is ill-conditioned
  there (a separate issue, not changed here): its 1% convergence tolerance
  is finer than the ~1.5% step of the MLE's fine kB grid, and the variance
  correction, hence the next iteration's chi seed, grows with kB, so `kB`
  runs away across the three iterations; 50% of the 6314 windows end
  unconverged with bin 1, 61% without. Through it, `kB` rises by a median
  ln 0.014 [0, 0.059], `K_max_ratio` falls as much, and more probe-windows
  pass the fom/K_max_ratio QC (5661 -> 5977; QC fallback windows 133 ->
  25). The 82 lost windows (1.3%; 29 of 3185 `chiMean`) are that runaway
  carried further (kB 1.1-98x main's, median 2x; 57 of them have two
  likelihood minima, and 22 sat on the low-kB one with bin 1), and the
  existing `kB > 1.5 K_AA` drop correctly removes them.
  `chi.first_bin: 1` (perturb and `rsi-tpw`; `chi_first_bin` in
  `run_pipeline`) reproduces the earlier products: on those 12 files (338
  profile products) every variable's values and every global attribute but
  the provenance stamps are identical to main's. The key is validated at
  load (an integer >= 1 leaving at least 3 bins up to Nyquist, against an
  explicit `fft_length`, and again when chi runs), hashed into the chi,
  chi_binned and chi_combo stage signatures, and recorded in the chi file's
  `first_bin` attribute (`rsi-tpw chi`, perturb and `rsi-tpw pipeline`),
  except at 1, which is left out of both as before the key existed; the
  written `config.yaml` keeps it either way. A window left with too few bins
  from `first_bin` up to the anti-alias limit (while bin 1 and up would do)
  warns naming `first_bin` instead of reporting a non-detection. Epsilon is
  unchanged; its shear path also uses bin 1 (see `docs/chi_mathematics.md`,
  "Lowest usable bin").
- **`fp07-cal` on a VMP against its own JAC CT (#238).** Six defects found
  fitting VMP beads against the instrument's own reference. On three glider
  deployments (osu684 2023/2025, osu685 2025) the coefficients, chosen
  orders and lag-trust decisions are unchanged; the record's held-out scores
  are lower (item 1's fold screen), and the report's T1 − T2 line and the
  figure's stability panel change (item 5).
  1. *The 1 K export gate counted pairs the robust fit had already
     rejected.* One 4.2 K reference event refused SUNRISE 2022 PointSur, fit
     rms 6-7 mK, on both channels. The gate is now judged over every pair but
     the robust loop's outliers (an unidentified fit mispredicts those it kept
     too, so the issue #180 F20 case is still refused); outliers beyond 1 K
     are reported in a `WARNING`, the report and the record's
     `outliers_beyond_gate`. Nor do rejected pairs set the fitted range
     (`T_range`/`L_range`: the report's do-not-extrapolate line, `patch`'s
     validity verdict, the sheet's `valid_T_degC`, the NTC check below) or the
     warm/cold folds that choose the order, from which pairs every order (1-3)
     rejects are left out: three 2 °C reference samples in 13-21 °C water had
     exported `T_range` [2.0, 21.0]. A fit that is not an FP07 curve (T not
     falling as L rises over its fitted range) is now refused at export,
     `error: "not an FP07 curve"`: without a prior, an isothermal synthetic
     had exported β₁ = −1.06×10⁵.
  2. *The lag-trust gate refused every VMP lag.* It asks a peak to fall by
     0.10 across the search, which a glider's ±20 s window shows and a VMP's
     ±1 s cannot. A smaller fall is now trusted when the peak's curvature,
     from the contiguous width around the peak (taken at its grid lower
     bound), implies 0.10 across ±20 s and two interleaved halves of the
     profiles find the peak again within two lag steps. The peak must be
     resolved (at least two steps wide), the only top within 1% of the fall,
     and no wider than a quarter of the search: two lobes, a flat top and a
     one-step bump on the 1/64 s grid are refused. Only searches narrower than
     ±20 s qualify, judged on the configured `max_lag`; a wider one measures
     the fall itself and is judged as before. On eight VMP deployments the
     implied fall is 2.3-49, the peaks 5-12 steps wide, and the halves agree to
     0.1-8 ms, so every lag is trusted and `patch` accepts where it refused all
     eight; a glider's mean-removed ramp (the plateau the gate exists for)
     gives 1.4×10⁻⁴-5.2×10⁻⁴ and stays refused. The record carries
     `lag_resolution` (with any `problem`) when the new rule decides.
  3. *The geometry term crashed on profiles under ~30 dbar* (`joint_fit`
     raised `ValueError`; on SUNRISE 2021 no descent's pairs span more than
     28.3 dbar), stopping the run before a `fit.prior` was consulted. The term
     is now skipped with a note in the report and `geometry_skipped` in the
     record.
  4. *One NaN count turned the rest of the file to NaN* through the single
     pole. The pole now restarts after a gap, blanking five time constants
     while it settles, and every pair whose kernel the gap or the blank
     touches is dropped; the pairs lost are counted (`thermistor_gap`, the
     record's `thermistor_gaps`). Finite input gives the same pairs bit for
     bit as before.
  5. *The reference-free T1 − T2 check used each file's embedded
     coefficients*, which per-file patches had left several K apart at fixed
     L (ARCTERX-2022 Interior: 13 sets in 30 files). Both channels now take
     their coefficients from one source, named in the report line: this run's
     fit when it fitted both, else the embedded sets when each is one set
     across the files, else the check is unavailable with the reason (never a
     fitted T1 against an embedded T2). On ARCTERX-2022 Interior the file-to-file steps in T1 − T2 fall
     from up to 2.5 K to 2.5 mK and its slope from +0.32 to +1.3×10⁻⁴ K/day;
     on osu685 2025 and osu684 2023, whose two beads carry identical nominal
     coefficients, the slope is 5× and 6.5× smaller (the old check read the
     change in water temperature as differential drift). This changes the
     T1 − T2 line of every two-channel report and the stability panel of the
     figure.
  6. *The ±40 s clock search ran against the instrument's own reference*,
     where the offset is zero by construction. `reference.same_clock: auto`
     (new; `true`/`false` force it) skips it when the reference's samples are
     the instrument's own in time (1 µs) and pressure (1 mm). On SUNRISE 2022
     PointSur (77 files) the search took 232 s of 894 s; the run now takes
     666 s, with identical coefficients (it had returned −1.3 µs). The clock
     offset is recorded as 0 with `clock_source`, which says when the zero
     was asserted (`true`) rather than detected: an asserted zero measured
     nothing and is not a value for perturb's `hotel.time_offset`.

  `profiles.direction` (new, default `glide`) selects a VMP's descents. The
  runbook has a VMP section (§8).
- **`fp07-cal fit` reported gradient changes as bead drift in its streaming
  pass.** The per-profile statistics that give a deployment's drift compared
  each profile with the raw CTD temperature, although the calibration was
  fitted with the sensor-geometry term (`dz·dT/dz + τ·w·dT/dz`) removed, so a
  change in stratification over the deployment read as drift. This is the
  issue #180 F08 defect, which had been fixed only in `blocked_offsets`. On
  osu685 (ARCTERX-2025) it had made a bead with no measurable drift read
  +0.049 mK/day (+3.1 mK over 66 days, *p* = 0.02); fixed, it reads +0.022 ±
  0.015 mK/day (*p* = 0.18), and the other bead +0.075 rather than +0.103
  mK/day. `docs/fp07cal/osu685_stability.md` is corrected. Fitted
  coefficients are unchanged.
- **`rsi-tpw prof` on an `rsi-tpw nc` (ATOMIX L1) file now gives usable
  profiles (#235).** It copied only the L1 file's 1-D variables, under their
  ATOMIX names, so every profile lacked the shear, vibration and FP07
  channels and `P`, and `rsi-tpw eps` on one died with `KeyError: 'P'`, while
  `prof` reported success. The L1 file is now read back by inverting
  `rsi-tpw nc`'s own role tables (`convert.l1_native_channels`): stacked rows
  by `sensor_names` (`SHEAR` times the square of the speed it was divided by),
  single-channel variables by the channel the embedded configuration gives
  their role, `PRES_SLOW` as `P`, and the channels the L1 file leaves out as
  copies (`T1` = every n-th `T1_dT1` sample, `P_dP` = `P`) rebuilt as `PFile`
  builds them; the decimal-day time axis snaps back to the sample grid it
  rounds, anchored at `start_time`. RDL bad-buffer spans travel too: the L1
  file's `L1_converted` group gains one attribute, `bad_buffer_spans_by_channel`
  (every channel's spans, the left-out `T1`/`P_dP` included; empty when
  clean), and the profiles carry them as the `.p` route's do. An L1 file
  written before it cannot say: `prof` warns, the profiles carry
  `bad_buffer_spans_unknown`, and epsilon/chi report `bad_buffer_fraction` and
  `interpolated_fraction` as NaN rather than a clean 0. `SHEAR` is restored
  with today's speed, unchanged since v0.3.0, with a warning when the file's
  `software_version` does not show v0.3.0 or later; a NaN in `PRES_SLOW` is
  repaired first, as for profile detection. On the committed SN479 file, the
  repo's full ARCTERX SN479_0006 (2 profiles) and two MicroRider-on-glider
  files, every channel of every profile is bit-identical to the `.p` route's,
  and epsilon and chi are bit-identical too, as they are on SN479 with
  injected dropouts and on SN479_0002, which has real ones; the profiles'
  attributes differ only in the piezo `units` (`1` in the L1 file, `counts`
  from `PFile`) and in the L1 file's `source` and history line, which they
  carry. `rsi-tpw
  eps`/`chi` given the full-record L1 file now stop with "extract its profiles
  first: rsi-tpw prof ..." instead of a bare netCDF4 `AttributeError`.
  `TEMP`'s `sensor_names` (`T1_dT1, T2_dT2`), suspected in the issue of
  naming the gradient channels, is correct and unchanged: it names the
  channel each row copies, and `PFile` keeps the deconvolved fast temperature
  under the pre-emphasized channel's name. The `.p` route is bit-identical
  to before, and so is every variable of the L1 writer's output.
- **An `instruments:` key that matches no input file is no longer silent.**
  perturb looks a file's per-instrument settings up by the raw directory name
  of its `.p` file, and a key that matched none was ignored without a word, so
  `exclude_shear_probes`, `fp07_tau_scale` and `fp07_response` could simply
  not be applied. A key YAML loads as a non-string (`465:` is an int,
  `2017-10-24:` a date), which can never match, is now refused at config load
  with a message to quote it. A string key that matches no input file of the
  run is logged at WARNING at run start and listed in the run summary's
  `notice:` lines, whichever settings it holds. This replaces the
  `exclude`-only notice added with `instruments.<key>.exclude`. None of the
  repo's example recipes was affected: the five with an `instruments:` block
  use quoted keys matching their input directories.
- **One Goodman vibration stack for every entry point (#168).** The adapter
  (`rsi-tpw pipeline`) chose the channels Goodman cleans shear against by
  sensor type, while `load_channels` (`rsi-tpw eps`/`chi`, perturb) and the
  quick-look viewers chose them by name (`^A[xyz]$`), and `nc_to_l1data` took
  a `p_to_L1` file's ACC alone. A piezo named anything else was therefore in
  one stack and not another. Rockland's own Zissou tutorial file `VMP_024.p`
  names its piezos `apx`/`apy`. On it, `rsi-tpw eps` and perturb's epsilon
  stage refused every profile ("No accelerometer channels found (required for
  Goodman)"), while chi and the viewers ran with no Goodman cleaning at all.
  Every route now uses `apx`/`apy`, so chi on such files changes (+8% median
  on that file's first profile). Next to a channel named Ax, such a piezo was dropped
  without a word. `select_vibration_channels` is now the one rule:
  every fast piezo whatever its name, plus the non-piezo channels named
  `^A[xyz]$`. **`load_channels(accel_pattern=...)` now names accelerometers
  only and can no longer exclude a piezo.** A piezo on a slow column is left
  out with a warning and a logged WARNING; the adapter used to crash on one
  in `np.stack`. No change on any instrument we fly (all piezo-only, named
  Ax/Ay): bit-identical on four VMP SN479 files through every route.
- **The v6.1 bad-buffer sentinel scan read the header version from record 0**,
  which ODAS `patch_setupstr` rewrites as v6.0 while leaving the data records
  as they were. It skipped the scan on such files (e.g. the ARCTERX-2023
  Seaspider MR429 set; impact unverified -- three of those files checked
  carry no sentinel runs). It now reads the data records' version.
- **Per-bead FP07 response equalization: `fp07-pair` and
  `instruments.<dir>.fp07_response`.** Two FP07 beads on one probe head
  respond differently, and chi gave both the same model response, so their chi
  disagreed by a factor that trends with `K_max_ratio`. `fp07-pair fit`
  measures each bead's response relative to its partner from the median ratio
  of their gradient spectra (no turbulence model), segmented in time where the
  pair changed, and writes one correction per segment. chi divides each bead's
  observed and noise spectra by its factor, weighted by the bin's S/N, so the
  pair's average stays on the tau model and only the disagreement is removed.
  On ARCTERX-2022 SN 194 / SN 428 (Method 1, 190 profiles) the `K_max_ratio`
  quartile spread of `ln(chi2/chi1)` fell from -0.37 / +0.24 to -0.04 / +0.03,
  the per-window scatter fell from 0.28 / 0.19 to 0.11 / 0.10 (MAD-sd), and
  the ratio landed on the pair's flat gain; the geometric-mean chi moved < 1%. Every
  file is checked against its correction (a mid-band disagreement > 0.3 in ln
  turns it off for that file), a file matching no correction is an error, and
  each chi product records what was applied and why not. Hashed by content:
  chi, chi_binned and chi_combo re-version, epsilon does not. Mutually
  exclusive with `fp07_tau_scale`. `rsi-tpw chi --fp07-response`. Runbook:
  `docs/fp07pair/runbook.md`; design record and acceptance:
  `docs/fp07_pair_response_PLAN.md`.
- **Converters for RSI's own JAC-CT board, `rsijac_t` and `rsijac_c`.** ODAS
  has had them since 2017 (`convert_odas.m`, WID); this package did not, so a
  MicroRider carrying that board kept `JAC_T` and `JAC_C` in raw Q3.28 counts
  (~3e8) under a "No converter for type" warning. perturb runs on, so every
  salinity, density and N² it then derives is garbage. Found on the MR-SE
  SN 240 of SeaExplorer SEA025 (Tanaka et al. 2022). The port matches ODAS
  v4.5.1 on every one of the file's 577,344 samples (to 6e-14), and JAC_T
  sits within 9 mK (median) of the FP07.
  - RSI writes some of these coefficients as arithmetic (`2^28`,
    `10.88/100`), which ODAS `eval`s and `float()` cannot read. A new
    `config_number` parses them with MATLAB's rules: `^` binds tighter than
    a unary sign and is left-associative (`2^3^2` is 64). Other names, hex,
    `**` and non-finite results are refused with a `ValueError` naming the
    channel and key. Every other reader of a channel coefficient now uses it
    too (see Fixed).
  - Like ODAS, `rsijac_t` reads `division_factor` (default 2^28) and ignores
    the `scale_factor` key RSI's SeaExplorer configs carry.
  - Unlike ODAS, a zero divisor (`T_0`, a beta, `cell_constant`,
    `division_factor`) raises instead of returning −273.15 °C or inf.
  - Expression-valued coefficients now reach the `cal_*` provenance; `float()`
    dropped them there.
  - `rsi-tpw nc` files the new types as the CTD (`COND_CTD`/`TEMP_CTD`), not
    as supplementary channels, and `rsi-tpw bench` range-checks `rsijac_t`
    like `jac_t`.
- **The v0.4.0 version DOI** (`10.5281/zenodo.22699141`) in `CITATION.cff`,
  the README and the suggested manuscript wording. It lands one commit behind
  the tag by necessity: Zenodo mints a version DOI only when the GitHub Release
  fires, and its GitHub integration cannot reserve one beforehand
  (zenodo-rdm#831).
- **chi takes epsilon's window layout: `anchor` and the `bbl_*` keys under
  `[chi]`.** chi laid out its own windows, always top-anchored, and refused
  these keys, so a bottom-up product had bottom-anchored epsilon and top-down
  chi. Its deepest window center then sat ~1.2 m above the bed: on SUNRISE
  2021/Pelican/SN194, chi occupancy was 0.0% at 0.62 m against epsilon's 95.7%,
  and Gamma and K_T had no near-bed values. Both paths now take their layout
  from one helper, `scor160.l3.window_groups`. `L3ChiData.dof_spec` is per
  window, because a shorter BBL window averages fewer FFT segments and the DOF
  gates chi's non-detection floor. The defaults (`anchor: top`, no BBL windows)
  are bit-identical to before: 167 variables in 11 epsilon, chi and pipeline
  outputs from `ARCTERX_Thompson_2025_SN479_0006.p` match exactly. The
  canonical config is unchanged too: with the engine fingerprint pinned, all
  308 stage hashes of the 28 example recipes that load on 0.4.0 match. (The
  fingerprint itself re-versions products, as it does for any engine change.)
  The 18 SUNRISE bottom-up recipes under `examples/` now set the chi keys
  their products were built with.

  The layout is now checked when the config loads, in both sections: an
  `anchor` other than `top`/`bottom` and a BBL window shorter than two FFT
  segments are refused (both used to fail per profile at run time, the second
  inside `csd_matrix_batch`, leaving an empty stage directory), and `bbl_*`
  under `anchor: top`, which is ignored, now warns. A `bbl_overlap` or
  `bbl_extent` given in samples beside a `bbl_diss_sec` window now reaches the
  stage hash; it used to be dropped, so changing it reused a stale product.

  **Known limitation, shared with epsilon's BBL windows since #203:** products
  still carry ONE `diss_length` and `dof_spec` per file, so the consumers that
  read them treat a BBL window as a full-length one. The N2/dTdz half-window
  behind Gamma and K_T, chi's `chiLnSigma`, and epsilon's `num_ffts` all use
  the long window's value for the near-bed windows.
- **`--version` on every command, with the git commit.** `rsi-tpw`,
  `perturb`, `perturb-plot`, `perturb-diag`, `scor160-tpw`, `fp07-cal`,
  `fp07-pair`, `mr-clocksync`, `dinkum-hotel` and `erddap-hotel` all print one
  line for a bug report, e.g. `perturb 0.4.0 (git v0.4.0-28-g5f6572b9a1e8)`.
  The release number alone did not identify the code, because `pyproject.toml`
  keeps the last release's number for every commit after it. The commit comes
  from the checkout the package was imported from (editable installs and
  `PYTHONPATH` worktrees, with `uncommitted changes` and a hash of the
  package's `.py` files when a file under `src/odas_tpw/` or
  `pyproject.toml` differs), else from pip's record of a
  `git+` install, else from a stamp the release workflow now writes into the
  PyPI wheel (`0.4.0 (release, git ...)`). The workflow also refuses a tag that
  does not match `project.version`. Anything it cannot establish prints
  `commit unknown` with the reason, so a wheel built elsewhere is never taken
  for the release. The editable install in the main checkout reported 0.3.1
  from metadata frozen at install time; the release is now read from the
  source tree's `pyproject.toml`. A test walks `[project.scripts]`, so a new
  command without `--version` fails CI. Like any code change this one moves
  perturb's engine fingerprint, so a campaign's next run recomputes; later
  edits to the version code will not (`_version_info.py` is excluded from the
  hash). See `docs/installation.md`.
- **Products name the code that made them.** `--version` names the code
  installed now; a product made last month needs the code that wrote it. Every
  NetCDF product (perturb profiles, diss, chi, CTD, binned and combo; rsi-tpw
  L1, profiles, epsilon, chi, L4-L6; hotel files; `fp07-pair` corrections) now
  carries a `software_version` attribute and a `history` line
  `<UTC time>: <step> by microstructure-tpw <version>`, appended to the history
  of the single input it came from (binned and combo files start fresh, keeping
  a `history` configured in `netcdf:`, and list every code that wrote their
  inputs in `input_software_versions`, since they are rebuilt from cached
  products another code state may have made). It replaces the old `Computed with
  microstructure-tpw on ...`, `Pipeline on ...`, `Created by perturb on ...`,
  `L1 converted from ... on ...` and `Profile N extracted on ...` lines, which
  named no version. perturb's run and worker logs, the `patch-config` /
  `fp07-cal patch` banner, `v1to6`'s `translator` (both of which recorded the
  stale installed-metadata version), `fp07-cal`'s `coefficients.json` and
  `mr-clocksync`'s report record it too. A test walks the source for NetCDF
  writers that do not stamp.

### Fixed
- **The `goto` FP07 time constant left out Goto et al.'s speed factor.** Goto
  et al. (2016, sections 2d and 3c) use `tau = tau0 * W^-0.32` with
  `tau0 = 3 ms`; the code used a fixed 3 ms, which is 13% short at their own
  0.64 m/s and 2.1x short at 0.1 m/s. It pairs with `fp07_model: double_pole`,
  which no shipped recipe selects. Chi from a user-run `double_pole` changes
  (tau +15% at 0.65 m/s), and `perturb-diag` now redraws an old `double_pole`
  product's FP07 response with the new tau, not the one its fit used.
  - The `lueck` model (`tau = 10 ms * W^-0.5`, single pole, the default) was
    credited to Lueck et al. (1977), which contains no such formula. Their
    0.15-mm beads barely depended on speed, measured at 0.5 and 1.25 m/s. The
    `-1/2` exponent is Vachon & Lueck's (1984) and Hill's (1987). The 10 ms
    is Sommer et al. (2013, Lueck a co-author), where it is a
    speed-independent double pole, not this single pole x `W^-1/2`
    (corrected 2026-10-28; an earlier version of this entry said the 10 ms
    had no source). The docstrings, `docs/chi_mathematics.md`
    and the bibliography now say so. The model itself is unchanged, but
    note what that means: it sets the FP07 correction in nearly every chi
    product. `fp07_tau_scale` is an optional per-thermistor multiplier
    (default 1, never fitted by the code), and the only shipped recipe that
    sets it is a sensitivity variant (CASPER-West `perturb_M1_tau2.yaml`).
    Changing the model would move every chi product.
  - Corrected while there: Peterson & Fer's `-0.32` is Gregg & Meagher's
    (1980), not Vachon & Lueck's, and ODAS `quick_look.m` implements Vachon &
    Lueck as a double pole with `f_3dB = 25*sqrt(W)` Hz, a response 1.6x
    faster than the `lueck` single pole.
- **perturb's in-pipeline FP07 fit no longer gives up on a glider file for
  reasons unrelated to the data.** On Tanaka 2015-11-13 (Slocum, CTD every
  4.5 s) it calibrated 3 of 12 files. It now calibrates all 12, and each fit
  agrees with the deployment-pooled `fp07-cal` fit to within 0.6% in gradient
  gain (median 0.9999) and 8 mK. Two defects caused it, as re-running with
  each fix reverted in turn shows. Without the first fix, 3 of 12 files are
  fitted; without the second, 11 (T1) and 10 (T2):
  - One NaN in a profile's reference (a hotel gap blanked by `max_gap`)
    passed through the lag filter and silenced the WHOLE profile, counted
    neither as accepted nor as rejected. A profile is now split at its gaps,
    and each finite stretch of at least twice the lag window is scored. A
    profile with no gap is scored exactly as before.
  - The low-pass started from zero, so its output climbed from 0 to the
    thermistor's counts (thousands) over seconds. A profile starting at the top
    of a file, as every glider file that begins mid-dive does, scored that
    ramp. A synthetic probe tracking its reference exactly scored |r| = 0.09.
    The filter now starts at rest on the first sample.
  - **This second fix also changes VMP output, slightly, on a file that
    starts mid-cast.** Of the 29 repo SN 479 files, 26 are bit-identical to
    before. In the other three (0004, 0018, 0029, starting at 128, 82 and
    134 dbar) the first profile begins at sample 0, its lag score rises from
    |r| 0.10-0.32 to 0.93-0.97, and it now enters the fit: one more profile,
    at most 0.56 mK change in temperature, and no change in lag. With the
    start-up fix alone reverted, all 29 are bit-identical, so the gap split
    changes nothing on gap-free profiles.
- **A channel coefficient written as arithmetic, or mistyped, no longer
  becomes a default without a word.** ODAS `eval`s every channel parameter,
  so `coef1 = 1/400` is a legal config. Fourteen converters (poly, voltage,
  piezo, accel, magn, inclxy, inclt, jac_c, jac_t, sbt, sbc, aem1g_a,
  aem1g_d, alec_emc) read it, or a decimal comma such as `0,5`, as 0 or their generic
  default. Every reader of a channel coefficient now goes through one parser,
  `config_number`: the converters and their `cal_*` provenance, the chi noise
  model's thermistor calibration, deconvolution's `diff_gain` (in six
  places), `fp07cal`'s bridge parameters, coefficients and patch check, the
  shear-sheet check, the `diff_gain` and sensor inventories, and the v1 setup
  cross-check. Previously they could read the same value three different
  ways. (Defaults for an absent key still differ where they always did:
  `t_0` is 289.0 K in `convert_therm`, 289.3 K in the noise model, and
  required by `fp07cal`.)
  - Arithmetic is evaluated with MATLAB's rules, including a signed exponent
    (`2^-3^2` is (2^-3)^2 = 0.015625, checked in MATLAB).
  - **Arithmetic outside JAC-CT warns**, naming the channel, key and value,
    once per file. In the configs of 19,064 real `.p` files (about 4,400
    distinct; local copies and SeaChest) the only arithmetic value not
    written by RSI is a typo (below); ODAS evaluates it without a word. The
    JAC-CT converters, where RSI writes `2^28` on purpose, stay silent.
  - A present value that is malformed, NaN or infinite raises a `ValueError`
    naming the channel and key. `ConfigNumberNotFinite` tells NaN/Inf from a
    malformed value, and now reaches callers of the converters too (except
    for shear `sens`, which keeps its own message pointing at `patch-config`).
  - An absent key behaves exactly as before. A blank one (`key =`) is
    treated as absent, with two exceptions that are refused: a blank
    polynomial coefficient, because ODAS drops the term and shifts every
    higher order down one, and a blank pre-emphasis `diff_gain` (`T1_dT1`,
    `P_dP`), because undeconvolved counts are no fallback.
  - A non-positive pre-emphasis `diff_gain` is refused, naming the channel.
    It used to fail inside scipy ("filter critical frequencies must be
    greater than 0") or with a bare `ZeroDivisionError`.
  - `beta_2`/`beta_3 = Inf` is no term, as in ODAS (1/Inf = 0). Rockland's own
    Zissou tutorial file (`VMP_024.p`) writes `beta_2 = Inf`; it was
    unreadable before.
  - A zero divisor (`g` for voltage, `coef1` for accel and magn), a
    non-positive Sea-Bird frequency term, and a non-positive AEM1-G `adc_fs`
    or `adc_bits` now raise instead of yielding inf, NaN or a fabricated
    speed. No real config trips any of these.
  - Whitespace inside an operand (`1 2`, `1e -5`) is refused, as MATLAB
    refuses it. The JAC-CT parser had deleted it and read 12.
  - A numpy float keeps its exact value rather than being re-read from its
    `str()`. A boolean is refused rather than read as 1 or 0.
  - Deliberate deviation: ODAS `deconvolve.m` reads `diff_gain` with
    `str2double`, which turns arithmetic into NaN; here it gets the same value
    the shear converter does. Root-section values (`recsize`) stay plain
    numbers, as in ODAS, and the sensor inventory compares `cal_date` as text
    (`2019-06-26` is valid arithmetic).
  - Checked against every `.p` config on SeaChest: 1,981 distinct configs in
    13,923 files, each channel converted by the old and new code. Output is
    bit-identical except in two places. The 64 JAC-CT files now convert
    (above). **One SUNRISE 2021 file now loads that did not:** Pelican SN 412
    `SR1P2_0003`, whose T1 (probe T2132) has `beta_1 = 3-1315.08`.
    It was refused before, so no SN 412 product contains it; it now reads
    -1312.08 (with the warning above), the same kind of garbage negative
    `beta_1` its 2021 siblings carry as plain numbers. The next SN 412
    rebuild picks it up. Its recipe sets `fp07.calibrate: true`, so a
    successful per-file fit replaces the coefficients; if the fit fails for
    this file, the garbage value reaches the product.
- **`perturb-plot mixing` failed on every bottom-up product.** It merges
  `diss_combo` and `chi_combo` by position and demanded identical bin axes, but
  near the bed epsilon's 1.0 s BBL window reaches bins chi's 2.0 s window does
  not (SUNRISE 2021/Pelican/SN194: 29 bins against 28). The merge now
  reindexes onto the primary product's bins by value, which is exact on a
  shared lattice and leaves the missing bins NaN. It warns on every reindex,
  and refuses when the two are binned at different widths
  (`binning.diss_width` vs `binning.chi_width`), when fewer than two bins
  match, or when the cast counts differ. Existing products need no rebuild.
- **`cutp` / `extract_pfile_segment` stamped segments early.** For
  `start_record > 0` it advanced the record-0 header clock by the nominal
  config `recsize` (1.0 s) per record, but a record lasts `data_words /
  f_clock` on the sampling clock that `PFile` puts every sample on: 1.0001067 s
  for a VMP-250 with 5120-word records at 5119.454 Hz. The error grows with
  the cut point: 53 ms after 500 records, 0.45 s after 4215 (found splitting a
  2023 Hydrographer Bank VMP file at a probe failure). The advance now uses
  the true duration and falls back to `recsize`, with a warning, only when the
  header carries no clock. Segment sample times now match the source within
  the header's 1 ms resolution.

### Changed
- **An in-pipeline FP07 fit against a HOTEL reference is refused unless
  `fp07.allow_hotel_reference: true`.** That fit is per `.p` file, so a file
  the glider CTD did not cover keeps the factory coefficients while its
  neighbors are fitted. In our own products, Taiwan13 husker carries T1
  on factory coefficients in 40 of 58 files. perturb now stops before any
  stage and names both ways forward: `fp07-cal` first (one calibration for
  the deployment), or the switch. The switch is excluded from the output-
  directory hash. The eight shipped glider recipes set it, so they run as
  before.
- **The run summary names every FP07 channel that kept the factory
  coefficients**, per channel, with the file count and the most common kind of
  reason, then the files. That used to be one warning per file in the worker
  logs. A new `notices` list on `PipelineResult` carries it; notices neither
  fail the run nor block the cache. The summary clips each line, so the notices
  are also logged whole, at WARNING. They cover the files processed in that
  run: a cached re-run reports none. `fp07_calibrate` returns a `factory` map
  giving the reason for every channel it did not fit. Its `n_profiles*` counts
  are now of scored segments (one per gap-free profile, so unchanged on a
  VMP).
- **SN 132's `diff_gain = 0.09` is correct (issue #178, confirmed by
  Rockland).** This supersedes two 0.4.0 notes below: that "the
  ladder points the other way", and the `--diff-gain` entry's "real miss ...
  inflating its epsilon by roughly 110x". A 512 Hz sampling rate did not imply
  a ~0.95 gain: Rockland converted SN 132 to a 1024 Hz tidal build in 2021, and
  its analog chain stayed on that rung when it went back to 512 Hz.
  Open-circuit bench noise fits 0.10–0.13 (the same fit reads SN 409's 0.949
  within 2% and SN 465's 0.988 3–14% high), and epsilon computed with 0.09
  matches SN 465's, cast near-simultaneously from a second boat in German
  Channel, at ~0.9–1.2× (95% CIs within ~0.7–1.7×), not the 109× a 0.94 gain
  would give. Rockland has since confirmed 0.09: the tidal build's 1/10 gain
  was never changed back, so SN 132 epsilon needs no gain correction and
  carries no extra gain uncertainty.
  `docs/deployment_procedures.md` no longer says a bench run cannot check
  `diff_gain` — the open-circuit noise spectrum estimates it against
  `noise_shearchannel` — and a test probe is documented as reading the config's
  `T_0`, which is ~16 °C only with nominal coefficients.

### Documentation
- **Statements the 2026-12-03 review found false, corrected (issue #284).**
  Docs, docstrings, comments, example-config comments and the `perturb init`
  template's comments; a test now compares every documented perturb default
  and every template value with the code. This entry's own changes alter no
  computed number, default or behavior: before the issue #284 code fixes
  listed under "Changed" and "Fixed" above were merged under it, with
  `$ODAS_TPW_ENGINE_FINGERPRINT` pinned, all 11 stage hashes of the default
  config equaled those of 27aeaa1. Those fixes do change numbers and
  defaults, and the text now describes the code with them. **Unpinned, the
  hashes all differ.** perturb's engine fingerprint hashes the bytes of every
  non-plot `.py` under `odas_tpw`, docstrings and comments included, so the
  next `perturb run` after this change writes new `_NN` directories for every
  stage and recomputes.
- **The Kraichnan constant and published FP07 responses, from the
  literature.** `q_K = 5.26` is a forced, unstratified DNS value; stratified
  estimates run 7.3-9.9, and q is now documented as a second unpriced chi
  systematic (#179, #256), with simulated Method-1 and Method-2 sensitivities
  (`docs/validation_and_limitations.md`). Shear-anchored FP07 time constants
  are effective and platform-dependent; Method 2's `k_star` is sourced; band
  rules bearing on #191 are noted (`docs/chi_mathematics.md`). No code or
  value changed.

## [0.4.0] - 2026-09-10

### Added
- **`docs/validation_and_limitations.md`** — one place to point a reviewer or
  a co-author at. States what the epsilon estimator was validated against
  (ATOMIX, 1416 spectra, re-run at this release commit), what that check does
  *not* cover (agreement with a consensus reference is not agreement with
  truth; the calibration constants, not the estimator, usually dominate), and
  why chi must be reported as a **relative** field with an absolute systematic
  of order **1.5x** (#179) rather than at the ±25% its tuned cross-probe
  spread suggests. Also records that a chi `fom` of 1.001 sits on top of a
  factor-of-two structured spectral residual (#191), so `fom` alone is not
  evidence of a good fit. Includes suggested manuscript wording.
- **`docs/atomix_benchmark.md`: a re-verification table stamped with the
  release commit.** The benchmark numbers previously carried no provenance,
  and the generated report in the (untracked) `AtomixData/` tree had drifted
  four months behind the code. The comparison is now re-run at release and
  the command to regenerate it is written down next to the result.

### Changed (BREAKING)
- **`hotel.max_gap` is now required, and `hotel.extrapolate` defaults to
  `false`.** The hotel merge used to interpolate across arbitrary gaps and
  edge-hold outside coverage, with no way to say otherwise. On an instrument
  whose CTD ran on only some profiles that produces a smooth *fabricated* ramp
  between real samples hours apart, and every consumer — `ct`, `ctd`,
  `stratification`, `salinity: "measured"`, `epsilon.T_source` — reads it as
  data. It also silently undid gap control applied upstream: a builder that
  NaN-marks its own dropouts (`dinkum-hotel`'s `projection.max_gap`) had that
  erased, because the loader drops non-finite samples and *then* interpolates
  across the hole.

  There is no safe default for the limit — the right value is the sensor's own
  rate, tens of seconds for a 1 Hz CTD and minutes for a flight-state variable
  — so omitting it now raises rather than guessing. Both settings accept
  per-channel overrides.

  **Migration:** add `max_gap: <seconds>` to your `hotel:` block (30 is a good
  starting point for a 1 Hz CTD). To keep the old behaviour exactly — to
  regenerate a historical result, say — write `max_gap: "unlimited"` and
  `extrapolate: true`. Any channel that then bridges a gap wider than 10× its
  own median sample interval warns, naming the channel and the fabricated
  fraction.

  The gate is honoured downstream, not just at the merge: the resolved
  `max_gap` travels with each merged channel (a `hotel_max_gap` attr in the
  per-profile NetCDFs), and the stratification / viscosity-salinity refills
  that interp-fill non-finite samples refuse to rule across a wider hole
  (viscosity falls back to fixed 35 PSU there, with a warning). Epsilon's
  per-window temperature now averages the finite samples only, so a window
  merely touching a NaN-ed gap keeps a real temperature; the 10 °C fallback
  (still warned about) applies only to windows with no finite sample at all.
  A missing `max_gap` fails once at config-load time, not once per file in
  the worker pool.

### Changed
- **A perturb stage that produced an EMPTY product now fails the run.**
  `stage_errors` has always meant "a product the config asked for was not
  written", but only a stage that raised *as a whole* ever recorded one. A
  fault that hits every profile identically arrives as N file errors, absorbed
  one at a time — so the run created an empty `chi_NN/`, reported
  `0 stage failure(s)` and `N file error(s)`, and exited **0**. That is how the
  `_compute_chi()` regression below cost 1330 profiles of chi on ARCTERX-2022
  while reporting success.

  `run_pipeline` now records a stage error when a per-profile stage the config
  enabled holds no `.nc` files **while profiles exist**. Two things that make
  it safe rather than noisy:

  - **Gated on profiles existing.** Zero profiles is a legitimate outcome — a
    corpus of nothing but deck files — and diss/chi then having nothing to do
    is correct, not a failure.
  - **Counted from the product directory, never from the per-file results.**
    On an incremental re-run every file is served from cache and returns no
    paths while the products sit complete on disk; counting results would fail
    every cached re-run. The directory is what "the product exists" means.

  The message distinguishes empty-with-file-errors (something failed on every
  profile) from empty-with-none (the stage produced nothing without failing) —
  different bugs. `ctd` is not covered: it derives from the `.p` file rather
  than from profiles, so it needs a gate of its own.

  This is the class of failure, not the one instance: any per-profile
  exception — a missing therm channel, a bad speed source — reproduced the
  same silent-empty-product before this.

### Fixed
- **perturb `chi` produced nothing at all, on every profile.** `chi.mixing_use_qc_fallback`
  was added as a config key but not to the list that filters the `chi:` section
  before it is splatted into `_compute_chi(**kwargs)`, so every profile raised
  `TypeError: _compute_chi() got an unexpected keyword argument`. The
  per-profile handler logs that and continues, so the run reported "N file
  errors", wrote an **empty** `chi_NN/` directory, and still exited reporting
  stage success — on ARCTERX-2022 that is 1330 profiles and zero chi files.

  Both splat filters (epsilon's and chi's) are now module-level constants
  (`_EPSILON_KWARG_EXCLUDE`, `_CHI_KWARG_EXCLUDE`) and
  `tests/test_kwarg_splat_guard.py` asserts that what survives them is a subset
  of the callee's real signature, for both stages. The failure mode is silent
  product loss rather than a traceback, so it needs a test rather than care.
  Epsilon was checked and was not leaking.
- **`perturb/fp07_cal.py` no longer emits confident, wrong coefficients.** Five
  defects, each a way the per-file in-situ calibration could fit something that
  was not a calibration:
  - It carried its **own copy of `ln(R_T/R_0)`** whose defaults disagreed with
    the reader's (`e_b` 0 vs 0.68, `g` 1 vs 6.0, `adc_fs` 5 vs 4.096), so a
    config missing any of them produced coefficients that did not reproduce.
    The bridge algebra now comes from `fp07cal.logr` — the same code the reader
    is verified against — and a missing parameter is refused, not defaulted.
  - It computed a **lag correlation and never compared it to anything**. A
    reference fabricated by interpolating across a gap yielded a confident lag
    at r ≈ 0.02 and was folded into the median. Profiles below `fp07.min_corr`
    (default 0.5) are now dropped, and a channel with none above it keeps the
    factory calibration rather than being fitted against noise.
  - Its **non-JAC low-pass cutoff was `fs/3`** — ~21 Hz for a 1 Hz reference on
    a 64 Hz grid, i.e. no filtering at all, leaving the regressor carrying
    bandwidth the reference cannot see and attenuating the fitted `beta_1`. The
    cutoff is now the reference's own Nyquist. The hotel merge records each
    channel's native sample interval (`pf.hotel_native_dt`) and the pipeline
    passes it through, so this engages for every `hotel.interpolation` kind;
    `fp07.reference_interval` overrides it. Inference from the merged array
    (linear-merge knots, per finite run, robust threshold) remains only as a
    fallback, and warns when it cannot tell and no filtering is applied.
  - It fitted a **raw Vandermonde in `L`**, badly conditioned over a narrow
    temperature range. The fit is now centred and scaled, and composed back
    exactly, so the emitted coefficients still reproduce in the reader.
  - **Clipped samples were regressed silently.** A sample on the ±0.6 bridge
    rail carries a wrong `L` and looks ordinary downstream; they are now
    excluded, and a channel more than 5% railed is refused outright.

  Also removes the unreachable non-therm branch of `_compute_RT_R0`
  (`_find_fp07_channels` only admits therm channels), which existed solely to
  be covered and carried the default mismatch. The module docstring now says
  plainly that this is a per-file calibration and points at the
  deployment-scoped `fp07-cal` CLI for a sparse reference.

### Changed
- **`instruments.<SN>.*` is now hashed only into the stages that consume it.**
  `fp07_tau_scale` is read solely by the chi computation, but the whole
  `instruments` block versioned the **diss** directory, so setting a τ forced a
  full epsilon recompute that could not change a single value — verified
  bit-identical over 34 820 `epsilon`/`FM`/`fom`/`var_resolved` values on
  ARCTERX-2022. It now versions chi only; `exclude_shear_probes`, which reaches
  diss directly and chi transitively through Method 1's `epsilonMean`, still
  versions both. An instrument whose settings are all irrelevant to a stage is
  dropped from that stage's hash entirely, so a config carrying only a chi-side
  knob hashes identically to one with no `instruments` at all.

  **Effect on existing outputs:** a config that set `fp07_tau_scale` will now
  resolve to the diss directory it would have used *without* it — reusing that
  output instead of the one the old hash minted. The two are bit-identical, so
  this reuses work rather than discarding it. Configs using only
  `exclude_shear_probes` are unaffected.

- **The applied FP07 τ multipliers are recorded on the chi product** as
  `fp07_tau_scale_<channel>` plus `fp07_tau_model`. They are deployment-specific
  fits, not derivable from the `.p` file, so without this the number behind a
  chi file was unrecoverable from the product alone. Written only for probes
  actually scaled, so an untouched file carries no misleading `1.0`.

### Removed
- **The `pyturb` compatibility layer (`src/odas_tpw/pyturb/`, `pyturb-cli`).**
  A re-implementation of Jesse Cusack's standalone
  [pyturb](https://github.com/oceancascades/pyturb) on top of our readers,
  hosted here so results could be compared. Nobody was using it, upstream has
  moved on, and it carried the last two open findings from the issue #180
  review (F11, F12) — for code on a path no product depends on.

  Removed with its tests, its `docs/pyturb/` comparison report, and the
  `scripts/compare_pyturb.py` / `scripts/generate_comparison_md.py` pair that
  shelled out to the deleted entry point. The *ideas* worth keeping were ported
  into `rsi/` instead (see Added, above).

  `docs/perturb/pyturb_comparison.md` stays: it compares upstream pyturb against
  our main `rsi`/`perturb`/`scor160` packages, which is a live question.

  **Migration:** none for pipeline users — `rsi-tpw`, `perturb` and `scor160-tpw`
  are untouched. Anyone invoking `pyturb-cli` should use upstream pyturb
  directly, or `rsi-tpw eps`.

### Added
- **Plausible-range checks on shear calibration coefficients.** The strict
  parse from issue #180 (F06) fails closed on a coefficient that is not a
  number, but it cannot see one that parses cleanly and is still impossible.
  The canonical case is the un-filled `sens = 1.0` placeholder: it converted
  without a murmur and scaled epsilon by roughly 200x. `sens` outside
  [0.03, 0.15] V*s/m now warns.

  The bounds are checked against our own corpus rather than adopted from the
  vendor sheet: over **15 998 channel-configs** (ARCTERX, SUNRISE, RIOT,
  CASPER, Taiwan, ASTRAL, Keck, goflow) `sens` spans 0.041-0.123, so the window
  brackets every probe we have deployed and fires on none of them.

  `diff_gain` gets a deliberately much wider bound ([0.001, 10]), because that
  distribution turned out to be **bimodal** — and measuring *why* changed the
  design. The low band is one rung of a Rockland design ladder: for
  higher-energy environments they double the sampling frequency (more of the
  Nasmyth spectrum) and drop the differential gain 10x to avoid saturating the
  differentiator — 512 Hz/~0.95, 1024 Hz/~0.095, 2048 Hz/~0.0095. The
  same-model comparison isolates it: `MR1000RDL-EM` reads 0.927/0.941 on the
  512 Hz gliders SN 433/435 and 0.099/0.094 on the 1024 Hz SN 429.

  So a tight band would flag a seventh of every shear channel we own; and
  `convert_shear` sees only the channel config, never the rate, so it cannot
  pick the right rung itself.

  **The floor is 0.001, not the 0.01 the data alone suggests.** We own no
  2048 Hz instruments, so ~0.0095 appears nowhere in the corpus — and a floor
  fitted to what we happen to have would have warned on every channel of the
  first one we read. Absence from our files is not evidence of non-existence.

  This takes no position on SN 132 (issue #178) — if anything the ladder points
  the other way. Over all 217 of its files, unanimously `fs_fast` = 511.9454 Hz
  on a 10-column `vmp-250-IR`, so it belongs on the ~0.95 rung with
  SN 412/465/479; yet it carries 0.09, the 1024 Hz rung's value, identically on
  both channels where every measured pair differs. Separating a real low-gain
  differentiator from a transcription error needs an instrument-keyed
  comparison, which is what `rsi-tpw sensors --diff-gain` is for.

- **`cal_<key>` provenance attributes on every converted L1 variable.** An L1
  file is read years later without the config that produced it, and a shear
  record is meaningless without the `sens` and `diff_gain` that scaled it.
  `SHEAR` now carries `cal_sens = [0.1075, 0.113]` and
  `cal_diff_gain = [0.954, 0.933]`, as arrays parallel to `sensor_names` so
  probe 0's coefficient stays with probe 0. An audit can now answer "which
  sensitivity is baked into this epsilon?" from the product, rather than by
  re-deriving it from a `.p` file that `fp07-cal` or `patch-config` may since
  have rewritten.

  Recorded **by observation**: `channels.CalRecorder` notes which keys each
  converter actually reads, so the attributes cannot drift from the conversion
  the way a hand-maintained per-type table would. Keys probed but absent are
  not recorded (`convert_poly` walking `coef0..coef9` is a loop exit, not
  provenance), and a pass-through converter that consumes no coefficients
  honestly publishes none.

  The prefix is required: this covers every variable, and `TEMP_CTD`'s JAC
  coefficients are literally named `a`-`f`. The older bare-name therm attrs on
  *per-profile* files (#131 m8, read by `chi_io`) are unchanged — that
  mechanism is confined to gradient channels where the names do not clash.

  Numerically inert: the sample-exact `v6_golden_converted.npz` regression
  passes unchanged. See
  [docs/rsi-tpw/calibration_provenance.md](docs/rsi-tpw/calibration_provenance.md).
- **`rsi-tpw sensors --diff-gain`: a differential-gain audit keyed by
  INSTRUMENT.** `diff_gain` belongs to an instrument's amplifier chain, not to
  the probe screwed into it, which made it invisible to the sensor inventory in
  two ways: that tool is keyed on *sensor* serial, so a shear `diff_gain` was
  attributed to whichever probe was installed, and it deliberately drops the
  `X_dX` pre-emphasized channels (`T1_dT1`, `P_dP`) as the same physical sensor
  as their base — so the thermistor and pressure gains were never reported at
  all.

  The leverage is the shear sensitivity's: shear goes as
  `1/(diff_gain*sens)`, so **epsilon goes as `(diff_gain*sens)^-2` and chi as
  `diff_gain^-2`**. A 2% gain error is 4% in both.

  It exists because of a real miss. On ARCTERX-2023 one VMP carried
  `diff_gain = 0.09` on *both* shear channels where its three siblings in the
  same cruise carried 0.92-0.99 — inflating its epsilon by roughly 110x — and
  nothing in the chain noticed. The audit now flags it automatically.

  Outliers are called out relative to the **fleet median for the same channel
  name** (>2x), not against a hardcoded band: the plausible range differs by
  channel class (differentiator channels near 1, `P_dP` near 20) and hardcoding
  either would be a guess. The median takes one vote per *instrument*, not per
  file, so a thousand files from one unit cannot drag it, and flagging needs at
  least three instruments rather than inventing an outlier from a sample of one.

  Changes over time are **reported with dates, not flagged**: gains follow the
  electronics, so a Persistor CF2 VMP upgraded to RDL hardware legitimately
  changes them. (The `model` string can lag the hardware — SN 142's 2021 files
  still read `vmp-250` while already carrying its RDL gains.)

  `--diff-gain-csv` writes the per-(file, channel) table; `--diff-gain-strict`
  exits **4** on an outlier, distinct from `--cal-strict`'s 3.

- **`epsilon.spectral_qc`: the ATOMIX-style per-probe cut epsilon was missing.**
  `chi.spectral_qc` has shipped and defaulted `true` for some time; epsilon had
  only `fom_max`, which thresholds a *different statistic*. This adds bits 1
  (`FM > FM_max`) and 16 (`var_resolved < min`, **`method == 0` only**) of
  `scor160.l4._compute_flags`, applied per-probe before `mk_epsilon_mean` so a
  failing probe leaves the geometric mean individually.

  Named `spectral_qc`, not `atomix_qc`, because it **cannot** be the full flag
  set: bits 2 and 8 need despike diagnostics the perturb diss product does not
  carry. Claiming conformance we do not have would be worse than the gap.

  Three things that are easy to get wrong and are pinned by tests:
  - **The `method` gate on bit 16 is not optional.** An ISR fit never
    integrates the dissipation range, so a low resolved fraction is expected
    rather than diagnostic, and ATOMIX exempts it. Ungated on ARCTERX-2022 the
    criterion rejects 3.51% of probe-windows instead of 0.18%. With no `method`
    variable the criterion is skipped with a warning, never guessed.
  - **`FM` is not `fom`.** ATOMIX's 1.15 was written for the MAD-based `FM`;
    `fom_max` thresholds the variance-ratio `fom`. They are only weakly related
    (r ~ -0.35 on ARCTERX-2022). Relatedly, `fom_max`'s docs now carry the
    warning that on a corpus with ISR estimates a low value cuts them *as a
    class* — on ARCTERX-2022 every window with `fom >= 1.15` was an ISR fit.
  - **A window where no probe survives is dropped (NaN), not backfilled** —
    matching rsi's `_compute_epsi_final` and deliberately unlike
    `chi.spectral_qc`. A finite-but-wrong epsilon rescales Method-1 chi roughly
    linearly while the chi `fom` stays ~1, so nothing downstream can reject it.

  Provenance is written onto the diss product (`spectral_qc_*`), including
  `spectral_qc_rejected_fraction`. Note `spectral_qc_n_pair_windows_flagged`
  counts *windows* while the other two counts are *(probe, segment) cells*, and
  under `flag_only` it records a flag rather than a cut.

  Default **`false`** while `chi.spectral_qc` defaults `true` — a deliberate,
  documented asymmetry. On ARCTERX-2022 enabling it cuts 19.99% of
  probe-windows (bit 1 19.92%, bit 16 0.18%), removes 47% of the top epsilon
  decile and shifts the median epsilon by 1.14x. That is a reshaping of the
  distribution, not a tidy-up, so it is opt-in and the size of the cut is
  written into the product (`spectral_qc_*` attributes, including
  `spectral_qc_rejected_fraction`) rather than left in the documentation.

- **`epsilon.pair_policy`: the two-probe case both existing rules decline.**
  `mk_epsilon_mean`'s outlier rule needs `n_probes >= 3` — with two probes
  neither is identifiable as the outlier, and always dropping the maximum would
  bias `epsilonMean` low — so on a 2-probe VMP, the common configuration, there
  was no inter-probe consistency check at all. ATOMIX bit 4 *does* act on a
  pair, and keeps the minimum. Both are defensible, so the choice is exposed:
  `keep_both` (default, bit-identical to today), `drop_high` (ATOMIX's action,
  which makes a low junk probe authoritative — a factor of 50 on the test
  fixture), or `flag_only`. Windows with >= 3 probes stay with
  `mk_epsilon_mean`, so two rules never contest the same window. Threshold and
  sigma_ln come from `processing.probe_consistency`, shared with the
  cross-probe consistency log added in #174, so gate and diagnostic always
  describe the same statistic. On ARCTERX-2022, 6.40% of windows exceed the
  threshold, so the policy is not academic.

- **`instruments.<SN>.fp07_tau_scale`: a per-thermistor FP07 time constant.**
  `tau` previously came from a single model (`fp07_tau`: `lueck` for
  `single_pole`, `goto` for `double_pole`) and was shared by every thermistor
  on an instrument. Two beads on one probe head can have materially different
  response, and that assumption biases them apart: on ARCTERX-2022 the two
  FP07s disagreed on chi by 1.77x (SN 194) and 0.72x (SN 428) — in opposite
  directions, persistently, over 1330 profiles.

  The disagreement is a **response** problem, not a flat gain error, and the
  diagnostic is that it varies with `K_max_ratio` (`K_max/kB`): SN 194 ran
  2.27 → 1.54 and SN 428 0.59 → 0.80 across quartiles, both converging toward
  1 as more of the Batchelor rolloff is resolved rather than extrapolated. A
  flat gain error would be quartile-independent. Fitting one tau per bead
  collapsed both units to 1.03x, with the quartile spread falling from
  1.47x/1.37x to 1.13x/1.11x.

  The config value multiplies the tau *model* rather than replacing it, so the
  model's speed dependence survives — a scale factor on `tau(U)` is what the
  data actually constrain. Keys take the bead name (`T1`) or the gradient
  channel (`T1_dT1`); an unmatched key raises rather than being ignored,
  because a silently-uncorrected probe would bias chi by the square of the
  response error with no downstream symptom. Omitted, every probe stays on the
  model and results are bit-identical to before.

  Internally `L3ChiData.tau0` and `.H2` are now emitted per thermistor —
  `(N_GRADT, N_SPECTRA)` and `(N_GRADT, N_SPECTRA, N_FREQ)`. The previous
  shared-across-probes layout is still accepted on input; read either through
  the new `L3ChiData.tau0_for(ci, j)` / `.H2_for(ci, j)` accessors rather than
  indexing directly. Note `fom` cannot arbitrate between two beads (it was
  ~1.000 for both on both units), and fitting tau makes the beads agree with
  each other without establishing the absolute chi level. See
  `docs/perturb/configuration.md`.
- **`mr-clocksync`: per-file clock offset and rate for a MicroRider, from the
  surface-wave band.** An MR clock jumps between `.p` files and runs at the
  wrong rate, so a single per-deployment offset is wrong by construction. Given
  a reference pressure record on a trusted clock — a MATLAB, NetCDF or `.p`
  source, so that the trusted clock can itself be *chained and verified*
  (CTD → ADCP → MR → MR) — the shared surface-wave signal recovers
  `offset + rate * (t - t0)` for each file, with a real error bar. On the
  ARCTERX-2023 Bank Seaspider mooring the MR clocks were 43–149 s out and drifted
  ~33 s/day; all 40 files solved to a median σ of 22 ms.

  Four subcommands: `probe` (is there a wave at all — always run it first),
  `extract` (`.p` trees to a resumable `.npz` cache, the only slow step),
  `solve` (`clock_offsets.csv` + `clock_report.txt`) and `report`. The output
  feeds perturb's `hotel.time_offset`.

  The estimator is a band-passed cross-correlation *envelope* peak refined by
  cross-spectral phase slope, not `xcorr`-and-`argmax`: the envelope picks the
  right side lobe of a narrowband swell, the zero-phase filter contributes no
  group delay of its own to the quantity being measured, and the phase slope
  gives sub-sample precision plus a coherence-derived σ. Gates are on peak
  sharpness, in-band amplitude and coherence — **never** on `r`, which a tidal
  ramp drives to 1.000000 at every lag. A peak on the search boundary is
  refused rather than reported.
- **RDL bad-buffer dropouts are now repaired or rejected in ε and χ.** v6.1+
  files substitute `-32753` for individual missing samples (TN-051 rev.
  2026-01-12 §3.2); `PFile` already detected them, but the affected samples
  still entered the spectra as ordinary physical values. A run is now repaired
  only when **both** tests pass, and rejects its windows otherwise. First, the
  channel must be consumed as a slowly-varying **scalar** — speed, pressure,
  reference T/C. **Shear, vibration and the FP07 thermistors are never
  interpolated**, however short the gap: their high-frequency content *is* the
  measurement, so a linear bridge substitutes a smooth ramp for real variance
  inside the band being fitted, fabricating a spectrum rather than repairing
  one. Second, the gap must be **≤ 0.25 s**; a longer one has no information to
  interpolate across at any scale, and the threshold is where the observed
  dropouts separate, since the RDL's fixed 64-sample buffer loss is 0.125 s on a
  fast channel but 1.0 s on a slow one. A window is rejected anyway once more
  than 5% of it has been interpolated. Both are
  published per probe × time as `bad_buffer_fraction` and
  `interpolated_fraction`, with `mask_bad_buffers=False` to opt out. The
  dependency scoping is the other half: a `sh1`
  dropout rejects only probe 1; an accelerometer dropout rejects every probe but
  only under Goodman; and a **`U_EM` dropout rejects nothing when the speed came
  from the flight model**, since `U_EM` is not a flight-model input (pressure
  still is, through `W_slow`). `prepare_profiles` stamps
  `metadata["speed_channels"]` with the channels the selected speed actually
  read, rather than letting the mask builder guess from a method name. On the χ
  side the rejection lands before `chi_final` is formed, so a contaminated probe
  cannot be averaged back in. Masks survive the per-profile NetCDF, so the
  `prof → eps/chi` and perturb routes behave like the direct `.p` route. Null
  test: ε, χ, `fom` and `epsilon_T` are bit-identical to the pre-masking code on
  the SN479 set, whose only dropouts are on `DO_T` (feeds nothing). See
  `docs/rsi-tpw/odas_file_format.md`.

### Fixed
- **A 32-bit channel's bad buffers were reported once instead of twice.**
  `bad_buffer_report` was keyed on the matrix address, so both words of a 2-id
  channel mapped to the same channel name and the second silently overwrote the
  first. Findings are now grouped per channel and the spans unioned. `spans` is
  also always populated (previously `None` whenever an address occupied several
  matrix cells) and is aligned with the samples extraction actually keeps, which
  is what makes it usable as a mask.
- **`perturb run` no longer exits 0 after failing to write a product.** A combo
  stage that raised was caught, logged into that stage's own `combo.log`, and
  the run went on to log "Pipeline complete." and exit 0 — and since `perturb`
  installs **no console handler without `--stdout`**, the terminal showed
  nothing at all. The two together made a missing `combo.nc` indistinguishable
  from a clean run: observed on ARCTERX-2023-Wake, where a transient `OSError`
  reading `chi_binned_00/binned.nc` off an SMB mount lost `chi_combo_00/combo.nc`
  silently, surfacing only later as `perturb-plot mixing: mixing combo not
  found`. `run_pipeline` now returns a `PipelineResult` separating **stage**
  failures (a product the config asked for was not written — combo, ctd combo,
  merge) from **file** failures the pipeline absorbs by design (a startup
  fragment with no data records, one profile whose fit blew up — trim, and
  everything `process_file` records in `result["errors"]`). The CLI prints a
  one-line-per-failure summary to **stderr unconditionally**, names the run log,
  and **exits 1 on any stage failure**; file-level errors are reported but still
  exit 0, since a campaign with one bad `.p` among 200 is a normal successful run
  and failing on those would train the operator to ignore the status entirely.
  Both buckets survive the incremental cache — a file with recorded errors is
  not cached, and a failed stage left no output to skip — so a repeat run
  reproduces the status instead of laundering it into a clean exit.
  `run_trim`/`run_merge` take an optional `errors` out-parameter (their
  `list[Path]` returns are consumed directly by the `trim`/`merge` subcommands,
  so the return type is unchanged).
- **Flight-model glide angle now ADDS the angle of attack** (issue #131 M7).
  `speed.method: "flight"` computed `U = |W| / sin(|pitch| − aoa)`; steady-glide
  force balance (Merckelbach et al. 2010) and the ODAS reference
  (`odas_p2mat.m`: `glide_angle = abs(Incl_Y) + aoa`) both make the glide path
  STEEPER than the pitch attitude, `U = |W| / sin(|pitch| + aoa)`. The
  subtraction inflated U by sin(|pitch|+aoa)/sin(|pitch|−aoa) — 1.24× at a
  typical 26° Slocum pitch — and, through epsilon's ~U⁻⁴ speed leverage, biased
  flight-method epsilon ~2.4× LOW (up to ~5× at 15° pitch; ~1.55× on steep 44°
  SL685 climbs). On `MR/AIOP2_SL685_0450.p` the corrected flight speed
  (0.397 m/s) now sits within 10% of the independent `U_EM` flowmeter
  (0.428 m/s). Only `speed.method: "flight"` output is affected; `pressure`,
  `em`, and `constant` are unchanged. A new cross-check warns whenever the
  flight speed and a present `U_EM` channel disagree by more than 20% (median),
  since a bad `aoa_deg`, a mis-picked pitch axis, or a stale EM calibration all
  leak into epsilon the same way. `min_pitch_deg` now gates on the pitch
  attitude itself (`|pitch| < min_pitch_deg` → NaN), not the aoa-shifted path
  angle — the steady-glide model is invalid near dive/climb inflections
  regardless of aoa; the effective default gate moves from |pitch| > 8° to
  |pitch| ≥ 5°. The path angle is clamped at 90° (railed inclinometers).
  Stale `sin(|pitch|−aoa)·cos|roll|` formulas in the perturb template, the
  ARCTERX example config, `--speed-method` help, and
  docs/perturb/configuration.md were corrected to match the code.

### Changed
- **Γ (mixing efficiency) now plots on a diverging colormap anchored at 0.2**
  in `perturb-plot mixing`/`overview` (and the `epsilon`/`chi`/`profiles`
  products, which share the same tables). Γ used to use the sequential cmocean
  `matter` on a plain `LogNorm`, so the canonical Osborn (1980) value the whole
  χ→K_ρ conversion assumes had no visual position at all. It now uses `balance`
  (two hues, neutral midpoint) with the robust 1/99% range symmetrized **in log
  space** about 0.2 — equal color distance ⇔ equal *ratio* from the anchor,
  which is the only reading that makes sense for a quantity spanning decades,
  and the reason this is not a `TwoSlopeNorm` (linear within each half, it would
  crush the entire sub-0.2 range into a sliver of the ramp). Staying on a plain
  `LogNorm` also keeps the colorbar's decade ticks. A thin rule marks the anchor
  on the colorbar (`layout.draw_cbar_anchor`, placed through the norm so it is
  norm-shape agnostic) and the label reads `Γ (diverging about 0.2)`. An
  explicit `--clim Gamma MIN MAX` / `--vmin` / `--vmax` wins outright and drops
  the centering, matching what the existing zero-centered diverging branch
  already does. New anchors go in `profiles._DIVERGING_LOG`.

### Added
- **Real-glider MicroRider end-to-end fixture + test** (issue #131 m11) —
  `tests/data/MR_SL685_climb.p`, a 150 s / 1.4 MB climb segment (481 → 429 dbar
  at ~0.35 dbar/s, EM speed ~0.5 m/s) cut at record boundaries from
  `MR/AIOP2_SL685_0450.p` (MR1000RDL-EM SN 435 on Slocum osu685, ARCTERX IOP2),
  and `tests/test_mr_e2e.py`: the first test to run the batch machinery
  (PFile → vehicle resolution → glide profile detection → ε → χ Method 2)
  against real MicroRider-on-glider data instead of mocks. Direction, `W_min`,
  and speed (median `|U_EM|`) are passed explicitly so the test is independent
  of vehicle-resolved defaults.
- Docs drift fixes (issue #131 m13): `docs/perturb/cli.md` documents
  `perturb run --force`; `docs/rsi-tpw/cli.md` adds the missing `sensors` row
  to the subcommand table and a `rsi-tpw ml` reference section.
- **Cross-probe consistency diagnostics** (#131) — with two or more shear
  probes (or FP07s), every per-profile epsilon/chi dataset now carries
  per-pair global attrs `probe_ratio_pairs` / `probe_ratio_median` /
  `n_ratio_windows` / `probe_ratio_z` (`chi_`-prefixed on the chi product):
  the median first/second-probe ratio over the windows where both are finite,
  plus the significance z of the median ln-ratio given the Lueck (2022)
  per-window `sigma_ln`. A two-tier `logging` warning flags persistent
  inter-probe disagreement — statistical (z > 3, ≥ 20 windows) and practical
  (median ratio beyond 1.8× either way, ≥ 10 windows) — because per-window QC
  (fom/FM) cannot see a persistent systematic offset (vmp142's pairs disagreed
  1.8×/2.2× with clean per-window QC; CAS_080.P has sh1 ≈ 1000× sh2 with
  fom ≈ 1). Observational only, nothing is auto-dropped; the attrs do **not**
  survive depth binning / combining (attrs are rebuilt from a schema there) —
  read them from the per-profile files. Shared helper in
  `processing/probe_consistency.py`; see docs/rsi-tpw/pipeline.md.
- **Calibration staleness guard** for `rsi-tpw sensors --cal-dir` (#131 m2) —
  each sheet's "Recommended re-calibration" date is parsed onto its
  calibration point, and observations governed by a calibration past that
  date are annotated `[cal N months old at use; recal was recommended by
  YYYY-MM-DD — verify no newer sheet exists]`. Sheets without the line fall
  back to `--cal-max-age-months` (default **12**, Rockland's actual
  recommendation — the flag only sets the fallback). The mismatch summary
  reports the stale count even when no sensitivities mismatch. The check is
  only as good as the sheets directory (completeness assumption documented in
  docs/rsi-tpw/sensors.md).
- **Strict exit codes** (#131 m3) — `rsi-tpw bench` now exits **1** when any
  file failed to evaluate (per-file errors still don't abort the batch;
  checklist FAIL/REVIEW verdicts don't affect the code), and
  `rsi-tpw sensors --cal-strict` exits **3** (distinct from the scan-failure
  code 1) when the `--cal-dir` check finds sensitivity mismatches outside
  `--cal-tol`; default behavior stays report-only. `--cal-strict` without
  `--cal-dir` is an error. Both flags are available on `rsi-tpw sensors` and
  `python -m odas_tpw.rsi.sensor_inventory`.
- **Old-format (2013-2017 CASPER-era) MicroRider config dialects** (#131 m1,
  m5, m6, m7) — pre-2017 configs now inventory and convert faithfully:
  `serial_num` is honored wherever the instrument SN is read (`summary`,
  NetCDF `instrument_sn`, epsilon/chi metadata, `rsi-tpw sensors` platform SN);
  `[cruise info]` — and any unknown section — is kept by `parse_config`
  (section names normalized: lower-cased, internal whitespace folded to `_`;
  `config-patch`/`patch-template` agree on the normalized name); channels
  declared `accel` with `coef0 = 0` / `coef1 = 1` are rewritten to `piezo`
  during config parsing (setupstr.m parity, exact-string trigger), so
  CASPER Ax/Ay convert as piezo counts and route to the `VIB` role instead of
  a fake 9.81·counts "m/s²" ACC; `id_even`/`id_odd` channel sections with no
  `id` synthesize the 2-id (32-bit) join; and a matrix address with no usable
  `[channel]` section now warns (read_odas.m parity; special address 255
  exempt). Note one deliberate side effect: the adapter's vibration routing is
  now type-based, so modern files whose Ax/Ay are declared `type = piezo`
  (e.g. SN479) report `vib_type = "VIB"` instead of `"ACC"` — harmonizing with
  `p_to_netcdf`'s classification. On mixed hardware the vibration stack is the
  name-sorted union of true accelerometers and piezo channels (labeled `ACC`),
  so Goodman noise removal keeps every coherent reference; the label is
  descriptive only and epsilon/chi values are unchanged.
- **Hotel-telemetry speed method** (issue #131 finding M10). New perturb
  `speed.method: "hotel"` (+ `speed.hotel_var`, default `"speed"`) consumes a
  hotel-merged channel as the through-water speed for epsilon/chi — previously
  a merged hotel `speed` channel was written to the outputs but consumed by
  nothing, while the docs claimed it fed the pipeline (finding m10; the
  pipeline/configuration docs now describe the real mechanism, which this
  change makes true). Slow-grid channels are interpolated and
  Butterworth-smoothed onto the fast grid exactly like the em/flight methods;
  fast-grid channels (the default `hotel.fast_channels` placement for
  `"speed"`) get the same NaN-interp/smooth/floor treatment without
  regridding. An explicitly requested hotel speed that is unusable (channel
  missing, matching neither time grid, or < 50% finite) is a per-file
  **error** that aborts the file with a recorded `errors` entry — never a
  silent fall-back to the 0.05 m/s `speed_cutout` floor, and never a silent
  downstream substitution with |dP/dt|. The same abort applies to any
  explicitly selected non-pressure method (em/flight/constant/hotel) whose
  speed stage fails; only the default pressure method keeps the historical
  warn-and-continue (its downstream fallback recomputes the same |dP/dt|).
  And the failures now actually fire: an `em`/`flight` speed with **zero**
  finite samples (dead flowmeter; level-flight/all-inflection pitch) errors
  before the cutout floor is applied — previously the all-NaN fill published
  a constant 0.05 m/s with provenance `"em"`/`"flight"`, indistinguishable
  from a real 0.05 m/s speed — and a non-finite `speed.value` errors for
  `constant`. em/flight deliberately use a zero-finite threshold rather than
  hotel's 50% rule: the flight model legitimately NaNs every sample below
  `min_pitch_deg` at dive/climb inflections, so a fraction cut could
  false-error real casts.
  Product provenance: `speed_source = "hotel:<var>"` on the per-profile
  NetCDFs, carried through to the diss/chi attrs by the precomputed-speed
  mechanism (which now retains upstream source strings that say more than the
  method name, e.g. `"hotel:speed"`, `"constant:0.4"`). And the other half of
  M10: when a hotel merge injected channels literally named
  `speed_fast`/`W_slow` whose values the speed stage recomputes and discards,
  the pipeline now **warns** and names the remedy instead of overwriting
  silently — `W_slow` always (it is always recomputed as smoothed |dP/dt|,
  method-independent), and `speed_fast` unless `speed.method: "hotel"` with
  `speed.hotel_var: "speed_fast"` actually consumes it. The rsi `--speed-method` layer
  keeps `hotel` perturb-only (hotel channels are merged there) and says so
  when asked for it. Note — hash churn: the new `speed.hotel_var` key changes
  the perturb `speed` section hash, so stage directories keyed on it recompute
  into fresh directories on the next run (the key set is part of the
  provenance signature).
- **Legacy ODAS header-v1 `.p` support: the `rsi-tpw v1to6` translator**
  (issue #141). Pre-2015 files (header word 11 == 1; record 0 holds a binary
  address matrix, configuration in an external old-dialect setup file) are
  translated to standard v6 files — vendor `patch_setupstr.m` header contract
  (words 11-14 → `0x0600`/config-size/0/0, everything else preserved), data
  records copied byte-for-byte (unlike the vendor tool, per-record headers,
  timestamps, and bad-buffer flags survive), and the embedded INI is
  **synthesized** from the setup file (old `key: values` dialect parser in
  `rsi/setup_v1.py`; auto-detected `setup.txt` > `setup*.txt` > `setup*.cfg`
  siblings with INI-dialect sniffing, cross-candidate consistency warnings,
  and a hard record-0-matrix assertion) with machine-readable provenance keys
  in `[root]`. The **complete** provenance set (`translated_from`,
  `v1_source_file`, `setup_file_source`, `setup_file_md5`, `sens_source`,
  `translator`, `translated_on`) is carried onto every derived product —
  full-record and per-profile NetCDF, standalone epsilon/chi files, and the
  pipeline L4 writers — on both routes (on-disk translated file and direct
  raw-v1 read); the setup-file md5 + sens source are the audit trail for the
  sens⁻² epsilon scaling. `PFile` reads raw v1 files directly via the same
  translation in memory (`setup_file=` kwarg to override discovery;
  `translated_from_v1` / `v1_provenance` attributes), refuses any other
  pre-v6 version loudly (raw + decoded version in the message), and the v6
  path is pinned by golden per-channel regressions of the three committed
  fixtures (exact raw-count hashes; converted channels via stats plus
  order-sensitive shape/finite-mask/decimated-value goldens).
  Shear sens is never defaulted: `--sens sh1=…,sh2=…`, `<name>_sens:` setup
  keys, or `patch-config --add-keys` on translated files (the per-epoch
  workflow); a sens-less shear channel errors at conversion time. FP07
  thermistors stay raw counts on v1 corpora (no authoritative calibration —
  the ~4.2 °C offset of the only on-disk candidate coefficients makes them
  untrustworthy); chi on v1 is deferred. See `docs/rsi-tpw/legacy_v1.md`.
- **Sea-Bird SBE3/SBE4 (`sbt`/`sbc`) converters** (vendor
  `odas_sbt/sbc_internal` parity; coef4-6 carry f0/f_ref/n_periods; verified
  to ≤1e-8 °C / ≤1e-8 mS/cm against the 2013 Taiwan channel-level ground
  truth; zero counts yield NaN instead of a division blow-up). Files whose
  configs declare `sbt`/`sbc`-type channels previously kept raw counts with a
  "no converter" warning — they now convert; files without such channels are
  bit-identical. The `auto` reference-temperature chain gains an `sbt`-typed
  candidate tail (after `JAC_T`, matched by channel TYPE, not name), so a v1
  corpus with counts-valued FP07s lands on the SeaBird automatically, and
  `--conductivity SBC1 --salinity measured` works (mS/cm, SP_from_C-ready).
- **v1 refusal guards** in every other positional `.p` reader — perturb trim
  (which would otherwise write a corrupt "trimmed" copy of every v1 file),
  perturb merge, `rsi-tpw sensors` (silently-empty inventory), patch-config /
  patch-template, `rsi-tpw config` (`read_config_string`), and `cutp`
  (`extract_pfile_segment`) — each names the `rsi-tpw v1to6` remedy.
- **Selectable reference temperature/conductivity with plausibility QC**
  (issue #131 finding B1). The reference temperature that drives seawater
  properties (viscosity ν for ε; ν and κ_T for χ; the published `T_mean`) is
  no longer hard-coded to `T1`:
  - **rsi**: new `epsilon.temperature` / `epsilon.conductivity` config keys
    (and the same in `chi`), plus `--temperature` / `--conductivity` flags on
    `rsi-tpw eps`, `chi`, and `pipeline`. Default `"auto"` picks the first
    plausible of `T1`..`Tn`, bare `T`, `JAC_T` — a railed/drifting/mostly-NaN
    channel is skipped with a warning (QC evaluates in-water samples,
    P > 0.5 dbar, when pressure is available), and a file with **no**
    plausible reference temperature errors per file instead of publishing
    wrong-viscosity products (on a railed-T1 corpus the old behavior was
    ε ≈ 5× low with all-green QC). An explicitly named channel is honored
    even when it fails QC (loud warning); a **number** is a constant
    reference temperature in °C (ODAS `constant_temp` parity). ODAS
    divergence is deliberate: ODAS uses T1 unchecked and silently
    substitutes 10 °C when temperature is missing.
  - `--salinity` (eps/chi) now also accepts `"measured"`: per-sample
    practical salinity from the resolved conductivity/temperature pair and
    pressure (TEOS-10), preferring the co-located `JAC_C`/`JAC_T` pair and
    falling back to the selected reference temperature (with a warning) when
    JAC_T is implausible; on `pipeline`, `--salinity measured` maps to the
    automatic path (measured JAC salinity was already preferred there).
  - Product provenance: the diss/chi NetCDFs gain `temperature_source`,
    `temperature_qc`, and `conductivity_source` (the resolved conductivity
    channel — consumed only under `salinity: measured`), plus
    `salinity_pair_temperature` when a measured salinity was actually
    computed; the run_pipeline L4 products gain `temperature_source`/
    `temperature_qc`. A constant reference outside the plausible ocean
    range is recorded in `temperature_qc` (and warns) instead of claiming
    "pass".
  - **perturb**: `epsilon.T_source` is now actually implemented (it was
    parsed but stripped before the computation — a dead key). `null`/`"auto"`
    = the QC chain above; a channel name or a number work as in rsi. One knob
    serves both the diss and chi stages. The interactive rsi viewers
    (`rsi-tpw ql`/`dl`/`ml`) reuse the same resolver for their viscosity
    preview.
  - **Note — hash churn**: adding the `temperature`/`conductivity` keys to
    the rsi `epsilon`/`chi` sections (and removing perturb's `T1_norm`/
    `T2_norm`, below) changes the config hashes, so existing `eps_NN`/
    `chi_NN` (and perturb stage) directories will not be reused (epsilon/chi always; prof dirs only when the merged profiles key-set changed — an explicit numeric W_min keeps them) — the next
    run recomputes into fresh directories. Deliberate: the key set is part
    of the provenance signature.
- **Salinity from a hotel file** — `epsilon.salinity`, `chi.salinity`, and the
  new `stratification.salinity` now accept `"hotel"` (or `"hotel:<var>"`) to draw
  practical salinity from a hotel-injected channel (default variable `salinity`),
  in addition to the existing `null` / number / `"measured"` forms. This feeds ε
  and χ **viscosity** and the `N2`/`Γ`/`K_ρ` **mixing** path from an external CTD
  feed, so gliders and MicroRiders with no onboard conductivity get correct
  viscosity and stratification instead of the fixed 35-PSU fallback. Set all
  three keys together (an unset `stratification.salinity` while ε/χ use `"hotel"`
  now warns). `epsilon.salinity` also gains the `"measured"` form for parity with
  `chi`. Note: the practical-/absolute-salinity/density (`SP`/`SA`/`ρ`) CTD and
  profile products still require onboard conductivity and are unaffected. See
  docs/perturb/configuration.md.
- **Shell tab-completion** for the argparse CLIs (`rsi-tpw`, `perturb`,
  `perturb-plot`, `perturb-diag`) via the optional
  [argcomplete](https://github.com/kislyuk/argcomplete) dependency (new
  `completion` extra: `pip install 'microstructure-tpw[completion]'`). Each CLI
  calls a shared `enable_argcomplete()` hook before parsing; it is a no-op unless
  argcomplete is installed and the shell's completion machinery is driving the
  process, so normal runs are unaffected. Enable it per shell with
  `eval "$(register-python-argcomplete rsi-tpw)"`. See docs/rsi-tpw/completion.md.
- **`rsi-tpw config FILE...`** — print a `.p` file's raw embedded configuration
  (INI) record — the `setup.cfg`-style text with the address matrix and every
  channel's calibration coefficients — to stdout. Useful for inspecting a
  coefficient in place (e.g. a suspect pressure `coef2`). Reads only the header
  and config record, so unlike `info` it also works on startup/truncated files
  that carry a config but no data records; backed by the new
  `PFile`-independent `read_config_string()`. See docs/rsi-tpw/cli.md.
- **`rsi-tpw sensors --cal-dir DIR`** — check each shear probe's configured
  `sens` against Rockland shear-probe calibration sheets (PDFs) in `DIR` and
  report mismatches. Parses `Probe SN`, sensitivity, calibration date, and the
  optional previous calibration date/sensitivity; the sensitivity applied to an
  observation is the calibration **in effect** at its date (hold-previous;
  linear interpolation between calibrations is intentionally deferred).
  `--cal-tol` sets the flag threshold as an **absolute** sensitivity difference
  (same units as `sens`, default `0.00005` — half the sheets' 4th-decimal
  resolution), not a percentage. PDF reading uses the new
  optional `cal` extra (`pip install 'microstructure-tpw[cal]'`, i.e. `pypdf`);
  it is imported lazily so the rest of `sensors` works without it. See
  docs/rsi-tpw/sensors.md.
- Zenodo DOI badge + identifiers (concept DOI `10.5281/zenodo.21366142`,
  version DOI `10.5281/zenodo.21366143`) in the README and `CITATION.cff`,
  plus a PyPI version badge — back-filled after v0.3.0 was archived on Zenodo.
- **`--speed-method {pressure,em,flight}` + `--aoa` on `rsi-tpw eps` and `chi`**
  (issue #131 findings M1/M2) — the through-water speed models that `pipeline`
  and perturb already had are now reachable from the modular commands (config
  keys `epsilon.speed_method` / `epsilon.aoa_deg`, same in `chi`; the
  `em`/`flight` methods are mutually exclusive with a fixed `--speed`, and
  the same exclusivity is now enforced by `run_pipeline`). An **explicit**
  `--speed-method pressure` forces the |dP/dt| path even when the input (a
  perturb per-profile file) carries a precomputed `speed_fast` channel;
  leaving the method unset prefers that channel, as before. `rsi-tpw
  pipeline` additionally honors the YAML `epsilon.speed_method`/`aoa_deg`
  (previously CLI-flag-only) and warns when the `[chi]` section sets a
  different `speed_method`/`aoa_deg`/`W_min` (single per-file resolution,
  like `temperature`/`conductivity`).
- **Speed provenance** (issue #131 finding M8): the diss/chi products now carry
  a `speed_source` attr stamped at the speed precedence point —
  `"fixed --speed <v>"` / `"precomputed speed_fast (perturb speed.method=em)"`
  / `"em (U_EM)"` / `"flight (aoa=3)"` / `"pressure |dP/dt|"` — and
  `compute_speed_for_pfile` returns its source string
  (`"pressure" | "em" | "flight" | "constant:<v>"`) as a third value so callers
  stamp what was actually computed. A stale upstream `speed_method` attr is
  cleared when a fixed speed or the pressure path is used, so the attrs can
  never claim e.g. `speed_method="em"` next to a fixed-speed source. The
  perturb pipeline writes `speed_method`/`speed_source` global attrs into the
  per-profile NetCDFs (new `extra_attrs` parameter on `extract_profiles`;
  written whenever the speed channel was computed) and the diss/chi stages
  inherit them.
- **perturb warning capture** (issue #131 finding M8): `warnings.warn(...)`
  (e.g. the glider |dP/dt| speed-bias warning) is now routed into the perturb
  run/worker/stage log files via `logging.captureWarnings(True)`, enabled in
  both `setup_root_logging` and `init_worker_logging` (spawn workers never run
  the former) — never at module import.

### Changed
- **Glider-correct detection defaults** (issue #131 findings M3/M13/M7):
  `W_min` now defaults to **auto** everywhere — 0.3 dbar/s for a free-falling
  profiler, 0.05 for glide/horizontal platforms — in rsi `prof`/`eps`/`chi`/
  `pipeline` (config `profiles.W_min: null`, new `epsilon.W_min`/`chi.W_min`
  keys + `--W-min` flags) and in perturb (`profiles.W_min: null`). In
  `run_pipeline` the resolved value also feeds `L2Params.profile_min_W`, so
  the L2 section selector no longer discards glider data that detection
  accepted. perturb's `profiles.direction` default flips **"down" → "auto"**
  (vehicle-resolved; a Slocum gets `glide` = up + down), and its detection
  site now resolves the same merged defaults that the cache signature hashes.
  Scope qualifier: **auto helps only vehicle-declaring corpora** — files whose
  `instrument_info` carries no `vehicle` (e.g. CASPER-era MicroRiders) still
  resolve to `down`/0.3 and need an explicit `direction: glide`. Note for
  local Rutgers configs: the `Rutgers/perturb.yaml` workaround comment
  ("REQUIRED: batch default 0.3 rejects gliders") is now obsolete — `W_min`
  and `direction` can be left unset there.
- **`rsi-tpw prof` is vehicle-aware** (issue #131 finding M13):
  `extract_profiles` now resolves `vehicle`/`direction`/`W_min`/tau before
  detection — `--vehicle slocum_glider` previously crashed with a
  `TypeError` (unexpected keyword) and `--direction auto` silently behaved
  as `down`. Full-record NetCDF sources resolve the vehicle from their
  `platform_type` attr (falling back to an instrument-model heuristic). VMP
  defaults are bit-identical (`down`, tau 1.5, W_min 0.3).
- **No more silent-empty products** (issue #131 finding M4): when profile
  detection finds nothing, `eps`/`chi` warn with the observed pressure span
  and peak fall rate vs the thresholds (and the flag to relax), print a
  per-file "no profiles detected" plus a final "N of M file(s) produced
  output" summary. **Exit-code change**: `rsi-tpw eps`/`chi` now exit **1**
  when *no* input file produced output (all failed and/or all empty), so a
  `set -e` batch script fails instead of reporting success over an empty
  directory — deliberate.
- **`rsi-tpw info`/`prof` batch robustness** (issue #131 finding M5): a
  startup file (valid config, no data records), 0-byte, or truncated `.p`
  file no longer aborts the batch — per-file errors print `ERROR: ...` and
  processing continues (exit 1 only when every file failed). The `eps`/`chi`
  loops additionally catch `struct.error` (truncated mid-file `.p`), matching
  `nc`.
- **Note — hash churn**: the `profiles`/`epsilon`/`chi` key-set and default
  changes above alter the rsi and perturb config hashes, so existing
  `prof_NN`/`eps_NN`/`chi_NN` and perturb stage directories will not be
  reused — the next run recomputes into fresh directories. Deliberate: the
  key set is part of the provenance signature, and this lands in the same
  release as the reference-temperature keys (one churn, not two).
- **FP07 factory calibration travels with per-profile NetCDFs** (issue #131
  finding m8). `extract_profiles` now writes `diff_gain` and the base
  thermistor's calibration (`e_b`, `b`, `gain`, `beta_1`, `beta_2`, `adc_fs`,
  `adc_bits`, `T_0` — exactly the set `_extract_therm_cal` can produce,
  including `b`, consumed by the electronics-noise model's eta term; the
  noise model's remaining knobs keep their defaults) as float variable attrs
  on every `T*_dT*` gradient channel — and on plain fast `T*` channels for
  instruments without pre-emphasis (the first-difference fallback) — and the
  chi loader reads them back from NetCDF sources. A per-profile file without
  the attrs (written before this change) falls back to the old generic
  defaults (`diff_gain=0.94`, ODAS-default thermistor coefficients) with a
  logged warning naming the file — never silently. The attrs carry the **factory** coefficients from the embedded
  `.p` config string; perturb's FP07 in-situ calibration may rewrite the
  channel *data*, which is compatible — the attrs describe the electronics.
  *(Corrected in issue #245: `T_0`/`beta_1`/`beta_2` are the bead's R(T), not
  the electronics, so under an in-situ fit they must be the fit's. See the
  Unreleased Fixed entry.)*
- **`load_channels` carries vibration-sensor types** (`channel_types`: `.p`
  from `pf.channel_info`, NetCDF from the `sensor_type` attr
  `extract_profiles` writes), and the shared L1 builder labels an
  all-piezo-typed vibration stack `VIB` instead of `ACC`, matching the
  adapter's piezo convention (#131 W5-ii, W3 review F5). Label-only: no
  numeric consumer branches on `vib_type` (Goodman treats both alike), but
  displays now say `VIB` for piezo instruments (e.g. SN479's `Ax`/`Ay`).
- **`perturb-plot gamma-scaling` temperature Thorpe route resolves its
  channel** through the QC'd reference-temperature resolver (`T1` first,
  then `T2`…/`T`/`JAC_T`) instead of hard-coding slow `T1`. A profile whose
  every candidate is missing or implausible loses only its temperature route
  (NaN `LT_temp`, counted in the "skipped/degraded" notes) — a figure is
  never crashed by a railed thermistor.

### Changed
- **A shear channel without a usable `sens` is now a hard per-file error**
  (was: a warning plus a fabricated default of 1.0 — plausible-looking shear
  that scales epsilon by sens⁻²). "Usable" means parseable, **finite**, and
  positive: `nan` would bypass a bare sign check (every NaN comparison is
  False → all-NaN shear) and `inf` yields all-zero shear, so both are
  rejected everywhere sens enters — conversion, the `v1to6 --sens` CLI
  parser, and the Python-API overrides. ODAS `convert_odas.m` parity: the
  vendor errors outright too. Modern configs always carry `sens`, so only
  genuinely broken configs and un-patched v1 translations are affected; the
  error names the three remedies (`patch-config --add-keys`, `v1to6 --sens`,
  `<name>_sens:` setup keys). (#141)

### Removed
- **perturb `epsilon.T1_norm` / `epsilon.T2_norm` config keys** — they were
  never implemented (stripped before the computation, a silent no-op) and the
  template comment ("null = blend T1/T2") described behavior that never
  existed. **Breaking**: `validate_config` is strict, so a config that still
  sets them now fails loudly with an unknown-key error — delete the two lines
  (they never did anything).

### Fixed
- **`rsi-tpw cutp` / `extract_pfile_segment` absolute time** — a segment cut
  with `--start N>0` used to copy record 0's header timestamp verbatim, so the
  output's derived start time read N records too early (embedded provenance
  that would mislead any hotel/GPS join or absolute-time consumer). The tool
  now advances the record-0 timestamp by `N x recsize` (record duration from
  the embedded config, default 1.0 s; datetime arithmetic carries milliseconds
  across minute/hour/day boundaries; a year-0 startup clock is left unchanged
  with a warning). `tests/data/MR_SL685_climb.p` was regenerated with the
  fixed tool — data records byte-identical, only the record-0 timestamp words
  changed — and `test_mr_e2e.py` now pins the fixture's absolute start time.
- **chi `dof_spec` now subtracts the Goodman DOF loss** (#131 m9) — the chi
  product's `dof_spec` attribute is `1.9 * max(num_ffts − n_vib, 1)` when
  Goodman noise removal ran (each coherently-removed vibration signal costs
  one FFT segment of DOF, Lueck 2022b), matching the epsilon convention in
  `dissipation.py` instead of the uncorrected `1.9 * num_ffts`. **Note for
  downstream consumers of `dof_spec`:** values on the chi product are now
  smaller wherever Goodman ran with vibration channels present (e.g. 9.5
  instead of 13.3 for the default 4-segment window with 2 accelerometers);
  chi values themselves are unchanged.
- **Stratification salinity is now scrubbed, with a truthful provenance note**
  (#131 M6). The N²/dT/dz paths (window-scale in the diss/chi products,
  slow-grid in the profile product) previously read a hotel-sourced salinity
  channel raw: an **all-NaN merged channel** (a hotel variable with fewer than
  two finite source samples) silently NaNed out N² and every mixing product
  (K_T/Γ/K_ρ) while the metadata still claimed "salinity from hotel channel",
  and **partial NaNs** (a `"hotel:<var>"` pointing at a derived profile
  variable, e.g. an SP computed from bad conductivity) NaNed the affected
  windows with no note. (The hotel merge itself never produces NaN outside the
  hotel file's time coverage — it boundary-holds and bridges interior gaps —
  so the earlier "outside CTD coverage" description of this failure mode was
  wrong.) Both stratification consumers now scrub the salinity: non-finite
  samples are filled by **interpolation over the finite samples**
  (nearest-finite hold at the edges) — **per cast** on the slow-grid path,
  because interpolating across a cast boundary would blend one cast's deep
  salinity toward the next cast's shallow values and fabricate a wrong-sign
  within-cast dS/dz (collapsing N² near the boundary). A channel — or a cast
  slice — with **fewer than two finite samples** falls through to
  conductivity/35 PSU (the hotel merge's own <2-finite convention; a single
  sample must not constant-fill a profile and beat a valid conductivity
  channel). The N² `comment` records exactly what was used: interpolated vs
  edge-held counts ("N/M non-finite salinity samples interpolated", "N/M edge
  samples held at the nearest finite value; N2 approaches temperature-only
  where held") or the fallback reason ("hotel channel 'x' entirely
  non-finite"). The **conductivity fallback is gated the same way**: a
  conductivity channel that is present but whose derived `SP_from_C` salinity
  has fewer than two finite samples (e.g. an all-NaN `JAC_C`) now falls
  through to the documented 35 PSU fallback with the reason noted ("JAC_C
  present but yielded no finite salinity"), instead of producing all-NaN N²
  under a note claiming C-derived salinity; a partially-NaN derived SP (two
  or more finite samples) keeps the existing per-window masking
  (interp-filling derived SP is deferred). The slow-grid N² comment also no
  longer claims the salinity
  came "from the profile's own C/T/P" when it did not. The viscosity path's
  scrub switches from a whole-profile **median** fill to the same
  interpolation fill: N² is first-order in dS/dz, so a constant fill would
  insert a spurious salinity step at every fill boundary (spurious N² ~
  g·β·ΔS/Δz, orders above thermocline values, and Thorpe sorting keeps it);
  for viscosity the difference is negligible.
- **Old-format MicroRider deconvolution** (#131 M11, M12) — two bugs that
  corrupted or crashed processing of old-MR corpora (e.g. CASPER 2015_East
  CAS_001-006, whose 4×10 matrix samples T1 *and* T1_dT1 as full fast columns
  and P/P_dP twice per scan). **M11**: a natively-fast base channel (T1) kept
  its "fast" classification after deconvolution overwrote it with slow-length
  data, so `is_fast()` lied and `rsi-tpw nc` crashed with a broadcast error in
  the gradT builder; the base is now reclassified slow (the full fast-rate
  deconvolved signal lives in `T1_dT1`, matching the modern-config invariant).
  **M12**: a duplicate-sampled slow pair (P/P_dP, 2× per scan) was deconvolved
  at the 2× matrix-occurrence rate instead of the decimated array's true rate,
  applying the pre-emphasis crossover at twice its design frequency and
  mis-blending P and P_dP — the pressure feeding fall-rate/speed and thus ε/χ.
  The deconvolution rate (and fast/slow branch) is now derived from the array
  actually extracted.
- **Perturb chi no longer computed with generic FP07 calibration** (issue
  #131 finding m8). The perturb pipeline computes chi from per-profile
  NetCDFs, whose loader hard-coded `diff_gain=0.94` and an empty thermistor
  calibration; with the new attrs (see Added) it now uses the instrument's
  real coefficients — on SN479, `diff_gain=0.912`/`0.920` and `b=0.99861`/
  `0.99927`, so the 0.94/1.0 hardcodes were provably wrong there. **Numerics
  note**: chi's FP07 noise floor and bilinear differentiator correction on
  the perturb path change wherever the real coefficients differ from the
  defaults — expected, and in the correct direction (`rsi-tpw chi` on the
  `.p` file and perturb-on-NetCDF now agree; measured on the SN479 fixture
  the residual matched-window difference drops from ≲3.5% to ≲0.15%).
- **Measured-salinity CT pairing QC** (rsi `run_pipeline` adapter): the
  practical salinity computed from `JAC_C` now pairs with `JAC_T` only when
  JAC_T passes the plausibility QC, falling back to the resolved reference
  temperature with a warning — previously a railed JAC_T silently poisoned
  the measured salinity.
- **`rsi-tpw pipeline` batch robustness**: one unreadable/implausible file no
  longer aborts a multi-file run; the pipeline logs the per-file error and
  continues (mirroring the `eps`/`chi` loops).
- **`rsi-tpw patch-template`** now scaffolds *every* per-channel calibration
  field, not just `coef0`/`coef1`. The previous hardcoded whitelist silently
  dropped higher-order polynomial coefficients (a pressure channel's `coef2`,
  `coef3`…) and thermistor Steinhart-Hart terms (`a`, `b`, `beta_1`, `t_0`, …),
  so a coefficient a user needed to patch never appeared in the template. The
  scaffold now emits all fields except the structural identifiers
  (`id`, `name`, `type`, `units`, `sign`), in config-file order.
- **Interactive viewers (`ql`/`dl`/`ml`) — direction-aware `W_min` default.**
  The fall-rate floor for profile detection now defaults to **0.05 dbar/s** when
  the resolved direction is `glide` or `horizontal` (slow glider/AUV motion),
  and stays **0.3 dbar/s** for `down`/`up` (free-falling profilers). Previously a
  fixed 0.3 rejected every cast from a slow platform, so `--direction glide`
  alone still found nothing; now it works without also passing `--W-min`. An
  explicit `--W-min` still overrides. The batch `prof` command is unchanged.
- **Interactive viewers (`ql`/`dl`/`ml`)** now explain *why* no profiles were
  detected instead of the bare "No profiles detected in this file". The message
  reports the observed pressure span and peak fall/rise rate against the
  `P_min`/`W_min` thresholds and suggests the fix — e.g. a slow or glider-style
  cast whose fall rate never reaches the `W_min` default is told to lower
  `--W-min` and/or use `--direction glide`.

## [0.3.0] - 2026-07-14

### Added
- **Release/citation metadata** — `CITATION.cff` (drives GitHub's "Cite this
  repository" button) and `.zenodo.json` (controls the Zenodo archive record),
  PyPI trove classifiers and expanded `[project.urls]`, a package-level
  `odas_tpw.__version__` sourced from the installed distribution, and a
  Citation section in the README. Groundwork for a tagged, DOI-archived
  `v0.3.0` release published to PyPI.
- **`rsi-tpw bench`** — a bench-test diagnostic, ported from ODAS
  `quick_bench.m` and extended to auto-evaluate the *Rockland Bench Test
  Review Checklist* (V3). Produces raw-count time-series and
  counts²·Hz⁻¹ spectra figures (plus a CT/CLTU figure when those
  channels exist) and a checklist report that marks each quantitative
  criterion PASS/FAIL and flags the subjective ones REVIEW. Reads with a
  new `PFile(path, deconvolve=False)` option so the pre-emphasized
  channels (`T1_dT1`, `T2_dT2`, `P_dP`) carry the raw counts the
  checklist thresholds are defined on. See docs/rsi-tpw/bench.md.

### Changed
- **perturb epsilon/chi windows are now duration-based** (`fft_sec`,
  `diss_sec`, `overlap_sec`), resolved to sample counts at each
  instrument's sampling rate, and the **epsilon FFT default changed from
  256 samples to 1 second** (512 samples on a 512-Hz VMP-250; 1-2 kHz
  coastal units scale automatically) per Lueck et al. (2024) best
  practices — see docs/perturb/dissipation_length.md. Sample-count keys
  (`fft_length`/`diss_length`/`overlap`) remain as expert overrides that
  win when set; legacy configs pinning them keep byte-identical stage
  signatures and resolve their existing output directories unchanged.

### Fixed
- Reference library (`papers/`) DOI corrections: fixed three wrong DOIs —
  Rehmann & Hwang (2005) was a dead link (`JPO2676.1` → `JPO-2676.1`) and
  the two Smyth & Moum (2000) companion papers were cross-linked to each
  other / an unrelated paper — plus nine old-AMS DOI hrefs whose literal
  parentheses truncated the clickable link (now percent-encoded), and two
  citation nits (Nash et al. 1999 page range, Shapiro et al. glider-paper
  year). All 53 DOIs now resolve to the correct paper.
- CT alignment (`ct_align`) and the despike pass-count flag: conductivity
  is now shifted with edge-hold instead of `np.roll` (which wrapped one
  end of the record into the other), and the too-many-passes QC flag
  uses each window's own section pass count
  (`PASS_COUNT_SH(probe, section)` semantics) instead of the per-channel
  maximum.
- Method-1 chi: parabolic refinement of the log-grid search removes the
  ~4.7 % grid quantization on chi (synthetic recovery now better
  than 0.5 %).
- No-Goodman shear spectra are detrended parabolically, matching ODAS
  `get_diss_odas.m` (`method='parabolic'` in the no-goodman branch);
  Goodman-cleaned spectra remain linear, as in `clean_shear_spec.m`.
- Fall-rate smoothing no longer reuses the shear high-pass cutoff
  (`HP_cut`) as a pre-smoothing knob when `speed_tau > 0`: the speed is
  smoothed exactly once, at 0.68/tau (the ODAS convention). Benchmark
  speed and epsilon agreement unchanged.
- Documented the FP07 tau/transfer-function pairings (`double_pole`
  pairs with the fixed 3 ms Goto tau, NOT Peterson & Fer's
  speed-dependent tau — and how to reproduce Peterson & Fer exactly)
  and the iterative chi fit's actual limit-refinement behavior.

### Added
- Complete ATOMIX QC flag set for epsilon (`EPSI_FLAGS`): in addition to
  the existing FM (bit 1) and variance-resolved (bit 16) criteria, the
  flags now include despike fraction (bit 2), inter-probe consistency
  (bit 4, `ln(e_i/e_min) > 1.96*sqrt(2)*sigma_ln` with the Lueck 2022a
  variance model — only the larger estimates are flagged), and
  too-many-despike-passes (bit 8). The variance-resolved criterion is
  now applied only to variance-method estimates (not ISR), matching the
  benchmark convention. Per-window `DESPIKE_FRACTION` is computed in
  L2/L3 and carried in `L4Data`. The benchmark comparison
  (`scor160-tpw l1-l4`/`l2-l4`) now reports QC flag agreement using each
  dataset's own thresholds (`read_l4_qc_limits`): 83-100% exact match
  on the VMP250 tidal and MR1000 datasets.
- Derived mixing quantities in the `perturb` chi stage (`chi.mixing`,
  default true): `N2`, `dTdz`, `K_T`, `Gamma`, `K_rho` on the chi window
  grid, with practical salinity from the profile's own C/T/P (TEOS-10)
  so `N2` is fully constrained.
- Derived mixing quantities in the `rsi-tpw pipeline` Method-1 chi output
  (`L4_chi_epsilon.nc`, propagated to `L5_binned.nc`/`L6_combined.nc`):
  window-scale `N2` (TEOS-10) and background `dTdz`, Osborn-Cox heat
  diffusivity `K_T`, measured mixing coefficient `Gamma` (Oakey 1982),
  and Osborn diffusivity `K_rho` (Gamma_0 = 0.2), with
  stratification/gradient validity masking. New module
  `odas_tpw.processing.mixing`.
- Robustness tests for corrupted/truncated `.p` files and for the
  `accel`/`magn` channel converters.
- `perturb` now runs profile detection and CT alignment *before* the CTD
  fork, so the CTD product's salinity/density are computed from
  time-aligned conductivity whenever profiles are detectable (previously
  always unaligned).
- Per-CLI / per-worker / per-stage / per-combo log fan-out for `perturb`. Every
  invocation now writes `<output_root>/logs/run_<stamp>.log`, plus
  `worker_<stamp>_<pid>.log` per parallel worker, `<stem>.log` inside each
  versioned `profiles_NN/`, `diss_NN/`, `chi_NN/`, `ctd_NN/`,
  `*_binned_NN/` dir, and `combo.log` in each combo dir. See
  `docs/perturb/logging.md`.
- `--stdout` and `--log-level` flags on every pipeline-running subcommand.
- YAML configuration file system with `rsi-tpw init` template generation
- Three-way parameter merge: defaults <- config file <- CLI flags
- Cumulative hash-tracked sequential output directories (`eps_00/`, `chi_00/`, ...)
- Configuration validation with clear error messages for unknown sections/keys
- Resolved `config.yaml` written to each output directory for reproducibility
- Comprehensive documentation in `docs/`: configuration reference, CLI reference, Python API, pipeline guide
- `scor160-tpw` CLI reference documentation (`docs/scor160/cli.md`)
- Regression test for parallel Method 1 chi (`test_cmd_chi_method1_parallel`)
- CHANGELOG

### Fixed
- `rsi-tpw chi --epsilon-dir` now works in parallel mode (`-j > 1`); previously `epsilon_dir` was ignored and all workers used Method 2
- Serial chi path now properly closes epsilon datasets via try/finally (prevents resource leak)
- `perturb run` merge stage now feeds merged files to downstream processing (return value was previously discarded)

### Changed
- `perturb` console output is now silent by default — every record goes to the
  per-invocation log file.  Pass `--stdout` to also stream to stderr.  Previously
  `logging.basicConfig` printed everything to stderr unconditionally.
- `*_binned_NN/` and `*_combo*/` output dirs are now created up-front (before
  the bin/combo work runs) so per-input log files can be opened inside them.
  An empty bin/combo step now leaves a dir with just `.params_sha256_*` and the
  log files, instead of no dir at all.
- Output directories now use sequential naming with parameter hash deduplication
- Each output directory includes a `config.yaml` recording the exact parameters used
- `README.md`, `CLAUDE.md`, and `docs/rsi-tpw/python_api.md` now use `run_pipeline()` / `compute_diss_file()` / `compute_chi_file()` instead of deprecated `get_diss()` / `get_chi()`
- `docs/rsi-tpw/pipeline.md` and `docs/rsi-tpw/output_directories.md` updated to reflect actual `{stem}/profile_NNN/` pipeline output layout
- `docs/perturb/pipeline.md` updated: `perturb run` covers the full chain trim→merge→process→bin→combo (`run_pipeline()` now calls `_run_combo`); `perturb combo` remains available to re-run combo assembly on its own
- `docs/perturb/cli.md` now documents `--hotel-file` and `--p-file-root` flags
- Fixed ~30 stale source paths in `docs/chi_mathematics.md`, `docs/epsilon_mathematics.md`, and `docs/rsi-tpw/vectorization.md` (`rsi/` → `chi/` or `scor160/` as appropriate)

## [0.1.0] - 2025-03-08

### Added
- `PFile` class for reading Rockland Scientific `.p` binary files
- Channel conversion functions (raw counts to physical units) for all sensor types
- NetCDF4 conversion with CF-1.13 compliance
- Profile detection from pressure time series
- Epsilon (TKE dissipation rate) calculation from shear probe spectra
  - Nasmyth universal spectrum fitting (Lueck improved coefficients)
  - Iterative despiking of shear signals
  - Goodman coherent noise removal using accelerometer cross-spectra
  - Macoun & Lueck wavenumber correction
  - Figure of merit (fom) and K_max_ratio QC metrics
- Chi (thermal variance dissipation rate) calculation from FP07 thermistor spectra
  - Method 1: from known epsilon with FP07 transfer function correction
  - Method 2a: MLE Batchelor spectrum fitting (Ruddick et al. 2000)
  - Method 2b: Iterative integration (Peterson & Fer 2014)
  - Batchelor and Kraichnan theoretical spectrum models
  - FP07 single-pole and double-pole transfer functions
  - Electronics noise model
- Unified `rsi-tpw` CLI with subcommands: `info`, `nc`, `prof`, `eps`, `chi`, `pipeline`
- Parallel processing support (`-j` flag)
- Seawater property functions via gsw/TEOS-10: viscosity, density, buoyancy frequency
- MATLAB implementation of chi calculation
- CI pipeline: ruff linting, mypy type checking, pytest on Python 3.12/3.13
- Mathematical documentation for epsilon and chi algorithms

[Unreleased]: https://github.com/mousebrains/turbulence/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/mousebrains/turbulence/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mousebrains/turbulence/releases/tag/v0.3.0
