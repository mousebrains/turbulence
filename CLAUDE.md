# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Processing and analysis code for calculating turbulent kinetic energy (TKE) and chi (thermal dissipation rate) from Rockland Scientific vertical microprofilers and microriders. Instruments use fast temperature sensors (e.g., FP07 thermistors).

## Package: microstructure-tpw

Installable Python package (`pip install -e ".[dev]"`). Source layout: `src/odas_tpw/`.

### Subpackages

- `rsi/` — Rockland Scientific instrument I/O, NetCDF conversion, profiles, epsilon, chi orchestration
- `chi/` — Chi (thermal variance dissipation) calculation, Batchelor/Kraichnan spectra, FP07 transfer function
- `scor160/` — ATOMIX shear-probe benchmark processing (L1–L4), shared physics/spectral modules
- `processing/` — Instrument-agnostic profile processing (top_trim, bottom-crash, ct_align, mk_epsilon_mean, mk_chi_mean, mixing N²/dT/dz/Γ/K_T/K_ρ)
- `perturb/` — Full campaign processing pipeline (trim, merge, calibrate, compute, bin)
- `dinkum/` — Slocum Dinkum Binary Data (`*.dbd`/`*.ebd`, LZ4 `*.dcd`/`*.ecd`) → perturb hotel file (`dinkum-hotel` entry point). See `docs/dinkum_hotel.md`.
- `erddap/` — ERDDAP `tabledap` → perturb hotel file (`erddap-hotel` entry point). The remote twin of `dinkum/`: same artifact, different source. See `docs/erddap_access_DESIGN.md` and `docs/rutgers_erddap_workflow.md`.
- `fp07cal/` — FP07 in-situ calibration against a CTD (`fp07-cal` entry point). A **pre-pipeline** step: fits one Steinhart-Hart set per deployment and patches it into the `.p` files. See `docs/fp07cal/runbook.md`.
- `clocksync/` — per-file instrument clock offset and rate against a trusted reference pressure record, from the surface-wave band (`mr-clocksync` entry point). A **pre-pipeline** step for a MicroRider, whose clock jumps between `.p` files. See `docs/clocksync/runbook.md`.

### Key Modules (rsi)

- `p_file.py` — `PFile` class: reads Rockland `.p` binary files, parses headers, demultiplexes address matrix, converts to physical units. `parse_config()` parses the embedded INI config string. A **mis-framed** file (one record of the wrong length) is repaired slot by slot or refused (`framing=`) instead of mis-assembled, unless its data headers carry no signature at all. The framing signature must not include the header version, which ODAS `patch_setupstr` rewrites in record 0 only (94 of 308 sampled SeaChest files).
- `channels.py` — Conversion functions (raw counts → physical units) for each sensor type. `CONVERTERS` dict maps type names to functions. `config_number()` is the **one** parser for a channel coefficient: ODAS `eval`s them, so `2^28` is a legal value. Never `float()` one; arithmetic outside JAC-CT warns, because in the configs of 19k real `.p` files it has only ever been a typo.
- `convert.py` — `p_to_netcdf()` and `convert_all()` for writing NetCDF4 output.
- `profile.py` — Profile detection and per-profile NetCDF extraction.
- `dissipation.py` — Core epsilon calculation with multi-source input, QC metrics (fom, K_max_ratio).
- `chi_io.py` — Chi orchestration: load instrument data and call chi computation.
- `config.py` — YAML configuration loading, merging, template generation.
- `cli.py` — Unified `rsi-tpw` CLI with subcommands.

### Key Modules (chi)

- `chi.py` — Chi (thermal variance dissipation) calculation, Methods 1 and 2, QC metrics.
- `batchelor.py` — Batchelor and Kraichnan temperature gradient spectra.
- `fp07.py` — FP07 thermistor transfer function and electronics noise model.
- `fp07_pair.py` — per-bead FP07 response equalization (`ResponseCorrection`, estimator, guard); CLI in `fp07_pair_cli.py`.
- `fp07_slow.py` — a bead's slow parallel response path (`fp07_slow_response`, issue #252): `|H_slow|^2`, config parsing, the 0.25->2 Hz guard.

### Key Modules (scor160)

- `spectral.py` — Cross-spectral density estimation (Welch method, cosine window).
- `goodman.py` — Goodman coherent noise removal using accelerometer spectra.
- `despike.py` — Iterative spike removal for shear probe signals.
- `nasmyth.py` — Nasmyth universal shear spectrum (Lueck improved fit).
- `ocean.py` — Seawater properties: `visc35`, `visc(T,S,P)`, `density(T,S,P)`, `buoyancy_freq(T,S,P)`, `kappa_T(T,S,P)` (thermal diffusivity for chi) via gsw (TEOS-10).

### CLI Commands

```bash
rsi-tpw info VMP/*.p                           # print .p file metadata
rsi-tpw nc VMP/*.p -o nc/                      # convert .p to NetCDF
rsi-tpw prof VMP/*.p -o profiles/              # extract profiles
rsi-tpw eps VMP/*.p -o epsilon/                # compute epsilon
rsi-tpw chi VMP/*.p -o chi/                    # compute chi (Method 2)
rsi-tpw chi VMP/*.p --epsilon-dir epsilon/ -o chi/  # chi with epsilon (Method 1)
rsi-tpw pipeline VMP/*.p -o results/           # full pipeline
rsi-tpw eps VMP/*.p --salinity 34.5 -o epsilon/  # custom salinity

dinkum-hotel backends                          # which DBD readers are available
dinkum-hotel sensors glider/*.ecd -C cache/    # what sensors do these files carry?
dinkum-hotel init -o dinkum-hotel.yaml         # commented template config
dinkum-hotel build -c dinkum-hotel.yaml        # Dinkum files -> hotel.nc

erddap-hotel init -o erddap-hotel.yaml         # commented template config
erddap-hotel info -c erddap-hotel.yaml         # variables, units, coverage
erddap-hotel fetch -c erddap-hotel.yaml --dry-run   # print the URLs only
erddap-hotel build -c erddap-hotel.yaml        # ERDDAP -> hotel.nc
erddap-hotel verify -c erddap-hotel.yaml       # has the dataset changed?

fp07-cal demo                                  # exercise the chain on synthetic data
fp07-cal init -o fp07-cal.yaml                 # commented template config
fp07-cal coverage -c fp07-cal.yaml             # what CTD reference do we actually have?
fp07-cal fit -c fp07-cal.yaml                  # coefficients + stability diagnostic
fp07-cal patch -c fp07-cal.yaml                # write them into calibrated .p copies
fp07-cal registry render                       # regenerate microstructure_sensors/fp07_calibrations.{md,csv}
fp07-cal registry check                        # validate the sheet's YAML; exit 1 if invalid or a view is stale
fp07-cal registry show T1592                   # one bead's calibration history and its prior
fp07-cal registry add fp07cal/coefficients.json --channel T1 --deployment "..." ...  # record a fit in the sheet

mr-clocksync init    -o clocksync.yaml         # commented template config
mr-clocksync probe   -c clocksync.yaml         # is there a wave to sync on? RUN THIS FIRST
mr-clocksync extract -c clocksync.yaml         # .p trees -> npz cache (slow, resumable)
mr-clocksync solve   -c clocksync.yaml         # -> clock_offsets.csv + clock_report.txt
mr-clocksync report  -c clocksync.yaml         # re-print the report from a solved run

fp07-pair fit 'results/chi_00/*.nc' -o fp07pair/   # per-bead response corrections + report
fp07-pair show fp07pair/*.nc                       # what a correction contains
fp07-pair tau 'results/chi_00/*.nc' --instrument 194 --first ... --last ... -o fp07tau/  # each bead's tau
fp07-cal registry response fp07tau/fp07tau_*.json --bead T1592 --deployment "..."  # tau into the sheet
```

### FP07 in-situ calibration (`fp07-cal`)

A **pre-pipeline** tool, run once per deployment against a CTD reference;
perturb then reads the patched files with `fp07.calibrate: false` and needs no
changes. Runbook: `docs/fp07cal/runbook.md`. Worked 72-day result:
`docs/fp07cal/osu685_stability.md`. Design and adversarial review:
`docs/fp07_insitu_calibration_PLAN.md`. Fitted calibrations are kept per bead in
`microstructure_sensors/fp07_calibrations.yaml`, the single hand-edited source; the `.md` sheet and
`.csv` are generated from it (`fp07-cal registry render`; a test fails when they are stale). A bead's
prior for a fresh deployment comes from its widest-range calibration not flagged short, fast-descent or
episode. With a `fit.prior` block, `fp07-cal fit` also fits `t_0` alone with the prior's shape held fixed
and keeps it unless the full fit is clearly better on held-out error (> 5%), and always over < 5 K of
range or when no full order is a plausible curve for the bead (dT/dL within 10% of the prior's). It
flags a result outside the prior's uncertainty over their common range (runbook §5). Without the
block its output is byte-identical. With or without it, an exported curve must be NTC with a local
beta `1/(d(1/T_K)/dL)` within 2723-3416 K over its range (`prior.FP07_BETA_K`, the sheet's
2995-3105 K, widened by a factor 1.1 each way: 2995/1.1 to 3105 x 1.1; a test holds it to the sheet), or the channel is refused (#247).
`fp07-cal registry add` records a fit by inserting text, never re-dumping the hand-edited YAML.
It takes `first`/`last`/`n_files` from the channel's own `span` in the record (`fp07-cal/2`, #249):
the TIME THE BEAD WAS ALIVE over every file of the run (the PI's decision; dead = half its 4 s
windows frozen or on the ADC rail, or < ~10 mK over the file; the span ends at the first 3
consecutive dead files, with `first_dead` and a NOTE for any later file that passes), never the
run's or the subsample's;
`first_kept_pair`/`last_kept_pair` are the calibration's support. An `fp07-cal/1` record is still
read, with the run's span and a NOTE.
An entry may carry a `response:` block, the bead's measured FP07 tau (a bead property
carried with its calibration); `fp07-cal registry response` inserts it as text from an
`fp07-pair tau` record. Tau is at the pair's own speed `W_ref` and is never converted to
another: W^-1/2 across gliders (~0.4 m/s) and VMPs (~1 m/s) is not established.

Facts that are easy to get wrong:

- The reference is read **directly from the CTD NetCDF on the CTD's own
  clock**, never through `perturb/hotel.py`. How that merge treats gaps and
  out-of-coverage samples is controlled by perturb's `hotel.max_gap` /
  `extrapolate` settings (PR #150); a calibration must not depend on any such
  configuration, so `fp07-cal` takes the file's **real samples only** and
  invents nothing between them.
- The thermistor is **decimated down onto real CTD samples**, not the CTD
  interpolated up. That invents no reference, bandwidth-matches the regressor
  (so `beta_1` is not attenuated by errors-in-variables), and makes a sparse
  reference a non-event: no CTD sample, no pair.
- **Lag is gated on peak sharpness, never on `r`.** A glider dive is a
  monotonic ramp, and a shifted straight line is the same line plus a constant,
  which every correlation removes: on real data raw pressure scored
  `r = 1.000000` at *every* lag over ±30 s. Scores use high-passed series, and
  a peak at the search boundary is refused. A peak must fall by 0.10 across
  the search; a VMP's ±1 s search cannot show that however well its ~0.1 s lag
  is identified, so a smaller fall in a search narrower than ±20 s (the
  CONFIGURED `max_lag`: `np.arange` ends a ±20 s, 0.2 s search at
  19.99999999999993) is trusted only when the peak's curvature implies 0.10
  over ±20 s **and** two interleaved halves of the profiles find it within two
  lag steps. The curvature comes from the CONTIGUOUS width around the peak,
  which must be ≥ 2 steps, the only top within 1%, and ≤ ¼ of the search: a
  mean-removed ramp replicates, a one-step bump passes the curvature bound on
  a 1/64 s grid, and two lobes or a flat top pass a width-based tolerance.
- **A VMP calibrates against its own JAC CT** (runbook §8): a reference of the
  instrument's own slow samples, `profiles.direction: down`. The clock search
  is then skipped (`reference.same_clock: auto` detects the instrument's own
  timestamps AND pressure), and the 1 K export gate ignores pairs the robust
  fit already rejected — one 4.2 K event had refused SUNRISE 2022 PointSur.
  Rejected pairs also set neither `T_range`/`L_range` nor the held-out folds.
  `same_clock: true` ASSERTS the zero: never copy that `clock_offset_s` into
  perturb's `hotel.time_offset`.
- **`beta_2 = 0` does not delete a quadratic term** — the config value is a
  reciprocal, so zero means an infinite term and `convert_therm` rejects it with
  a named `ValueError` (it raised a bare `ZeroDivisionError` before issue #180).
  `beta_2 = 1e30` is bit-identical to omitting the key, and so is `beta_2 = Inf`
  (ODAS: 1/Inf = 0; Rockland's Zissou tutorial file writes it). A *negative*
  `beta_2` is legitimate and is accepted.
- Polynomial order is chosen by **held-out** error split on temperature, not by
  in-sample fit or a t-test: `beta_3` can carry a t-statistic of 10 while
  making extrapolation four times worse (osu685's FIRST analysis only: in its
  later fits order 3 is 1.15-1.22x order 2 on T1 and beats it on T2, where the
  sheet records order 3; `docs/fp07cal/osu685_stability.md` says which run
  each number is from).
- **The robust loops clip about the MEDIAN residual** (issue #246; least
  squares centers the mean, which a minority population drags off the
  majority). A minority offset by more than 4 sigma is rejected whole, at 5 K
  or at 50 mK, and so drops out of the stability blocks too: a `WARNING` and
  the record's `robust_rejection` mark a rejected POPULATION (> 15% of the
  pairs, or >= half the rejections in profiles that lost over half their
  pairs, holding >= 0.5% of all). On 11 real deployments: at most 7.5%, 12.7%
  and 0.44%. The joint geometry fit judges the pairs it cannot fit (no
  reference gradient) too, or a population there refused the channel.
- **Bad-buffer thermistor counts are blanked, not paired** (#248). PFile
  reports bad buffers (and framing-repair slots) but leaves the values;
  `load_probe_series` sets to NaN what chi's per-thermistor mask marks
  (`rsi.bad_buffer.probe_masks` on `T*`/`T*_dT*`, with the deconvolution
  smear; not pressure), and the record's `bad_buffer_samples` counts them.
  A framing-repair slot stays local, and so does an RDL MARKER run on a
  deconvolved pair: PFile interpolates its sentinels out of `X` and `X_dX`
  (isolated hits, and any rebuilt framing slot a run touches, included)
  BEFORE the deconvolution's whole-file regressions (#259; left in, 64 of
  them moved T1 by up to -270 mK and P by +-10 dbar file-wide), and flags the
  entry `interpolated_before_deconvolution`. Only a run it could not
  interpolate still drops the channel from that file whole (`files_dropped`).
  v6.0 header-word-16 records only warn in PFile and are still paired.
- **perturb's per-file fit refuses a curve no FP07 has** (#257), over the L
  range of every DETECTED cast it is applied to, not just the segments it was
  fitted on: NTC; local beta within 2x of `prior.FP07_BETA_K` (NOT fp07-cal's
  10%: Taiwan 2013 husker's MR046, an early MR1000-LP, fits T1 ~4560 K and T2
  ~4270 K steadily in every file, cause unverified: its identical, nominal
  electronics constants or its beads); local beta changing by
  at most 2%/K (`MAX_BETA_CURVATURE`; curvature fitted to noise, which chi
  converts squared). A 10% level or 10% total-variation rule refused all of
  husker's fits. An order > 1 curve that fails is refitted at
  order 1 (`order_fallback`, tagged "order 1" on the product); one that fails
  at both keeps the factory coefficients. Both are run-summary notices. The
  8 K range warning is still only a warning: a narrow-range order-2 curve that
  IS an FP07's is kept, so plausible deployments are unchanged.
- **perturb refuses its own per-file fit against a hotel reference** unless
  `fp07.allow_hotel_reference: true`. A file the glider CTD did not cover
  keeps the factory coefficients while its neighbors are fitted, putting one
  deployment on two calibrations. No product of ours shows that yet: Taiwan13
  husker's T1 is on factory coefficients in 39 of 58 files, but 38 are a dead
  bead (constant from FSB_020 on) and FSA_010 has no temperature range to fit,
  both correct refusals. Sparseness alone is not the problem. Once gaps split
  profiles and the low-pass started at rest, a 4.5 s CTD fitted all 12 files of
  Tanaka 2015-11-13, within 0.6% of `fp07-cal` in gradient gain. Whatever is
  left on factory coefficients is named in the run summary's `notice:` lines
  and logged whole at WARNING.

### Hotel files from Slocum gliders

`dinkum-hotel` builds the hotel file that perturb's `hotel:` block consumes.
Key facts (details in `docs/dinkum_hotel.md`):

- A Slocum record carries only the sensors that reported that cycle, and there
  are **three clocks**: `m_present_time` (flight), `sci_m_present_time`
  (science), `sci_ctd41cp_timestamp` (arrival of the CTD print). Each sensor is
  attributed to its own via `sensors.<name>.time_sensor`, then projected onto
  the single `time.base`.
- Timestamps out of the raw converters are **not monotonic** — Slocum repeats
  the last CTD stamp on rows the CTD did not refresh and writes `0.0` for
  never-set. Sanitizing (NaN / `< min_value` / `> max_value`, then dedupe) is
  the reason this build step exists.
- `time.min_value`/`max_value` take epoch seconds or an ISO-8601 date;
  `null` falls back to 100 s and now + 365 days.
- **Unit conversion happens once, in the builder** (`sensors.*.scale`: S/m →
  mS/cm and bar → dbar are both `10.0`). The perturb side must not re-apply it.
- The **sensor-list cache directory is effectively required**: a Slocum file
  whose sensor-list hash is not cached cannot be decoded. The build refuses to
  proceed on a partial decode, naming the skipped files.

### Hotel files from ERDDAP

`erddap-hotel` is the remote twin of `dinkum-hotel`, for a CTD published on an
ERDDAP server rather than sitting on disk. Full workflow:
`docs/rutgers_erddap_workflow.md`. Facts that are easy to get wrong:

- **perturb never sees a URL.** A URL in `hotel.file` would leave the
  skip-cache with a constant fingerprint (`{"missing": True}`), so a run that
  fetched genuinely new data would look unchanged and skip the work. The
  builder writes a file; a file gets a real size and mtime.
- **The QC is not a third implementation.** `build_hotel` in `dinkum/build.py`
  takes a `dataset=` argument, so both front ends share the sanitising,
  projection, gap-blanking and provenance. Only the fetch, the cache and
  `_FillValue` masking are ERDDAP's own.
- **ERDDAP's `time` axis is not the CTD's clock.** On Rutgers raw trajectory
  datasets it has `long_name "m_present_time"` — the flight computer. Build on
  `sci_ctd41cp_timestamp`.
- **`_FillValue` (9.96921e+36) is not masked on read**; it arrives as an
  ordinary finite float. `qc.valid_range` is what catches it.
- **Unit conversion happens in the builder, once**: `S m-1` → mS/cm and `bar`
  → dbar are both `scale: 10.0`. The perturb side must not re-apply it.
- **The `.das` digest must be normalised before hashing.** ERDDAP stamps the
  time *you asked* into the `.das`'s own `history`, so a verbatim hash changes
  every request — the cache would never hit and `verify` would always report
  CHANGED. See `fetch.normalize_das` and design §13.1.
- A **404 can mean "no rows in this window"**, which is not an error — the same
  status a wrong dataset ID gives. Only the message distinguishes them.
- Use **`-trajectory-raw-delayed`**, not `-profile-sci-*`: the sci product
  renames every variable, adds derived fields, exposes no QC flags, and if it
  has gap-filled then `hotel.max_gap` is defeated at source.

### Clock synchronization for a MicroRider (`mr-clocksync`)

A **pre-pipeline** step. An MR clock jumps between `.p` files and runs at the
wrong rate, so a single per-deployment offset is wrong by construction. When the
MR is deployed alongside an instrument whose clock is trusted, a shared
surface-wave signal in pressure recovers the offset and drift **per file** to a
few tens of milliseconds. Nothing in the package consumes `clock_offsets.csv`
yet: perturb's `hotel.time_offset` is ONE scalar per run and cannot carry a
per-file offset and rate (for a single file it is `-offset_s`).
Runbook: `docs/clocksync/runbook.md`.

Facts that are easy to get wrong:

- **A target's time is `PFile.start_time + n/fs`** (the header stamp with its
  timezone word, MINUS `recsize`): clocksync calls PFile, it does not read the
  stamp itself (#284 M21; it did, and was `recsize` = 1.0000 s later than
  perturb's time base). `offset_s` = seconds to ADD to PFile time; each CSV row
  carries `time_base`. A CSV without that column is on the raw stamp.
- **`max_lag` is the setting that wastes your afternoon.** Start at 900 s and
  narrow afterwards. On Bank Seaspider the MR clocks were **43 to 149 s** out; a
  60 s search solved 6 of 40 files, a 900 s search solved 40 of 40. A peak
  landing on the search boundary is **refused** — no answer rather than a wrong
  one.
- **Never gate on `r`.** A tide is a ramp, and a shifted straight line is the
  same line plus a constant, so raw pressure scores `r = 1.000000` at *every*
  lag. Everything is band-passed first and gated on peak **sharpness**, on
  in-band amplitude, and on coherence.
- **The 5 mm amplitude gate is not optional.** Band-passing a window that holds
  only tide leaves numerical ringing that is *identical* in both records —
  coherence 1.00, a sharp peak, and a confident lag derived from filter
  transients. `probe` reports the real in-band amplitude first (94–130 mm on
  Bank Seaspider); single-digit millimeters means stop.
- **`sigma` is a real error bar**, from the cross-spectral coherence, not the
  scatter of the windows. It is deliberately **not** inflated by reduced χ²:
  a clock that did something non-linear inside a file is reported and flagged
  (χ² > 10), not buried in a wider error bar.
- **Header word 10 is integer milliseconds** (TN-051's 1-based numbering, as
  in `docs/rsi-tpw/odas_file_format.md`; index 9 in `p_file._H`). ODAS MATLAB's `Milli` is
  *fractional seconds* despite the name (`d.Milli = y(6) - d.Second`). Reading
  one as the other is a factor-of-1000 error in exactly the sub-second term this
  package measures.
- **The reference is never resampled onto the target's questionable clock** —
  the target is interpolated onto the reference's grid, the same convention as
  `fp07cal`. `extract` is the only slow step (~12 min for 431 files / 67 GB) and
  is resumable; each `.p` becomes a ~700 kB `.npz`.

### Per-bead FP07 response (`fp07-pair`)

Measures each FP07 bead's response RELATIVE to its partner from the median
ratio of their gradient spectra, per time segment; perturb applies it via
`instruments.<dir>.fp07_response` (rsi-tpw: `chi --fp07-response`). Runbook:
`docs/fp07pair/runbook.md`; design + acceptance: `docs/fp07_pair_response_PLAN.md`.

Facts that are easy to get wrong:

- **The data is divided, not the model multiplied.** Method 1 and iterative
  Method 2 apply the response through a MODEL-weighted resolved-variance
  correction, so multiplying the model by e over-applies a relative
  correction wherever the spectrum is redder than the model (it left most of
  the K_max_ratio trend on ARCTERX-2022). Dividing S and N by e is exact for
  the pair whatever the spectral shape, but only in bins at S/N >= 10: below
  that the next rule applies less than the full e, and none below 2.
- **Only where the signal dominates**: ln e is weighted by the bin's smoothed
  S/N (full at >= 10, none below 2). Scaling noise-floor bins by 1/e inflated
  the slow bead's chi on the osu684 glider's low-S/N windows.
- **It never sets the absolute level and never removes ln G.** The pair's
  geometric mean stays on the tau model; the residual ln(chi2/chi1) is the
  flat gain at ~1 Hz, by design. That gain is calibration or diff_gain, OR a
  bead response component slower than ~1 Hz, which looks flat above its
  corner: T2005 (SN194 T2, 2021-06-29 to 2022-06-20) loses ~12% of its
  amplitude through a ~110 ms path (130-190 ms in issue #252's first fits,
  which left the bead's own fast pole unfitted), which is its pairs' ln G of
  -0.27. `fp07_slow_response` (below) divides the slow path out, but that
  does NOT reconcile the pair: the key excludes `fp07_response`, so SN194's
  fast-response difference stays. ARCTERX-2022 Interior chi_01 (92938ae):
  median ln(chi_T2/chi_T1) -0.33 (n 7663 windows passing QC on both probes,
  MAD-sd 0.24); quartile medians -0.40 to -0.26, the windows ranked by the
  smaller of the two probes' K_max_ratio (K_max/kB).
- **Mutually exclusive with `fp07_tau_scale`** (refused at config load).
  Dropping ARCTERX-2022's production tau scales moves absolute chi by their
  geometric mean (~1.4x for SN194).
- **No match is an error.** Refused segments get a `*_notapplied.nc` record
  so their files run uncorrected and say why; list every file the fit wrote.
- **Matching includes the instrument** (`fp07_pair.pair_identity`, from the
  config string on both sides). A placeholder bead serial (`T`, as on SN479)
  falls back to time but never across instruments; an unreadable config is an
  error, never a wildcard.
- **Segments split only between different `start_time`s**: every profile cut
  from one `.p` carries the file's start, which is also the chi-time match key.
- The `instruments:` key is still the raw directory name (`patched` for
  fp07-cal output). An unmatched key is no longer silent: a non-string key
  (`465:`) is refused at load, and a key matching no input file is a run-start
  WARNING and a summary `notice:` line. It is still a notice, not an error.
- **`fp07-pair tau` gives each bead's tau for the FP07 sheet** (runbook §6):
  single-pole-equivalent over 1-25 Hz at the pair's median speed, from the same
  median ln(S2/S1). The pole form is undetermined and the absolute level is
  anchored by nothing. A bead's value also DEPENDS ON ITS PARTNER unless both
  really are single poles: a double-pole bead with a 13 ms single-pole 3-dB
  point fits 10.6, 9.7, 6.5 and 4.9 ms against partners of 6.5, 9, 19.5 and
  26 ms (noise-free, the real fitter; in the sheet T1592 is 10.67 ms beside
  T1593 and 15.24 ms beside T2005). So compare the two beads of one pair, or
  beads measured against the same partner; the 10/20 Hz power ratios are
  the robust part. Matched beads give NO tau (rule set on synthetics: >= 16 chi
  files from >= 5 recordings, |ln R'(20 Hz)| >= max(3 bootstrap sigma, 0.15),
  each 16-84% interval within x1.5), nor does a pair with a DEAD bead (spectrum
  identically zero through a file; SUNRISE 2021 Pelican T1593), nor one whose
  60-100 Hz quiet-window floor exceeds 1.25x a probe's noise model (unmodelled
  content on ONE probe biases BOTH taus; SUNRISE 2022 PointSur T2). The
  bootstrap resamples recordings (.p files), never profiles: profiles of one .p
  are not independent. Records and sheet blocks carry the thresholds used.
  `fp07-cal registry response` records it; nothing in chi reads it yet (a
  per-bead tau would be a third route beside `fp07_tau_scale` and
  `fp07_response`, which are mutually exclusive).

### A bead's slow response path (`fp07_slow_response`)

`chi/fp07_slow.py` (issue #252) divides a bead's slow parallel path,
`|H_slow(f)|^2 = |(1-beta) + beta/(1 + i 2 pi f tau_s)|^2`, out of its
spectra. perturb: `instruments.<dir>.fp07_slow_response: {T2005: {beta,
tau_s_ms, first, last}}` (or a list of spans); rsi-tpw: `[chi]
fp07_slow_response` in the config file (`rsi-tpw pipeline` refuses it). T2005:
beta 0.124, tau_s 110 ms (0.122-0.128 / 105-112 ms per deployment; beta spans
0.09-0.13 across single-pole model choices), first 2021-06-29T18:00Z, last
2022-06-20T08:30Z (after that PointSur's T2005 changes and is excluded, not
corrected).

Facts that are easy to get wrong:

- **Keyed by BEAD SERIAL, not channel**, read from each file's configuration
  exactly as `fp07_pair.pair_identity` reads it; the span (`first <= start_time
  <= last`, UTC) is mandatory. A file without the bead keeps its chi (it
  records `fp07_slow_response_serials`, the beads it does carry, for the run
  summaries); one with it outside every span is uncorrected and says so. A
  bead on two channels INSIDE its span, or an unreadable configuration, is an
  error; outside every span a doubled serial is a placeholder and is only
  recorded.
- **Divided from the DATA, in every bin, UNWEIGHTED** (`L3ChiData.slow_factor`,
  before `response_factor`). The noise is unattenuated electronics noise, so
  `S/e = B*H2 + N/e` is exact, and 1/e <= (1-beta)^-2 ~ 1.3 is nearly flat in
  band: fp07_pair's S/N weighting would under-correct the low-chi windows.
  Each bin keeps its S/N, so under Method 1 the detection gate is unchanged,
  K_max is unchanged or one bin lower (the model sets the band's edge against
  the divided noise, #284) and, where the band is the same, chi rises by a
  weighted mean of 1/e over it; under Method 2 chi rises by about the same
  factor and the fitted kB hardly moves (synthetics under the clipped
  estimator: chi x1.29-1.32, kB ratio 1.000 on 0.5-s FFTs, 1.000-1.015 on 1-s
  ones), since 1/e is nearly flat in band.
- **A1: the partner is the norm.** T2005 is corrected to T1592, which reads
  like T1593 on the same port; every other pair checked is flat. Whether the
  norm has a slow path is untested (JAC_T cannot test it: its own response time
  sits on tau_s). If it had one, T2005 would be under-corrected, never over.
- **Calibrated temperature only**: `|H_slow(0)| = 1` is relative to the DC level
  an in-situ calibration (`fp07.calibrate: true`, `fp07-cal`) fixes.
- **Never with `fp07_tau_scale` or `fp07_response`** (refused at load and in
  chi): both were fitted on spectra that already contain the path
  (ARCTERX-2022's tau scales; a pair correction's ln e holds part of it), so
  stacking corrects the bead twice. Composition waits for fp07-pair to fit on
  slow-corrected spectra.
- **The guard is per FILE.** The chi spectra cannot see below 2 Hz, so chi
  measures the change in median ln(S_bead/S_partner) from 0.25 to 2 Hz on the
  gradient time series (32-s windows, 8-s Hann segments) and warns when it is
  more than 0.10 from the prediction (85 healthy T2005 files: -0.08..+0.01,
  5-95%; the pair's pole difference adds ~-0.03). It needs >= 40 windows: one
  window scatters by ~0.17 at 2 Hz and a SUNRISE cast is one window, so perturb
  pools a `.p` file's profiles (`guard_lnr_lo/hi` attributes) before judging
  and writes the file's verdict to `chi_NN/<stem>.fp07_slow_response.json`
  (outside the skip-cache, which lists and scans `*.nc` only); a rerun that
  skips the file reads it back, so its notices recur. `rsi-tpw chi` prints the
  same as end-of-run WARNINGs; per-profile `.nc` inputs never reach 40 windows.
  It warns; it never refuses. The measured change is recorded even outside the
  spans.

### Python API

```python
from odas_tpw.rsi import PFile
from odas_tpw.rsi.pipeline import run_pipeline
from odas_tpw.rsi.dissipation import compute_diss_file
from odas_tpw.rsi.chi_io import compute_chi_file
from odas_tpw.scor160.ocean import visc, density, buoyancy_freq
from pathlib import Path

pf = PFile("VMP/ARCTERX_Thompson_2025_SN479_0001.p")
pf.channels["T1"]    # numpy array, physical units (°C)
pf.channels["sh1"]   # un-normalized shear intermediate (needs /speed²; s⁻¹ only after)
pf.t_fast             # time vector for fast channels
pf.fs_fast            # fast sampling rate (~512 Hz)

# Full pipeline: .p → profiles → epsilon → chi → binning → combine
run_pipeline([Path("VMP/file.p")], Path("results/"))

# Or use modular file-level functions
eps_paths = compute_diss_file("VMP/file.p", "epsilon/")
chi_paths = compute_chi_file("VMP/file.p", "chi/")

# Note: get_diss() and get_chi() still work but are deprecated
```

## Commands

```bash
pip install -e ".[dev]"       # install in editable mode with test deps
python -m pytest              # run all tests
python -m pytest tests/test_p_file.py::test_header  # single test
```

## Domain Context

- **Chi (χ)**: Thermal variance dissipation rate, computed from temperature gradient spectra. Units: K²/s.
- **TKE dissipation (ε)**: Turbulent kinetic energy dissipation rate, computed from shear probe spectra. Units: W/kg.
- **FP07**: Fast-response glass-bead thermistor. Has a known frequency response rolloff that must be corrected.
- **P file format** (RSI TN-051, rev. 2026-01-12): binary records with 128-byte headers (64 uint16 words). Record 0 = header + ASCII config string. Records 1..N = header + multiplexed int16 data. Endian flag at header word 64 (0=unknown, 1=little, 2=big). Versions 6.0–6.3 differ in timekeeping and bad-buffer handling — see `docs/rsi-tpw/odas_file_format.md`. `fs_fast` from words 21/22 is correct as read (511.9454 Hz on a 10-column VMP is the by-design rate, confirmed against ODAS MATLAB output); the §2.4.3 count-by-one bug affects **per-record synthesized timestamps**, which we never read. The note's 38.4 MHz clock figure is wrong: **Rockland confirmed 24 MHz** (2026-08-26), matching our files, where every rate is an exact integer divisor of 24 MHz. The header clock is `f_clock = clock_hz + clock_frac/1000` — thousandths of a Hz, **not** /65536 (e.g. 9216 + 590/1000 = 9216.590 = 24 MHz/2604, giving `fs_fast` = clock/n_cols and `fs_slow` = `fs_fast`/n_rows).
- **fom (figure of merit)**: Ratio of observed to model variance in the spectral fit range; values near 1.0 indicate a good fit. For **epsilon** the model is the **Nasmyth** spectrum (observed/Nasmyth variance ratio; see `scor160/l4.py`). For **chi** the model is the **Batchelor/Kraichnan** spectrum convolved with the FP07 transfer function plus the noise floor (`chi/chi.py`); under Method 1 and the MLE fit with `noise_subtraction: signed` (the default) chi's `fom` is 1 by construction (their chi IS the noise-subtracted integral over the band; SN479_0006: 0.996-1.001, 1-99%, n 198), so it tests nothing there, while the iterative Method 2 fit's varies (0.90-1.39). An integrated ratio near 1 does not mean a good shape in any case (`docs/chi_mathematics.md`, figure of merit). (Distinct from the Lueck-2022 `FM` reject statistic on the epsilon side.)
- **FP07 time constant (`chi/fp07.py: fp07_tau`)**: `goto` = 3 ms·W^−0.32,
  double pole (Goto et al. 2016 §2d, §3c; it was a fixed 3 ms until 2026-10).
  `lueck` = 10 ms·W^−0.5, single pole, the default. The 10 ms is Sommer et al.
  (2013, Lueck a co-author; doi:10.1175/JTECH-D-12-00272.1), but there as a
  speed-INDEPENDENT DOUBLE pole (f_half-power 10.2 Hz; they rejected W-scaling),
  so the repo's form is not theirs. Lueck et al. (1977) has no such formula. The
  −½ exponent is Vachon & Lueck (1984) / Hill (1987); −0.32 is Gregg & Meagher
  (1980). That 10 ms prefactor sets the FP07 correction in nearly every chi
  product: `fp07_tau_scale` is an optional multiplier (default 1, nothing
  fits it), set only by a CASPER-West sensitivity variant. Compare models by
  3-dB frequency, not τ: a double pole rolls off sooner than a single pole
  with the same τ. Published taus fitted against shear epsilon are EFFECTIVE
  values at q = 5.26 (Goto et al. 2016: double pole 3 ms on a VMP; Ijichi &
  St. Laurent 2025, doi:10.1175/JTECH-D-24-0087.1: single pole ~6 ms on a
  VMP-6000 at 0.67 m/s vs 8 ms·(U/1 m/s)^−½ on Slocum MicroRiders). They absorb
  q and the fitting method, are all faster than `lueck`, and are not the
  per-bead pair tau in the calibration sheet.
- **K_max_ratio**: K_max/K_95 (epsilon) or K_max/kB (chi). At 0.5 the band holds 77% of the model variance (Nasmyth and Kraichnan alike); half at 0.30, so "most variance is extrapolated" is true only below ~0.30. The soft chi QC (`chi.spectral_qc`) keeps a probe only with enough of its spectrum resolved, by `chi.spectral_qc_criterion` (`auto`, from the product's own `chi_method`): **Method 1 `var_resolved >= 0.5`** (`var_resolved_min`; 0.3 the looser option), **Method 2 `K_max_ratio >= 0.5`** (`k_max_ratio_min`; 1.0 the stricter). Under Method 1 either is an upper limit on EPSILON (K_max_ratio 0.5: ~3e-8 W/kg at 1 m/s; var_resolved 0.5: ~1e-7): K_T and Gamma exist only below it, K_rho is not gated (`mixing_flag`, `K_T_n`/`K_rho_n`, `K_rho_K_T`; docs/mixing_efficiency.md). `spectral_qc_criterion: k_max_ratio` is every product before 2026-12 (values identical; files gain variables/attributes), and is left out of the hash; a product without `chi_spectral_qc_criterion` was gated on K_max_ratio. Method 2 is NOT gated on var_resolved: a too-low fitted kB has a large var_resolved by construction. `var_resolved_sensor` (= 1/the variance correction, |H|^2 in the band) is REPORTED, never gated: a 20% tau error biases Method 1 chi +20..+31% / -15..-20% from the best-resolved windows to the worst, and it never reached 0.7 on the VMP/glider sets studied (docs/chi_mathematics.md, "What the resolution criterion selects"). **On a slow platform `var_resolved >= 0.5` also withholds the QUIETEST Method 1 windows**: the band's low edge (bin `first_bin`) caps var_resolved from above, below 0.5 near epsilon 1e-11 W/kg at 0.3 m/s (1e-12 at 1 m/s); `tests/data/MR_SL685_climb.p` loses its six lowest-epsilon windows of 74 (K_max/kB ~2, var_resolved 0.38-0.50), osu685 as a whole 1.4% of its 1e-12 decade. chi is unbiased there; `var_resolved_min: 0.3` or `k_max_ratio` keeps them.
- **chi noise subtraction (`chi.noise_subtraction`, #284)**: `signed` (default) subtracts the noise model
  with its sign over a band the MODEL sets (`chi.chi._signed_amplitude`: from bin `first_bin` to the last bin
  where the model signal is >= 1/4 of the noise, the edge chosen from a matched-filter amplitude), so chi is
  unbiased near the noise floor given kB and a result <= 0 is NaN. `clipped` is the estimator before the
  change (bins of the window above 2x noise, negative differences zeroed): 1.2-2.2x high at chi 1e-10 on a
  glider, 1.02-1.15x on a VMP. It reproduces an older product and is left out of the hash and the
  `noise_subtraction` attr. The detection gate and the kB likelihood still use the bins above 2x noise, so
  means over DETECTED windows stay censored (1.05-1.2 at 50% detected) and Method-2 kB still reads high
  near the floor (and low where kB reaches K_AA: Method-2 chi 0.74-0.93 on a VMP at epsilon 1e-8, where
  clipped was closer). Under Method 1 `fom` is now 1 by construction. **K_max is the model band's edge, so
  a resolution gate on K_T/Gamma is a cut on chi at a given epsilon** (`var_resolved` is over the same
  band). Measured under the `k_max_ratio` criterion (`K_max_ratio >= 0.5`: Method 1's gate until 2026-12,
  now `chi.spectral_qc_criterion: k_max_ratio`; Method 2's default still): under Method 1 it
  drops low-chi windows at epsilon >~ 1e-8 (ARCTERX-2025 VMP: 93 -> 69% eligible at chi 1e-11..1e-10,
  epsilon 1e-9..1e-8; total 69.4 -> 68.8%). Not re-measured under the Method 1 default `var_resolved >= 0.5`. Binned/combo/L5/L6 products carry
  `noise_subtraction` merged over inputs (`mixed` if they differ; no attr = clipped).
- **Inclinometers**: on a VMP, `Incl_Y` is capped at 90° with **+90° = pointing
  straight down** (so a falling VMP reads Incl_Y ≈ +90). On an MR, `Incl_Y` is
  approximately pitch and `Incl_X` mostly roll.

## Data

- **ARCTERX campaign structure**: a three-year effort with at least six field
  campaigns (~2/year; each year split into a **Wake** effort and an
  **Interior** effort). Ships: R/V Revelle (2022), R/V Thompson (2023, 2025).
  Instruments differ per effort — e.g. ARCTERX-2025-**Interior** used VMP SNs
  **142 and 194** (`/Volumes/SeaChest/ARCTERX/2025/Interior/`), while SN
  **479** was a **Wake** effort (believed 2025). Do not assume one serial
  number spans the campaign.
- **Instrument (repo-local `VMP/` data)**: VMP-250IR_RT SN 479 (ARCTERX Wake,
  R/V Thompson, Jan 2025, Saipan)
- **Address matrix**: 8 rows × 10 cols (8 fast + 2 slow). fs_fast ≈ 512 Hz, fs_slow ≈ 64 Hz.
- `VMP/` — 30 raw `.p` files
- `odas/` — Rockland's ODAS MATLAB Library (v4.5.1), reference implementation. Key files: `odas_p2mat.m`, `read_odas.m`, `convert_odas.m`, `setupstr.m`.

## MATLAB parallel (removed)

A hand-maintained MATLAB port of the chi calculation and its comparison tests
used to live in `matlab/`. It drifted ~4 months behind the Python side and no
CI test enforced parity, so it was **removed on purpose** (commit on branch
`chore/remove-matlab-parallel`, July 2026) pending a re-sync once the Python
code base settles. This is not the vendor `odas/` library above — that stays.
The removed files remain in git history; a working copy was archived outside the
repo at `/Users/pat/tpw/turbulence-matlab-reference/` (see its `ARCHIVE_NOTE.md`
for the source commit). Revisit re-porting after the algorithms stabilize.
