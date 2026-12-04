# Perturb Processing Pipeline

The `perturb` pipeline is a batch-processing system for Rockland VMP/MicroRider data. It takes raw `.p` files through a multi-stage chain, producing depth-binned and time-binned NetCDF outputs.

## Pipeline Stages

```
.p files ──> trim ──> merge ──> process ──> bin ──> combo
                                  │
                     ┌────────────┼────────────┐
                     ▼            ▼            ▼
                   CTD        profiles       diss
                (time-bin)   (per-profile)  (epsilon)
                     │            │            │
                     │       FP07 cal     epsilon_mean
                     │       CT align          │
                     │            │          chi (opt)
                     │            ▼            ▼
                     │     profiles_binned  diss_binned
                     │            │         chi_binned
                     ▼            ▼            ▼
                 ctd_combo      combo      diss_combo
```

### Stage 1: Trim

Removes corrupt final records from `.p` files (partial writes from power loss or buffer flush). Output goes to `trimmed/`.

### Stage 2: Merge

Merges split `.p` files that were recorded as sequential segments of the same deployment. Detects mergeable files by matching config strings and record sizes, then concatenates data records.

### Stage 3: Process (per-file)

Each `.p` file is processed through several sub-stages:

1. **Hotel data** (optional) — If a hotel file is configured, external telemetry channels (speed, pitch, roll, heading, CTD from gliders/AUVs) are loaded and interpolated onto the instrument's fast or slow time axes. Channels listed in `fast_channels` are interpolated onto `t_fast`; all others go to `t_slow`. The interpolated data is injected into `pf.channels` before any downstream processing: merged channels are written into the per-profile NetCDFs and can feed QC rules and the `salinity: "hotel[:<var>]"` selectors. A merged speed channel drives the through-water speed only when `speed.method: "hotel"` selects it (step 2); a hotel channel colliding with a native instrument channel (e.g. `P`) is refused unless `replace: true` is set, so hotel data cannot silently redefine profile detection.

2. **Speed** — Computes the through-water speed channel (`|dP/dt|`, flight model, EM flowmeter, a constant, or a hotel-merged channel, per `speed.method`) and injects `speed_fast` / `W_slow` for the downstream stages, stamping `speed_source` provenance (e.g. `"hotel:speed"`) into the per-profile NetCDFs. If this stage fails under an explicitly selected non-pressure method, the file is aborted with a recorded error instead of silently falling back to `|dP/dt|`. On a glider, `pressure` (the default) is itself refused: the file is aborted with an error naming the remedy, and the run is a stage failure (exit 1); see [`speed`](configuration.md#speed--through-water-speed-source). If a hotel merge injected channels literally named `speed_fast`/`W_slow`, any recompute-and-discard is flagged with a warning naming the remedy: `W_slow` is always recomputed (smoothed `|dP/dt|`, method-independent), and a hotel `speed_fast` survives only when `speed.method: "hotel"` with `speed.hotel_var: "speed_fast"` actually consumes it.

3. **Internal QC rules** — Evaluates the configured segment-drop rules (from external/hotel flag channels) so flagged windows can be masked in the dissipation stages.

4. **Profile detection + CT alignment** — Detects down-cast (or up-cast) segments from pressure and fall rate, then cross-correlation-aligns conductivity to temperature. Alignment runs **here**, before any product that consumes salinity — the CTD and stratification steps use the aligned C/T, not raw conductivity.

5. **CTD time-binning** — Bins the slow channels (T, C, P) by time and computes seawater properties (SP, SA, CT, sigma0, rho, depth via TEOS-10) from the aligned C/T; interpolates GPS. This fork covers the whole file, up and down. The per-file `ctd_NN/<file>.nc` it writes carries **no `units` or `long_name` on its data variables** (only `time` has them); the values are `JAC_T` and `CT` in °C, `JAC_C` in mS/cm, `P` in dbar, `SP` unitless (practical salinity), `SA` in g/kg, `sigma0` and `rho` in kg/m³ with **`rho` the in-situ density minus 1000**, `depth` in m, `lat`/`lon` in degrees. The `ctd_combo_NN` product carries the attributes.

6. **Profile-bound adjustment** — Trims each profile's start (prop-wash `top_trim`) and, if enabled, its end (bottom-crash detection).

7. **FP07 calibration** — In-situ calibration of the FP07 thermistors against a reference sensor (JAC_T), using cross-correlation lag estimation. Runs **before** extraction, so the per-profile NetCDFs carry the in-situ calibration rather than factory coefficients: in the data, and in the `T_0`/`beta_1`/`beta_2` (and, for order 3, `beta_3`) attributes of each fitted channel's `T*_dT*` variable, which the chi noise model reads and inverts exactly (`bead_coefficients_source` names the fit; a channel the fit refused keeps the embedded values on both).

8. **Background stratification** — Computes N² and dT·dz⁻¹ per window on the slow grid (TEOS-10), to be written into every per-profile NetCDF. It runs after the FP07 calibration and before extraction (in the code: CTD fork, then the profile fork of steps 6-9).

9. **Profile extraction** — Writes the per-profile NetCDF files (with the aligned/calibrated channels and the stratification fields). Two labels in these files are wrong and are not yet corrected in the metadata ([issue #284](https://github.com/mousebrains/turbulence/issues/284)): `P_dP` is described as a "pressure offset" but holds the deconvolved pressure itself, identical to `P`; and `sh1`/`sh2` carry `units = "s-1"` while holding the un-normalized shear intermediate, which is a shear in s⁻¹ only after division by speed² (their own `comment` says so).

10. **Dissipation (epsilon)** — Computes TKE dissipation rate per profile via `rsi.dissipation._compute_epsilon`, which drives the scor160 epsilon estimator (`scor160.l4._estimate_epsilon`). Combines multi-probe estimates via `mk_epsilon_mean` (geometric mean with 95% CI filtering). Probes named by `instruments.<key>.exclude_shear_probes`, and shear entries of `instruments.<key>.exclude` inside their pressure/time windows, are masked first.

11. **Chi** (optional) — Computes thermal variance dissipation rate per profile via `rsi.chi_io._compute_chi`. By default (`chi.use_epsilon: true`) the combined epsilon seeds the calculation (Method 1); set `chi.use_epsilon: false` for Method 2 spectral fitting. Thermistor entries of `instruments.<key>.exclude` are masked before `mk_chi_mean`.

### Stage 4: Bin

Depth-bins (or time-bins) the per-profile and per-diss NetCDF files into 2D arrays (bin x profile). Produces `profiles_binned_NN/`, `diss_binned_NN/`, and `chi_binned_NN/` directories.

### Stage 5: Combo

Assembles binned NetCDF files into combined datasets with CF-1.13/ACDD-1.3 compliant global attributes, geospatial extent, and standardized variable metadata.

`perturb run` covers the full chain trim → merge → process → bin → combo. Combo assembly can also be re-run on its own via `perturb combo`.

## Full Pipeline

```bash
# Process all .p files in VMP/ (trim → merge → process → bin → combo)
perturb run -o results/ VMP/*.p

# Explicit file list with 4 parallel workers
perturb run -o results/ -j 4 VMP/*002*.p

# With a configuration file
perturb run -c config.yaml -o results/

# Re-run combo assembly on its own
perturb combo -c config.yaml -o results/
```

## Individual Stages

Each stage can be run independently:

```bash
perturb trim -o results/ VMP/*.p
perturb merge -o results/
perturb profiles -o results/ -j 4 VMP/*.p
perturb diss -o results/ -j 4 VMP/*.p
perturb chi -o results/ -j 4 VMP/*.p
perturb ctd -o results/ -j 4 VMP/*.p
perturb bin -c config.yaml -o results/
perturb combo -c config.yaml -o results/
```

## Output Directory Structure

```
results/
  trimmed/                    .p files with corrupt records removed
  profiles_00/                per-profile NetCDFs
    SN479_0002_prof001.nc
    SN479_0002_prof002.nc
    ...
  diss_00/                    per-profile dissipation estimates
    SN479_0002_prof001.nc
    ...
  chi_00/                     per-profile chi estimates (if enabled)
  ctd_00/                     per-file time-binned CTD
    SN479_0002.nc
    ...
  profiles_binned_00/         depth-binned profiles
    binned.nc
  diss_binned_00/             depth-binned dissipation
    binned.nc
  chi_binned_00/              depth-binned chi (if enabled)
    binned.nc
  combo_00/                   combined profiles product (combo.nc)
  diss_combo_00/              combined dissipation product
  chi_combo_00/               combined chi product (if enabled)
  ctd_combo_00/               combined time-binned CTD
```

Output directories use a sequential, hash-tracked naming scheme (`_00`, `_01`, ...) that automatically deduplicates runs with identical parameters. See [Output Directories](../rsi-tpw/output_directories.md) for the hashing mechanism.

## Parallel Processing

The pipeline supports parallel file processing via the `-j` flag:

```bash
perturb run -j 4 -o results/ VMP/*.p   # 4 workers
perturb run -j 0 -o results/ VMP/*.p   # auto (all cores)
perturb run -j 1 -o results/ VMP/*.p   # serial (default)
```

Parallelism applies to the per-file processing stage (Stage 3). Trimming, merging, binning, and combo assembly run serially.

## Incremental re-runs (caching)

Re-running `perturb run` with the same config skips work whose inputs are
unchanged — each `.p` file is reprocessed only when something that could change
its outputs has changed:

- **Trim** (Stage 1): an unchanged source's trim decision is reused from a
  single `stat` (no per-file header read), keyed on the same `size + 2 s-mtime`
  fingerprint, and trusted only while its physical output is still present.
  Only a clean run is cached.
- **Per-file processing** (Stage 3): a file is skipped when an up-to-date cache
  marker (under `<output_root>/.cache/`) matches and its output NetCDFs still
  exist. The marker key folds the input file's identity (size + mtime), the
  hotel/GPS files referenced by path, and the **signature hash** of each output
  dir the file targets. A run that hit a caught failure is not cached (it retries
  next run).
- **Bin/combo** (Stages 4–5): re-bin/re-combine is skipped when the contributing
  per-file outputs are unchanged. This is keyed on the per-file cache keys (an
  `_input_manifest` attribute on `binned.nc`/`combo.nc`), **not** on file mtimes
  — so it is correct on filesystems with coarse mtime granularity (e.g. exFAT
  external drives at 2 s).

**Built for slow/network mounts.** A no-op re-run touches each input once (a
`stat`, not an `open`) and lists each output directory once (membership test, not
a `stat` per NetCDF), so the per-run overhead is a handful of round-trips rather
than thousands — important over an SMB mount where each round-trip is costly. On
a 135-file campaign on an external drive, the trim re-check alone drops from
~18 s to ~1.5 s on the second run.

**Code-aware.** The output-dir hash includes a fingerprint of the processing
code and key numeric dependencies (numpy/scipy/gsw/netCDF4/xarray). So editing
the epsilon/chi/mixing code — or upgrading one of those packages — produces new
`{stage}_NN` dirs and recomputes; it never silently reuses stale results.
(Editing plotting/standalone code does not invalidate the cache.) Plotting still
resolves a dir by config alone, independent of the code version that wrote it.

To pin or override the fingerprint (e.g. to reuse the cache across a code change
you know can't affect numerics, or for reproducible runs), set
`$ODAS_TPW_ENGINE_FINGERPRINT`.

```bash
perturb run --config perturb.yaml          # incremental: skips up-to-date files
perturb run --config perturb.yaml --force  # ignore all caches: re-trim, reprocess,
                                            # re-bin, re-combine everything
```

See [Parallel Scaling](parallel.md) for benchmark results.
