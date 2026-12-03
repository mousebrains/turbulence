# Software Architecture

One top-level package (`odas_tpw`) with nine subpackages.  Four of them form a
layered dependency hierarchy, where each layer can only import from layers
below it:

```
odas_tpw.perturb     Campaign pipeline (VMP data -> science-ready NetCDF)
    |
odas_tpw.rsi         Rockland .P file I/O, NetCDF conversion, profiles
    |
odas_tpw.chi         Thermal variance dissipation (chi) from FP07 thermistors
    |
odas_tpw.scor160     SCOR-160 / ATOMIX spectral processing + shared physics
```

Five further subpackages sit alongside the hierarchy:

- `odas_tpw.processing` — instrument-agnostic profile-processing helpers
  (top trim, bottom-crash, CT alignment, multi-probe epsilon combining),
  used by `perturb`.
- `odas_tpw.dinkum` — Slocum Dinkum binary files to a perturb hotel file
  ([dinkum_hotel.md](dinkum_hotel.md)).
- `odas_tpw.erddap` — an ERDDAP `tabledap` dataset to a perturb hotel file,
  sharing `dinkum`'s builder ([rutgers_erddap_workflow.md](rutgers_erddap_workflow.md)).
- `odas_tpw.fp07cal` — pre-pipeline FP07 in-situ calibration against a CTD
  ([fp07cal/runbook.md](fp07cal/runbook.md)).
- `odas_tpw.clocksync` — pre-pipeline per-file clock offsets for a
  MicroRider ([clocksync/runbook.md](clocksync/runbook.md)).

The sections below describe the four layered packages and `processing`; the
other four are documented in the pages linked above.

---

## Package dependency diagram

```mermaid
graph TD
    subgraph "Layer 0 -- Foundation"
        S[scor160]
    end

    subgraph "Layer 1 -- Chi"
        C[chi]
    end

    subgraph "Layer 2 -- Instrument I/O"
        R[rsi]
    end

    subgraph "Layer 3 -- Campaign"
        P[perturb]
    end

    P --> R
    R --> C
    R --> S
    C --> S
```

---

## Package contents

### scor160 -- Foundation (Layer 0)

Base-level processing library.  No dependencies on other in-repo
packages.  Contains the ATOMIX benchmark pipeline **and** the shared
physics / signal-processing modules used by all higher layers.

| Module | Role |
|--------|------|
| `ocean.py` | Seawater properties: `visc35`, `visc(T,S,P)`, `density`, `buoyancy_freq` (TEOS-10 via gsw) |
| `nasmyth.py` | Nasmyth universal shear spectrum (Lueck improved fit) |
| `spectral.py` | Cross-spectral density estimation (Welch method, cosine window) |
| `goodman.py` | Goodman coherent noise removal using accelerometer cross-spectra |
| `despike.py` | Iterative spike removal for shear probe signals |
| `profile.py` | Profile detection: `get_profiles()`, `smooth_fall_rate()` |
| `io.py` | ATOMIX-format NetCDF I/O and data classes (`L1Data` ... `L4Data`) |
| `l2.py` | L1->L2: section selection, despiking, HP filtering |
| `l3.py` | L2->L3: wavenumber spectra (Welch + Goodman) |
| `l4.py` | L3->L4: epsilon estimation (variance + ISR methods), `_estimate_epsilon()` |
| `compare.py` | Benchmark comparison utilities and report formatting |
| `cli.py` | `scor160-tpw` CLI entry point |

**External dependencies:** numpy, scipy, gsw, netCDF4

```mermaid
graph LR
    subgraph scor160
        ocean
        nasmyth
        spectral
        goodman --> spectral
        despike
        profile
        io
        l2 --> despike
        l2 --> io
        l3 --> goodman
        l3 --> spectral
        l3 --> io
        l4 --> nasmyth
        l4 --> ocean
        l4 --> io
        compare --> io
    end
```

---

### chi -- Thermal Dissipation (Layer 1)

Chi (thermal variance dissipation rate) calculation.  Depends on
`scor160` for ocean properties, spectral processing, Goodman
cleaning, despiking, and data classes.

| Module | Role |
|--------|------|
| `chi.py` | Chi estimation, Methods 1 and 2, QC metrics |
| `batchelor.py` | Batchelor and Kraichnan temperature gradient spectra |
| `fp07.py` | FP07 thermistor transfer function and electronics noise model |
| `l2_chi.py` | `process_l2_chi()` -- temperature cleaning (despike, HP filter) |
| `l3_chi.py` | `process_l3_chi()` -- temperature gradient spectra (Welch + Goodman) |
| `l4_chi.py` | `process_l4_chi_epsilon()`, `process_l4_chi_fit()` -- chi from epsilon or iterative fit |

**Imports from scor160:** `ocean`, `spectral`, `goodman`, `despike`, `io`

```mermaid
graph LR
    subgraph chi
        chi_mod[chi] --> batchelor
        chi_mod --> fp07
        l2_chi --> scor160.despike
        l3_chi --> scor160.goodman
        l3_chi --> scor160.spectral
        l3_chi --> scor160.io
        l4_chi --> scor160.io
    end
    chi_mod --> scor160.ocean
    chi_mod --> scor160.spectral
    chi_mod --> scor160.goodman
```

---

### rsi -- Instrument I/O (Layer 2)

Reads Rockland Scientific `.P` binary files, converts to NetCDF,
extracts profiles, and runs the full epsilon/chi pipeline.
Depends on `scor160` for spectral processing and ocean physics,
and on `chi` for thermal dissipation.

| Module | Role |
|--------|------|
| `p_file.py` | `PFile` class: reads `.P` binary, parses headers, demultiplexes, converts to physical units |
| `channels.py` | Raw counts -> physical units conversion functions |
| `deconvolve.py` | Sensor deconvolution filters |
| `convert.py` | `p_to_L1()` / `p_to_netcdf()`, `convert_all()` -- NetCDF output |
| `profile.py` | Profile detection (re-exports from scor160) and per-profile NetCDF extraction |
| `helpers.py` | `load_channels()`, `prepare_profiles()` -- bridge PFile/NetCDF to spectral processing |
| `dissipation.py` | `get_diss()`, `compute_diss_file()` -- core epsilon calculation |
| `chi_io.py` | `get_chi()`, `compute_chi_file()` -- load instrument data and call chi computation |
| `adapter.py` | `pfile_to_l1data()` -- bridge PFile to scor160 L1Data |
| `pipeline.py` | `run_pipeline()` -- full L0->L6 processing pipeline |
| `binning.py` | `bin_by_depth()` -- depth-bin averaging |
| `combine.py` | `combine_profiles()` -- merge profiles across deployments |
| `window.py` | Per-window epsilon and chi computation (shared by pipeline and viewers) |
| `config.py` | YAML configuration loading, merging, template generation |
| `cli.py` | `rsi-tpw` CLI entry point |
| `quick_look.py` | Interactive quick-look viewer |
| `diss_look.py` | Interactive dissipation quality viewer |
| `viewer_base.py` | Shared viewer base class |
| `shear_noise.py` | Shear probe electronics noise model |

**Imports from scor160:** `ocean`, `spectral`, `goodman`, `despike`, `l4`, `profile`
**Imports from chi:** `chi`, `l2_chi`, `l3_chi`, `l4_chi`, `fp07`

```mermaid
graph LR
    subgraph rsi
        p_file --> channels
        p_file --> deconvolve
        convert --> p_file
        convert --> profile
        helpers --> scor160.ocean
        dissipation --> scor160.l4
        dissipation --> scor160.despike
        dissipation --> scor160.goodman
        chi_io --> helpers
        chi_io --> chi.chi
        adapter --> scor160.io
        pipeline --> adapter
        pipeline --> dissipation
        pipeline --> chi_io
        pipeline --> binning
        pipeline --> combine
        window --> scor160.l4
        profile
        config
        cli
    end
```

---

### processing -- Instrument-agnostic profile processing (Layer 2.5)

Algorithms that operate on raw arrays (and a thin layer of xarray for
mk_epsilon_mean) — no PFile, no NetCDF, no perturb config.  Suitable for any
vertical profiler whose pipeline can hand over the right arrays.

| Module | Role |
|--------|------|
| `top_trim.py` | Depth where shear/accel variance settles below quantile (prop-wash exit) |
| `bottom.py` | Depth where vibration spikes near deepest bin (seafloor crash) |
| `ct_align.py` | Cross-correlate diff(T) vs diff(C); shift C by median lag |
| `epsilon_combine.py` | Lueck (2022) iterative 95% CI geometric mean of multi-probe ε |

---

### perturb -- Campaign Pipeline (Layer 3)

End-to-end processing pipeline for VMP deployment campaigns.  Discovers
`.P` files, merges split recordings, runs epsilon and chi, bins results,
and combines across profiles and casts.

| Module | Role |
|--------|------|
| `pipeline.py` | Orchestrates the full L0->L6 pipeline |
| `discover.py` | Finds and orders `.P` files from a directory tree |
| `merge.py` | Merges split `.P` files into contiguous records |
| `trim.py` | Trims `.P` file headers/records |
| `fp07_cal.py` | FP07 thermistor calibration |
| `ctd.py` | CTD processing (salinity, density) |
| `seawater.py` | Seawater properties (TEOS-10 via gsw) |
| `hotel.py` | Ship hotel data ingestion |
| `gps.py` | GPS position processing |
| `binning.py` | Depth-bin averaging |
| `combo.py` | Cross-profile combination |
| `netcdf_schema.py` | NetCDF output schema definitions |
| `config.py` | Campaign-level configuration |
| `cli.py` | `perturb` CLI entry point |

**Imports from rsi:** `PFile`, `extract_profiles`, `get_profiles`

```mermaid
graph LR
    subgraph perturb
        pipeline --> discover
        pipeline --> merge
        pipeline --> fp07_cal
        pipeline --> ctd
        pipeline --> hotel
        pipeline --> gps
        pipeline --> binning
        combo
        config
        cli
    end
    pipeline --> rsi.p_file
    pipeline --> rsi.profile
    pipeline --> processing.top_trim
    pipeline --> processing.bottom
    fp07_cal --> rsi.p_file
    merge --> rsi.p_file
    config --> rsi.config
```

---

## Full dependency graph

```mermaid
graph TB
    subgraph "Layer 3: perturb"
        P_pipe[pipeline]
        P_disc[discover]
        P_merge[merge]
        P_trim[trim]
        P_fp07[fp07_cal]
        P_ctd[ctd]
        P_hotel[hotel]
        P_gps[gps]
        P_bin[binning]
        P_combo[combo]
        P_nc[netcdf_schema]
        P_conf[config]
    end

    subgraph "Layer 2.5: processing"
        Q_top[top_trim]
        Q_bot[bottom]
        Q_ct[ct_align]
        Q_eps[epsilon_combine]
    end

    subgraph "Layer 2: rsi"
        R_pfile[p_file]
        R_chan[channels]
        R_deconv[deconvolve]
        R_diss[dissipation]
        R_chi_io[chi_io]
        R_conv[convert]
        R_prof[profile]
        R_help[helpers]
        R_adapt[adapter]
        R_pipe[pipeline]
        R_bin[binning]
        R_comb[combine]
        R_win[window]
        R_conf[config]
    end

    subgraph "Layer 1: chi"
        C_chi[chi]
        C_bat[batchelor]
        C_fp07[fp07]
        C_l2[l2_chi]
        C_l3[l3_chi]
        C_l4[l4_chi]
    end

    subgraph "Layer 0: scor160"
        S_ocean[ocean]
        S_nas[nasmyth]
        S_spec[spectral]
        S_good[goodman]
        S_desp[despike]
        S_prof[profile]
        S_io[io]
        S_l2[l2]
        S_l3[l3]
        S_l4[l4]
        S_comp[compare]
    end

    %% Layer 0 internal
    S_good --> S_spec
    S_l2 --> S_desp
    S_l2 --> S_io
    S_l3 --> S_good
    S_l3 --> S_spec
    S_l3 --> S_io
    S_l4 --> S_nas
    S_l4 --> S_ocean
    S_l4 --> S_io
    S_comp --> S_io

    %% Layer 1 -> Layer 0
    C_chi --> C_bat
    C_chi --> C_fp07
    C_chi --> S_ocean
    C_chi --> S_spec
    C_chi --> S_good
    C_l2 --> S_desp
    C_l3 --> S_good
    C_l3 --> S_spec
    C_l3 --> S_io
    C_l4 --> S_io

    %% Layer 2 internal
    R_pfile --> R_chan
    R_pfile --> R_deconv
    R_conv --> R_pfile
    R_conv --> R_prof

    %% Layer 2 -> Layer 1
    R_chi_io --> C_chi
    R_chi_io --> R_help

    %% Layer 2 -> Layer 0
    R_help --> S_ocean
    R_diss --> S_l4
    R_diss --> S_desp
    R_diss --> S_good
    R_win --> S_l4
    R_adapt --> S_io

    %% Layer 3 -> Layer 2
    P_pipe --> R_pfile
    P_pipe --> R_prof
    P_fp07 --> R_pfile
    P_merge --> R_pfile
    P_trim --> R_pfile
    P_conf --> R_conf

    %% Layer 3 -> Layer 2.5
    P_pipe --> Q_top
    P_pipe --> Q_bot
    P_pipe --> Q_ct
    P_pipe --> Q_eps
```

---

## CLI entry points

| Command | Package | Description |
|---------|---------|-------------|
| `scor160-tpw` | scor160 | ATOMIX benchmark processing (L1-L4) |
| `rsi-tpw` | rsi | .P file I/O, epsilon, chi, full pipeline, viewers |
| `perturb` | perturb | Full campaign pipeline |
| `perturb-plot` | perturb.plot | Static section figures from a perturb run's outputs |
| `perturb-diag` | perturb.diag | Interactive diagnostics of a perturb run's outputs |
| `fp07-cal` | fp07cal | FP07 in-situ calibration against a CTD; the per-bead calibration sheet |
| `fp07-pair` | chi | Per-bead FP07 response corrections and time constants |
| `mr-clocksync` | clocksync | Per-file clock offset and rate for a MicroRider |
| `dinkum-hotel` | dinkum | Slocum Dinkum files to a hotel file |
| `erddap-hotel` | erddap | ERDDAP dataset to a hotel file |

---

## `rsi-tpw` vs `perturb`: shared core, divergent multi-probe combine

The `rsi-tpw pipeline` (`rsi.pipeline.run_pipeline`) and the `perturb`
campaign pipeline (`perturb.pipeline`) both build on the **same** spectral
core — `scor160` (`process_l2`/`process_l3`/`process_l4`) for epsilon and
`chi` (`process_l2_chi`/`process_l3_chi`/`process_l4_chi_*`) for chi — so
per-window epsilon and chi estimates agree between them. Several settings that
once differed have been reconciled: the chi-viscosity salinity (measured
JAC C/T), the epsilon shear high-pass cutoff (`0.5·fs/fft_length`), and the
depth-bin averaging (arithmetic mean).

**One difference is intentional and is *not* reconciled: the multi-probe
combine.** The two pipelines fold several shear probes into one epsilon (and
several thermistors into one chi) by different code:

| | `rsi-tpw` pipeline | `perturb` |
|---|---|---|
| Function | `scor160.l4._compute_flags` + `_compute_epsi_final` (chi: `chi.l4_chi`) | `processing.epsilon_combine.mk_epsilon_mean` (chi: `chi_combine.mk_chi_mean`) |
| Method | ATOMIX flag-then-geomean | Lueck (2022) iterative 95% CI |
| Output names | `epsilon_final`, `chi_final` | `epsilonMean`, `chiMean`, `epsilonLnSigma` |

What they **share**: the same `σ(ln ε)` variance model
(`var = 5.5 / (1 + (L̂_f/4)^(7/9))`, Lueck 2022a), the same inter-probe rejection
threshold (`1.96·√2 ≈ 2.772`; `scor160.l4.DEFAULT_DISS_RATIO_LIMIT`), and the same
final **geometric mean** of the surviving probes. The length is derated by the
Lueck eq (18) spectral-truncation factor `L̂_f = L̂ · V_f^(3/4)`, where `V_f` is
the resolved-variance fraction — the **Nasmyth** fraction for `epsilonLnSigma`
and the **Batchelor** gradient-spectrum fraction for `chiLnSigma` (each stored as
`var_resolved` in its own product; a window truncated at `K_max` gets a wider
sigma). Older products lacking `var_resolved` fall back to the plain `L̂` (no-op). But for the campaign's **two-probe**
VMP-250 (`sh1`/`sh2`) the two paths do **not** produce identical epsilon: on a
disagreeing pair `perturb` keeps both probes while `rsi` drops the larger (see
the "Rejection form" bullet below), so the published `epsilonMean` and
`epsilon_final` diverge whenever the probes disagree beyond the CI.

What they **differ** in:

- **Rejection form** — `perturb` removes the worst probe iteratively and
  re-evaluates; `rsi` flags all inconsistent probes in a single pass. For
  **two** probes they already differ: `perturb`'s iterative loop is gated on
  `n_probes >= 3` (`epsilon_combine.py:136`), so it never drops a probe and
  reports the pair's geometric mean, whereas `rsi`'s bit-4 (`diss_ratio`) flag
  drops the larger probe when the pair disagrees beyond the CI. They can also
  differ for three or more.
- **QC placement** — `rsi` folds FOM / variance-resolved / despike rejection
  *into* the combine via ATOMIX flags (`_compute_flags`); `perturb` applies
  FOM rejection earlier (the per-probe `fom_max` cut in `perturb.pipeline`,
  before `mk_epsilon_mean`) and has a separate `perturb.qc_gate`, so
  `mk_epsilon_mean` itself only does the inter-probe CI step.
- **Variable names** — the ATOMIX `*_final` convention vs the Matlab-port
  `*Mean` (+ `epsilonLnSigma`) convention.

**Why it stays divergent:** `scor160._compute_epsi_final` / `_compute_flags`
are pinned by the ATOMIX shear-probe benchmark (`tests/test_scor160_*`,
`AtomixData/*.nc`) — changing them would break benchmark agreement — so the
`rsi` path must keep the ATOMIX combine. `perturb` deliberately follows the
Matlab campaign convention with its own QC gate and the `epsilonLnSigma`
uncertainty output. For two-probe data the two therefore diverge whenever the
probes disagree beyond `1.96·√2·σ(ln ε)`: `rsi` yields `epsilon_final ≤
epsilonMean` (larger probe dropped) while `perturb` keeps both. The divergence
is one of QC philosophy — both are defensible — but the products are **not**
numerically identical, and any comparison between them must account for it.
