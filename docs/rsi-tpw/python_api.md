# Python API

## Reading `.p` Files

```python
from odas_tpw.rsi import PFile

pf = PFile("VMP/ARCTERX_Thompson_2025_SN479_0005.p")

# Channel data (physical units)
pf.channels["sh1"]   # shear probe 1, un-normalized: divide by speed² for [s⁻¹]
pf.channels["T1"]    # temperature [°C]
pf.channels["P"]     # pressure [dbar]

# Time vectors
pf.t_fast             # time vector for fast channels [s]
pf.t_slow             # time vector for slow channels [s]

# Sampling rates
pf.fs_fast            # fast sampling rate (~512 Hz)
pf.fs_slow            # slow sampling rate (~64 Hz)

# Metadata
pf.start_time         # datetime object
pf.config             # parsed INI configuration dict
pf.channel_info       # dict of channel metadata (type, units, etc.)
```

## Computing Epsilon

```python
from odas_tpw.rsi.dissipation import compute_diss_file

# Compute epsilon and write to output directory
eps_paths = compute_diss_file("VMP/ARCTERX_Thompson_2025_SN479_0005.p", "epsilon/")

# Read back the results
import xarray as xr
ds = xr.open_dataset(eps_paths[0])

# Output variables
ds["epsilon"]         # dissipation rate [W/kg]
ds["spec_shear"]      # shear wavenumber spectra
ds["spec_nasmyth"]    # fitted Nasmyth spectra
ds["fom"]             # observed/Nasmyth variance ratio; ~1.0 = good fit
                      # (NOT the ATOMIX FM statistic)
ds["FM"]              # Lueck (2022) MAD-based figure of merit; good fits
                      # approach 0, ATOMIX QC limit ~1.15
ds["K_max_ratio"]     # K_max/K_95 (spectral resolution)

# With options
eps_paths = compute_diss_file("VMP/file.p", "epsilon/",
    fft_length=512,
    goodman=True,
    salinity=34.5,
    speed=0.6,
)
```

## Computing Chi

```python
from odas_tpw.rsi.chi_io import compute_chi_file
import xarray as xr

# Method 1: chi from known epsilon (preferred)
# compute_diss_file names its outputs {stem}_eps.nc for single-profile
# files and {stem}_prof001_eps.nc, {stem}_prof002_eps.nc, ... when the
# .p file contains more than one profile. (When epsilon was produced by
# the CLI, the files live in the hash-tracked subdirectory epsilon/eps_00/.)
# load_epsilon_dataset handles all of that: it searches the directory and
# its eps_* subdirectories and concatenates per-profile files along time.
from odas_tpw.rsi.chi_io import load_epsilon_dataset

eps_ds = load_epsilon_dataset("VMP/ARCTERX_Thompson_2025_SN479_0005.p", "epsilon/")
chi_paths = compute_chi_file("VMP/ARCTERX_Thompson_2025_SN479_0005.p",
                             "chi/", epsilon_ds=eps_ds)
eps_ds.close()

ds = xr.open_dataset(chi_paths[0])
ds["chi"]             # thermal dissipation rate [K²/s]
ds["spec_gradT"]      # temperature gradient spectra
ds["spec_batch"]      # fitted Batchelor spectra
ds["fom"]             # observed/model variance ratio over the fit band (level)
ds["mad_shape"]       # spread of log10(observed/model) across it [dex] (shape);
                      # floor ~0.17 at 9.5 dof for a perfect fit, not 0

# Method 2: chi without epsilon (spectral fitting; defaults are
# fit_method="iterative" (after Peterson & Fer 2014) with
# spectrum_model="kraichnan"; pass fit_method="mle" for MLE fitting)
chi_paths = compute_chi_file("VMP/ARCTERX_Thompson_2025_SN479_0005.p", "chi/")
ds = xr.open_dataset(chi_paths[0])
ds["chi"]             # thermal dissipation rate [K²/s]
ds["epsilon_T"]       # epsilon estimated from temperature
```

> **Note:** `get_diss()` and `get_chi()` still work for backward compatibility
> but are deprecated in favor of `run_pipeline()` or the modular
> `compute_diss_file()` / `compute_chi_file()` functions.

## Seawater Properties

```python
from odas_tpw.scor160.ocean import visc, density, buoyancy_freq

# Kinematic viscosity [m²/s]
nu = visc(10.0, 35.0, 100.0)  # T=10°C, S=35, P=100 dbar

# Density [kg/m³]
rho = density(10.0, 35.0, 100.0)

# Buoyancy frequency squared [s⁻²]
import numpy as np
T = np.array([20.0, 15.0, 10.0, 5.0])
S = np.full(4, 35.0)
P = np.array([0.0, 100.0, 200.0, 300.0])
N2, p_mid = buoyancy_freq(T, S, P)
```

## Processing Pipeline

The pipeline can also be driven from Python:

```python
from pathlib import Path

from odas_tpw.rsi.convert import p_to_netcdf
from odas_tpw.rsi.profile import extract_profiles
from odas_tpw.rsi.dissipation import compute_diss_file
from odas_tpw.rsi.chi_io import compute_chi_file

# Stage 1: Convert to NetCDF (the output directory must already exist)
Path("output").mkdir(parents=True, exist_ok=True)
pf, nc_path = p_to_netcdf("VMP/file.p", "output/file.nc")

# Stage 2: Extract profiles
prof_paths = extract_profiles("VMP/file.p", "profiles/")

# Stage 3: Compute epsilon
eps_paths = compute_diss_file("VMP/file.p", "epsilon/", fft_length=256)

# Stage 4: Compute chi with epsilon (Method 1)
import xarray as xr
eps_ds = xr.open_dataset(eps_paths[0])
chi_paths = compute_chi_file("VMP/file.p", "chi/", epsilon_ds=eps_ds)
eps_ds.close()
```

## Modules

### rsi (Instrument I/O, Layer 2)

| Module | Description |
|--------|-------------|
| `p_file.py` | `PFile` class: reads `.p` binary files, parses headers, demultiplexes address matrix, converts to physical units |
| `channels.py` | Sensor conversion functions (raw counts to physical units) |
| `deconvolve.py` | Sensor deconvolution filters |
| `convert.py` | `p_to_L1()` / `p_to_netcdf()` — full-record NetCDF export; `l1_native_channels()` — its inverse, the channels under their native names |
| `profile.py` | Profile detection (re-exports from scor160) and per-profile NetCDF extraction |
| `dissipation.py` | Core epsilon calculation (`get_diss`, `compute_diss_file`) |
| `chi_io.py` | Chi orchestration: load instrument data and call chi computation |
| `helpers.py` | `load_channels()`, `prepare_profiles()` — bridge PFile/NetCDF to spectral processing |
| `adapter.py` | `pfile_to_l1data()` — bridge PFile to scor160 L1Data |
| `pipeline.py` | `run_pipeline()` — full L0-L6 processing pipeline |
| `binning.py` | `bin_by_depth()` — depth-bin averaging |
| `combine.py` | `combine_profiles()` — merge profiles across deployments |
| `window.py` | Per-window epsilon and chi computation (shared by pipeline and viewers) |
| `config.py` | YAML configuration file support |

### chi (Thermal Dissipation, Layer 1)

| Module | Description |
|--------|-------------|
| `chi.py` | Chi calculation, Methods 1 and 2, QC metrics |
| `batchelor.py` | Batchelor and Kraichnan temperature gradient spectra |
| `fp07.py` | FP07 thermistor transfer function and electronics noise model |
| `l2_chi.py` | `process_l2_chi()` — temperature cleaning for chi |
| `l3_chi.py` | `process_l3_chi()` — temperature gradient spectra |
| `l4_chi.py` | `process_l4_chi_epsilon()`, `process_l4_chi_fit()` — chi estimation |

### scor160 (Foundation, Layer 0)

| Module | Description |
|--------|-------------|
| `spectral.py` | Cross-spectral density estimation (Welch method, cosine window) |
| `goodman.py` | Goodman coherent noise removal using accelerometer spectra |
| `despike.py` | Iterative spike removal for shear probe signals |
| `nasmyth.py` | Nasmyth universal shear spectrum (Lueck improved fit) |
| `ocean.py` | Seawater properties: viscosity, density, buoyancy frequency (gsw/TEOS-10) |
| `profile.py` | Profile detection (`get_profiles`, `smooth_fall_rate`) |
| `io.py` | ATOMIX-format NetCDF I/O and data classes (`L1Data` ... `L4Data`) |
| `l2.py` | L1-L2: section selection, despiking, HP filtering |
| `l3.py` | L2-L3: wavenumber spectra (Welch + Goodman) |
| `l4.py` | L3-L4: epsilon estimation (variance + ISR methods) |
