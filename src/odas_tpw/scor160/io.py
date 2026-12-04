"""I/O for ATOMIX-format NetCDF benchmark files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import netCDF4
import numpy as np

# Grades for the RDL bad-buffer masks carried on L1Data/L2ChiData (TN-051
# s3.2). Defined here, with the structures that hold them, so the generic
# scor160/chi layers can read them without importing the instrument-specific
# odas_tpw.rsi package (which depends on this one, not the other way round).
# odas_tpw.rsi.bad_buffer -- which assigns them -- re-exports these names.
BAD_CLEAN = 0
BAD_INTERPOLATED = 1
BAD_DROPPED = 2

# Per-window ceiling on the interpolated fraction, above which the window is
# rejected even though every individual gap was short enough to repair.
# Interpolating a fraction f of a stationary record removes ~f of its variance,
# biasing epsilon low by ~f; 5% sits well inside the ~10-20% uncertainty of a
# single dissipation estimate. Lives here rather than in odas_tpw.rsi.bad_buffer
# so the L4 stages can apply it without importing that package.
BAD_MAX_INTERP_FRACTION = 0.05


@dataclass
class L1Data:
    """Level-1 converted time series in physical units."""

    time: np.ndarray  # (N_TIME,), decimal days
    pres: np.ndarray  # (N_TIME,), dbar
    shear: np.ndarray  # (N_SHEAR, N_TIME), s⁻¹
    # Vibration/acceleration — whichever the instrument provides
    vib: np.ndarray  # (N_VIB, N_TIME)
    vib_type: str  # "ACC" or "VIB"

    fs_fast: float  # fast sampling rate [Hz]
    f_AA: float  # anti-alias filter cutoff [Hz]
    vehicle: str  # "vmp", "mss", etc.
    profile_dir: str  # "down", "up", or "horizontal"
    time_reference_year: int

    # Optional: pre-computed speed (e.g. Epsifish, MSS provide this in L1)
    pspd_rel: np.ndarray = field(default_factory=lambda: np.array([]))

    # Optional slow-rate arrays (may be empty)
    time_slow: np.ndarray = field(default_factory=lambda: np.array([]))
    pres_slow: np.ndarray = field(default_factory=lambda: np.array([]))
    pitch: np.ndarray = field(default_factory=lambda: np.array([]))
    roll: np.ndarray = field(default_factory=lambda: np.array([]))
    temp: np.ndarray = field(default_factory=lambda: np.array([]))
    fs_slow: float = 0.0
    # The reference temperature and practical salinity as the instrument
    # sampled them, on time_slow (empty when the source has no slow series).
    # ``temp`` and ``salinity`` are these interpolated onto the fast grid, which
    # suits a per-window mean (viscosity) but not the background stratification:
    # an interpolated series carries no sample noise to measure and counts
    # each slow sample several times (processing.mixing.sample_independence).
    temp_slow: np.ndarray = field(default_factory=lambda: np.array([]))
    salinity_slow: np.ndarray = field(default_factory=lambda: np.array([]))

    # Optional fast-rate FP07 temperature (for chi computation)
    temp_fast: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    diff_gains: list[float] = field(default_factory=list)

    # Optional fast-rate practical salinity, derived from CTD conductivity when
    # the .p file carries a JAC C/T pair (VMP). Empty for instruments without
    # conductivity at the .p level (e.g. MicroRiders), in which case the
    # stratification falls back to a supplied/assumed salinity.
    salinity: np.ndarray = field(default_factory=lambda: np.array([]))

    # Optional per-probe grades for RDL bad-buffer dropouts (TN-051 s3.2),
    # (N_SHEAR, N_TIME) and (N_TEMP, N_TIME) int8: CLEAN / INTERPOLATED /
    # DROPPED, over the channels THAT PROBE depends on. Assembled by
    # odas_tpw.rsi.bad_buffer, which resolves both the dependency (a U_EM
    # dropout only counts when the speed actually came from U_EM) and the
    # repair (short gaps are already interpolated in the data by the time this
    # arrives; long ones are not, and their windows get rejected). Empty for
    # clean files, pre-6.1 files, and every non-RSI benchmark source.
    bad_mask_sh: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.int8))
    bad_mask_temp: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.int8))

    @property
    def n_shear(self) -> int:
        """Number of shear probe channels."""
        return self.shear.shape[0]

    @property
    def n_vib(self) -> int:
        """Number of vibration/accelerometer channels."""
        return self.vib.shape[0]

    @property
    def n_time(self) -> int:
        """Number of fast-rate time samples."""
        return self.time.shape[0]

    @property
    def has_speed(self) -> bool:
        """Whether pre-computed profiling speed is available."""
        return self.pspd_rel.size > 0

    @property
    def n_temp(self) -> int:
        """Number of fast thermistor channels."""
        return self.temp_fast.shape[0] if self.temp_fast.ndim == 2 else 0

    @property
    def has_temp_fast(self) -> bool:
        """Whether fast-rate temperature data is available."""
        return self.temp_fast.size > 0 and self.temp_fast.ndim == 2


@dataclass
class L2Params:
    """Processing parameters for L1→L2, read from L2_cleaned group attributes."""

    HP_cut: float  # high-pass cutoff frequency [Hz]
    despike_sh: np.ndarray  # [threshold, smooth_freq, half_width_frac]
    despike_A: np.ndarray  # same for accelerometers
    profile_min_W: float  # minimum speed [m/s]
    profile_min_P: float  # minimum pressure [dbar]
    profile_min_duration: float  # minimum section duration [s]
    speed_tau: float  # speed smoothing time constant [s] (ODAS default 1.5)


@dataclass
class L2Data:
    """Level-2 cleaned time series."""

    time: np.ndarray
    shear: np.ndarray  # (N_SHEAR, N_TIME), despiked + HP-filtered
    vib: np.ndarray  # (N_VIB, N_TIME), despiked + HP-filtered
    vib_type: str
    pspd_rel: np.ndarray  # (N_TIME,), profiling speed [m/s]
    section_number: np.ndarray  # (N_TIME,), 0 = excluded
    # Despike bookkeeping for ATOMIX QC flags (empty when despiking was
    # disabled or for benchmark reference reads): per-sample
    # replaced-by-despike masks, and pass counts per (channel, section)
    # — the benchmark's PASS_COUNT_SH layout, with the section ids in
    # ``despike_section_ids``.
    despike_mask_sh: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    despike_passes_sh: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )
    despike_mask_A: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    despike_passes_A: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )
    despike_section_ids: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )


@dataclass
class L3Params:
    """Processing parameters for L2→L3, read from L3_spectra group attributes."""

    fft_length: int  # FFT segment length [samples]
    diss_length: int  # dissipation window length [samples]
    overlap: int  # dissipation window overlap [samples]
    HP_cut: float  # high-pass cutoff frequency [Hz]
    fs_fast: float  # fast sampling rate [Hz]
    goodman: bool  # whether Goodman cleaning was applied
    # Window layout. The defaults reproduce the historical top-anchored layout
    # bit-for-bit, which the ATOMIX benchmark is pinned to; a benchmark read
    # that supplies none of these is unaffected.
    anchor: str = "top"  # "top" (historical) or "bottom" (BBL work)
    bbl_diss_length: int | None = None  # shorter window near the seabed [samples]
    bbl_overlap: int = 0  # overlap between those [samples]
    bbl_extent: int | None = None  # how far above the seabed they apply [samples]
    # Divide the shear spectra by the power response of the L2 high-pass at
    # ``HP_cut`` (Lueck et al. 2024, Sec. 3.3.3).  ``HP_cut`` must therefore be
    # the cutoff L2 really applied.  False reproduces products from before the
    # correction existed (and ODAS, which does not apply it).
    hp_correction: bool = True


@dataclass
class L3Data:
    """Level-3 wavenumber spectra."""

    time: np.ndarray  # (N_SPECTRA,), center time of each window
    pres: np.ndarray  # (N_SPECTRA,), mean pressure per window
    temp: np.ndarray  # (N_SPECTRA,), mean temperature per window
    pspd_rel: np.ndarray  # (N_SPECTRA,), mean speed per window
    section_number: np.ndarray  # (N_SPECTRA,)
    kcyc: np.ndarray  # (N_WAVENUMBER, N_SPECTRA), wavenumber [cpm]
    sh_spec: np.ndarray  # (N_SHEAR, N_WAVENUMBER, N_SPECTRA), raw spectrum
    sh_spec_clean: np.ndarray  # (N_SHEAR, N_WAVENUMBER, N_SPECTRA), Goodman-cleaned
    # Despike bookkeeping for ATOMIX QC flags (empty for benchmark
    # reference reads): per-window fraction of shear samples replaced by
    # despiking, and the pass count of each window's section.
    despike_fraction: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0))
    )  # (N_SHEAR, N_SPECTRA)
    despike_passes: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.int64)
    )  # (N_SHEAR, N_SPECTRA)
    # Per-window fractions of RDL bad-buffer samples, from L1Data.bad_mask_sh:
    # bad_fraction counts DROPPED (unrepairable, rejects the window),
    # interp_fraction counts INTERPOLATED (repaired, rejects the window only
    # once it exceeds bad_buffer.MAX_INTERP_FRACTION). Both (N_SHEAR,
    # N_SPECTRA); empty when no mask was supplied.
    bad_fraction: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    interp_fraction: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    @property
    def n_spectra(self) -> int:
        """Number of spectral windows."""
        return self.time.shape[0]

    @property
    def n_wavenumber(self) -> int:
        """Number of wavenumber bins."""
        return self.kcyc.shape[0]

    @property
    def n_shear(self) -> int:
        """Number of shear probe channels."""
        return self.sh_spec.shape[0]


@dataclass
class L4Params:
    """Processing parameters for L3→L4, read from L4_dissipation group attributes."""

    fft_length: int  # FFT segment length [samples]
    diss_length: int  # dissipation window length [samples]
    overlap: int  # dissipation window overlap [samples]
    fs_fast: float  # fast sampling rate [Hz]
    fit_order: int  # polynomial order for spectral minimum detection
    f_AA: float  # anti-alias filter cutoff [Hz]
    FOM_limit: float  # QC threshold for figure of merit
    variance_resolved_limit: float  # QC threshold for variance resolved


@dataclass
class L4Data:
    """Level-4 dissipation estimates."""

    time: np.ndarray  # (N_SPECTRA,)
    pres: np.ndarray  # (N_SPECTRA,)
    pspd_rel: np.ndarray  # (N_SPECTRA,)
    section_number: np.ndarray  # (N_SPECTRA,)
    epsi: np.ndarray  # (N_SHEAR, N_SPECTRA), epsilon per probe
    epsi_final: np.ndarray  # (N_SPECTRA,), combined epsilon
    epsi_flags: np.ndarray  # (N_SHEAR, N_SPECTRA), QC flags
    # NOTE: dual-use depending on the constructor. _read_l4 (benchmark reference
    # load) fills this with the benchmark FOM = ATOMIX/Lueck (2022)
    # MAD-normalized statistic; the compute path (process_l4) fills it with the
    # obs/Nasmyth variance-ratio fom. They are different statistics — check the
    # source before thresholding (the 1.15 limit belongs to the Lueck FM).
    fom: np.ndarray  # (N_SHEAR, N_SPECTRA), FOM — see note (benchmark FM vs variance-ratio fom)
    mad: np.ndarray  # (N_SHEAR, N_SPECTRA), mean absolute deviation
    kmax: np.ndarray  # (N_SHEAR, N_SPECTRA), upper integration limit
    method: np.ndarray  # (N_SHEAR, N_SPECTRA), 0=variance, 1=ISR
    var_resolved: np.ndarray  # (N_SHEAR, N_SPECTRA), fraction of variance resolved
    FM: np.ndarray | None = None  # (N_SHEAR, N_SPECTRA), Lueck (2022) MAD-based FM statistic
    despike_fraction: np.ndarray | None = None  # (N_SHEAR, N_SPECTRA), per-window
    # RDL bad-buffer provenance, carried through from L3Data so the REASON a
    # window was rejected survives to the product.  Without them a masked window
    # is indistinguishable (flag 255 = "invalid estimate") from one whose
    # spectrum was simply unusable (issue #180 F01).
    bad_fraction: np.ndarray | None = None  # (N_SHEAR, N_SPECTRA)
    interp_fraction: np.ndarray | None = None  # (N_SHEAR, N_SPECTRA)

    @property
    def n_spectra(self) -> int:
        """Number of spectral windows."""
        return self.time.shape[0]

    @property
    def n_shear(self) -> int:
        """Number of shear probe channels."""
        return self.epsi.shape[0]


class AtomixData(NamedTuple):
    """All data from an ATOMIX benchmark NetCDF file."""

    l1: L1Data
    l2_params: L2Params
    l2_ref: L2Data
    l3_params: L3Params
    l3_ref: L3Data
    l4_ref: L4Data


def read_l4_qc_limits(path: str | Path) -> dict[str, float]:
    """Read the dataset's own QC thresholds from the L4 group attributes.

    The ATOMIX benchmark files store per-dataset QC limits
    (``FOM_limit``, ``variance_resolved_limit``,
    ``despike_shear_fraction_limit``, ``despike_shear_iterations_limit``,
    ``diss_ratio_limit``) plus ``diss_length``/``fs_fast``; comparing
    computed flags against the reference is only meaningful with the
    same limits.  Missing attributes fall back to the package defaults.
    """
    from odas_tpw.scor160.l4 import (
        DEFAULT_DESPIKE_FRACTION_LIMIT,
        DEFAULT_DESPIKE_PASSES_LIMIT,
        DEFAULT_DISS_RATIO_LIMIT,
        DEFAULT_FOM_LIMIT,
        DEFAULT_VAR_RESOLVED_LIMIT,
    )

    defaults = {
        "FOM_limit": DEFAULT_FOM_LIMIT,
        "variance_resolved_limit": DEFAULT_VAR_RESOLVED_LIMIT,
        "despike_shear_fraction_limit": DEFAULT_DESPIKE_FRACTION_LIMIT,
        "despike_shear_iterations_limit": float(DEFAULT_DESPIKE_PASSES_LIMIT),
        "diss_ratio_limit": DEFAULT_DISS_RATIO_LIMIT,
    }
    out: dict[str, float] = {}
    ds = netCDF4.Dataset(str(path), "r")
    try:
        g = ds.groups.get("L4_dissipation")
        for name, default in defaults.items():
            val = getattr(g, name, None) if g is not None else None
            out[name] = float(val) if val is not None else default
        # diss window duration [s] for the sigma_ln model
        diss_len = getattr(g, "diss_length", None) if g is not None else None
        fs = getattr(g, "fs_fast", None) if g is not None else None
        out["diss_length_s"] = (
            float(diss_len) / float(fs) if diss_len is not None and fs else 0.0
        )
    finally:
        ds.close()
    return out


def read_atomix(path: str | Path) -> AtomixData:
    """Read an ATOMIX benchmark NetCDF file.

    Returns L1 data, L2 processing parameters, reference L2 result,
    L3 processing parameters, reference L3 result, and reference L4 result.
    """
    path = Path(path)
    ds = netCDF4.Dataset(str(path), "r")
    try:
        l1 = _read_l1(ds)
        l2_params = _read_l2_params(ds, l1)
        l2_ref = _read_l2(ds)
        l3_params = _read_l3_params(ds)
        l3_ref = _read_l3(ds)
        l4_ref = _read_l4(ds)

        # If L1 has no speed but L2 does (e.g. Nemo: speed from hotel file),
        # copy L2 reference speed into L1 so process_l2 can use it.
        if not l1.has_speed and l2_ref.pspd_rel.shape[0] == l1.n_time:
            l1.pspd_rel = l2_ref.pspd_rel.copy()
    finally:
        ds.close()
    return AtomixData(l1, l2_params, l2_ref, l3_params, l3_ref, l4_ref)


# ---------------------------------------------------------------------------
# Helpers for resolving attributes across groups
# ---------------------------------------------------------------------------


def _resolve_attr(ds: netCDF4.Dataset, name: str, default=None):
    """Look for an attribute in L1_converted, then L2_cleaned, then root."""
    for source in [ds.groups["L1_converted"], ds.groups["L2_cleaned"], ds]:
        if name in {a for a in source.ncattrs()}:
            return source.getncattr(name)
    return default


# ---------------------------------------------------------------------------
# L1 reader
# ---------------------------------------------------------------------------


def _read_l1(ds: netCDF4.Dataset) -> L1Data:
    g = ds.groups["L1_converted"]

    time = np.asarray(g.variables["TIME"][:], dtype=np.float64)
    shear = np.asarray(g.variables["SHEAR"][:], dtype=np.float64)

    # Pressure may be on a slower grid (e.g. Epsifish: TIME_CTD)
    pres_var = g.variables["PRES"]
    pres_raw = np.asarray(pres_var[:], dtype=np.float64)
    if pres_raw.shape[0] == len(time):
        pres = pres_raw
    else:
        pres_dim = pres_var.dimensions[0]
        if pres_dim in g.variables:
            time_pres = np.asarray(g.variables[pres_dim][:], dtype=np.float64)
            pres = np.interp(time, time_pres, pres_raw)
        else:
            pres = np.interp(
                np.linspace(0, 1, len(time)),
                np.linspace(0, 1, len(pres_raw)),
                pres_raw,
            )

    # ACC or VIB
    if "ACC" in g.variables:
        vib = np.asarray(g.variables["ACC"][:], dtype=np.float64)
        vib_type = "ACC"
    elif "VIB" in g.variables:
        vib = np.asarray(g.variables["VIB"][:], dtype=np.float64)
        vib_type = "VIB"
    else:
        vib = np.zeros((0, len(time)), dtype=np.float64)
        vib_type = "NONE"

    # Pre-computed speed (Epsifish, MSS provide this in L1).
    # May be on a slower time grid (e.g. CTD rate) — interpolate to fast.
    pspd_rel = np.array([])
    if "PSPD_REL" in g.variables:
        pspd_var = g.variables["PSPD_REL"]
        pspd_raw = np.asarray(pspd_var[:], dtype=np.float64)
        if pspd_raw.shape[0] == len(time):
            pspd_rel = pspd_raw
        else:
            # On a different time grid — find the corresponding time variable
            pspd_dims = pspd_var.dimensions
            time_dim = pspd_dims[0]  # e.g. "TIME_CTD"
            if time_dim in g.variables:
                time_slow_spd = np.asarray(g.variables[time_dim][:], dtype=np.float64)
                pspd_rel = np.interp(time, time_slow_spd, pspd_raw)
            else:
                # Fallback: assume uniform spacing, just resample
                pspd_rel = np.interp(
                    np.linspace(0, 1, len(time)),
                    np.linspace(0, 1, len(pspd_raw)),
                    pspd_raw,
                )

    # Optional slow-rate channels
    time_slow = np.array([])
    pres_slow = np.array([])
    pitch = np.array([])
    roll = np.array([])
    temp = np.array([])

    if "TIME_SLOW" in g.variables:
        time_slow = np.asarray(g.variables["TIME_SLOW"][:], dtype=np.float64)
    if "PRES_SLOW" in g.variables:
        pres_slow = np.asarray(g.variables["PRES_SLOW"][:], dtype=np.float64)
    if "PITCH" in g.variables:
        pitch = np.asarray(g.variables["PITCH"][:], dtype=np.float64)
    if "ROLL" in g.variables:
        roll = np.asarray(g.variables["ROLL"][:], dtype=np.float64)
    if "TEMP" in g.variables:
        temp = np.asarray(g.variables["TEMP"][:], dtype=np.float64)
        # Some datasets (MSS Baltic, VMP2000 Faroe Bank) store TEMP as
        # (N_TEMP_SENSORS, TIME); use the first sensor.
        if temp.ndim == 2:
            temp = temp[0] if temp.shape[0] <= temp.shape[1] else temp[:, 0]
        # TEMP may be sampled on the slow grid; interpolate to the fast
        # time grid so per-window means (and hence viscosity) are defined.
        # Without this, L3 windows get temp=NaN -> visc35(NaN)=NaN -> all
        # epsilon estimates NaN, silently.
        if temp.shape[0] != len(time):
            temp_dims = g.variables["TEMP"].dimensions
            temp_dim = temp_dims[-1] if len(temp_dims) > 1 else temp_dims[0]
            if temp_dim in g.variables:
                time_temp = np.asarray(g.variables[temp_dim][:], dtype=np.float64)
            elif time_slow.size == temp.shape[0]:
                time_temp = time_slow
            else:
                time_temp = np.linspace(time[0], time[-1], temp.shape[0])
            temp = np.interp(time, time_temp, temp)

    fs_fast = float(_resolve_attr(ds, "fs_fast", 512.0))
    fs_slow = float(_resolve_attr(ds, "fs_slow", 0.0))

    return L1Data(
        time=time,
        pres=pres,
        shear=shear,
        vib=vib,
        vib_type=vib_type,
        fs_fast=fs_fast,
        f_AA=float(_resolve_attr(ds, "f_AA", 98.0)),
        vehicle=str(_resolve_attr(ds, "vehicle", "unknown")),
        profile_dir=str(_resolve_attr(ds, "profile_dir", "down")),
        time_reference_year=int(_resolve_attr(ds, "time_reference_year", 2000)),
        pspd_rel=pspd_rel,
        time_slow=time_slow,
        pres_slow=pres_slow,
        pitch=pitch,
        roll=roll,
        temp=temp,
        fs_slow=fs_slow,
    )


# ---------------------------------------------------------------------------
# L2 params reader
# ---------------------------------------------------------------------------


def _read_l2_params(ds: netCDF4.Dataset, l1: L1Data) -> L2Params:
    """Read L2 processing parameters, falling back to sensible defaults.

    Parameters are read from the L2_cleaned group attributes first, then
    from global attributes (e.g. ``speed_cutout``), then defaults.
    """
    g = ds.groups["L2_cleaned"]
    attrs = {a: g.getncattr(a) for a in g.ncattrs()}
    gattrs = {a: ds.getncattr(a) for a in ds.ncattrs()}

    # Defaults per Lueck et al. (2024) recommendations.
    # HP_cut from the global attrs has a different meaning (e.g. 0 for
    # already-differentiated shear on epsifish) so only fall back to it
    # for speed_cutout, not HP_cut.
    HP_cut = float(attrs.get("HP_cut", 0.25))
    despike_sh = np.asarray(attrs.get("despike_sh", [8.0, 0.5, 0.04]), dtype=np.float64)
    despike_A = np.asarray(attrs.get("despike_A", [np.inf, 0.5, 0.04]), dtype=np.float64)
    profile_min_W = float(attrs.get("profile_min_W", gattrs.get("speed_cutout", 0.1)))
    profile_min_P = float(attrs.get("profile_min_P", 1.0))
    profile_min_duration = float(attrs.get("profile_min_duration", 10.0))
    speed_tau = float(attrs.get("speed_tau", gattrs.get("speed_tau", 1.5)))

    return L2Params(
        HP_cut=HP_cut,
        despike_sh=despike_sh,
        despike_A=despike_A,
        profile_min_W=profile_min_W,
        profile_min_P=profile_min_P,
        profile_min_duration=profile_min_duration,
        speed_tau=speed_tau,
    )


# ---------------------------------------------------------------------------
# L2 reference reader
# ---------------------------------------------------------------------------


def _read_l2(ds: netCDF4.Dataset) -> L2Data:
    g = ds.groups["L2_cleaned"]
    time = np.asarray(g.variables["TIME"][:], dtype=np.float64)

    shear = np.asarray(g.variables["SHEAR"][:], dtype=np.float64)
    section_number = np.asarray(g.variables["SECTION_NUMBER"][:], dtype=np.float64)

    # PSPD_REL may be on a slower time grid (e.g. Epsifish: TIME_CTD)
    pspd_var = g.variables["PSPD_REL"]
    pspd_raw = np.asarray(pspd_var[:], dtype=np.float64)
    if pspd_raw.shape[0] == len(time):
        pspd_rel = pspd_raw
    else:
        pspd_dim = pspd_var.dimensions[0]
        if pspd_dim in g.variables:
            time_pspd = np.asarray(g.variables[pspd_dim][:], dtype=np.float64)
            pspd_rel = np.interp(time, time_pspd, pspd_raw)
        else:
            pspd_rel = np.interp(
                np.linspace(0, 1, len(time)),
                np.linspace(0, 1, len(pspd_raw)),
                pspd_raw,
            )

    if "ACC" in g.variables:
        vib = np.asarray(g.variables["ACC"][:], dtype=np.float64)
        vib_type = "ACC"
    elif "VIB" in g.variables:
        vib = np.asarray(g.variables["VIB"][:], dtype=np.float64)
        vib_type = "VIB"
    else:
        vib = np.zeros((0, len(time)), dtype=np.float64)
        vib_type = "NONE"

    return L2Data(
        time=time,
        shear=shear,
        vib=vib,
        vib_type=vib_type,
        pspd_rel=pspd_rel,
        section_number=section_number,
    )


# ---------------------------------------------------------------------------
# L3 params reader
# ---------------------------------------------------------------------------


def _read_l3_params(ds: netCDF4.Dataset) -> L3Params:
    """Read L3 processing parameters from L3_spectra group attributes.

    Handles three cases:
    1. ODAS-style attributes (fft_length, diss_length, overlap in samples).
    2. Epsifish-style attributes (spectral_fft_length, spectral_disslength,
       overlap as percentage).
    3. No attributes — infer fft_length from the KCYC/SH_SPEC shape.
    """
    g = ds.groups["L3_spectra"]
    attrs = {a: g.getncattr(a) for a in g.ncattrs()}

    fs_fast = float(attrs.get("fs_fast", _resolve_attr(ds, "fs_fast", 512.0)))

    # --- FFT length ---
    if "fft_length" in attrs:
        fft_length = int(attrs["fft_length"])
    elif "spectral_fft_length" in attrs:
        fft_length = int(attrs["spectral_fft_length"])
    elif "KCYC" in g.variables:
        # Infer from wavenumber dimension: n_freq = nfft/2 + 1
        n_freq = g.variables["KCYC"].shape[0]
        fft_length = (n_freq - 1) * 2
    else:
        fft_length = 512

    # --- Dissipation window length ---
    if "diss_length" in attrs:
        diss_length = int(attrs["diss_length"])
    elif "spectral_disslength" in attrs:
        diss_length = int(attrs["spectral_disslength"])
    else:
        # Infer from reference time spacing if possible
        diss_length = _infer_diss_length(g, fft_length, fs_fast)

    # --- Overlap ---
    if "overlap" in attrs:
        overlap = int(attrs["overlap"])
    elif "spectral_disslength_overlap" in attrs:
        # Overlap given as percentage
        overlap = int(diss_length * float(attrs["spectral_disslength_overlap"]) / 100)
    else:
        overlap = diss_length // 2

    return L3Params(
        fft_length=fft_length,
        diss_length=diss_length,
        overlap=overlap,
        # The L3 spectra are corrected for the high-pass at this cutoff, so
        # it must be the dataset's own: the group's, else the file's global
        # attribute (0.15 for the MSS record; 0 for the Epsilometer one, whose
        # reference spectra carry no correction), else the 0.25 Hz the L2
        # reader also assumes.
        HP_cut=float(attrs.get("HP_cut", _resolve_attr(ds, "HP_cut", 0.25))),
        fs_fast=fs_fast,
        goodman=bool(attrs.get("goodman", True)),
    )


def _infer_diss_length(g: netCDF4.Group, fft_length: int, fs_fast: float) -> int:
    """Infer dissipation window length from reference L3 time spacing."""
    if "TIME" not in g.variables or "SECTION_NUMBER" not in g.variables:
        return fft_length * 4  # fallback

    time = np.asarray(g.variables["TIME"][:], dtype=np.float64)
    sec = np.asarray(g.variables["SECTION_NUMBER"][:], dtype=np.float64)

    if len(time) < 2:
        return fft_length * 4

    # Use within-section time spacing to infer diss_step
    dt_all = []
    for sid in np.unique(sec[sec > 0]):
        t_sec = time[sec == sid]
        if len(t_sec) >= 2:
            dt_all.extend(np.diff(t_sec).tolist())
    if not dt_all:
        return fft_length * 4

    dt_s = np.median(dt_all) * 86400  # days → seconds
    diss_step = round(dt_s * fs_fast)

    # Also need total section to infer diss_length.
    # Use the L2_cleaned section to find total samples, then:
    # n_spectra = (sec_len - diss_length) // diss_step + 1
    # → diss_length = sec_len - (n_spectra - 1) * diss_step
    # But we don't have the L2 here. Use a heuristic: diss_length = 2 * diss_step
    # (50% overlap), rounded to a multiple of fft_length.
    # Assume 50% overlap: diss_length = 2 * diss_step.
    diss_length = 2 * diss_step
    return max(2 * fft_length, diss_length)


# ---------------------------------------------------------------------------
# L3 reference reader
# ---------------------------------------------------------------------------


def _read_l3(ds: netCDF4.Dataset) -> L3Data:
    g = ds.groups["L3_spectra"]

    time = np.asarray(g.variables["TIME"][:], dtype=np.float64)
    pres = np.asarray(g.variables["PRES"][:], dtype=np.float64)
    pspd_rel = np.asarray(g.variables["PSPD_REL"][:], dtype=np.float64)
    section_number = np.asarray(g.variables["SECTION_NUMBER"][:], dtype=np.float64)

    # NaN marks missing temperature (process_l4 falls back to 10 degC with
    # a warning).  A 0 degC default would silently bias viscosity +35 %
    # relative to 10 degC, and epsilon with it.
    temp = np.full_like(time, np.nan)
    if "TEMP" in g.variables:
        temp = np.asarray(g.variables["TEMP"][:], dtype=np.float64)

    kcyc = np.asarray(g.variables["KCYC"][:], dtype=np.float64)
    sh_spec = np.asarray(g.variables["SH_SPEC"][:], dtype=np.float64)

    sh_spec_clean = sh_spec.copy()
    if "SH_SPEC_CLEAN" in g.variables:
        sh_spec_clean = np.asarray(g.variables["SH_SPEC_CLEAN"][:], dtype=np.float64)

    return L3Data(
        time=time,
        pres=pres,
        temp=temp,
        pspd_rel=pspd_rel,
        section_number=section_number,
        kcyc=kcyc,
        sh_spec=sh_spec,
        sh_spec_clean=sh_spec_clean,
    )


# ---------------------------------------------------------------------------
# L4 reference reader
# ---------------------------------------------------------------------------


def _read_l4(ds: netCDF4.Dataset) -> L4Data:
    g = ds.groups["L4_dissipation"]

    time = np.asarray(g.variables["TIME"][:], dtype=np.float64)
    pres = np.asarray(g.variables["PRES"][:], dtype=np.float64)
    pspd_rel = np.asarray(g.variables["PSPD_REL"][:], dtype=np.float64)
    section_number = np.asarray(g.variables["SECTION_NUMBER"][:], dtype=np.float64)

    epsi = np.asarray(g.variables["EPSI"][:], dtype=np.float64)
    epsi_final = np.asarray(g.variables["EPSI_FINAL"][:], dtype=np.float64)
    epsi_flags = np.asarray(g.variables["EPSI_FLAGS"][:], dtype=np.float64)
    fom = np.asarray(g.variables["FOM"][:], dtype=np.float64)
    mad = np.asarray(g.variables["MAD"][:], dtype=np.float64)
    kmax = np.asarray(g.variables["KMAX"][:], dtype=np.float64)
    method = np.asarray(g.variables["METHOD"][:], dtype=np.float64)
    var_resolved = np.asarray(g.variables["VAR_RESOLVED"][:], dtype=np.float64)

    return L4Data(
        time=time,
        pres=pres,
        pspd_rel=pspd_rel,
        section_number=section_number,
        epsi=epsi,
        epsi_final=epsi_final,
        epsi_flags=epsi_flags,
        fom=fom,
        mad=mad,
        kmax=kmax,
        method=method,
        var_resolved=var_resolved,
    )
