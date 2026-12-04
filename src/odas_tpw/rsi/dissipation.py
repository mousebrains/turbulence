# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Core epsilon (TKE dissipation rate) calculation.

Port of get_diss_odas.m from the ODAS MATLAB library.

.. deprecated::
    ``get_diss`` and ``_compute_profile_diss`` are deprecated.
    Use :func:`odas_tpw.rsi.pipeline.run_pipeline` or the modular
    ``process_l2`` → ``process_l3`` → ``process_l4`` chain from
    :mod:`odas_tpw.scor160` instead.

References
----------
Lueck, R.G., 2022a: The statistics of oceanic turbulence measurements.
    Part 1: Shear variance and dissipation rates. J. Atmos. Oceanic
    Technol., 39, 1259-1271.
Lueck, R.G., 2022b: The statistics of oceanic turbulence measurements.
    Part 2: Shear spectra and a new spectral model. J. Atmos. Oceanic
    Technol., 39, 1273-1282.
Lueck, R.G., I. Fer, C. Bluteau, M. Dengler, P. Holtermann, R. Inoue,
    A. LeBoyer, S.-A. Nicholson, K. Schulz, and C. Stevens, 2024: Best
    practices recommendations for estimating dissipation rates from shear
    probes. Front. Mar. Sci., 11, 1334327.
"""

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import xarray as xr

if TYPE_CHECKING:
    from odas_tpw.rsi.p_file import PFile

from odas_tpw._version_info import stamp_provenance
from odas_tpw.rsi.bad_buffer import UNKNOWN_ATTR
from odas_tpw.rsi.helpers import _build_l1data_from_channels, load_channels, prepare_profiles
from odas_tpw.scor160.io import BAD_MAX_INTERP_FRACTION as MAX_INTERP_FRACTION
from odas_tpw.scor160.l4 import (
    DEFAULT_E10_MODEL,
    DEFAULT_ISR_MARGIN,
    DOF_NUTTALL,
    E_ISR_THRESHOLD,
    _estimate_epsilon,
    estimator_attrs,
)
from odas_tpw.scor160.nasmyth import E10_MODELS
from odas_tpw.scor160.ocean import visc, visc35

# ---------------------------------------------------------------------------
# Named constants — citations inline
# ---------------------------------------------------------------------------

# Minimum profiling speed to avoid wavenumber singularity [m/s]
SPEED_MIN = 0.01

# DOF_NUTTALL (imported from scor160.l4, where the ISR log-bias correction
# uses the same number): Nuttall (1971) DOF correction for cosine-windowed
# overlapped FFTs.
# Note: dof_spec below subtracts the number of Goodman-removed vibration
# signals (DOF loss per Lueck 2022b); ODAS get_diss_odas.m:445-447 uses
# 1.9*num_of_ffts with no subtraction, so dof_spec here is slightly
# lower than the ODAS attribute for the same data.

# Macoun & Lueck (2004), J. Atmos. Oceanic Technol., 21, 284-297,
# wavenumber correction: 1 + (K/MACOUN_LUECK_DENOM)^2
# Applied for K <= MACOUN_LUECK_K
MACOUN_LUECK_K = 150  # [cpm]
MACOUN_LUECK_DENOM = 48  # [cpm]

# Anti-aliasing safety margin (ODAS convention)
F_AA_MARGIN = 0.9

# Shear despike removal half-width [s]. ODAS despike.m's default is
# N = 0.04*fs samples, and scor160/despike.py (like despike.m) blanks N//2
# samples BEFORE each detected spike and 2*(N//2) AFTER it, so the 0.04 s
# default replaces ~60 ms around a spike (31 samples at 512 Hz) and 0.01 s
# ~14 ms (7 samples). Configurable because a narrow electrical pulse needs
# less than a probe strike: a ~16 ms pulse injected at 20x the record rms into
# clean VMP-250 shear biased epsilon by -0.05 dex at 0.04 s, -0.01 to -0.02 at
# 0.02 s and +0.02 to +0.05 at 0.01 s (median over windows; two pulse shapes
# and host files). A pulse below despike_thresh is never detected, so no
# half-width helps it (record_locked_shear does). The bound keeps the value in
# seconds (L2Params reads a value >= 1 as samples); 0.5 s already blanks 0.75 s
# per spike, most of a 1 s FFT segment.
DESPIKE_HALF_WIDTH = 0.04
DESPIKE_HALF_WIDTH_MAX = 0.5


def validate_despike_half_width(value: Any) -> float:
    """Return the shear despike half-width [s] as a float, or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"despike_half_width: expected a number of seconds, got {value!r}")
    half_width = float(value)
    # The chained comparison is False for NaN, so NaN is refused too.
    if not 0.0 < half_width <= DESPIKE_HALF_WIDTH_MAX:
        raise ValueError(
            f"despike_half_width: must be in (0, {DESPIKE_HALF_WIDTH_MAX:g}] seconds, "
            f"got {value!r}"
        )
    return half_width


def validate_record_locked_shear(value: Any) -> bool:
    """Return ``record_locked_shear`` as a bool, or raise ValueError.

    Strict, because a truthy string ("false") must not switch it on.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"record_locked_shear: expected true or false, got {value!r}")
    return bool(value)


def validate_epsilon_options(section: Any) -> None:
    """Load-time check of the epsilon keys only ``_compute_epsilon`` reads.

    Shared by the rsi-tpw and perturb config loaders; ``None`` (unset) passes.
    """
    if section.get("despike_half_width") is not None:
        validate_despike_half_width(section["despike_half_width"])
    if section.get("record_locked_shear") is not None:
        validate_record_locked_shear(section["record_locked_shear"])
    validate_estimator_options(
        section.get("hp_correction", True),
        section.get("e10_model", DEFAULT_E10_MODEL),
        section.get("isr_margin", DEFAULT_ISR_MARGIN),
        section.get("isr_log_bias_correction", True),
    )


def validate_estimator_options(
    hp_correction: Any, e10_model: Any, isr_margin: Any, isr_log_bias_correction: Any
) -> None:
    """Check the estimator-convention options, or raise ValueError.

    Strict on the booleans, because a truthy string ("false") must not switch
    a correction on, and on the margin, because NaN silently disables the
    inertial-subrange method (``e_1 >= NaN`` is always False).
    """
    for name, value in (
        ("hp_correction", hp_correction),
        ("isr_log_bias_correction", isr_log_bias_correction),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name}: expected true or false, got {value!r}")
    if e10_model not in E10_MODELS:
        raise ValueError(f"e10_model: expected one of {list(E10_MODELS)}, got {e10_model!r}")
    if (
        isinstance(isr_margin, bool)
        or not isinstance(isr_margin, (int, float, np.integer, np.floating))
        or not 0.0 < float(isr_margin) < np.inf
    ):
        raise ValueError(f"isr_margin: expected a positive number, got {isr_margin!r}")


# ---------------------------------------------------------------------------
# Core dissipation calculation
# ---------------------------------------------------------------------------


def _compute_epsilon(
    source: "PFile | str | Path",
    fft_length: int = 1024,
    diss_length: int | None = None,
    overlap: int | None = None,
    anchor: str = "top",
    bbl_diss_length: int | None = None,
    bbl_overlap: int | None = None,
    bbl_extent: int | None = None,
    speed: float | None = None,
    speed_method: str | None = None,
    aoa_deg: float = 3.0,
    direction: str = "auto",
    W_min: float | None = None,
    goodman: bool = True,
    f_AA: float = 98.0,
    f_limit: float | None = None,
    fit_order: int = 3,
    despike_thresh: float = 8,
    despike_smooth: float = 0.5,
    despike_half_width: float = DESPIKE_HALF_WIDTH,
    record_locked_shear: bool = False,
    salinity: npt.ArrayLike | None = None,
    temperature: str | float = "auto",
    conductivity: str = "auto",
    vehicle: str | None = None,
    mask_bad_buffers: bool = True,
    hp_correction: bool = True,
    e10_model: str = DEFAULT_E10_MODEL,
    isr_margin: float = DEFAULT_ISR_MARGIN,
    isr_log_bias_correction: bool = True,
    _pre_loaded: dict[str, Any] | None = None,
) -> list[xr.Dataset]:
    """Compute epsilon from any source (internal, no deprecation warning).

    Four options set the estimator's conventions; each is recorded as a
    product attribute of the same name.  The defaults follow Lueck et al.
    (2024); ``hp_correction=False, e10_model="odas", isr_margin=1.6,
    isr_log_bias_correction=False`` reproduces products from before 2026-12.

    ``hp_correction`` divides the shear spectra by the power response of the
    L2 high-pass (their Sec. 3.3.3), which otherwise leaves the first FFT bin
    at 0.64 of its value.  ``e10_model`` is the model for the first estimate
    ``e_1``: ``"lueck2024"`` (their eq. 19, with the window's viscosity) or
    ``"odas"`` (one constant for every viscosity).  ``isr_margin`` multiplies
    the 1.5e-5 W/kg threshold at which ``e_1`` switches the estimate from
    spectral integration to the inertial-subrange fit.
    ``isr_log_bias_correction`` removes the log bias of that fit, which reads
    low by ``exp(1.5 (psi(d/2) - ln(d/2)))`` for the window's own spectral
    degrees of freedom ``d`` (0.85 at 9.5; a ``bbl_diss_length`` window has
    fewer than the ``dof_spec`` attribute, which is the regular window's);
    it departs from ODAS and from the ATOMIX reference values, which
    carry the bias (:func:`odas_tpw.scor160.l4.isr_log_bias`).

    ``speed_method`` selects the through-water speed model: ``None`` /
    ``"pressure"`` is the historical |dP/dt| path (with a bias warning on
    glide/horizontal platforms); ``"em"`` uses the U_EM flowmeter channel;
    ``"flight"`` the inviscid glider flight model (``aoa_deg`` = angle of
    attack). Mutually exclusive with a fixed ``speed``. ``W_min`` is the
    profile-detection fall-rate floor [dbar/s]; ``None`` resolves it from
    the vehicle direction (0.3 free-fall, 0.05 glide/horizontal).

    ``temperature`` selects the reference-temperature source for viscosity
    and ``T_mean``: ``"auto"`` (first plausible of T1..Tn, T, JAC_T), an
    explicit channel name (QC failure warns but proceeds), or a number =
    constant reference temperature [degC] (ODAS ``constant_temp`` parity).
    ``conductivity`` selects the channel behind ``salinity="measured"``
    (``"auto"`` = JAC_C when present). ``salinity`` additionally accepts the
    string ``"measured"``: practical salinity is computed from the resolved
    C/T pair and pressure (TEOS-10), falling back to ``None`` (visc35) with
    a warning when no conductivity channel exists.

    ``despike_half_width`` [s] is the shear despiker's removal half-width
    (see :data:`DESPIKE_HALF_WIDTH`): 0.04 s replaces ~60 ms around each
    detected spike, 0.01 s ~14 ms. Accelerometers are not despiked.

    ``record_locked_shear`` (default False) subtracts, profile by profile and
    before the high-pass and despike, each shear channel's waveform locked to
    the ``.p`` data record, at the samples where its profile mean is
    significant: electrical interference at fixed positions in every record,
    which the despiker misses below its threshold
    (:mod:`odas_tpw.rsi.record_locked`). It needs
    the source's record framing: a ``.p`` file, or a per-profile NetCDF from
    :func:`~odas_tpw.rsi.profile.extract_profiles`; any other source raises.
    Each product records per channel the quiet records used, the samples per
    record corrected, the waveform's peak and its SNR
    (``record_locked_<channel>_*`` attributes). False leaves every number
    exactly as before.

    ``mask_bad_buffers`` (default True) rejects an epsilon estimate whose
    window carries an RDL bad-buffer gap (TN-051 s3.2) too long to interpolate
    on a channel that probe depends on, or more than
    ``bad_buffer.MAX_INTERP_FRACTION`` of interpolated samples. Short gaps are
    repaired at the load boundary regardless. ``bad_buffer_fraction`` and
    ``interpolated_fraction`` record both either way, so False keeps the
    estimates and leaves the filtering to the caller.

    ``_pre_loaded`` is a private hook for ``perturb.pipeline`` to pass an
    already-loaded channels dict (saving the redundant per-profile NC read
    when both diss and chi are computed for the same source).  External
    callers should not use it; when given, the dict already carries the
    resolved T/C/metadata, so ``temperature``/``conductivity`` are ignored
    for loading.
    """
    from odas_tpw.rsi.helpers import _validate_speed_selection, resolve_measured_salinity
    from odas_tpw.scor160.io import L2Params, L3Params
    from odas_tpw.scor160.l2 import process_l2
    from odas_tpw.scor160.l3 import process_l3, window_groups
    from odas_tpw.scor160.spectral import n_segments

    if diss_length is None:
        diss_length = 4 * fft_length
    if overlap is None:
        overlap = diss_length // 2
    if f_limit is None:
        f_limit = np.inf
    # Fail fast (before any file access); prepare_profiles re-validates.
    _validate_speed_selection(speed, speed_method)
    despike_half_width = validate_despike_half_width(despike_half_width)
    record_locked_shear = validate_record_locked_shear(record_locked_shear)
    validate_estimator_options(hp_correction, e10_model, isr_margin, isr_log_bias_correction)

    # Validate the salinity form BEFORE any file access so a bad string fails
    # fast; "measured" itself is resolved after the channels are loaded.
    salinity_is_measured = False
    if isinstance(salinity, str):
        if salinity.strip().lower() == "measured":
            salinity_is_measured = True
        else:
            # Other string forms (e.g. "hotel:<var>") are resolved upstream by
            # the perturb pipeline; only "measured" is handled at this layer.
            raise ValueError(
                f"salinity={salinity!r} is not resolved at this layer; pass a "
                "number, an array, None, or 'measured'. The 'hotel[:<var>]' "
                "option is resolved by the perturb pipeline."
            )

    data = (
        _pre_loaded
        if _pre_loaded is not None
        else load_channels(source, temperature_name=temperature, conductivity_name=conductivity)
    )

    if salinity_is_measured:
        salinity = resolve_measured_salinity(data)

    shear_names = [s[0] for s in data["shear"]]
    n_shear = len(shear_names)
    n_accel = len(data["accel"])

    if n_shear == 0:
        raise ValueError("No shear channels found")
    if goodman and n_accel == 0:
        raise ValueError("No accelerometer channels found (required for Goodman)")

    fs_fast = data["fs_fast"]

    if vehicle is None:
        vehicle = data.get("vehicle", "")

    # Resolve "auto" to a concrete up/down here (matching adapter.py): otherwise
    # the raw "auto" leaks into L1Data.profile_dir, since prepare_profiles
    # resolves direction internally but does not return it.
    from odas_tpw.rsi.vehicle import resolve_direction

    direction = resolve_direction(direction, vehicle)
    # prepare_profiles owns the speed precedence (fixed speed > em/flight
    # method > precomputed speed_fast > pressure) and stamps speed_source/
    # speed_method into data["metadata"] accordingly.
    prepared = prepare_profiles(
        data,
        speed,
        direction,
        salinity,
        vehicle=vehicle,
        W_min=W_min,
        speed_method=speed_method,
        aoa_deg=aoa_deg,
    )
    if prepared is None:
        return []
    (profiles_slow, speed_fast, P_fast, T_fast, sal_fast, fs_fast, _fs_slow, ratio, t_fast) = (
        prepared
    )

    f_AA_eff = F_AA_MARGIN * f_AA
    if f_limit < f_AA_eff:
        f_AA_eff = f_limit

    # Shear high-pass cutoff: half the inverse FFT-segment duration
    # (ODAS get_diss_odas.m guidance, lines 25-27).  0.25 Hz for the
    # default 1024-sample FFT at 512 Hz; scales with fft_length.
    hp_cut = 0.5 * fs_fast / fft_length

    # Pipeline parameters — lenient section selection since profiles
    # are already detected by prepare_profiles
    l2_params = L2Params(
        HP_cut=hp_cut,
        despike_sh=np.array([despike_thresh, despike_smooth, despike_half_width]),
        despike_A=np.array([np.inf, 0.5, 0.04]),
        profile_min_W=0.05,
        profile_min_P=0.0,
        profile_min_duration=0.0,
        speed_tau=0.0,
    )
    l3_params = L3Params(
        fft_length=fft_length,
        diss_length=diss_length,
        overlap=overlap,
        HP_cut=hp_cut,
        fs_fast=fs_fast,
        goodman=goodman,
        anchor=anchor,
        bbl_diss_length=bbl_diss_length,
        bbl_overlap=bbl_overlap if bbl_overlap is not None else 0,
        bbl_extent=bbl_extent,
        hp_correction=bool(hp_correction),
    )

    # Record-locked interference is subtracted from a COPY of each shear
    # channel, profile by profile; the caller's arrays (perturb shares the
    # _pre_loaded dict with chi) are never written through.
    l1_source: dict[str, Any] = cast(dict[str, Any], data)
    framing = None
    if record_locked_shear:
        framing = data.get("record_framing")
        if framing is None:
            raise ValueError(
                "record_locked_shear needs the .p data-record framing of the "
                f"source ({data['metadata'].get('source', '')}), which carries no "
                "samples_per_record_fast / record_offset_fast attributes. NetCDFs "
                "written before those attributes existed lack them: run on the .p "
                "file, or re-extract the profiles (rsi-tpw prof, perturb) from the "
                ".p, or from an rsi-tpw nc file, with this version"
            )
        l1_source = {
            **data,
            "shear": [(name, np.array(arr, dtype=np.float64)) for name, arr in data["shear"]],
        }

    results: list[xr.Dataset] = []
    for i_prof, (s_slow, e_slow) in enumerate(profiles_slow, 1):
        s_fast = s_slow * ratio
        e_fast = min((e_slow + 1) * ratio, len(t_fast))

        sal_prof = sal_fast[s_fast:e_fast] if isinstance(sal_fast, np.ndarray) else sal_fast

        record_locked_attrs: dict[str, Any] = {}
        if framing is not None:
            from odas_tpw.rsi.record_locked import remove_from_profile

            src_name = Path(str(data["metadata"].get("source", ""))).name
            record_locked_attrs = remove_from_profile(
                data,
                l1_source["shear"],
                s_fast,
                e_fast,
                framing=framing,
                fs=fs_fast,
                hp_cut=hp_cut,
                context=f"{src_name} profile {i_prof}",
            )

        # Build L1Data (shear normalized by speed^2)
        l1 = _build_l1data_from_channels(
            l1_source,
            s_fast,
            e_fast,
            speed_fast,
            P_fast,
            T_fast,
            direction,
            goodman=goodman,
        )

        # L2: HP filter + despike + section selection
        l2 = process_l2(l1, l2_params)

        # L3: wavenumber spectra (Goodman-cleaned, Macoun-Lueck corrected)
        l3 = process_l3(l2, l1, l3_params)

        if l3.n_spectra == 0:
            continue

        # L4: custom epsilon loop with salinity support and full output
        n_spec = l3.n_spectra
        n_freq = l3.n_wavenumber
        n_sh = l3.n_shear

        # Segment count and DOF are PER WINDOW (#284 M3). window_groups() is
        # the layout process_l3 just used, in the order it emitted the
        # spectra: with bbl_diss_length set, the near-bed group is shorter and
        # averages fewer FFT segments (3 instead of 7 in the SUNRISE
        # bottom-up layout). One num_ffts from the long window gave those
        # windows an FM 1.870x too large (((7-2)/(3-2))**(7/18)) and the long
        # window's dof and length. n_segments() is the estimator's own count.
        win_len = np.concatenate(
            [
                np.full(len(starts), int(length), dtype=np.int64)
                for _sec, starts, length in window_groups(l2.section_number, l3_params)
                if len(starts) >= 1
            ]
            or [np.zeros(0, dtype=np.int64)]
        )
        if win_len.size != n_spec:
            raise RuntimeError(
                f"window layout mismatch: process_l3 returned {n_spec} spectra, "
                f"window_groups lays out {win_len.size}"
            )
        num_ffts_win = np.array([n_segments(int(n), fft_length) for n in win_len], dtype=np.int64)
        n_v = n_accel if goodman else 0
        dof_win = _window_dof(num_ffts_win, n_v)
        # The file attribute describes the REGULAR window (diss_length).
        dof_spec = float(_window_dof(n_segments(diss_length, fft_length), n_v))
        # Goodman fits n_v transfer functions per frequency bin from the
        # window's FFT segments. With no more segments than vibration signals
        # the fit is exact and the "cleaned" spectrum is identically zero (3
        # segments, 3 accelerometers): no estimate exists for that window.
        undetermined = (num_ffts_win - n_v <= 0) if n_v > 0 else np.zeros(n_spec, dtype=bool)
        n_zero_spec = 0

        epsilon = np.full((n_sh, n_spec), np.nan)
        K_max_out = np.full((n_sh, n_spec), np.nan)
        mad_out = np.full((n_sh, n_spec), np.nan)
        fom_out = np.full((n_sh, n_spec), np.nan)
        FM_out = np.full((n_sh, n_spec), np.nan)
        K_max_ratio_out = np.full((n_sh, n_spec), np.nan)
        var_resolved_out = np.full((n_sh, n_spec), np.nan)
        method_out = np.zeros((n_sh, n_spec), dtype=np.int8)
        spec_shear = np.full((n_sh, n_freq, n_spec), np.nan)
        spec_nasmyth = np.full((n_sh, n_freq, n_spec), np.nan)

        # Window temperature may be NaN (l3.temp is NaN when temp data is
        # absent, or when every sample in the window fell in a NaN-ed hotel
        # gap -- partial windows already average their finite samples in L3),
        # and visc/visc35(NaN)->NaN propagates to all-NaN epsilon and Nasmyth
        # spectra with no warning. Mirror the process_l4 guard: substitute the
        # 10 degC default for the windows with no temperature at all.
        temp_win = np.asarray(l3.temp, dtype=np.float64)
        if not np.all(np.isfinite(temp_win)):
            n_bad = int(np.count_nonzero(~np.isfinite(temp_win)))
            warnings.warn(
                f"Non-finite window temperature in {n_bad}/{temp_win.size} "
                "window(s) (no finite sample); using 10 degC for viscosity there",
                stacklevel=2,
            )
            temp_win = np.where(np.isfinite(temp_win), temp_win, 10.0)

        # Viscosity per window (with salinity support) — visc/visc35 broadcast.
        if salinity is not None:
            if np.ndim(sal_prof) > 0:
                sal_window = np.interp(l3.time, l1.time, sal_prof)
            else:
                sal_window = np.full(n_spec, float(sal_prof))
            nu_out = np.asarray(visc(temp_win, sal_window, l3.pres), dtype=np.float64)
        else:
            nu_out = np.asarray(visc35(temp_win), dtype=np.float64)

        for j in range(n_spec):
            K = l3.kcyc[:, j]
            K_AA = f_AA_eff / max(l3.pspd_rel[j], SPEED_MIN)
            nu = nu_out[j]

            if undetermined[j]:
                continue  # every output stays NaN (method 0); reported below

            for ci in range(n_sh):
                shear_spec = l3.sh_spec_clean[ci, :, j]
                if np.all(shear_spec[1:] <= 0):
                    # An identically zero (or non-positive) spectrum, however it
                    # arose, is not a measurement of a small epsilon: it used to
                    # come back as the 1e-15 W/kg floor. (A NaN spectrum is not
                    # caught here; it yields NaN below, as before.)
                    n_zero_spec += 1
                    spec_shear[ci, :, j] = shear_spec
                    continue

                (
                    e_4,
                    k_max,
                    mad,
                    meth,
                    fom_val,
                    var_res,
                    nas_spec,
                    K_max_ratio_val,
                    FM_val,
                    _eisr,
                    _evar,
                ) = _estimate_epsilon(
                    K,
                    shear_spec,
                    nu,
                    K_AA,
                    fit_order,
                    e_isr_threshold=E_ISR_THRESHOLD,
                    num_ffts=int(num_ffts_win[j]),
                    n_v=n_v,
                    isr_margin=float(isr_margin),
                    e10_model=e10_model,
                    isr_log_bias_correction=bool(isr_log_bias_correction),
                )
                epsilon[ci, j] = e_4
                K_max_out[ci, j] = k_max
                mad_out[ci, j] = mad
                fom_out[ci, j] = fom_val
                FM_out[ci, j] = FM_val
                K_max_ratio_out[ci, j] = K_max_ratio_val
                var_resolved_out[ci, j] = var_res
                method_out[ci, j] = meth
                spec_shear[ci, :, j] = shear_spec
                spec_nasmyth[ci, :, j] = nas_spec

        if undetermined.any() or n_zero_spec:
            src_name = Path(str(data["metadata"].get("source", ""))).name
            parts = []
            if undetermined.any():
                short = sorted({int(n) for n in num_ffts_win[undetermined]})
                parts.append(
                    f"{int(undetermined.sum())} of {n_spec} window(s) average "
                    f"{'/'.join(str(n) for n in short)} FFT segment(s), no more than the "
                    f"{n_v} vibration signals Goodman removes, which leaves nothing "
                    "(the cleaned spectrum is identically zero)"
                )
            if n_zero_spec:
                parts.append(
                    f"{n_zero_spec} cleaned spectrum/spectra with no positive value"
                )
            warnings.warn(
                f"{src_name} profile {i_prof}: epsilon set to NaN: {'; '.join(parts)}. "
                "Lengthen the window (bbl_diss_length), shorten fft_length, or turn "
                "Goodman off for this layout.",
                stacklevel=2,
            )

        # RDL bad-buffer dropouts (TN-051 s3.2) on a channel THIS probe
        # depends on. Short gaps were already interpolated into the data at the
        # load boundary, so they only cost a window once they accumulate past
        # MAX_INTERP_FRACTION; gaps too long to interpolate through reject it
        # outright. Both fractions are published either way as the audit trail.
        bad_frac_out = np.zeros((n_sh, n_spec))
        interp_frac_out = np.zeros((n_sh, n_spec))
        if l3.bad_fraction.shape == (n_sh, n_spec):
            bad_frac_out = l3.bad_fraction
            if l3.interp_fraction.shape == (n_sh, n_spec):
                interp_frac_out = l3.interp_fraction
            if mask_bad_buffers:
                hit = (bad_frac_out > 0) | (interp_frac_out > MAX_INTERP_FRACTION)
                if hit.any():
                    epsilon[hit] = np.nan
                    warnings.warn(
                        f"{int(hit.sum())} of {n_sh * n_spec} epsilon estimate(s) "
                        "rejected: bad-buffer gaps (RDL markers or records rebuilt "
                        "after mis-framing) too long to interpolate, or "
                        f"more than {100 * MAX_INTERP_FRACTION:.0f}% of the window "
                        "interpolated "
                        f"({data['metadata'].get('bad_buffer_channels', '')})",
                        stacklevel=2,
                    )

        if UNKNOWN_ATTR in data["metadata"]:
            # The source could not say where its bad buffers were (#235).
            bad_frac_out = np.full((n_sh, n_spec), np.nan)
            interp_frac_out = np.full((n_sh, n_spec), np.nan)

        # F vector (constant across windows) — broadcast view is read-only
        # but suffices for xarray storage and NetCDF serialization.
        F = np.arange(n_freq) * fs_fast / fft_length
        F_out = np.broadcast_to(F[:, np.newaxis], (n_freq, n_spec))

        ds = _build_diss_dataset(
            epsilon=epsilon,
            K_max_out=K_max_out,
            mad_out=mad_out,
            fom_out=fom_out,
            FM_out=FM_out,
            K_max_ratio_out=K_max_ratio_out,
            var_resolved_out=var_resolved_out,
            method_out=method_out,
            bad_frac_out=bad_frac_out,
            interp_frac_out=interp_frac_out,
            speed_out=l3.pspd_rel,
            nu_out=nu_out,
            P_out=l3.pres,
            T_out=l3.temp,
            t_out=l3.time,
            spec_shear=spec_shear,
            spec_nasmyth=spec_nasmyth,
            K_out=l3.kcyc,
            F_out=F_out,
            shear_names=shear_names,
            fft_length=fft_length,
            diss_length=diss_length,
            overlap=overlap,
            fs_fast=fs_fast,
            dof_spec=dof_spec,
            win_len=win_len,
            dof_win=dof_win,
            do_goodman=goodman,
            f_AA=f_AA_eff,
            fit_order=fit_order,
        )
        ds.attrs.update(data["metadata"])
        # The estimator's conventions (issue #284).  A product without these
        # attributes predates them: no high-pass correction, the ODAS e/e_10
        # constant, a 1.6 margin and no ISR log-bias correction.
        ds.attrs.update(
            estimator_attrs(hp_cut, hp_correction, e10_model, isr_margin, isr_log_bias_correction)
        )
        ds.attrs.update(record_locked_attrs)
        stamp_provenance(ds.attrs, "epsilon")
        start_time = data["metadata"].get("start_time", "")
        t_units = f"seconds since {start_time}" if start_time else "seconds"
        ds.coords["t"].attrs.update(
            {
                "standard_name": "time",
                "long_name": "time of dissipation estimate",
                "units": t_units,
                "calendar": "standard",
                "axis": "T",
            }
        )

        # Cross-probe consistency diagnostic (issue #131): per-pair median
        # epsilon ratio + significance attrs, with a two-tier warning on
        # persistent disagreement.  Computed here at the ds build over ALL
        # finite windows (no fom/FM cut at this stage) — the attrs do not
        # survive binning/combo (see probe_consistency module docs).
        if n_shear >= 2:
            from odas_tpw.processing.probe_consistency import (
                annotate_probe_consistency,
                lueck_ln_sigma,
            )

            # L is each window's own length: a BBL window is shorter.
            sigma_ln = lueck_ln_sigma(
                epsilon, nu_out, l3.pspd_rel, win_len, fs_fast, var_resolved_out
            )
            src_name = Path(str(data["metadata"].get("source", ""))).name
            annotate_probe_consistency(
                ds,
                epsilon,
                sigma_ln,
                shear_names,
                quantity="epsilon",
                context=f"{src_name} profile {len(results) + 1}",
            )

        results.append(ds)

    return results


def get_diss(
    source: "PFile | str | Path",
    fft_length: int = 1024,
    diss_length: int | None = None,
    overlap: int | None = None,
    anchor: str = "top",
    bbl_diss_length: int | None = None,
    bbl_overlap: int | None = None,
    bbl_extent: int | None = None,
    speed: float | None = None,
    direction: str = "down",
    goodman: bool = True,
    f_AA: float = 98.0,
    f_limit: float | None = None,
    fit_order: int = 3,
    despike_thresh: float = 8,
    despike_smooth: float = 0.5,
    salinity: npt.ArrayLike | None = None,
) -> list[xr.Dataset]:
    """Compute epsilon from any source.

    .. deprecated::
        Use :func:`odas_tpw.rsi.pipeline.run_pipeline` or the modular
        ``process_l2`` → ``process_l3`` → ``process_l4`` chain instead.

    Parameters
    ----------
    source : PFile, str, or Path
        A PFile object, .p file path, or per-profile .nc (a full-record
        ATOMIX L1 .nc is refused: extract its profiles first).
    fft_length : int
        FFT segment length in samples. Default: 1024 (2 s at 512 Hz).
    diss_length : int or None
        Dissipation window in samples. Default: 4 * fft_length.
    overlap : int or None
        Window overlap in samples. Default: diss_length // 2.
    speed : float or None
        Profiling speed [m/s]. If None, computed from dP/dt.
    direction : str
        'up' or 'down' for speed sign convention.
    goodman : bool
        Apply Goodman coherent noise removal. Default: True.
    f_AA : float
        Anti-aliasing filter cutoff [Hz]. Default: 98.
    f_limit : float or None
        Maximum frequency for integration. Default: None (use f_AA).
    fit_order : int
        Polynomial order for spectral minimum fit. Default: 3.
    despike_thresh : float
        Despike threshold. Default: 8.
    despike_smooth : float
        Despike smoothing frequency [Hz]. Default: 0.5.
    salinity : float or array_like or None
        Practical salinity [PSU]. If provided, uses gsw-based viscosity
        instead of visc35. Scalar or array matching slow time series.

    Returns
    -------
    list of xarray.Dataset
        One Dataset per profile. Each contains:
        epsilon, K_max, speed, nu, T_mean, P_mean, spec_shear,
        spec_nasmyth, K, mad, fom, K_max_ratio.
    """
    warnings.warn(
        "get_diss() is deprecated. Use run_pipeline() or the modular "
        "process_l2 → process_l3 → process_l4 chain from odas_tpw.scor160 "
        "instead. See odas_tpw.rsi.pipeline.run_pipeline().",
        DeprecationWarning,
        stacklevel=2,
    )
    return _compute_epsilon(
        source,
        fft_length=fft_length,
        diss_length=diss_length,
        overlap=overlap,
        anchor=anchor,
        bbl_diss_length=bbl_diss_length,
        bbl_overlap=bbl_overlap,
        bbl_extent=bbl_extent,
        speed=speed,
        direction=direction,
        goodman=goodman,
        f_AA=f_AA,
        f_limit=f_limit,
        fit_order=fit_order,
        despike_thresh=despike_thresh,
        despike_smooth=despike_smooth,
        salinity=salinity,
    )


def _window_dof(num_ffts: Any, n_v: int) -> Any:
    """Spectral degrees of freedom per bin for *num_ffts* averaged segments.

    The Nuttall factor times the segments left after Goodman removed *n_v*
    vibration signals (Lueck 2022b). Zero when nothing is left: a window with
    no more segments than vibration signals has no estimate (see the
    ``undetermined`` guard in :func:`_compute_epsilon`).
    """
    return DOF_NUTTALL * np.maximum(np.asarray(num_ffts) - n_v, 0)


def _build_diss_dataset(
    *,
    epsilon: np.ndarray,
    K_max_out: np.ndarray,
    mad_out: np.ndarray,
    fom_out: np.ndarray,
    FM_out: np.ndarray,
    K_max_ratio_out: np.ndarray,
    var_resolved_out: np.ndarray,
    method_out: np.ndarray,
    bad_frac_out: np.ndarray,
    interp_frac_out: np.ndarray,
    speed_out: np.ndarray,
    nu_out: np.ndarray,
    P_out: np.ndarray,
    T_out: np.ndarray,
    t_out: np.ndarray,
    spec_shear: np.ndarray,
    spec_nasmyth: np.ndarray,
    K_out: np.ndarray,
    F_out: np.ndarray,
    shear_names: list[str],
    fft_length: int,
    diss_length: int,
    overlap: int,
    fs_fast: float,
    dof_spec: float,
    win_len: np.ndarray,
    dof_win: np.ndarray,
    do_goodman: bool,
    f_AA: float,
    fit_order: int,
) -> xr.Dataset:
    """Build an xarray Dataset from epsilon estimation output arrays."""
    from odas_tpw.rsi.helpers import _build_result_dataset

    variables: list[tuple[str, list[str], np.ndarray, dict]] = [
        (
            "epsilon",
            ["probe", "time"],
            epsilon,
            {
                "units": "W kg-1",
                "long_name": "TKE dissipation rate",
            },
        ),
        (
            "K_max",
            ["probe", "time"],
            K_max_out,
            {
                "units": "cpm",
                "long_name": "upper wavenumber integration limit",
            },
        ),
        (
            "mad",
            ["probe", "time"],
            mad_out,
            {
                "units": "1",
                "long_name": "mean absolute deviation of spectral fit in log10 space",
            },
        ),
        (
            "fom",
            ["probe", "time"],
            fom_out,
            {
                "units": "1",
                "long_name": "figure of merit (observed/Nasmyth variance ratio)",
                "comment": (
                    "Values near 1.0 indicate a good fit. NOT the MAD-based "
                    "ATOMIX/Rockland FM statistic; see the FM variable for that."
                ),
            },
        ),
        (
            "FM",
            ["probe", "time"],
            FM_out,
            {
                "units": "1",
                "long_name": "Lueck (2022) figure of merit",
                "comment": (
                    "FM = MAD_ln / (T_M * sigma_ln) with sigma_ln = "
                    "sqrt(1.25 * N_eff**(-7/9)) and T_M = 0.8 + sqrt(1.56/N_s) "
                    "(Lueck 2022, doi:10.1175/JTECH-D-21-0051.1). A good fit "
                    "sits near its expected value ~0.7-0.8, NOT 0 (spectral "
                    "scatter floors this MAD statistic); ATOMIX recommends "
                    "rejecting FM > ~1.15. N_eff is THIS window's count of FFT "
                    "segments minus the vibration signals Goodman removed "
                    "(dof_spec_window / 1.9): a near-bed window laid out with "
                    "bbl_diss_length averages fewer segments than a regular one."
                ),
            },
        ),
        (
            "K_max_ratio",
            ["probe", "time"],
            K_max_ratio_out,
            {
                "units": "1",
                "long_name": "K_max / K_95 spectral resolution ratio",
            },
        ),
        (
            "var_resolved",
            ["probe", "time"],
            var_resolved_out,
            {
                "units": "1",
                "long_name": "fraction of Nasmyth shear variance resolved below K_max",
                "comment": (
                    "V_f in Lueck (2022, doi:10.1175/JTECH-D-21-0051.1) eq (17); "
                    "used to apply the eq (18) L_hat_f = L_hat * V_f**0.75 "
                    "spectral-truncation correction to sigma_ln(epsilon) in "
                    "mk_epsilon_mean."
                ),
            },
        ),
        (
            "method",
            ["probe", "time"],
            method_out,
            {
                "long_name": "spectral fitting method",
                "flag_values": np.array([0, 1], dtype=np.int8),
                "flag_meanings": "variance inertial_subrange",
            },
        ),
        (
            "bad_buffer_fraction",
            ["probe", "time"],
            bad_frac_out,
            {
                "units": "1",
                "long_name": "fraction of window dropped as unrepairable RDL bad buffer",
                "comment": (
                    "RDL v6.1+ substitutes a sentinel for missing samples "
                    "(TN-051 rev. 2026-01-12 s3.2). This counts only the gaps too "
                    "long to interpolate through (> 0.25 s), per probe over the "
                    "channels THAT probe depends on: its own shear channel, the "
                    "vibration stack when Goodman cleaning is on, pressure, the "
                    "reference T/C, and the speed inputs actually used — a U_EM "
                    "dropout counts only when the speed came from U_EM, not "
                    "under a flight model. Nonzero values have epsilon set to "
                    "NaN unless mask_bad_buffers=False."
                ),
            },
        ),
        (
            "interpolated_fraction",
            ["probe", "time"],
            interp_frac_out,
            {
                "units": "1",
                "long_name": "fraction of window linearly interpolated across short RDL gaps",
                "comment": (
                    "RDL bad-buffer gaps of 0.25 s or less are repaired by linear "
                    "interpolation before the spectra rather than rejected: the "
                    "variance lost is about this fraction, well inside a single "
                    "estimate's own uncertainty. Epsilon is still set to NaN where "
                    "this exceeds 0.05, bounding the accumulated bias."
                ),
            },
        ),
        (
            "diss_length_window",
            ["time"],
            np.asarray(win_len, dtype=np.int32),
            {
                "units": "1",
                "long_name": "samples in this dissipation window",
                "comment": (
                    "The length of THIS window in fast samples. It equals the "
                    "diss_length attribute except in the near-bed group laid out "
                    "with bbl_diss_length, whose windows are shorter. sigma_ln "
                    "(epsilonLnSigma) uses this length."
                ),
            },
        ),
        (
            "dof_spec_window",
            ["time"],
            np.asarray(dof_win, dtype=np.float64),
            {
                "units": "1",
                "long_name": "spectral degrees of freedom per bin in this window",
                "comment": (
                    "1.9 * (FFT segments averaged in this window - vibration "
                    "signals removed by Goodman). The dof_spec attribute is the "
                    "regular window's value. 0 means no more segments than "
                    "vibration signals: the cleaned spectrum is identically zero "
                    "and the window has no estimate (epsilon NaN)."
                ),
            },
        ),
        (
            "speed",
            ["time"],
            speed_out,
            {
                "units": "m s-1",
                "long_name": "profiling speed",
            },
        ),
        (
            "nu",
            ["time"],
            nu_out,
            {
                "units": "m2 s-1",
                "long_name": "kinematic viscosity of sea water",
            },
        ),
        (
            "P_mean",
            ["time"],
            P_out,
            {
                "units": "dbar",
                "long_name": "mean sea water pressure",
                "standard_name": "sea_water_pressure",
                "positive": "down",
            },
        ),
        (
            "T_mean",
            ["time"],
            T_out,
            {
                "units": "degree_Celsius",
                "long_name": "mean sea water temperature",
                "standard_name": "sea_water_temperature",
            },
        ),
        (
            "spec_shear",
            ["probe", "freq", "time"],
            spec_shear,
            {
                "units": "s-2 cpm-1",
                "long_name": "shear wavenumber spectrum (observed, cleaned)",
            },
        ),
        (
            "spec_nasmyth",
            ["probe", "freq", "time"],
            spec_nasmyth,
            {
                "units": "s-2 cpm-1",
                "long_name": "Nasmyth theoretical shear spectrum",
            },
        ),
        (
            "K",
            ["freq", "time"],
            K_out,
            {
                "units": "cpm",
                "long_name": "wavenumber (cycles per meter)",
            },
        ),
        (
            "F",
            ["freq", "time"],
            F_out,
            {
                "units": "Hz",
                "long_name": "frequency",
            },
        ),
    ]
    return _build_result_dataset(
        variables,
        shear_names,
        t_out,
        "shear probe name",
        {
            "Conventions": "CF-1.13, ACDD-1.3",
            "fft_length": fft_length,
            "diss_length": diss_length,
            "overlap": overlap,
            "fs_fast": fs_fast,
            # diss_length and dof_spec describe the REGULAR window. Near-bed
            # (bbl_diss_length) windows differ: see the per-window variables
            # diss_length_window and dof_spec_window.
            "dof_spec": dof_spec,
            "window_metadata": (
                "diss_length and dof_spec are the regular window's values; "
                "diss_length_window and dof_spec_window hold each window's own"
            ),
            "goodman": int(do_goodman),
            "f_AA": f_AA,
            "fit_order": fit_order,
        },
    )


# ---------------------------------------------------------------------------
# File-level processing
# ---------------------------------------------------------------------------


def compute_diss_file(
    source_path: str | Path,
    output_dir: str | Path,
    **diss_kwargs: Any,
) -> list[Path]:
    """Compute epsilon for one file and write NetCDF output(s).

    Parameters
    ----------
    source_path : str or Path
        Input file (.p or per-profile .nc; not a full-record ATOMIX L1 .nc).
    output_dir : str or Path
        Output directory for epsilon .nc files.
    **diss_kwargs
        Keyword arguments forwarded to ``_compute_epsilon`` (the epsilon
        parameter set; ``get_diss`` is the deprecated public wrapper).

    Returns
    -------
    list of Path
        Paths to output files written.
    """
    from odas_tpw.rsi.helpers import write_profile_results

    source_path = Path(source_path)
    output_dir = Path(output_dir)
    results = _compute_epsilon(source_path, **diss_kwargs)
    return write_profile_results(results, source_path, output_dir, "eps")


def _compute_diss_one(args: tuple) -> tuple[str, int]:
    """Worker for parallel dissipation computation."""
    source_path, output_dir, kwargs = args
    paths = compute_diss_file(source_path, output_dir, **kwargs)
    return str(source_path), len(paths)
