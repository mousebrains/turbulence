"""Full VMP data processing pipeline.

.P file → L1Data → L2 → L3 (shear spectra) → L4 (epsilon)
                       → L3_chi (temperature gradient spectra) → L4_chi
                       → L5 (depth binning) → L6 (combine profiles)
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from odas_tpw._version_info import stamp_provenance
from odas_tpw.chi.chi import (
    FIRST_BIN,
    NOISE_SUBTRACTION,
    check_first_bin_fits,
    validate_first_bin,
    validate_noise_subtraction,
)
from odas_tpw.chi.l2_chi import L2ChiParams, process_l2_chi
from odas_tpw.chi.l3_chi import process_l3_chi
from odas_tpw.chi.l4_chi import (
    _CHI_FOM_LIMIT,
    _CHI_K_MAX_RATIO_MIN,
    _CHI_VAR_RESOLVED_MIN,
    CHI_QC_CRITERION,
    L4ChiData,
    chi_final_and_fallback,
    process_l4_chi_epsilon,
    process_l4_chi_fit,
    qc_limit_text,
    validate_qc_criterion,
    validate_qc_minimum,
)
from odas_tpw.rsi.adapter import pfile_to_l1data
from odas_tpw.rsi.binning import bin_by_depth
from odas_tpw.rsi.combine import combine_profiles
from odas_tpw.scor160.io import L1Data, L2Params, L3Data, L3Params, L4Data
from odas_tpw.scor160.l2 import process_l2
from odas_tpw.scor160.l3 import process_l3
from odas_tpw.scor160.l4 import (
    DEFAULT_E10_MODEL,
    DEFAULT_ISR_MARGIN,
    estimator_attrs,
    process_l4,
)

logger = logging.getLogger(__name__)

# Canonical chi (temperature-gradient) vibration high-pass cutoff [Hz]. Fixed
# across the modular chi path (chi_io.py) and perturb, independent of the chi
# FFT length, so the rsi pipeline pins it here too rather than reusing the
# epsilon shear high-pass (which scales with the epsilon FFT length).
_CHI_HP_CUT = 0.25

# QC thresholds for the per-probe chi used in the derived mixing quantities
# (K_T/Gamma) are the SINGLE source of truth in l4_chi.py (imported above), so
# the reported L4ChiData.chi_final and the mixing products here are guaranteed
# to filter with identical limits — they cannot drift out of sync. The band
# mirrors the chi-from-epsilon fom_limit in window.py. The RESOLUTION criterion
# is the one the L4ChiData applied (var_resolved >= 0.5 for Method 1,
# K_max_ratio >= 0.5 for Method 2 by default; l4_chi.CHI_QC_CRITERIA).


def _qc_chi_final(
    chi: np.ndarray,
    fom: np.ndarray,
    k_max_ratio: np.ndarray,
    fom_limit: float = _CHI_FOM_LIMIT,
    k_max_ratio_min: float = _CHI_K_MAX_RATIO_MIN,
    use_qc_fallback: bool = False,
    *,
    var_resolved: np.ndarray | None = None,
    criterion: str = "k_max_ratio",
    var_resolved_min: float = _CHI_VAR_RESOLVED_MIN,
) -> np.ndarray:
    """Per-window geometric-mean chi over probes that pass spectral QC.

    Thin wrapper over :func:`odas_tpw.chi.l4_chi._compute_chi_final` with the QC
    arguments always supplied. As of the 2026-07-03 review (Gemini C),
    ``L4ChiData.chi_final`` is itself QC'd at the source with these same
    thresholds, so the mixing products and the reported chi are filtered
    identically; this wrapper is retained for the two-sided-band QC contract it
    documents and tests. All inputs are ``(n_probe, n_window)``; returns
    ``(n_window,)``.

    ``use_qc_fallback`` (default False) governs the windows in which NO probe
    passed. The reported chi keeps them — never lose a window — but the MIXING
    products do not: K_T = chi/(2 dT/dz^2) built from a chi that failed every
    spectral test is a finite number with no evidence behind it, and nothing
    downstream could tell it apart (issue #180 F04). Set True to restore the
    pre-#180 behaviour.

    ``criterion`` is the APPLIED resolution criterion, as
    :func:`odas_tpw.chi.l4_chi.chi_final_and_fallback` takes it: ``"k_max_ratio"``
    (the default of this helper, and the only one before 2026-12) or
    ``"var_resolved"``, which tests ``var_resolved >= var_resolved_min``
    instead of ``k_max_ratio >= k_max_ratio_min``.
    """
    res = chi_final_and_fallback(
        chi,
        fom,
        k_max_ratio,
        fom_limit,
        k_max_ratio_min,
        var_resolved=var_resolved,
        criterion=criterion,
        var_resolved_min=var_resolved_min,
    )
    if use_qc_fallback:
        return res.chi_final
    return np.where(res.qc_fallback, np.nan, res.chi_final)


def _epsilon_hp_cut(fs_fast: float, fft_length: int, override: float | None) -> float:
    """Shear high-pass cutoff [Hz] for epsilon, matching ``_compute_epsilon``.

    Half the inverse FFT-segment duration (ODAS ``get_diss_odas.m`` guidance):
    ``0.5 * fs_fast / fft_length`` — 0.25 Hz for a 1024-sample FFT at 512 Hz,
    and it scales with the FFT length so a 256-sample window gives 1.0 Hz. An
    explicit ``override`` (if not None) wins, for callers that pin the cutoff.
    """
    if override is not None:
        return override
    return 0.5 * fs_fast / fft_length


def _resolve_salinity(
    l1: L1Data, salinity: float | np.ndarray | None
) -> tuple[float | np.ndarray | None, bool]:
    """Choose the salinity used for both chi viscosity and stratification.

    Preference order, so the two consumers never disagree:

    1. The per-sample practical salinity measured from the profile's own
       conductivity (VMP JAC C/T, computed on the L1 fast time base in
       ``pfile_to_l1data``). MicroRiders have no .p-level conductivity, so this
       is empty for them.
    2. A user-supplied ``salinity`` (scalar, or an array on the fast time base;
       a mismatched-length array is collapsed to its nanmean).
    3. ``None`` → 35 PSU assumed downstream (``visc35`` / temperature-only N2).

    Returns ``(salinity_value, measured)`` where ``measured`` is True only when
    the per-sample measured salinity is used.
    """
    if l1.salinity.size == l1.n_time and bool(np.isfinite(l1.salinity).any()):
        return l1.salinity, True
    if isinstance(salinity, np.ndarray) and len(salinity) != l1.n_time:
        return float(np.nanmean(salinity)), False
    return salinity, False


def resolve_stratification_options(
    sort_resolution: str | None, significance: float | None
) -> tuple[str, float]:
    """Validated ``(sort_resolution, significance)``; None takes the library default.

    Raises ValueError on a resolution outside
    :data:`odas_tpw.processing.mixing.SORT_RESOLUTIONS` or a significance that
    is not a finite number >= 0 (0 = no gate).
    """
    from odas_tpw.processing.mixing import (
        DEFAULT_SIGNIFICANCE,
        DEFAULT_SORT_RESOLUTION,
        SORT_RESOLUTIONS,
    )

    if sort_resolution is None:
        sort_resolution = DEFAULT_SORT_RESOLUTION
    if sort_resolution not in SORT_RESOLUTIONS:
        raise ValueError(
            f"sort_resolution={sort_resolution!r}: expected one of {list(SORT_RESOLUTIONS)}"
        )
    if significance is None:
        significance = DEFAULT_SIGNIFICANCE
    if (
        isinstance(significance, bool)
        or not isinstance(significance, (int, float))
        or not np.isfinite(significance)
        or significance < 0
    ):
        raise ValueError(f"significance={significance!r}: expected a finite number >= 0")
    return sort_resolution, float(significance)


def _stratification_inputs(
    l1: L1Data, salinity: float | np.ndarray | None, sort_resolution: str = "noise"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | np.ndarray | None]:
    """``(t, P, T, S)`` for the background stratification of one profile.

    The slow-rate series as the instrument sampled them when L1 carries them
    (``time_slow``/``pres_slow``/``temp_slow``, and ``salinity_slow`` when
    *salinity* is L1's measured fast series). A salinity supplied on the fast
    grid is read at the slow sample times.

    The fast-grid series (L1's interpolation of the slow channels) are
    returned instead under ``sort_resolution="sample"``, which exists to
    reproduce products made before 2026-12 and those sorted that grid, and
    when L1 has no slow series. The stratification functions void the
    standard errors of an interpolated input, so neither case reports any.
    """
    n_slow = l1.time_slow.size
    if sort_resolution == "sample" or not (
        n_slow > 1 and l1.pres_slow.size == n_slow and l1.temp_slow.size == n_slow
    ):
        return l1.time, l1.pres, l1.temp, salinity
    S: float | np.ndarray | None = salinity
    if isinstance(salinity, np.ndarray):
        if salinity is l1.salinity and l1.salinity_slow.size == n_slow:
            S = l1.salinity_slow
        elif salinity.size == l1.n_time:
            S = np.interp(l1.time_slow, l1.time, salinity)
    return l1.time_slow, l1.pres_slow, l1.temp_slow, S


def _epsilon_window_salinity(
    salinity: float | np.ndarray | None,
    sample_time: np.ndarray,
    n_time: int,
    win_time: np.ndarray,
    n_spectra: int,
) -> float | np.ndarray | None:
    """Per-window salinity for L4 epsilon viscosity.

    ``process_l4`` accepts only per-window salinity (size ``n_spectra``); it
    collapses any other-sized array to its nanmean.  A *measured* per-sample
    series (size ``n_time``) would therefore drive epsilon viscosity with a
    constant profile mean while chi and N2 use the per-window measured series —
    so the three viscosities would not share a salinity basis.  Interpolate the
    per-sample series onto the window center times so they do.  Scalars,
    ``None``, and already-per-window arrays pass through unchanged.
    """
    if not (isinstance(salinity, np.ndarray) and salinity.size == n_time and n_spectra > 0):
        return salinity
    finite = np.isfinite(salinity)
    if not finite.any():
        return salinity
    return np.asarray(np.interp(win_time, sample_time[finite], salinity[finite]), dtype=np.float64)


def run_pipeline(
    p_files: list[Path],
    output_dir: Path,
    *,
    # Profile detection
    P_min: float = 0.5,
    W_min: float | None = None,
    direction: str = "auto",
    min_duration: float = 7.0,
    speed: float | None = None,
    speed_tau: float = 1.5,
    speed_method: str | None = None,
    aoa_deg: float = 3.0,
    vehicle: str | None = None,
    # L2 params
    HP_cut: float | None = None,
    despike_thresh: float = 8.0,
    # Epsilon spectral params
    fft_length: int = 1024,
    diss_length: int | None = None,
    overlap: int | None = None,
    f_AA: float = 98.0,
    fit_order: int = 3,
    salinity: float | None = None,
    temperature: str | float = "auto",
    conductivity: str = "auto",
    # Chi cleaning params
    despike_T_thresh: float = 10.0,
    # Chi spectral params
    chi_fft_length: int = 1024,
    chi_diss_length: int | None = None,
    chi_overlap: int | None = None,
    fp07_model: str = "single_pole",
    spectrum_model: str = "kraichnan",
    fit_method: str = "iterative",
    chi_first_bin: int = FIRST_BIN,
    chi_noise_subtraction: str = NOISE_SUBTRACTION,
    chi_qc_criterion: str = CHI_QC_CRITERION,
    chi_var_resolved_min: float = _CHI_VAR_RESOLVED_MIN,
    chi_k_max_ratio_min: float = _CHI_K_MAX_RATIO_MIN,
    # Chain selection
    compute_chi_epsilon: bool = True,
    compute_chi_fit: bool = False,
    # Binning
    bin_size: float = 1.0,
    # Output
    goodman: bool = True,
    # Background stratification and the mixing coefficients
    sort_resolution: str | None = None,
    significance: float | None = None,
) -> Path:
    """Run the full processing pipeline.

    Per .P file, per profile:
    1. pfile_to_l1data → L1Data
    2. process_l2 → L2Data
    3. process_l3 → L3Data (shear spectra)
    4. process_l4 → L4Data (epsilon)
    5. process_l3_chi → L3ChiData (temperature gradient spectra)
    6. process_l4_chi_epsilon or process_l4_chi_fit → L4ChiData
    7. bin_by_depth → L5
    8. combine_profiles → L6

    Parameters
    ----------
    p_files : list of Path
        Input .P files.
    output_dir : Path
        Base output directory.
    W_min : float or None
        Profile-detection fall-rate floor [dbar/s]. ``None`` (default)
        resolves per file from the vehicle direction — 0.3 for a
        free-falling profiler, 0.05 for glide/horizontal platforms — and
        the resolved value also feeds ``L2Params.profile_min_W``.
    temperature : str or float
        Reference-temperature source: "auto" (first plausible of T1..Tn, T,
        JAC_T — see helpers.resolve_temperature_channel), an explicit channel
        name (QC failure warns but proceeds), or a number = constant
        reference temperature [degC] (ODAS ``constant_temp`` parity). The
        resolved source lands in the L4 products' ``temperature_source`` /
        ``temperature_qc`` attrs.
    conductivity : str
        Conductivity channel for the measured practical salinity
        ("auto" = JAC_C when present).
    chi_first_bin : int
        Lowest FFT bin chi uses, DC = bin 0 (``[chi] first_bin``;
        :data:`odas_tpw.chi.chi.FIRST_BIN`, issue #191). 1 reproduces a
        product from before bin 1 was dropped.
    sort_resolution : {"noise", "sample"} or None
        What the temperature sort of the background stratification orders
        (``[stratification] sort_resolution``; None =
        :data:`odas_tpw.processing.mixing.DEFAULT_SORT_RESOLUTION`).
        ``"sample"`` sorts the raw samples.
    significance : float or None
        K_T/Gamma need ``|dTdz| >= significance * dTdz_se`` and Gamma/K_rho
        ``N2 >= significance * N2_se`` (``[stratification] significance``;
        None = :data:`odas_tpw.processing.mixing.DEFAULT_SIGNIFICANCE`; 0 = no
        gate).
    chi_noise_subtraction : str
        How the noise model is subtracted in the chi amplitude (``[chi]
        noise_subtraction``; :data:`odas_tpw.chi.chi.NOISE_SUBTRACTION`, issue
        #284). ``"clipped"`` reproduces a product from before the change.
    chi_qc_criterion : {"auto", "var_resolved", "k_max_ratio"}
        Resolution criterion of the soft spectral QC behind ``chi_final``,
        ``K_T`` and ``Gamma`` (``[chi] spectral_qc_criterion``;
        :data:`odas_tpw.chi.l4_chi.CHI_QC_CRITERIA`). ``"auto"``:
        ``var_resolved >= chi_var_resolved_min`` for Method 1 (L4_chi_epsilon),
        ``K_max_ratio >= chi_k_max_ratio_min`` for Method 2 (L4_chi_fit).
        ``"k_max_ratio"`` reproduces a product from before 2026-12.
    chi_var_resolved_min, chi_k_max_ratio_min : float
        The limits (``[chi] var_resolved_min``, ``[chi] k_max_ratio_min``;
        0.5 each). 0.3 is the documented looser ``var_resolved`` option and 1.0
        the stricter ``K_max_ratio`` one for Method 2.
    (all other params documented in plan)

    Returns
    -------
    Path
        Output directory.
    """
    from odas_tpw.rsi.helpers import _validate_speed_selection

    # Same speed/speed_method exclusivity contract as the eps/chi commands —
    # the adapter would otherwise silently prefer the fixed speed. Validate
    # the EXPLICIT combination first (None = unset), and only then resolve
    # the unset method to the historical pressure default: a "pressure"
    # default here would make a plain fixed speed always trip the guard.
    _validate_speed_selection(speed, speed_method)
    if speed_method is None:
        speed_method = "pressure"
    chi_first_bin = validate_first_bin(chi_first_bin, where="chi_first_bin")
    check_first_bin_fits(chi_first_bin, chi_fft_length // 2 + 1, where="chi_first_bin")
    sort_resolution, significance = resolve_stratification_options(sort_resolution, significance)
    chi_noise_subtraction = validate_noise_subtraction(
        chi_noise_subtraction, where="chi_noise_subtraction"
    )
    chi_qc_criterion = validate_qc_criterion(chi_qc_criterion, "chi_qc_criterion")
    chi_var_resolved_min = validate_qc_minimum(chi_var_resolved_min, "chi_var_resolved_min")
    chi_k_max_ratio_min = validate_qc_minimum(chi_k_max_ratio_min, "chi_k_max_ratio_min")

    if diss_length is None:
        diss_length = 4 * fft_length
    if overlap is None:
        overlap = diss_length // 2
    if chi_diss_length is None:
        chi_diss_length = 4 * chi_fft_length
    if chi_overlap is None:
        chi_overlap = chi_diss_length // 2

    if diss_length != chi_diss_length:
        warnings.warn(
            f"Epsilon and chi use different dissipation lengths "
            f"(diss_length={diss_length}, chi_diss_length={chi_diss_length}). "
            f"Depth-binned estimates will have different vertical resolution.",
            stacklevel=2,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for p_path in p_files:
        logger.info("=" * 60)
        logger.info(p_path.name)
        logger.info("=" * 60)

        # Per-file guard (mirrors the eps/chi CLI loops): one bad file — e.g.
        # unreadable, or no plausible reference temperature — must not kill a
        # multi-file pipeline run.
        try:
            _pipeline_one_file(
                p_path,
                output_dir,
                P_min=P_min,
                W_min=W_min,
                direction=direction,
                min_duration=min_duration,
                speed=speed,
                speed_tau=speed_tau,
                speed_method=speed_method,
                aoa_deg=aoa_deg,
                vehicle=vehicle,
                HP_cut=HP_cut,
                despike_thresh=despike_thresh,
                fft_length=fft_length,
                diss_length=diss_length,
                overlap=overlap,
                f_AA=f_AA,
                fit_order=fit_order,
                salinity=salinity,
                temperature=temperature,
                conductivity=conductivity,
                despike_T_thresh=despike_T_thresh,
                chi_fft_length=chi_fft_length,
                chi_diss_length=chi_diss_length,
                chi_overlap=chi_overlap,
                fp07_model=fp07_model,
                spectrum_model=spectrum_model,
                fit_method=fit_method,
                chi_first_bin=chi_first_bin,
                chi_noise_subtraction=chi_noise_subtraction,
                chi_qc_criterion=chi_qc_criterion,
                chi_var_resolved_min=chi_var_resolved_min,
                chi_k_max_ratio_min=chi_k_max_ratio_min,
                compute_chi_epsilon=compute_chi_epsilon,
                compute_chi_fit=compute_chi_fit,
                bin_size=bin_size,
                goodman=goodman,
                sort_resolution=sort_resolution,
                significance=significance,
            )
        except (OSError, ValueError, RuntimeError) as e:
            logger.error(f"{p_path.name}: ERROR: {e}")

    logger.info(f"Pipeline complete. Output: {output_dir}")
    return output_dir


def _pipeline_one_file(
    p_path: Path,
    output_dir: Path,
    *,
    P_min: float,
    W_min: float | None,
    direction: str,
    min_duration: float,
    speed: float | None,
    speed_tau: float,
    speed_method: str,
    aoa_deg: float,
    vehicle: str | None,
    HP_cut: float | None,
    despike_thresh: float,
    fft_length: int,
    diss_length: int,
    overlap: int,
    f_AA: float,
    fit_order: int,
    salinity: float | None,
    temperature: str | float,
    conductivity: str,
    despike_T_thresh: float,
    chi_fft_length: int,
    chi_diss_length: int,
    chi_overlap: int,
    fp07_model: str,
    spectrum_model: str,
    fit_method: str,
    chi_first_bin: int,
    chi_noise_subtraction: str,
    compute_chi_epsilon: bool,
    compute_chi_fit: bool,
    bin_size: float,
    goodman: bool,
    sort_resolution: str = "noise",
    significance: float = 3.0,
    chi_qc_criterion: str = CHI_QC_CRITERION,
    chi_var_resolved_min: float = _CHI_VAR_RESOLVED_MIN,
    chi_k_max_ratio_min: float = _CHI_K_MAX_RATIO_MIN,
) -> None:
    """Process one .P file (run_pipeline's per-file body)."""
    from odas_tpw.rsi.helpers import (
        _resolve_reference_temperature,
        pfile_channel_types,
        temperature_candidates,
    )
    from odas_tpw.rsi.p_file import PFile
    from odas_tpw.rsi.profile import _smooth_fall_rate, get_profiles

    pf = PFile(p_path)
    pfile_dir = output_dir / p_path.stem
    pfile_dir.mkdir(parents=True, exist_ok=True)

    # Resolve vehicle, direction, tau, and the detection floor per file.
    # Resolved once so profile detection and L2Params.profile_min_W (the L2
    # section selector) apply the same floor.
    from odas_tpw.rsi.vehicle import resolve_detection

    file_vehicle = vehicle or pf.config["instrument_info"].get("vehicle", "").lower()
    file_direction, file_tau, file_W_min = resolve_detection(
        direction, file_vehicle, W_min=W_min
    )
    file_speed_tau = file_tau if speed_tau == 1.5 else speed_tau
    logger.info(
        "profile detection: direction=%s W_min=%g dbar/s (vehicle=%r)",
        file_direction,
        file_W_min,
        file_vehicle,
    )

    # Detect profiles on slow-rate pressure
    P_slow = pf.channels.get("P_dP", pf.channels.get("P"))
    assert P_slow is not None, "No pressure channel (P or P_dP) found"

    # Resolve the reference-temperature source ONCE per file (full-channel QC)
    # for provenance; the concrete selection is passed to the adapter so the
    # per-profile resolution cannot diverge from what the attrs report.
    if temperature == "auto" and not temperature_candidates(
        pf.channels, len(pf.t_slow), pfile_channel_types(pf)
    ):
        # Historical tolerance: an instrument with no slow temperature channel
        # still runs; the adapter warns and fills L1.temp with NaN (downstream
        # substitutes 10 degC loudly).
        temp_for_l1: str | float = "auto"
        temperature_source = "none"
        temperature_qc = "no slow temperature channel found"
    else:
        # Same shared resolver as the modular path (load_channels): handles
        # auto/explicit channels AND the numeric constant escape hatch, so an
        # implausible constant (99 degC, NaN) warns and records its QC reason
        # identically on both paths (and a bool is rejected identically).
        # types= carries channel types for the sbt CT candidate tail (#141).
        _T, temperature_source, temperature_qc = _resolve_reference_temperature(
            pf.channels,
            len(pf.t_slow),
            temperature,
            P_slow,
            p_path.name,
            types=pfile_channel_types(pf),
        )
        temp_for_l1 = (
            float(temperature) if isinstance(temperature, (int, float)) else temperature_source
        )

    W_slow = _smooth_fall_rate(P_slow, pf.fs_slow, tau=file_speed_tau)
    profiles = get_profiles(
        P_slow,
        W_slow,
        pf.fs_slow,
        P_min=P_min,
        W_min=file_W_min,
        direction=file_direction,
        min_duration=min_duration,
    )

    if not profiles:
        from odas_tpw.scor160.profile import explain_no_profiles

        logger.warning(
            explain_no_profiles(
                P_slow, W_slow, P_min=P_min, W_min=file_W_min, direction=file_direction
            )
        )
        return

    logger.info(f"{len(profiles)} profile(s) detected")

    # Epsilon shear high-pass cutoff, scaled with the epsilon FFT length
    # exactly as the modular _compute_epsilon / perturb path: 0.25 Hz at the
    # default 1024-sample FFT (512 Hz), 1.0 Hz at 256 samples. Chi keeps the
    # fixed canonical 0.25 Hz (see _CHI_HP_CUT) regardless of its FFT length.
    eps_hp_cut = _epsilon_hp_cut(pf.fs_fast, fft_length, HP_cut)

    all_binned = []
    profile_metadata = []
    se_notes: list[str] = []  # one WARNING per file for void standard errors

    for prof_idx, (s_slow, e_slow) in enumerate(profiles):
        prof_num = prof_idx + 1
        prof_dir = pfile_dir / f"profile_{prof_num:03d}"
        prof_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Profile {prof_num}: slow samples {s_slow}-{e_slow}")

        binned = _process_profile(
            pf,
            prof_slice=(s_slow, e_slow),
            prof_num=prof_num,
            prof_dir=prof_dir,
            p_path=p_path,
            speed=speed,
            direction=file_direction,
            speed_tau=file_speed_tau,
            speed_method=speed_method,
            aoa_deg=aoa_deg,
            l2_params=L2Params(
                HP_cut=eps_hp_cut,
                despike_sh=np.array([despike_thresh, 0.5, 0.04]),
                despike_A=np.array([np.inf, 0.5, 0.04]),
                profile_min_W=file_W_min,
                profile_min_P=P_min,
                profile_min_duration=min_duration,
                # Vehicle-resolved tau (matches L1 speed + profile detection);
                # the raw user default 1.5 would re-smooth glider speed at the
                # wrong 0.68/1.5 cutoff for non-VMP vehicles.
                speed_tau=file_speed_tau,
            ),
            l3_params=L3Params(
                fft_length=fft_length,
                diss_length=diss_length,
                overlap=overlap,
                HP_cut=eps_hp_cut,
                fs_fast=0,  # placeholder, overridden in _process_profile
                goodman=goodman,
            ),
            f_AA=f_AA,
            fit_order=fit_order,
            salinity=salinity,
            temperature=temp_for_l1,
            conductivity=conductivity,
            temperature_source=temperature_source,
            temperature_qc=temperature_qc,
            despike_T_thresh=despike_T_thresh,
            chi_fft_length=chi_fft_length,
            chi_diss_length=chi_diss_length,
            chi_overlap=chi_overlap,
            fp07_model=fp07_model,
            spectrum_model=spectrum_model,
            fit_method=fit_method,
            chi_first_bin=chi_first_bin,
            chi_noise_subtraction=chi_noise_subtraction,
            chi_qc_criterion=chi_qc_criterion,
            chi_var_resolved_min=chi_var_resolved_min,
            chi_k_max_ratio_min=chi_k_max_ratio_min,
            compute_chi_epsilon=compute_chi_epsilon,
            compute_chi_fit=compute_chi_fit,
            bin_size=bin_size,
            sort_resolution=sort_resolution,
            significance=significance,
            se_notes=se_notes,
        )

        if binned is not None:
            all_binned.append(binned)
            profile_metadata.append(
                {
                    "source_file": p_path.name,
                    "profile_number": prof_num,
                    "s_slow": s_slow,
                    "e_slow": e_slow,
                }
            )

    # Step 8: Combine profiles
    if all_binned:
        combined = combine_profiles(all_binned, profile_metadata)
        combined_path = pfile_dir / "L6_combined.nc"
        stamp_provenance(combined.attrs, "combining profiles (L6)", inherit=False)
        combined.to_netcdf(combined_path)
        logger.info(f"Combined: {combined_path}")


def _process_profile(
    pf,
    prof_slice: tuple[int, int],
    prof_num: int,
    prof_dir: Path,
    p_path: Path,
    *,
    speed: float | None,
    direction: str,
    speed_tau: float,
    speed_method: str = "pressure",
    aoa_deg: float = 3.0,
    l2_params: L2Params,
    l3_params: L3Params,
    f_AA: float,
    fit_order: int,
    salinity: float | None,
    temperature: str | float = "auto",
    conductivity: str = "auto",
    temperature_source: str | None = None,
    temperature_qc: str | None = None,
    despike_T_thresh: float,
    chi_fft_length: int,
    chi_diss_length: int,
    chi_overlap: int,
    fp07_model: str,
    spectrum_model: str,
    fit_method: str,
    chi_first_bin: int,
    chi_noise_subtraction: str,
    compute_chi_epsilon: bool,
    compute_chi_fit: bool,
    bin_size: float,
    sort_resolution: str = "noise",
    significance: float = 3.0,
    se_notes: list[str] | None = None,
    chi_qc_criterion: str = CHI_QC_CRITERION,
    chi_var_resolved_min: float = _CHI_VAR_RESOLVED_MIN,
    chi_k_max_ratio_min: float = _CHI_K_MAX_RATIO_MIN,
) -> xr.Dataset | None:
    """Process a single profile: L1→L2→L3→L4→chi→binning→NetCDF."""
    s_slow, e_slow = prof_slice

    # Step 1: L1Data
    l1 = pfile_to_l1data(
        pf,
        profile_slice=(s_slow, e_slow),
        speed=speed,
        direction=direction,
        speed_tau=speed_tau,
        speed_method=speed_method,
        aoa_deg=aoa_deg,
        temperature=temperature,
        conductivity=conductivity,
    )

    # Step 2: L2
    l2 = process_l2(l1, l2_params)

    # Step 3: L3 shear spectra (update fs_fast from actual L1)
    l3_params = L3Params(
        fft_length=l3_params.fft_length,
        diss_length=l3_params.diss_length,
        overlap=l3_params.overlap,
        HP_cut=l3_params.HP_cut,
        fs_fast=l1.fs_fast,
        goodman=l3_params.goodman,
    )
    l3 = process_l3(l2, l1, l3_params)

    if l3.n_spectra == 0:
        logger.warning("No valid spectral windows")
        return None

    # Salinity resolved once (measured JAC C/T > user-supplied > 35 PSU) so the
    # epsilon, chi, and N2 viscosities never disagree within a run. This matches
    # perturb's chi.salinity:"measured" feeding both process_l3_chi and N2.
    chi_salinity, measured_sal = _resolve_salinity(l1, salinity)
    # chi (process_l3_chi) and N2 (sorted_stratification) consume the per-sample
    # series with timestamps; process_l4 only takes per-window salinity, so a
    # measured series is interpolated onto the L3 window times here — otherwise
    # epsilon would silently use the profile mean while chi/N2 use per-window.
    eps_salinity = _epsilon_window_salinity(
        chi_salinity, l1.time, l1.n_time, l3.time, l3.n_spectra
    )

    # Step 4: L4 epsilon.  The pipeline takes no estimator options (the CLI
    # refuses them): it runs on the defaults, and they are passed and recorded
    # from this one dict so the products say what was really applied.
    eps_conventions = estimator_attrs(
        l3_params.HP_cut,
        l3_params.hp_correction,
        DEFAULT_E10_MODEL,
        DEFAULT_ISR_MARGIN,
        True,
    )
    l4 = process_l4(
        l3,
        temp=l3.temp,
        salinity=eps_salinity,
        f_AA=f_AA,
        fit_order=fit_order,
        num_ffts=2 * (l3_params.diss_length // l3_params.fft_length) - 1,
        n_v=l1.n_vib if l3_params.goodman else 0,
        diss_length_s=l3_params.diss_length / l1.fs_fast,
        isr_margin=eps_conventions["isr_margin"],
        e10_model=eps_conventions["e10_model"],
        isr_log_bias_correction=bool(eps_conventions["isr_log_bias_correction"]),
    )
    logger.info(f"Epsilon: {l4.n_spectra} estimates")

    # Step 5: L2_chi cleaning + chi spectra (if temperature data available)
    l3_chi = None
    l4_chi_eps = None
    l4_chi_fit_result = None

    if l1.has_temp_fast:
        l2_chi_params = L2ChiParams(
            HP_cut=_CHI_HP_CUT,
            despike_T=np.array([despike_T_thresh, 0.5, 0.04]),
        )
        l2_chi = process_l2_chi(l1, l2, l2_chi_params)

        l3_chi_params = L3Params(
            fft_length=chi_fft_length,
            diss_length=chi_diss_length,
            overlap=chi_overlap,
            HP_cut=_CHI_HP_CUT,
            fs_fast=l1.fs_fast,
            goodman=l3_params.goodman,
        )

        try:
            l3_chi = process_l3_chi(
                l2_chi,
                l3_chi_params,
                fp07_model=fp07_model,
                salinity=chi_salinity,
            )
        except (ValueError, RuntimeError) as e:
            logger.error(f"Chi spectra error: {e}")

        if l3_chi is not None and l3_chi.n_spectra > 0:
            # Step 6a: Chi from epsilon (Method 1)
            if compute_chi_epsilon and l4.n_spectra > 0:
                try:
                    l4_chi_eps = process_l4_chi_epsilon(
                        l3_chi,
                        l4,
                        spectrum_model=spectrum_model,
                        f_AA=f_AA,
                        first_bin=chi_first_bin,
                        noise_subtraction=chi_noise_subtraction,
                        qc_criterion=chi_qc_criterion,
                        var_resolved_min=chi_var_resolved_min,
                        k_max_ratio_min=chi_k_max_ratio_min,
                    )
                    n_valid = np.sum(np.isfinite(l4_chi_eps.chi_final))
                    logger.info(f"Chi (Method 1): {n_valid} valid estimates")
                except (ValueError, RuntimeError) as e:
                    logger.error(f"Chi epsilon error: {e}")

            # Step 6b: Chi from fit (Method 2)
            if compute_chi_fit:
                try:
                    l4_chi_fit_result = process_l4_chi_fit(
                        l3_chi,
                        spectrum_model=spectrum_model,
                        fit_method=fit_method,
                        f_AA=f_AA,
                        first_bin=chi_first_bin,
                        noise_subtraction=chi_noise_subtraction,
                        qc_criterion=chi_qc_criterion,
                        var_resolved_min=chi_var_resolved_min,
                        k_max_ratio_min=chi_k_max_ratio_min,
                    )
                    n_valid = np.sum(np.isfinite(l4_chi_fit_result.chi_final))
                    logger.info(f"Chi (Method 2): {n_valid} valid estimates")
                except (ValueError, RuntimeError) as e:
                    logger.error(f"Chi fit error: {e}")

    # Step 6c: Stratification + derived mixing quantities on the chi window
    # grid. N2/dTdz need only the CTD profile (no epsilon/chi) and K_T needs
    # only chi, so they are written whenever a chi result and temperature
    # exist; Gamma/K_rho additionally require shear epsilon. chi_primary is the
    # Method-1 result when present (chi-from-epsilon, the primary product) else
    # the Method-2 fit, so a Method-2-only run still gets these instead of
    # silently dropping the whole block (bug_003).
    chi_primary = l4_chi_eps if l4_chi_eps is not None else l4_chi_fit_result
    mixing_vars: dict[str, tuple[np.ndarray, dict]] | None = None
    if chi_primary is not None and chi_primary.n_spectra > 0 and l1.temp.size == l1.n_time:
        try:
            from odas_tpw.processing.mixing import (
                DEFAULT_SORT,
                kappa_summary,
                kappa_warning,
                mixing_coefficients,
                pair_nearest,
                sorted_stratification,
            )

            # Same salinity as chi viscosity (resolved once, above): measured
            # JAC C/T > user-supplied > 35 PSU.
            half_w = 0.5 * chi_diss_length / l1.fs_fast
            # The instrument's own slow samples, not L1's fast-grid
            # interpolation of them: an interpolated series has no sample
            # noise for the sort to resolve and counts each slow sample
            # fs_fast/fs_slow times in the standard errors (#284 H3).
            # sort_resolution "sample" keeps the fast grid, as before 2026-12.
            strat_t, strat_P, strat_T, strat_S = _stratification_inputs(
                l1, chi_salinity, sort_resolution
            )
            strat = sorted_stratification(
                chi_primary.time,
                half_w,
                strat_t,
                strat_P,
                strat_T,
                S=strat_S,
                sort=DEFAULT_SORT,
                resolution=sort_resolution,
            )
            n2_se_attr: dict[str, str] = {}
            dtdz_se_attr: dict[str, str] = {}
            if strat.dTdz_se_note:
                dtdz_se_attr["se_void"] = strat.dTdz_se_note
            if strat.N2_se_note:
                n2_se_attr["se_void"] = strat.N2_se_note
                if se_notes is not None:
                    if not se_notes:
                        logger.warning(
                            "%s: N2_se and/or dTdz_se are NaN (%s). %s%s",
                            p_path.name,
                            strat.N2_se_note,
                            "The significance gate passes nothing for them: K_T, Gamma "
                            "and K_rho are NaN."
                            if significance > 0
                            else "The significance gate is off, so the coefficients "
                            "are not gated.",
                            " sort_resolution: sample sorts the fast-grid interpolation "
                            "of the slow channels, as before 2026-12, and that grid "
                            "gives no standard errors; use it with significance: 0."
                            if sort_resolution == "sample"
                            else " The temperature sort had no noise to resolve and "
                            "ordered the raw samples.",
                        )
                    se_notes.append(strat.N2_se_note)
            # Does the salinity scramble the density order? Only defined for a
            # per-sample salinity: with a constant one the two orders coincide.
            kappa_attrs: dict[str, float] = {}
            if chi_salinity is not None and np.ndim(np.asarray(chi_salinity)) > 0:
                summ = kappa_summary(
                    strat.dTdz_rho,
                    strat.dTdz_T,
                    np.interp(chi_primary.time, l1.time, l1.pres, left=np.nan, right=np.nan),
                )
                if np.isfinite(summ.overall):
                    kappa_attrs["sort_kappa"] = summ.overall
                if np.isfinite(summ.worst_P):
                    kappa_attrs["sort_kappa_worst_band"] = summ.worst
                    kappa_attrs["sort_kappa_worst_band_P"] = summ.worst_P
                msg = kappa_warning(summ, "chi-window stratification", DEFAULT_SORT)
                if msg:
                    logger.warning(msg)
            # Pair epsilon from the nearest shear window when available; with no
            # shear epsilon K_T = chi/(2 dT/dz^2) stays valid while Gamma/K_rho
            # fall to NaN (bug_003). The else is defensive: run_pipeline returns
            # early when the shear L3 is empty (l4.n_spectra == l3.n_spectra),
            # so l4.n_spectra > 0 always holds here today — but mixing_coefficients
            # is kept robust to an all-NaN epsilon for reuse/future entry points.
            if l4.n_spectra > 0:
                eps_on_chi = pair_nearest(l4.time, l4.epsi_final, chi_primary.time)
            else:
                eps_on_chi = np.full(chi_primary.n_spectra, np.nan)
            # QC the per-probe chi before the mixing products (K_T/Gamma) so a
            # high-fom / poorly-resolved thermistor window cannot bias them. This
            # matches chi_primary.chi_final, which is now QC'd at the source with
            # the same criterion and thresholds (read back from chi_primary, so
            # the two cannot differ); the raw per-probe chi_primary.chi array is
            # what the L4_chi output carries for traceability.
            mix_criterion = chi_primary.qc_criterion or "k_max_ratio"
            mix_vr_min = (
                _CHI_VAR_RESOLVED_MIN
                if chi_primary.qc_var_resolved_min is None
                else chi_primary.qc_var_resolved_min
            )
            mix_kmr_min = (
                _CHI_K_MAX_RATIO_MIN
                if chi_primary.qc_k_max_ratio_min is None
                else chi_primary.qc_k_max_ratio_min
            )
            chi_for_mixing = _qc_chi_final(
                chi_primary.chi,
                chi_primary.fom,
                chi_primary.K_max_ratio,
                k_max_ratio_min=mix_kmr_min,
                var_resolved=chi_primary.var_resolved,
                criterion=mix_criterion,
                var_resolved_min=mix_vr_min,
            )
            gate_note = (
                " NaN also where no probe passed chi's spectral QC "
                f"(chi_qc_fallback=1): fom within a factor {_CHI_FOM_LIMIT:.4g} of 1 and "
                f"{qc_limit_text(mix_criterion, mix_vr_min, mix_kmr_min)} "
                f"(the {mix_criterion} criterion)."
            )
            # The coefficients need a gradient `significance` standard errors
            # from zero (#284 H3; 0 = no gate).
            mix = mixing_coefficients(
                eps_on_chi,
                chi_for_mixing,
                strat.N2,
                strat.dTdz,
                N2_se=strat.N2_se,
                dTdz_se=strat.dTdz_se,
                significance=significance,
            )
            sig_T = sig_N = ""
            if significance > 0:
                sig_T = f" or |dT/dz| < {significance:g} x dTdz_se"
                sig_N = f" or N2 < {significance:g} x N2_se"
            sig_attr = {"significance": float(significance)}
            res_attr = {"sort_resolution": sort_resolution}
            res_note = (
                " The sort orders a key averaged to the sensor's noise-limited "
                "vertical resolution."
                if sort_resolution == "noise"
                else " The sort orders the raw samples."
            )
            grid_note = (
                " From the instrument's slow-rate samples."
                if strat_t is not l1.time
                else " From the slow channels interpolated onto the fast grid"
                + (
                    ", as before 2026-12 (sort_resolution = sample)."
                    if sort_resolution == "sample"
                    else " (no slow series available)."
                )
            )
            if measured_sal:
                sal_note = "practical salinity from JAC_C/JAC_T/P (TEOS-10)"
            elif salinity is None:
                sal_note = (
                    "salinity assumed 35 PSU (none provided); N2 reflects "
                    "temperature stratification only"
                )
            else:
                sal_note = "salinity from user-provided values"
            mixing_vars = {
                "N2": (
                    strat.N2,
                    {
                        "units": "s-2",
                        "long_name": "buoyancy frequency squared (window scale)",
                        "comment": (
                            "TEOS-10 (gsw.Nsquared) between the shallow- and "
                            "deep-half means of each chi window after sorting "
                            "its parcels by conservative temperature; each keeps "
                            "its own salinity, so N2 is not forced positive "
                            f"(salinity noise makes some windows negative); {sal_note}."
                            f"{res_note}{grid_note}"
                        ),
                        **kappa_attrs,
                        **res_attr,
                        **n2_se_attr,
                    },
                ),
                "N2_se": (
                    strat.N2_se,
                    {
                        "units": "s-2",
                        "long_name": "standard error of N2 (one sigma)",
                        **res_attr,
                        **n2_se_attr,
                    },
                ),
                "dTdz_se": (
                    strat.dTdz_se,
                    {
                        "units": "K m-1",
                        "long_name": "standard error of dTdz (one sigma)",
                        **res_attr,
                        **dtdz_se_attr,
                    },
                ),
                "dTdz": (
                    strat.dTdz,
                    {
                        "units": "K m-1",
                        "long_name": "background temperature gradient (positive down)",
                        "comment": (
                            "Least-squares slope of the temperature-sorted "
                            "conservative temperature vs depth over each chi "
                            "window (along the trend of a fit over five "
                            "windows; as measured where that is unresolved)."
                            f"{res_note}{grid_note}"
                        ),
                        **res_attr,
                        **dtdz_se_attr,
                    },
                ),
                "K_T": (
                    mix.K_T,
                    {
                        "units": "m2 s-1",
                        "long_name": "Osborn-Cox eddy diffusivity of heat",
                        "comment": (
                            "K_T = chi / (2*(dT/dz)^2), Osborn & Cox (1972), "
                            "doi:10.1080/03091927208236085. NaN where "
                            f"|dT/dz| < 1e-4 K/m{sig_T} (well-mixed).{gate_note}"
                        ),
                        **sig_attr,
                    },
                ),
                "Gamma": (
                    mix.Gamma,
                    {
                        "units": "1",
                        "long_name": "mixing coefficient (measured)",
                        "comment": (
                            "Gamma = N2*chi / (2*epsilon*(dT/dz)^2), Oakey "
                            "(1982), doi:10.1175/1520-0485(1982)012<0256:DOTROD>"
                            "2.0.CO;2. epsilon paired from the nearest shear-"
                            f"probe window. NaN where N2 < 1e-9 s-2{sig_N} or "
                            f"|dT/dz| < 1e-4 K/m{sig_T}. Canonical value ~0.2.{gate_note}"
                        ),
                        **sig_attr,
                    },
                ),
                "K_rho": (
                    mix.K_rho,
                    {
                        "units": "m2 s-1",
                        "long_name": "Osborn diapycnal diffusivity (Gamma_0 = 0.2)",
                        "comment": (
                            "K_rho = 0.2*epsilon/N2, Osborn (1980), "
                            "doi:10.1175/1520-0485(1980)010<0083:EOTLRO>2.0.CO;2. "
                            "Compare with K_T: agreement implies the measured "
                            "Gamma is near the canonical 0.2. NaN where "
                            f"N2 < 1e-9 s-2{sig_N} or K_rho > 10 m2 s-1 (physically "
                            "implausible diffusivity: the unbounded near-floor-N2 "
                            "artifact, or contaminated near-surface windows where "
                            "epsilon is itself spurious). NOT gated by chi's "
                            "spectral QC: compare K_T with K_rho_K_T."
                        ),
                        **sig_attr,
                    },
                ),
                "K_rho_K_T": (
                    np.where(np.isfinite(mix.K_T), mix.K_rho, np.nan),
                    {
                        "units": "m2 s-1",
                        "long_name": "K_rho in the windows that carry a K_T",
                        "comment": (
                            "K_rho where K_T is finite, NaN elsewhere: the Osborn "
                            "diffusivity over the sample of windows K_T is built "
                            f"from, for a like-for-like comparison.{gate_note}"
                        ),
                        **sig_attr,
                    },
                ),
            }
            n_gamma = int(np.sum(np.isfinite(mix.Gamma)))
            logger.info(f"Mixing quantities: {n_gamma} valid Gamma estimates")
        except (ValueError, RuntimeError) as e:
            logger.error(f"Mixing quantities error: {e}")

    # Step 7: Depth binning
    binned_parts = []
    have_eps = l4.n_spectra > 0
    have_chi = chi_primary is not None and chi_primary.n_spectra > 0

    # Shared depth grid so eps and chi bin onto a bit-identical depth_bin coord:
    # independent per-array np.arange grids can differ by an ULP for a
    # non-binary-exact bin_size, and the join="outer" merge below would then
    # split one physical depth into two NaN-padded columns (M-16). With both
    # present, snap a single range from the union of pressures.
    shared_range: tuple[float, float] | None = None
    if have_eps and chi_primary is not None and have_chi:
        all_pres = np.concatenate(
            [np.asarray(l4.pres, dtype=float), np.asarray(chi_primary.pres, dtype=float)]
        )
        finite = all_pres[np.isfinite(all_pres)]
        if finite.size:
            shared_range = (
                float(np.floor(np.min(finite) / bin_size) * bin_size),
                float(np.ceil(np.max(finite) / bin_size) * bin_size),
            )

    if have_eps:
        eps_bin = bin_by_depth(
            l4.pres,
            {"epsilon": l4.epsi_final, "P_mean": l4.pres, "speed": l4.pspd_rel},
            bin_size=bin_size,
            pres_range=shared_range,
        )
        binned_parts.append(eps_bin)

    if chi_primary is not None and have_chi:
        chi_vals: dict[str, np.ndarray] = {"chi": chi_primary.chi_final}
        if mixing_vars is not None:
            chi_vals.update({name: arr for name, (arr, _a) in mixing_vars.items()})
        chi_bin = bin_by_depth(
            chi_primary.pres,
            chi_vals,
            bin_size=bin_size,
            pres_range=shared_range,
        )
        binned_parts.append(chi_bin)

    binned = None
    if binned_parts:
        binned = binned_parts[0]
        for extra in binned_parts[1:]:
            binned = binned.merge(extra, join="outer")
        binned.attrs["profile_number"] = prof_num
        binned.attrs["source_file"] = p_path.name
        binned.attrs["bin_size"] = bin_size
        # How the binned chi's noise was subtracted, by the L4 chi file's rule:
        # absent means clipped (the estimator before the key, issue #284).
        if chi_primary is not None and have_chi:
            noise_subtraction = getattr(chi_primary, "noise_subtraction", None)
            if noise_subtraction is not None and noise_subtraction != "clipped":
                binned.attrs["noise_subtraction"] = str(noise_subtraction)
            # The soft-QC gate behind the binned chi, K_T and Gamma, under the
            # L4 chi file's attribute names.
            binned.attrs.update(_chi_qc_attrs(chi_primary))

        stamp_provenance(binned.attrs, "binning (L5)", inherit=False)
        binned.to_netcdf(prof_dir / "L5_binned.nc")

    # Write per-level NetCDF
    time_ref = pf.start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
    v1_provenance = getattr(pf, "v1_provenance", None) or None
    _write_l4_epsilon(
        l4,
        l3,
        prof_dir / "L4_epsilon.nc",
        pf,
        temperature_source=temperature_source,
        temperature_qc=temperature_qc,
        provenance=v1_provenance,
        estimator=eps_conventions,
    )

    # Attach the mixing vars to whichever chi product they were computed on
    # (chi_primary): Method-1 when present, else the Method-2 fit (bug_003).
    if l4_chi_eps is not None:
        _write_l4_chi(
            l4_chi_eps,
            prof_dir / "L4_chi_epsilon.nc",
            time_ref,
            extra_vars=mixing_vars if chi_primary is l4_chi_eps else None,
            temperature_source=temperature_source,
            temperature_qc=temperature_qc,
            provenance=v1_provenance,
            # Method 1 takes kB from this epsilon: its conventions are part of
            # this product's lineage (the Method-2 fit uses no epsilon).
            epsilon_estimator=eps_conventions,
        )
    if l4_chi_fit_result is not None:
        _write_l4_chi(
            l4_chi_fit_result,
            prof_dir / "L4_chi_fit.nc",
            time_ref,
            extra_vars=mixing_vars if chi_primary is l4_chi_fit_result else None,
            temperature_source=temperature_source,
            temperature_qc=temperature_qc,
            provenance=v1_provenance,
        )

    return binned


def _write_l4_epsilon(
    l4: L4Data,
    l3: L3Data,
    path: Path,
    pf,
    temperature_source: str | None = None,
    temperature_qc: str | None = None,
    provenance: dict[str, str] | None = None,
    estimator: dict[str, Any] | None = None,
) -> None:
    """Write L4 epsilon to NetCDF.

    ``estimator`` is :func:`odas_tpw.scor160.l4.estimator_attrs`: the
    conventions the epsilon was estimated with (issue #284), the same
    attributes ``rsi-tpw eps`` and perturb write.
    """
    n_shear = l4.n_shear
    probe_names = [f"sh{i + 1}" for i in range(n_shear)]
    time_ref = pf.start_time.strftime("%Y-%m-%dT%H:%M:%SZ")

    ds = xr.Dataset(
        {
            "epsilon": (
                ["probe", "time"],
                l4.epsi,
                {
                    "units": "W kg-1",
                    "long_name": "TKE dissipation rate per shear probe",
                },
            ),
            "epsilon_final": (
                ["time"],
                l4.epsi_final,
                {
                    "units": "W kg-1",
                    "long_name": "TKE dissipation rate (best estimate)",
                },
            ),
            "fom": (
                ["probe", "time"],
                l4.fom,
                {
                    "units": "1",
                    "long_name": "figure of merit (observed/Nasmyth variance ratio)",
                    "comment": (
                        "Values near 1.0 indicate a good fit. NOT the MAD-based "
                        "ATOMIX/Rockland FM statistic; see the FM variable for that."
                    ),
                },
            ),
            "FM": (
                ["probe", "time"],
                l4.FM if l4.FM is not None else np.full_like(l4.fom, np.nan),
                {
                    "units": "1",
                    "long_name": "Lueck (2022) figure of merit",
                    "comment": (
                        "FM = MAD_ln / (T_M * sigma_ln) with sigma_ln = "
                        "sqrt(1.25 * N_eff**(-7/9)) and T_M = 0.8 + sqrt(1.56/N_s) "
                        "(Lueck 2022, doi:10.1175/JTECH-D-21-0051.1). A good fit "
                        "sits near its expected value ~0.7-0.8, NOT 0 (spectral "
                        "scatter floors this MAD statistic); ATOMIX recommends "
                        "rejecting FM > ~1.15."
                    ),
                },
            ),
            "mad": (
                ["probe", "time"],
                l4.mad,
                {
                    "units": "1",
                    "long_name": "mean absolute deviation ratio",
                },
            ),
            "kmax": (
                ["probe", "time"],
                l4.kmax,
                {
                    "units": "cpm",
                    "long_name": "upper integration wavenumber",
                },
            ),
            "var_resolved": (
                ["probe", "time"],
                l4.var_resolved,
                {
                    "units": "1",
                    "long_name": "fraction of variance resolved",
                },
            ),
            "sea_water_pressure": (
                ["time"],
                l4.pres,
                {
                    "units": "dbar",
                    "standard_name": "sea_water_pressure",
                    "long_name": "mean pressure per window",
                },
            ),
            "pspd_rel": (
                ["time"],
                l4.pspd_rel,
                {
                    "units": "m s-1",
                    "long_name": "profiling speed",
                },
            ),
        },
        coords={
            "probe": probe_names,
            "time": (
                ["time"],
                l4.time,
                {
                    "units": f"seconds since {time_ref}",
                    "standard_name": "time",
                    "calendar": "standard",
                },
            ),
        },
        attrs={
            "Conventions": "CF-1.13, ACDD-1.3",
            "source_file": str(pf.filepath.name),
        },
    )
    if temperature_source is not None:
        ds.attrs["temperature_source"] = temperature_source
    if temperature_qc is not None:
        ds.attrs["temperature_qc"] = temperature_qc
    if provenance:
        # Complete v1->v6 translation provenance (issue #141): the
        # setup-file md5 + sens source audit the sens^-2 epsilon scaling.
        ds.attrs.update({k: str(v) for k, v in provenance.items()})
    if estimator:
        ds.attrs.update(estimator)
    stamp_provenance(ds.attrs, "epsilon (L4)")
    ds.to_netcdf(path)


def _chi_qc_attrs(l4_chi: L4ChiData) -> dict[str, Any]:
    """The ``chi_spectral_qc_*`` attributes of the gate *l4_chi*'s chi_final used.

    The perturb products' names. Only the limit of the APPLIED resolution
    criterion is written. An object built without the record is
    ``K_max_ratio >= 0.5``, the only gate before 2026-12.
    """
    criterion = l4_chi.qc_criterion or "k_max_ratio"
    attrs: dict[str, Any] = {
        "chi_spectral_qc": "true",
        "chi_spectral_qc_fom_limit": float(
            _CHI_FOM_LIMIT if l4_chi.qc_fom_limit is None else l4_chi.qc_fom_limit
        ),
        "chi_spectral_qc_criterion": criterion,
    }
    if criterion == "var_resolved":
        attrs["chi_spectral_qc_var_resolved_min"] = float(
            _CHI_VAR_RESOLVED_MIN
            if l4_chi.qc_var_resolved_min is None
            else l4_chi.qc_var_resolved_min
        )
    else:
        attrs["chi_spectral_qc_K_max_ratio_min"] = float(
            _CHI_K_MAX_RATIO_MIN
            if l4_chi.qc_k_max_ratio_min is None
            else l4_chi.qc_k_max_ratio_min
        )
    return attrs


def _write_l4_chi(
    l4_chi: L4ChiData,
    path: Path,
    time_ref: str,
    extra_vars: dict[str, tuple[np.ndarray, dict]] | None = None,
    temperature_source: str | None = None,
    temperature_qc: str | None = None,
    provenance: dict[str, str] | None = None,
    epsilon_estimator: dict[str, Any] | None = None,
) -> None:
    """Write L4 chi to NetCDF.

    ``epsilon_estimator`` (Method 1 only) is the estimator conventions of the
    epsilon the chi was computed from, written under the same attribute names
    as on the epsilon product.

    ``extra_vars`` maps variable name -> (1-D array on the time dim,
    attrs dict); used for the derived mixing quantities (N2, dTdz, K_T,
    Gamma, K_rho).
    """
    n_gradt = l4_chi.n_gradt
    probe_names = [f"T{i + 1}" for i in range(n_gradt)]
    # The soft-QC gate chi_final was formed with, as the L4ChiData records it.
    qc_attrs = _chi_qc_attrs(l4_chi)
    qc_text = qc_limit_text(
        qc_attrs["chi_spectral_qc_criterion"],
        qc_attrs.get("chi_spectral_qc_var_resolved_min", _CHI_VAR_RESOLVED_MIN),
        qc_attrs.get("chi_spectral_qc_K_max_ratio_min", _CHI_K_MAX_RATIO_MIN),
    )

    ds = xr.Dataset(
        {
            "chi": (
                ["probe", "time"],
                l4_chi.chi,
                {
                    "units": "K2 s-1",
                    "long_name": "thermal variance dissipation rate per probe",
                },
            ),
            "chi_final": (
                ["time"],
                l4_chi.chi_final,
                {
                    "units": "K2 s-1",
                    "long_name": "thermal variance dissipation rate (best estimate)",
                },
            ),
            "chi_qc_fallback": (
                ["time"],
                (
                    np.zeros(l4_chi.n_spectra, dtype=np.int8)
                    if l4_chi.chi_qc_fallback is None
                    else l4_chi.chi_qc_fallback.astype(np.int8)
                ),
                {
                    "units": "1",
                    "long_name": "chi_final came from the soft-QC fallback",
                    "flag_values": np.array([0, 1], dtype=np.int8),
                    "flag_meanings": "at_least_one_probe_passed no_probe_passed",
                    "comment": (
                        "1 where NO probe passed the two-sided fom band with "
                        f"{qc_text} (the resolution criterion applied: global "
                        "attributes chi_spectral_qc_*), so chi_final is the "
                        "geometric mean of "
                        "probes that all failed spectral QC. The value is reported "
                        "(no window is lost) but it is EXCLUDED from K_T / Gamma / "
                        "K_rho by default: a mixing coefficient built from a chi "
                        "that failed every test is a finite number with no evidence "
                        "behind it. Before issue #180 F04 these windows were "
                        "indistinguishable from passing ones."
                    ),
                },
            ),
            "epsilon_T": (
                ["probe", "time"],
                l4_chi.epsilon_T,
                {
                    "units": "W kg-1",
                    "long_name": "TKE dissipation rate from chi",
                },
            ),
            "kB": (
                ["probe", "time"],
                l4_chi.kB,
                {
                    "units": "cpm",
                    "long_name": "Batchelor wavenumber",
                },
            ),
            "K_max": (
                ["probe", "time"],
                l4_chi.K_max,
                {
                    "units": "cpm",
                    "long_name": "upper integration wavenumber",
                },
            ),
            "fom": (
                ["probe", "time"],
                l4_chi.fom,
                {
                    "units": "1",
                    "long_name": "figure of merit",
                },
            ),
            "mad_shape": (
                ["probe", "time"],
                (
                    np.full_like(l4_chi.fom, np.nan)
                    if l4_chi.mad_shape is None
                    else l4_chi.mad_shape
                ),
                {
                    "units": "1",
                    "long_name": "spread of log10(observed/model) across the chi fit band",
                    "comment": (
                        "mean_k |r_k - median(r)| in dex, r_k = log10(observed/model), "
                        "over the bins and model fom uses. SHAPE, not level: a perfect "
                        "fit sits at the spectral-scatter floor, ~0.17 / 0.14 / 0.11 dex "
                        "for 9.5 / 13.3 / 19 degrees of freedom, not 0; evaluate it at "
                        "the window's own dof with odas_tpw.chi.chi.mad_shape_floor (a "
                        "shorter BBL window has fewer). See odas_tpw.chi.chi._shape_mad "
                        "and issue #191. Not a QC gate."
                    ),
                },
            ),
            "K_max_ratio": (
                ["probe", "time"],
                l4_chi.K_max_ratio,
                {
                    "units": "1",
                    "long_name": "K_max to Batchelor wavenumber ratio",
                },
            ),
            "var_resolved": (
                ["probe", "time"],
                (
                    np.full_like(l4_chi.fom, np.nan)
                    if l4_chi.var_resolved is None
                    else l4_chi.var_resolved
                ),
                {
                    "units": "1",
                    "long_name": "Batchelor gradient-spectrum variance-resolved fraction",
                    "comment": (
                        "Fraction of the model temperature-gradient (Batchelor/"
                        "Kraichnan) variance within the band [K_min, K_max] chi "
                        "integrated, relative to the full spectrum; NO FP07 |H|^2 "
                        "attenuation. The resolution criterion of the soft spectral "
                        "QC under Method 1 (var_resolved >= var_resolved_min). NOT "
                        "the L4_epsilon product's var_resolved, which is the Nasmyth "
                        "shear fraction."
                    ),
                },
            ),
            "var_resolved_sensor": (
                ["probe", "time"],
                (
                    np.full_like(l4_chi.fom, np.nan)
                    if l4_chi.var_resolved_sensor is None
                    else l4_chi.var_resolved_sensor
                ),
                {
                    "units": "1",
                    "long_name": "sensor-weighted resolved fraction of the gradient variance",
                    "comment": (
                        "Integral over the band [K_min, K_max] of the model gradient "
                        "spectrum times the FP07 |H|^2, divided by the model's "
                        "variance over all wavenumbers: the fraction of the true "
                        "gradient variance the sensor-attenuated, band-limited "
                        "measurement contains, and the reciprocal of the total "
                        "correction the estimate applied. var_resolved is the same "
                        "ratio without |H|^2. REPORTED, NOT GATED "
                        "(docs/chi_mathematics.md). NaN where the correction could "
                        "not be integrated."
                    ),
                },
            ),
            "sea_water_pressure": (
                ["time"],
                l4_chi.pres,
                {
                    "units": "dbar",
                    "standard_name": "sea_water_pressure",
                    "long_name": "mean pressure per window",
                },
            ),
            "pspd_rel": (
                ["time"],
                l4_chi.pspd_rel,
                {
                    "units": "m s-1",
                    "long_name": "profiling speed",
                },
            ),
        },
        coords={
            "probe": probe_names,
            "time": (
                ["time"],
                l4_chi.time,
                {
                    "units": f"seconds since {time_ref}",
                    "standard_name": "time",
                    "calendar": "standard",
                },
            ),
        },
        attrs={
            "Conventions": "CF-1.13, ACDD-1.3",
            "method": l4_chi.method,
        },
    )
    # The soft-QC gate behind chi_final (and K_T / Gamma).
    ds.attrs.update(qc_attrs)
    # The chi band's lowest FFT bin (issue #191), as chi_io records it: only a
    # value other than 1, so the attr's absence means bin 1.
    first_bin = getattr(l4_chi, "first_bin", None)
    if first_bin is not None and first_bin != 1:
        ds.attrs["first_bin"] = int(first_bin)
    # How the noise was subtracted (issue #284), as chi_io records it: only a
    # value other than "clipped", so the attr's absence means clipped.
    noise_subtraction = getattr(l4_chi, "noise_subtraction", None)
    if noise_subtraction is not None and noise_subtraction != "clipped":
        ds.attrs["noise_subtraction"] = str(noise_subtraction)
    if temperature_source is not None:
        ds.attrs["temperature_source"] = temperature_source
    if temperature_qc is not None:
        ds.attrs["temperature_qc"] = temperature_qc
    if provenance:
        # Complete v1->v6 translation provenance (issue #141).
        ds.attrs.update({k: str(v) for k, v in provenance.items()})
    if epsilon_estimator:
        ds.attrs.update(epsilon_estimator)
    if extra_vars:
        for name, (arr, attrs) in extra_vars.items():
            ds[name] = xr.DataArray(arr, dims=["time"], attrs=attrs)
    stamp_provenance(ds.attrs, "chi (L4)")
    ds.to_netcdf(path)
