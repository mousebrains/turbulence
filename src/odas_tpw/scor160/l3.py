"""L2 → L3: wavenumber spectra from cleaned time series.

Implements Sec. 3.3 of Lueck et al. (2024).

Steps:
  1. Divide each section into overlapping dissipation windows.
  2. Compute frequency spectra (Welch method, cosine window, 50% FFT overlap).
  3. Apply Goodman coherent-noise removal using vibration/accel signals.
  4. Correct the shear spectra for the L2 high-pass filter (Sec. 3.3.3).
  5. Convert frequency spectra to wavenumber spectra using mean segment speed.
  6. Record per-window pressure, temperature, speed, section number.
"""

from __future__ import annotations

import logging

import numpy as np

from odas_tpw.scor160.goodman import clean_shear_spec_batch
from odas_tpw.scor160.io import (
    BAD_DROPPED,
    BAD_INTERPOLATED,
    L1Data,
    L2Data,
    L3Data,
    L3Params,
)
from odas_tpw.scor160.l2 import hp_power_response
from odas_tpw.scor160.spectral import csd_matrix_batch

logger = logging.getLogger(__name__)

#: A high-pass correction above this at the first non-zero FFT bin is reported
#: (never capped).  The recommended cutoff, half that bin's frequency, gives
#: 1.5625; a cutoff AT the bin gives 4.  The per-segment detrend already
#: removes part of what a segment holds at that bin (about 15% of white noise,
#: more of a red spectrum), and the filter response is steep there, so a large
#: factor multiplies leakage rather than restoring signal.
HP_CORRECTION_WARN = 2.0

# Macoun & Lueck (2004) spatial response correction constants
MACOUN_LUECK_K_MAX = 150  # cpm — correction not applied above this wavenumber
MACOUN_LUECK_DENOM = 48  # cpm — denominator in correction formula

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_window_arrays(
    l2: L2Data,
    starts: np.ndarray,
    diss_length: int,
    n_shear: int,
    n_vib: int,
    do_goodman: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build (n_windows, diss_length, n_channels) arrays for shear and vib."""
    n_windows = len(starts)
    shear_windows = np.zeros((n_windows, diss_length, n_shear), dtype=np.float64)
    for w in range(n_windows):
        s = starts[w]
        shear_windows[w] = l2.shear[:, s : s + diss_length].T

    vib_windows = None
    if n_vib > 0 and do_goodman:
        vib_windows = np.zeros((n_windows, diss_length, n_vib), dtype=np.float64)
        for w in range(n_windows):
            s = starts[w]
            vib_windows[w] = l2.vib[:, s : s + diss_length].T

    return shear_windows, vib_windows


def hp_spectral_correction(F: np.ndarray, fs: float, f_hp: float) -> np.ndarray:
    """Factor that undoes the L2 high-pass in a shear frequency spectrum.

    Lueck et al. (2024, Sec. 3.3.3): "the spectra should be corrected for the
    first-order, high-pass filter applied both forwards and backwards at L2",
    by the inverse of its magnitude-squared response, ``[1 + (f_HP/f)^2]^2``
    (1.5625 at the first non-zero bin for the recommended ``f_HP`` of half
    that bin).  The response comes from :func:`scor160.l2.hp_power_response`,
    i.e. from the coefficients L2 filtered with.

    The zero-frequency bin is left alone (factor 1): the filter's response is
    0 there, the bin is not an estimate of the shear spectrum, and the
    estimators treat it separately.

    One factor serves the raw and the Goodman-cleaned spectra.  L2 runs the
    SAME filter over shear and vibration, so every term of the cleaned
    spectrum ``UU - UA AA^-1 AU`` carries ``|H_HP|^2`` exactly once (it
    cancels between ``UA``, ``AU`` and ``AA^-1``) and the coherent-noise
    removal is unchanged by correcting afterwards (the cleaned spectra then
    match the ATOMIX Faroe Bank reference to 1.000 at bins 1-5, with no
    scatter; docs/atomix_benchmark.md).  The vibration spectra need the same
    factor only if they are published, and L3Data does not carry them.
    """
    corr = np.ones(len(F))
    if f_hp > 0:
        pos = F > 0
        corr[pos] = 1.0 / hp_power_response(F[pos], fs, f_hp)
    return corr


def _apply_macoun_lueck(kcyc: np.ndarray) -> np.ndarray:
    """Macoun & Lueck (2004) spatial response correction for probe tip size."""
    ml_corr = np.ones(len(kcyc))
    ml_mask = kcyc <= MACOUN_LUECK_K_MAX
    ml_corr[ml_mask] = 1 + (kcyc[ml_mask] / MACOUN_LUECK_DENOM) ** 2
    return ml_corr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def section_groups(
    sec_id: float,
    sec_start: int,
    sec_end: int,
    diss_length: int,
    diss_step: int,
    *,
    anchor: str = "top",
    bbl_diss_length: int | None = None,
    bbl_step: int | None = None,
    bbl_extent: int | None = None,
) -> list[tuple[float, np.ndarray, int]]:
    """Window start indices for one section, as ``(sec_id, starts, diss_length)``.

    ``anchor="top"`` reproduces the historical layout exactly: the first window
    begins at ``sec_start`` and they march down on ``diss_step``, so the
    ``(sec_len - diss_length) % diss_step`` samples at the BOTTOM are discarded.
    For a profiler that crashes into the seabed that is precisely the bottom
    boundary layer: measured on SUNRISE 2022 Point Sur the deepest window's
    CENTRE sat a median 1.40 m above the deepest retained sample.

    ``anchor="bottom"`` instead pins the deepest window's lower edge to
    ``sec_end`` and marches UP, so the remainder lands at the top of the
    section -- where ``top_trim`` has already removed the contaminated water
    and what is left is well-resolved interior.

    ``bbl_*`` adds a near-bottom group of SHORTER dissipation windows, which is
    what buys vertical resolution in the boundary layer: a window's epsilon is
    attributed to its centre, so halving ``diss_length`` halves the distance
    from the seabed to the deepest estimate. Only ``diss_length`` may differ
    between groups -- ``fft_length`` is shared, because ``L3Data.sh_spec`` is
    ``(N_SHEAR, N_WAVENUMBER, N_SPECTRA)`` and a second FFT length would need a
    second, incompatible wavenumber axis. The price of a shorter window is DOF:
    at ``fft_length = 256`` a 1024-sample window averages 7 FFTs and a
    512-sample window only 3, so BBL spectra are noisier and their fits looser.
    That is a deliberate trade, not an oversight.
    """
    sec_len = sec_end - sec_start
    shortest = bbl_diss_length if (anchor == "bottom" and bbl_diss_length) else diss_length
    if sec_len < shortest:
        return []

    if anchor == "top":
        n = (sec_len - diss_length) // diss_step + 1
        if n < 1:
            return []
        return [(sec_id, sec_start + np.arange(n) * diss_step, diss_length)]

    if anchor != "bottom":
        raise ValueError(f"anchor must be 'top' or 'bottom', got {anchor!r}")

    groups: list[tuple[float, np.ndarray, int]] = []
    boundary = sec_end

    if bbl_diss_length and bbl_extent:
        step = bbl_step if bbl_step else max(bbl_diss_length // 2, 1)
        zone_top = max(sec_end - bbl_extent, sec_start)
        starts: list[int] = []
        s = sec_end - bbl_diss_length
        while s >= zone_top and s >= sec_start:
            starts.append(s)
            s -= step
        if starts:
            groups.append((sec_id, np.array(sorted(starts)), bbl_diss_length))
            # The normal windows sit entirely ABOVE the BBL zone, so no long
            # window straddles the boundary layer and the interior and reports
            # the average of the two as a single number.
            boundary = min(starts)

    starts_n: list[int] = []
    s = boundary - diss_length
    while s >= sec_start:
        starts_n.append(s)
        s -= diss_step
    if starts_n:
        groups.append((sec_id, np.array(sorted(starts_n)), diss_length))

    return groups


#: Backwards-compatible alias. The window layout is now shared with the chi
#: path (``chi/l3_chi.py``), so it is public; the private name predates that.
_section_groups = section_groups


def window_groups(
    section_number: np.ndarray, params: L3Params
) -> list[tuple[float, np.ndarray, int]]:
    """Every window group for every section, derived from *params*.

    The single place where an :class:`L3Params` becomes a window layout. Both
    L3 paths call it -- the shear path in this module and the chi path in
    ``chi/l3_chi.py`` -- because they are two pipelines that look like one, and
    the last time they each did their own layout the bottom anchor reached only
    the shear side: chi kept marching down from the top of every section, so a
    "bottom-up" product had bottom-anchored epsilon and top-down chi, with no
    chi at all in the bottom ~1.2 m.

    Returns ``(sec_id, starts, diss_length)`` per group. With ``bbl_diss_length``
    set a section yields TWO groups of different length, so callers must treat
    ``diss_length`` as per-group -- notably for anything derived from it, such
    as the number of averaged FFT segments and hence the spectral DOF.
    """
    diss_step = max(params.diss_length - params.overlap, 1)
    # Not clamped: a zero step falls back to half a BBL window in
    # section_groups, as process_l3 did before this helper existed.
    bbl_step = (
        params.bbl_diss_length - params.bbl_overlap
        if params.bbl_diss_length
        else None
    )
    sections = np.unique(section_number)
    sections = sections[sections > 0]
    groups: list[tuple[float, np.ndarray, int]] = []
    for sec_id in sections:
        idx = np.where(section_number == sec_id)[0]
        if len(idx) == 0:
            continue
        groups.extend(
            section_groups(
                sec_id,
                int(idx[0]),
                int(idx[-1]) + 1,
                params.diss_length,
                diss_step,
                anchor=params.anchor,
                bbl_diss_length=params.bbl_diss_length,
                bbl_step=bbl_step,
                bbl_extent=params.bbl_extent,
            )
        )
    return groups


def process_l3(l2: L2Data, l1: L1Data, params: L3Params) -> L3Data:
    """Compute L3 wavenumber spectra from L2 cleaned time series.

    Parameters
    ----------
    l2 : L2Data
        Level-2 cleaned time series (despiked, HP-filtered).
    l1 : L1Data
        Level-1 data (needed for pressure, temperature, fs_fast).
    params : L3Params
        Spectral parameters (fft_length, diss_length, overlap, etc.).

    Returns
    -------
    L3Data with wavenumber spectra per dissipation window.
    """
    fs = params.fs_fast
    nfft = params.fft_length
    # Window length and step are per-GROUP now (a BBL group is shorter) and
    # come from window_groups() below, with the rest of the layout.
    n_freq = nfft // 2 + 1

    n_shear = l2.shear.shape[0]
    n_vib = l2.vib.shape[0]

    # Collect windows from all sections
    all_times = []
    all_pres = []
    all_temp = []
    all_speed = []
    all_section = []
    all_sh_spec = []
    all_sh_spec_clean = []
    all_kcyc = []
    all_despike_frac = []
    all_despike_passes = []
    all_bad_frac = []
    all_interp_frac = []

    groups = window_groups(l2.section_number, params)

    # Once per call, not per window: say so when the high-pass correction is
    # large.  Nothing is capped or changed.
    if params.hp_correction and params.HP_cut > 0 and n_freq > 1:
        f1 = fs / nfft
        hp_first = float(hp_spectral_correction(np.array([0.0, f1]), fs, params.HP_cut)[1])
        if hp_first > HP_CORRECTION_WARN:
            logger.warning(
                "High-pass correction is x%.2f at the first non-zero FFT bin "
                "(%.3g Hz; HP_cut %.3g Hz, fft_length %d): the lowest bins are "
                "dominated by detrend leakage and filter transients, not by "
                "shear the correction can restore.  The recommended cutoff is "
                "half the first bin's frequency (x1.5625).  Nothing is capped.",
                hp_first,
                f1,
                params.HP_cut,
                nfft,
            )

    for sec_id, starts, diss_length_g in groups:
        n_windows = len(starts)
        if n_windows < 1:
            continue

        # Build windowed arrays: (n_windows, diss_length_g, n_channels)
        shear_windows, vib_windows = _build_window_arrays(
            l2,
            starts,
            diss_length_g,
            n_shear,
            n_vib,
            params.goodman,
        )

        # Compute raw frequency spectra (Welch method)
        # Returns: (n_windows, n_freq, n_shear, n_shear) — diagonal is auto-spectrum
        # Detrend convention per ODAS: parabolic when Goodman cleaning is
        # NOT applied (get_diss_odas.m:460 sets method='parabolic' in the
        # no-goodman branch); linear when it is (the raw spectra then come
        # from clean_shear_spec.m, which detrends linearly).
        goodman_active = vib_windows is not None and n_vib > 0
        Cxy, F, _, _ = csd_matrix_batch(
            shear_windows,
            None,
            nfft,
            fs,
            overlap=nfft // 2,
            detrend="linear" if goodman_active else "parabolic",
        )
        # Extract auto-spectra: diagonal elements
        # Cxy shape: (n_windows, n_freq, n_shear, n_shear)
        sh_freq_spec = np.real(np.diagonal(Cxy, axis1=2, axis2=3))  # (n_windows, n_freq, n_shear)

        # Goodman cleaning
        if vib_windows is not None and n_vib > 0:
            clean_UU, _ = clean_shear_spec_batch(
                vib_windows,
                shear_windows,
                nfft,
                fs,
            )
            # clean_UU: (n_windows, n_freq, n_shear, n_shear)
            sh_freq_spec_clean = np.real(
                np.diagonal(clean_UU, axis1=2, axis2=3)
            )  # (n_windows, n_freq, n_shear)
        else:
            sh_freq_spec_clean = sh_freq_spec.copy()

        # Undo the L2 high-pass (Lueck et al. 2024, Sec. 3.3.3), raw and
        # cleaned alike: see hp_spectral_correction.
        if params.hp_correction:
            hp_corr = hp_spectral_correction(F, fs, params.HP_cut)
            sh_freq_spec = sh_freq_spec * hp_corr[np.newaxis, :, np.newaxis]
            sh_freq_spec_clean = sh_freq_spec_clean * hp_corr[np.newaxis, :, np.newaxis]

        # Per-window mean values
        for w in range(n_windows):
            s = starts[w]
            e = s + diss_length_g
            center_idx = s + diss_length_g // 2

            all_times.append(l2.time[center_idx])
            all_pres.append(np.mean(l1.pres[s:e]))
            # Average only the finite temperature samples, so a window that
            # merely touches a NaN-ed hotel gap still carries a real
            # temperature; an all-NaN window records NaN (the L4 stage falls
            # back to 10 degC there, with a warning).
            if l1.temp.size > 0 and l1.temp.shape[0] == l1.n_time:
                _tmp_seg = l1.temp[s:e]
                _tmp_finite = np.isfinite(_tmp_seg)
                all_temp.append(
                    float(np.mean(_tmp_seg[_tmp_finite])) if _tmp_finite.any() else np.nan
                )
            else:
                all_temp.append(np.nan)
            # Average only the finite speed samples (a single NaN otherwise
            # NaN's the whole window's mean); an all-NaN window records NaN and
            # is floored at the wavenumber step below (#59).
            _spd_seg = l2.pspd_rel[s:e]
            _spd_finite = np.isfinite(_spd_seg)
            all_speed.append(
                float(np.mean(_spd_seg[_spd_finite])) if _spd_finite.any() else np.nan
            )
            all_section.append(sec_id)

            # Fraction of shear samples replaced by despiking in this
            # window (ATOMIX DESPIKE_FRACTION_SH; drives QC flag bit 2),
            # and this window's section pass count (PASS_COUNT_SH;
            # drives flag bit 8)
            if l2.despike_mask_sh.size > 0:
                all_despike_frac.append(l2.despike_mask_sh[:, s:e].mean(axis=1))
            else:
                all_despike_frac.append(np.full(n_shear, np.nan))
            sec_pos = np.where(l2.despike_section_ids == sec_id)[0]
            if l2.despike_passes_sh.size > 0 and len(sec_pos) == 1:
                all_despike_passes.append(l2.despike_passes_sh[:, sec_pos[0]])
            else:
                all_despike_passes.append(np.zeros(n_shear, dtype=np.int64))

            # Fractions of this window hit by RDL bad-buffer dropouts on a
            # channel this probe depends on (TN-051 s3.2), split by whether the
            # gap was short enough to interpolate. Indexed on l1 because the
            # mask shares l1's time base, exactly as l1.pres above.
            if l1.bad_mask_sh.shape == (n_shear, l1.n_time):
                seg = l1.bad_mask_sh[:, s:e]
                all_bad_frac.append((seg == BAD_DROPPED).mean(axis=1))
                all_interp_frac.append((seg == BAD_INTERPOLATED).mean(axis=1))
            else:
                all_bad_frac.append(np.zeros(n_shear))
                all_interp_frac.append(np.zeros(n_shear))

            # Convert frequency spectrum → wavenumber spectrum
            # k = f / W [cpm], Ψ(k) = Ψ(f) * W [variance/cpm]
            W = all_speed[-1]
            # nan_to_num before the floor: max(NaN, 0.05) stays NaN (NaN
            # comparisons are False), which would NaN the whole window's
            # wavenumber axis and silently drop its epsilon (#59).
            W = max(np.nan_to_num(W, nan=0.05), 0.05)  # min speed avoids infinities
            kcyc_w = F / W  # (n_freq,)
            all_kcyc.append(kcyc_w)

            # Frequency → wavenumber: multiply by W
            # Ψ(k) dk = Ψ(f) df, and k = f/W, dk = df/W
            # So Ψ(k) = Ψ(f) * W
            sh_k = sh_freq_spec[w] * W  # (n_freq, n_shear)
            sh_k_clean = sh_freq_spec_clean[w] * W

            # Macoun & Lueck (2004) spatial response correction
            ml_corr = _apply_macoun_lueck(kcyc_w)
            sh_k *= ml_corr[:, np.newaxis]
            sh_k_clean *= ml_corr[:, np.newaxis]

            all_sh_spec.append(sh_k)
            all_sh_spec_clean.append(sh_k_clean)

    if not all_times:
        # No valid windows
        return L3Data(
            time=np.array([]),
            pres=np.array([]),
            temp=np.array([]),
            pspd_rel=np.array([]),
            section_number=np.array([]),
            kcyc=np.zeros((n_freq, 0)),
            sh_spec=np.zeros((n_shear, n_freq, 0)),
            sh_spec_clean=np.zeros((n_shear, n_freq, 0)),
        )

    # Assemble arrays in ATOMIX format: (N_WAVENUMBER, N_SPECTRA) etc.
    time_out = np.array(all_times)
    pres_out = np.array(all_pres)
    temp_out = np.array(all_temp)
    speed_out = np.array(all_speed)
    section_out = np.array(all_section)

    # kcyc: (N_WAVENUMBER, N_SPECTRA)
    kcyc_out = np.column_stack(all_kcyc)  # (n_freq, n_spec)

    # sh_spec: list of (n_freq, n_shear) → (N_SHEAR, N_WAVENUMBER, N_SPECTRA)
    sh_spec_arr = np.stack(all_sh_spec, axis=-1)  # (n_freq, n_shear, n_spec)
    sh_spec_out = np.transpose(sh_spec_arr, (1, 0, 2))  # (n_shear, n_freq, n_spec)

    sh_spec_clean_arr = np.stack(all_sh_spec_clean, axis=-1)
    sh_spec_clean_out = np.transpose(sh_spec_clean_arr, (1, 0, 2))

    # (N_SHEAR, N_SPECTRA) despike fraction and pass count per window
    despike_frac_out = np.column_stack(all_despike_frac) if all_despike_frac else np.zeros((0, 0))
    despike_passes_out = (
        np.column_stack(all_despike_passes)
        if all_despike_passes
        else np.zeros((0, 0), dtype=np.int64)
    )

    bad_frac_out = np.column_stack(all_bad_frac) if all_bad_frac else np.zeros((0, 0))
    interp_frac_out = (
        np.column_stack(all_interp_frac) if all_interp_frac else np.zeros((0, 0))
    )

    return L3Data(
        time=time_out,
        pres=pres_out,
        temp=temp_out,
        pspd_rel=speed_out,
        section_number=section_out,
        kcyc=kcyc_out,
        sh_spec=sh_spec_out,
        sh_spec_clean=sh_spec_clean_out,
        despike_fraction=despike_frac_out,
        despike_passes=despike_passes_out,
        bad_fraction=bad_frac_out,
        interp_fraction=interp_frac_out,
    )
