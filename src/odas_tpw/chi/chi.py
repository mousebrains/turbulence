# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Chi (thermal variance dissipation rate) calculation.

Two methods:
1. Chi from known epsilon (shear probes) — Dillon & Caldwell 1980
2. Chi without epsilon (Batchelor spectrum fitting) — Ruddick et al. 2000;
   an iterative variant of the chi-constrained MLE of Peterson & Fer 2014
   (the iteration and the lower limit are this package's: see
   ``_iterative_fit``)

References
----------
Dillon, T.M. and D.R. Caldwell, 1980: The Batchelor spectrum and dissipation
    in the upper ocean. J. Geophys. Res., 85, 1910-1916.
Ruddick, B., A. Anis, and K. Thompson, 2000: Maximum likelihood spectral
    fitting: The Batchelor spectrum. J. Atmos. Oceanic Technol., 17, 1541-1555.
Peterson, A.K. and I. Fer, 2014: Dissipation measurements using temperature
    microstructure from an underwater glider. Methods in Oceanography, 10, 44-69.
"""

import functools
import warnings
from typing import NamedTuple

import numpy as np
from scipy.signal import butter, freqz

from odas_tpw.chi.batchelor import (
    KAPPA_T,
    Q_BATCHELOR,
    Q_KRAICHNAN,
    batchelor_grad,
    batchelor_kB,
    kraichnan_grad,
)


class ChiEpsilonResult(NamedTuple):
    """Result from Method 1: chi from known epsilon."""

    chi: float
    kB: float
    K_max: float
    spec_batch: np.ndarray
    fom: float
    K_max_ratio: float
    # Fraction of the model temperature-gradient variance resolved in
    # [K_min, K_max] (Batchelor V_f; see _batchelor_resolved_fraction). Feeds
    # the Lueck (2022) eq (18) L_hat*V_f^0.75 truncation in chiLnSigma. Trailing
    # default so failure-path constructions need not supply it. (#104 U4-F1.)
    var_resolved: float = np.nan
    # Spread of log10(observed/model) across the fom band [dex]: the SHAPE
    # diagnostic fom cannot be (see _shape_mad, issue #191). NaN wherever fom is.
    mad_shape: float = np.nan
    # Fraction of the true gradient variance the SENSOR-attenuated, band-limited
    # measurement contains: 1 / (the total correction the estimate applied).
    # Reported, never gated (see _sensor_resolved_fraction).
    var_resolved_sensor: float = np.nan


class ChiFitResult(NamedTuple):
    """Result from Methods 2 & 3: Batchelor spectrum fitting."""

    kB: float
    chi: float
    epsilon: float
    K_max: float
    spec_batch: np.ndarray
    fom: float
    K_max_ratio: float
    var_resolved: float = np.nan  # Batchelor V_f; see ChiEpsilonResult.
    mad_shape: float = np.nan  # shape statistic [dex]; see ChiEpsilonResult.
    var_resolved_sensor: float = np.nan  # 1 / total correction; see ChiEpsilonResult.


# ---------------------------------------------------------------------------
# Spectrum model dispatcher
# ---------------------------------------------------------------------------

# The variance-correction grid resolves the model spectrum by its OWN scale kB,
# not by K_max: a fixed point count spread over ~5*K_max leaves the steep
# Batchelor/Kraichnan peak near kB unresolved when kB << K_max (low-epsilon
# windows where K_max is pushed out near K_AA), biasing the correction by up to
# ~15%. Span 40*kB (the spectrum is negligible beyond that, so V_total is fully
# captured and the V_resolved mask can be clamped there) at ~2000 points per kB.
_K_SPAN_KB = 40  # grid extends to _K_SPAN_KB * kB
_PTS_PER_KB = 2000  # points per kB of span -> dK = kB / _PTS_PER_KB
_KB_COARSE = np.logspace(0, 4.5, 100)  # Coarse MLE grid: 1 to ~31623 cpm
_KB_COARSE_2D = _KB_COARSE[:, np.newaxis]  # (100, 1) for broadcasting


def _spectrum_func(model: str) -> tuple:
    """Return (grad_func, q_constant) for the named spectrum model."""
    if model == "batchelor":
        return batchelor_grad, Q_BATCHELOR
    elif model == "kraichnan":
        return kraichnan_grad, Q_KRAICHNAN
    else:
        raise ValueError(f"Unknown spectrum model: {model!r}")


def _variance_correction(
    kB: float,
    K_max: float,
    speed: float,
    tau0: float,
    _h2,
    grad_func,
    K_min: float = 0.0,
) -> float:
    """Compute V_total / V_resolved for the unresolved-variance correction.

    V_total is the model variance over all wavenumbers; V_resolved is the
    model variance within [K_min, K_max] *after* FP07 attenuation (|H|²),
    so the ratio simultaneously corrects for the unresolved band edges and
    for in-band sensor response.  The correction factor is independent of
    chi (linear scaling cancels in the ratio).  The grid resolution is set by
    kB (dK ~ kB/_PTS_PER_KB over [0, 40*kB]), giving <0.1% accuracy independent
    of how far K_max is pushed out — verified against a high-n reference for kB
    in [2, 400] including the K_min-masked iterative path.

    Returns correction factor, or NaN if integration fails.
    """
    # Tightened guard: kB=+inf passes ``kB > 0`` but makes K_fine all-inf, and
    # the inf-inf subtract in np.trapezoid leaks a RuntimeWarning (audit nit).
    if not (0 < kB < np.inf):
        return np.nan
    # Fixed dK ~ kB/_PTS_PER_KB so the peak near kB is always resolved; span
    # 40*kB so the model variance is fully captured.
    K_upper = _K_SPAN_KB * kB
    n = _K_SPAN_KB * _PTS_PER_KB
    K_fine = np.arange(1, n + 1, dtype=np.float64) * (K_upper / n)
    spec_fine = grad_func(K_fine, kB, 1.0)  # chi=1.0 (cancels in ratio)

    V_total = np.trapezoid(spec_fine, K_fine)
    if V_total <= 0:
        return np.nan

    F_fine = K_fine * speed
    H2_fine = _h2(F_fine, tau0)
    # Clamp the mask to the grid: past 40*kB the model spectrum is ~0, so a
    # larger K_max contributes nothing to V_resolved.
    mask = (K_fine >= K_min) & (K_fine <= min(K_max, K_upper))
    if not np.any(mask):
        return np.nan
    V_resolved = np.trapezoid(spec_fine[mask] * H2_fine[mask], K_fine[mask])

    if V_resolved <= 0:
        return np.nan
    return float(V_total / V_resolved)


def _batchelor_resolved_fraction(
    kB: float,
    K_max: float,
    grad_func,
    K_min: float = 0.0,
) -> float:
    """Fraction of the model temperature-gradient variance resolved in [K_min, K_max].

    The chi-side analog of the shear/Nasmyth ``_variance_resolved_fraction``
    (``scor160.l4``, Lueck 2022 Part 1 eq (17)):
    ``V_f = integral_{K_min}^{K_max} S(k) dk / integral_0^inf S(k) dk`` for the
    model (Batchelor/Kraichnan) temperature-gradient spectrum ``S``.

    Unlike :func:`_variance_correction` this does **not** apply the FP07 ``|H|²``
    attenuation: it is the pure spectral band-truncation fraction, analogous to
    the shear V_f (which is likewise a band fraction of the universal Nasmyth
    spectrum, with no sensor response). It feeds the Lueck 2022 Part 1 eq (18)
    degrees-of-freedom reduction ``L_hat_f = L_hat * V_f**0.75`` used to widen
    ``chiLnSigma`` when the Batchelor spectrum is truncated at ``K_max``.
    Including ``|H|²`` here would double-count the sensor response that the chi
    amplitude correction (``_variance_correction``'s ``V_total/V_resolved``)
    already undoes. (#104 U4-F1 chi-side follow-up.)

    One difference from the shear V_f: this uses the *same* ``[K_min, K_max]``
    band as the chi amplitude correction (band-consistent, so the two are not
    double-counted), whereas the shear ``_variance_resolved_fraction`` integrates
    ``[0, K_upper]`` with no low-k bound. Because the chi fit band starts at
    ``K_min ~ 0.044*kB``, a few percent of the gradient variance sits below
    ``K_min``, so this V_f is ~0.97 (not 1.0) even for a window fully resolved at
    the top — chiLnSigma therefore gets a small non-zero widening the epsilon
    path never applies.

    Shares the kB-scaled integration grid of :func:`_variance_correction`
    (span ``_K_SPAN_KB*kB`` at ``_PTS_PER_KB`` points per kB) so ``V_total`` is
    fully captured regardless of how far ``K_max`` is pushed out. Returns the
    fraction clipped to ``[0, 1]``, or ``NaN`` if the model variance cannot be
    integrated (non-finite ``kB`` etc.).
    """
    if not (0 < kB < np.inf):
        return np.nan
    K_upper = _K_SPAN_KB * kB
    n = _K_SPAN_KB * _PTS_PER_KB
    K_fine = np.arange(1, n + 1, dtype=np.float64) * (K_upper / n)
    spec_fine = grad_func(K_fine, kB, 1.0)  # chi=1.0 cancels in the ratio
    V_total = np.trapezoid(spec_fine, K_fine)
    if not (V_total > 0):
        return np.nan
    # Same band the correction uses: [K_min, min(K_max, K_upper)], but without |H|².
    mask = (K_fine >= K_min) & (K_fine <= min(K_max, K_upper))
    if not np.any(mask):
        return np.nan
    V_resolved = np.trapezoid(spec_fine[mask], K_fine[mask])
    return float(np.clip(V_resolved / V_total, 0.0, 1.0))


def _sensor_resolved_fraction(correction: float, chi: float | None = None) -> float:
    """Sensor-weighted resolved fraction ``V_s`` from the correction an estimate applied.

    :func:`_variance_correction` returns ``V_total / V_resolved`` with
    ``V_resolved = integral_{K_min}^{K_max} B(k) |H(k)|^2 dk`` (the model
    spectrum ``B`` after FP07 attenuation, inside the band) and
    ``V_total = integral_0^inf B(k) dk``. Its reciprocal,

        ``V_s = integral_band B |H|^2 dk / integral_0^inf B dk``,

    is therefore the fraction of the true temperature-gradient variance that the
    sensor-attenuated, band-limited measurement contains, and ``1 / V_s`` is the
    whole factor by which the estimate multiplied the measured variance. With a
    flat response (``|H|^2 = 1``) it equals :func:`_batchelor_resolved_fraction`
    (``V_k``, the product's ``var_resolved``); otherwise ``V_s <= V_k`` and
    ``V_k / V_s`` is the FP07 part of the correction.

    Stored as ``var_resolved_sensor``. It is REPORTED, not gated: on the
    instruments studied it never reached 0.7 (medians 0.27 on a VMP, 0.52-0.56
    on a glider), and a time-constant error biases
    chi by about the same factor at every ``V_s`` (docs/chi_mathematics.md,
    "What the resolution criterion selects").

    NaN where the correction was not integrable (the estimate then applied none)
    or is not a positive finite number, and, when the estimate's *chi* is
    passed, wherever that is not finite: a window with no chi has no fraction
    of a chi to describe. (``var_resolved`` is NOT blanked there: it is the
    band's property at the estimate's kB, and stays what it was before
    ``var_resolved_sensor`` existed.)

    Under the clipped iterative fit the number is the correction of the band
    the returned chi came from: the final band's, or, where the final band
    holds fewer than three bins or no positive variance and chi is carried
    from the last refinement, that refinement's. ``var_resolved`` is always
    the final band's there, so the two can describe different bands in such a
    window (clipped reproduces earlier products; signed has one band).
    """
    if chi is not None and not np.isfinite(chi):
        return np.nan
    if not (np.isfinite(correction) and correction > 0):
        return np.nan
    return float(1.0 / correction)


def _shape_mad(spec_obs: np.ndarray, spec_model: np.ndarray, min_points: int = 3) -> float:
    """Spread of ``log10(observed / model)`` across the fit band [dex].

    ``mad_shape = mean_k |r_k - median(r)|`` with ``r_k = log10(obs_k / model_k)``,
    where ``model`` is the same attenuated model the figure of merit uses
    (Batchelor/Kraichnan x FP07 ``|H|^2`` + noise) and the bins are the same
    bins ``fom`` integrates over.

    ``fom`` is an INTEGRATED variance ratio, so a mid-band deficit cancels
    against excesses at the band ends: on CASPER-West a model wrong by ~2x
    bin-by-bin scored fom = 1.001 (issue #191). This is the per-bin view that
    cannot cancel.

    It is the epsilon side's ``mad`` (``scor160.l4``: ``mean |log10(obs/Nasmyth)|``)
    with one change: the deviation is taken about the window's own MEDIAN log
    ratio instead of about 0. The median minimizes a mean absolute deviation,
    so this is the epsilon-style ``mad`` after the best constant rescaling of
    the model -- the part of the misfit that no choice of level can remove. It
    is therefore a diagnostic of SHAPE, not of level (level is ``fom``'s job).
    Centering also absorbs the bias of a log spectral estimate: a chi-squared
    estimate with ``d`` degrees of freedom has its median, and the mean of its
    log, BELOW its mean (``E[ln X] = psi(d/2) - ln(d/2)``), which about 0 would
    read as misfit.

    A perfect model does not give 0. Spectral scatter alone floors it at the
    mean absolute deviation of ``log10(chi2_d / d)`` about its median
    (:func:`mad_shape_floor`): 0.214, 0.166, 0.138, 0.115 dex for d = 6, 9.5,
    13.3, 19. ``d`` is the window's OWN spectral DOF -- a BBL window averages
    fewer FFT segments than the file's ``dof_spec`` attribute assumes, so its
    floor is higher. Adjacent Welch bins are correlated, which leaves that
    expectation alone but widens the scatter of the statistic between windows.
    With few bins it reads low (one term of ``|r - median|`` is always 0 for
    odd n).

    Bins with a non-finite or non-positive ratio are dropped (the epsilon
    ``mad`` likewise drops ``ratio <= 0``); fewer than *min_points* usable bins,
    the same 3-bin floor ``fom`` requires, returns NaN. A diagnostic only:
    nothing gates on it.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.asarray(spec_obs, dtype=np.float64) / np.asarray(spec_model, dtype=np.float64)
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if ratio.size < min_points:
        return np.nan
    r = np.log10(ratio)
    return float(np.mean(np.abs(r - np.median(r))))


def mad_shape_floor(dof: float) -> float:
    """``mad_shape`` of a PERFECT model with ``dof`` spectral degrees of freedom [dex].

    ``E|log10(X) - median(log10 X)|`` for ``X ~ chi2_dof / dof``: what chi-squared
    scatter alone gives in a band of many bins. Evaluate it at the window's own
    DOF, ``1.9 * (n_segments - n_v)`` (``n_v`` = vibration signals Goodman
    removed). A chi product's ``dof_spec`` attribute is that value for its
    ``diss_length``; near-bed windows laid out with ``bbl_diss_length`` average
    fewer segments, so their floor is higher than ``mad_shape_floor(dof_spec)``.
    """
    from scipy import integrate, stats

    if not (dof > 0 and np.isfinite(dof)):
        return np.nan
    dist = stats.chi2(dof, scale=1.0 / dof)
    med = float(dist.median())
    m = np.log10(med)

    def integrand(x: float) -> float:
        return abs(np.log10(x) - m) * float(dist.pdf(x))

    lo = integrate.quad(integrand, 0.0, med, limit=200)[0]
    hi = integrate.quad(integrand, med, np.inf, limit=200)[0]
    return float(lo + hi)


# ---------------------------------------------------------------------------
# Shared wavenumber masking helper
# ---------------------------------------------------------------------------

# The lowest FFT bin any chi estimate uses, counting DC as bin 0 (issue #191
# step 2). Every FFT segment is LINEARLY detrended, and a straight line is not
# orthogonal to bin 1's one-cycle sinusoid, so the detrend removes part of bin
# 1's own variance while leakage from its neighbors adds some back: bin 1 reads
# the local spectral SLOPE as much as the level. Through csd_matrix_batch (fft
# 512, long records) it reads ln -0.33 on a flat spectrum, +0.22 on one rising
# as k and -0.59 on one falling as 1/k. At real window geometry with the
# low-wavenumber variance real spectra carry, it is low by a median ln 0.36 /
# 0.38 / 0.31 (fft_length 256 / 512 / 1024) with bins 2-8 within 3%; with
# Kraichnan + noise alone, 2-5% low. So bin 1 does not estimate the spectrum at
# its own wavenumber. ``chi.first_bin: 1`` restores the earlier band (bin 1 and
# up) to reproduce a product made before the change.
FIRST_BIN = 2


def validate_first_bin(value: object, where: str = "chi.first_bin") -> int:
    """*value* as the lowest FFT bin chi may use (an int >= 1), or ValueError.

    Bin 0 is DC and never usable. A bool is refused although Python counts it
    as an int (``True`` would silently mean bin 1), and so is a float, even a
    whole one: a bin is an index.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{where}: must be an integer FFT bin >= 1, got {value!r}")
    if value < 1:
        raise ValueError(
            f"{where}: must be >= 1 (bin 0 is DC, which chi never uses), got {value}"
        )
    return int(value)


# The fewest bins any chi path can work with (Method 1's band, fom, the detection
# gate); Method 2 needs 6.
_MIN_BAND_BINS = 3


def check_first_bin_fits(first_bin: int, n_freq: int, where: str = "chi.first_bin") -> None:
    """ValueError when *first_bin* leaves fewer than 3 bins up to Nyquist.

    *n_freq* is the one-sided grid's length, ``fft_length // 2 + 1`` (DC and
    Nyquist included). Such a value would make every window NaN; refusing it
    names the cause instead of a non-detection warning per window. Whether
    enough bins remain below the anti-alias limit depends on the speed, so that
    is reported per window (:func:`_first_bin_starves`).
    """
    left = int(n_freq) - int(first_bin)
    if left < _MIN_BAND_BINS:
        raise ValueError(
            f"{where} = {first_bin} leaves {max(left, 0)} FFT bin(s) up to Nyquist at "
            f"fft_length {2 * (int(n_freq) - 1)}; chi needs at least {_MIN_BAND_BINS}"
        )


def _first_bin_starves(K: np.ndarray, K_AA: float, first_bin: int, need: int) -> str | None:
    """Why a window has too few bins, when *first_bin* is the reason; else None.

    Fewer than *need* bins lie from bin *first_bin* up to ``K_AA`` while bin 1
    and up would give enough. The window is NaN either way; this only makes the
    warning name the cause. ``None`` when bin 1 and up would be too few as well
    (the anti-alias limit's doing) and always at ``first_bin = 1``, so those
    paths warn exactly as before.
    """
    if first_bin <= 1:
        return None
    in_aa = K <= K_AA
    n = int(np.sum(_usable_bins(K, first_bin) & in_aa))
    if n >= need:
        return None
    n1 = int(np.sum((K > 0) & in_aa))
    if n1 < need:
        return None
    return (
        f"only {n} FFT bin(s) from first_bin = {first_bin} up to K_AA = {K_AA:.3g} cpm "
        f"({n1} from bin 1); chi needs {need}, so it is NaN"
    )


def _usable_bins(K: np.ndarray, first_bin: int = FIRST_BIN) -> np.ndarray:
    """Bins a chi estimate may use: positive wavenumber, at or above bin *first_bin*.

    DC (``K <= 0``) is never usable, and of the positive-wavenumber bins the
    lowest ``first_bin - 1`` are dropped. On the production grid (``K[0]`` = DC,
    ``K[i]`` = bin ``i``) that is exactly ``index >= first_bin``; a caller whose
    grid starts at bin 1 loses the same bins. *K* is monotone increasing, as
    every FFT grid is. ``first_bin = 1`` is ``K > 0``, the band before
    :data:`FIRST_BIN` existed.
    """
    usable = np.asarray(K) > 0
    if first_bin > 1:
        usable[np.flatnonzero(usable)[: first_bin - 1]] = False
    return usable


def _band_slice(valid: np.ndarray) -> slice:
    """The CONTIGUOUS index band spanned by a selection mask.

    ``_valid_wavenumber_mask`` returns a possibly non-contiguous mask, and
    ``np.trapezoid(y[mask], K[mask])`` integrates the SUBSET GRID: every excluded
    interval is bridged with a straight line between its neighbors, so
    unobserved area is counted as measured. Three isolated excess bins at
    k = 1, 80, 160 integrate to 53x their true area on the original grid; on the
    repo's own VMP corpus (29 files, 2944 probe-windows) 28.8% of selected bands
    have an interior hole, 5.50% of windows were inflated by more than 5% and
    1.19% by more than 50%, worst case 3.79x (issue #180 F03).

    Integrating over ``[first, last]`` on the ORIGINAL grid keeps the true bin
    weights, and it is also what the rest of the estimator already assumes:
    ``_variance_correction`` and ``_batchelor_resolved_fraction`` both treat
    ``[K_min, K_max]`` as a CONTINUOUS interval, so a subset-grid integral
    contradicts its own correction factor. Sub-threshold bins inside the band
    contribute their own (small, noise-clipped) excess rather than a bridge.
    """
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return slice(0, 0)
    return slice(int(idx[0]), int(idx[-1]) + 1)


def _valid_wavenumber_mask(
    spec_obs: np.ndarray,
    noise: np.ndarray,
    K: np.ndarray,
    K_AA: float,
    min_points: int = 3,
    first_bin: int = FIRST_BIN,
) -> np.ndarray:
    """Build a boolean mask for valid wavenumber points.

    Selects points where the observed spectrum exceeds 2x noise, at or above
    FFT bin *first_bin* (:func:`_usable_bins`), and K <= K_AA.  Falls back to
    every usable bin with K <= K_AA if too few points pass the noise criterion.

    Parameters
    ----------
    spec_obs : ndarray
        Observed spectrum.
    noise : ndarray
        Noise floor spectrum (same units as spec_obs).
    K : ndarray
        Wavenumber vector [cpm].
    K_AA : float
        Anti-aliasing wavenumber limit [cpm].
    min_points : int
        Minimum valid points required.
    first_bin : int
        Lowest FFT bin used, DC = bin 0 (:data:`FIRST_BIN`).

    Returns
    -------
    mask : ndarray of bool
    """
    above_noise = spec_obs > 2 * noise
    usable = _usable_bins(K, first_bin) & (K <= K_AA)
    mask = above_noise & usable
    if np.sum(mask) < min_points:
        mask = usable
    return mask


# How the chi amplitude is taken from a window's spectrum (issue #284 H1).
#
# "clipped" is the estimator before the key existed: the band is the span of
# the bins of THIS window that exceed 2x the noise model, and the noise is
# subtracted bin by bin with negative differences set to zero. Both choices
# select on the window's own upward fluctuations, so the estimate is biased
# high wherever noise matters: on model-consistent spectra with 9.5 degrees of
# freedom the mean of chi_hat/chi is 1.15-1.5 at chi = 1e-10 K^2/s and 1.8-2.7
# at 3e-11 on a glider (Method 2, 0.4 m/s), 1.05-1.12 at 1e-10 on a VMP
# (Method 1, 0.7 m/s). The clip is about half of it and the band the rest.
#
# "signed" subtracts the noise with its sign and integrates over a band set by
# the MODEL (:func:`_signed_amplitude`), so no bin enters or leaves the
# estimate because it fluctuated. ``chi.noise_subtraction: clipped`` reproduces
# a product made before the change.
NOISE_SUBTRACTION = "signed"
NOISE_SUBTRACTIONS = ("signed", "clipped")


def validate_noise_subtraction(value: object, where: str = "chi.noise_subtraction") -> str:
    """*value* as a chi noise-subtraction convention, or ValueError."""
    if not isinstance(value, str) or value not in NOISE_SUBTRACTIONS:
        raise ValueError(
            f"{where}: must be one of {', '.join(NOISE_SUBTRACTIONS)}, got {value!r}"
        )
    return value


# The signed band ends at the last bin where the model signal is at least this
# fraction of the noise model. Bias does not depend on it (0.1 to 1 all read
# 1.00 on model-consistent spectra); it sets the variance and how much of the
# spectrum is measured instead of modeled. 0.25 is within 2% of the smallest rms
# error of any edge tried at every chi and epsilon (VMP and glider geometry), and
# a noise model wrong by x% moves chi by about 0.65x% at chi = 1e-11 K^2/s and
# 0.2x% at 1e-10 (glider, epsilon 1e-8; half that at 1e-9). An edge at 1 (the
# clipped estimator's "observed > 2x noise", in expectation) stops lower, at
# K_max/kB below 0.5 for many weak windows, with no gain in accuracy. Even at
# 0.25 the band's K_max/kB is a function of chi relative to epsilon, so the
# K_max_ratio >= 0.5 gate on K_T/Gamma cuts on chi (docs/chi_mathematics.md,
# "What the K_max_ratio floor selects"). tests/test_chi_noise_floor.py pins it.
_BAND_SIGNAL_TO_NOISE = 0.25


class _Amplitude(NamedTuple):
    """Result of :func:`_signed_amplitude`."""

    chi: float  # signed chi estimate [K^2/s]; <= 0 is possible, NaN if not computable
    hi: int  # index of the band's last bin (the band is K[lo] .. K[hi]); -1 if none
    correction: float  # V_total / V_resolved over that band (NaN if not integrable)


def _signed_amplitude(
    spec_obs: np.ndarray,
    noise_K: np.ndarray,
    K: np.ndarray,
    H2: np.ndarray,
    kB: float,
    lo: int,
    top: int,
    speed: float,
    tau0: float,
    _h2,
    grad_func,
    kappa_T: float,
    min_bins: int = 3,
) -> _Amplitude:
    """Signed chi amplitude at a given kB, over a band the MODEL chooses (#284 H1).

    ``chi = 6 kappa_T * integral_{K[lo]}^{K[hi]} (Phi_obs - Phi_noise) dk * V_total/V_resolved``

    with the noise subtracted WITH ITS SIGN (a bin below the noise model
    contributes a negative area), so the integral is unbiased for the in-band
    signal variance whatever the signal-to-noise ratio, and its mean is 0 for a
    window of noise. The result can therefore be zero or negative.

    The band starts at bin *lo* and ends at the last bin, no higher than *top*,
    where the MODEL signal ``chi_0 * B(k) * |H|^2`` is at least
    :data:`_BAND_SIGNAL_TO_NOISE` (0.25) of the noise model, instead of the
    last bin of this window that happened to fluctuate above 2x noise. It never
    has fewer than *min_bins* bins.

    ``chi_0`` is the minimum-variance linear (matched-filter) amplitude over
    all of ``lo..top``: weights ``B_i / (chi_0 B_i + N_i)^2``, started from the
    noise-only weights ``B_i / N_i^2`` and re-weighted twice (negative values
    count as 0 in the weights). Choosing the band from THAT statistic is what
    keeps the selection from biasing the result: an efficient estimator is
    uncorrelated with the difference between itself and any other unbiased
    estimator, so to first order the band integral's error does not depend on
    which band chi_0 picked. Near the noise floor the weights do not depend on
    the data at all. (A band iterated to a fixed point on its own integral read
    5-10% low in the weakest cells of a 300-draw trial, 2-3 standard errors.)

    ``chi_0`` only sets the band edge. The reported amplitude is the variance
    integral, which needs the model for nothing but the unresolved part.

    Returns ``chi = NaN, hi = -1`` when fewer than *min_bins* bins lie in
    ``lo..top`` or the model is not usable there.
    """
    lo = int(lo)
    top = int(top)
    if top - lo + 1 < min_bins or not (0 < kB < np.inf):
        return _Amplitude(np.nan, -1, np.nan)
    sl = slice(lo, top + 1)
    B = grad_func(K[sl], kB, 1.0) * H2[sl]
    N = noise_K[sl]
    x = spec_obs[sl] - N
    ok = np.isfinite(x) & np.isfinite(B) & (B > 0) & np.isfinite(N) & (N > 0)
    if not np.any(ok):
        return _Amplitude(np.nan, -1, np.nan)
    Bk, Nk, xk = B[ok], N[ok], x[ok]
    chi0 = 0.0
    for _ in range(3):
        w = Bk / (chi0 * Bk + Nk) ** 2
        den = float(np.sum(w * Bk))
        if not (den > 0 and np.isfinite(den)):
            return _Amplitude(np.nan, -1, np.nan)
        chi0 = max(float(np.sum(w * xk) / den), 0.0)
    signal_bins = np.flatnonzero(ok & (chi0 * B >= _BAND_SIGNAL_TO_NOISE * N))
    last = int(signal_bins[-1]) if signal_bins.size else 0
    hi = lo + max(last, min_bins - 1)
    band = slice(lo, hi + 1)
    K_band = K[band]
    correction = _variance_correction(
        kB, float(K_band[-1]), speed, tau0, _h2, grad_func, K_min=float(K_band[0])
    )
    var = float(np.trapezoid(spec_obs[band] - noise_K[band], K_band))
    chi = 6.0 * kappa_T * var * (correction if np.isfinite(correction) else 1.0)
    return _Amplitude(chi, hi, correction)


_SIGNED_NONPOSITIVE = (
    "Noise-subtracted variance <= 0 in a window that passed the detection gate; "
    "chi is NaN (signed estimate, not a clipped positive number)"
)


# Window-level detection floor. A FIXED "3 bins above 2x noise" ignores how many
# bins were searched and how tight each one is: with 7 overlapping FFTs the
# per-bin chi^2 scatter alone puts several hundred bins over 2x the mean, so
# 554/1000 pure-noise windows produced a finite chi -- 393 of them inside the
# two-sided FOM band, which cannot catch it because the model amplitude is
# fitted to the same observations (issue #180 F03). These scale the floor with
# the searched bandwidth and the window's own degrees of freedom.
#
# HONEST LIMIT: Welch bins from 50%-overlapped segments are CORRELATED, so the
# binomial tail below understates the true spread of the null count. The
# inflation factor is a deliberate allowance for that, not a derivation, and the
# achieved false-positive rate is MEASURED by a Monte-Carlo regression rather
# than asserted. This is a calibrated floor, not the full window-level null test
# the review asks for.
_DETECT_Z = 3.0  # one-sided normal margin on the null count
_DETECT_CORR_INFLATION = 2.0  # variance allowance for overlapped-Welch correlation


def detection_floor(n_bins: int, dof: float, min_points: int = 3) -> int:
    """Bins that must clear 2x noise before a window counts as a detection.

    ``dof`` is the spectral degrees of freedom per bin (this package's
    convention: ``1.9 * (num_ffts - n_vib_removed)``).  ``dof <= 0`` means
    "unknown" and returns ``min_points`` — exactly the pre-#180 behaviour, so an
    older product or a direct call is never made stricter by accident.
    """
    if not (dof and dof > 0) or n_bins <= 0:
        return min_points
    from scipy.stats import chi2

    p = float(chi2.sf(2.0 * dof, dof))  # P(bin > 2x its mean) under noise only
    mu = n_bins * p
    sd = np.sqrt(max(mu * (1.0 - p), 0.0) * _DETECT_CORR_INFLATION)
    return max(min_points, int(np.ceil(mu + _DETECT_Z * sd)))


def _below_detection(
    spec_obs: np.ndarray,
    noise: np.ndarray,
    K: np.ndarray,
    K_AA: float,
    min_points: int = 3,
    dof: float = 0.0,
    first_bin: int = FIRST_BIN,
) -> bool:
    """True when a window is a non-detection.

    Fewer than :func:`detection_floor` bins clear 2x the noise floor within the
    resolved band, bin *first_bin* up to ``K_AA`` — the strict ``above_noise``
    criterion of :func:`_valid_wavenumber_mask` *without* its whole-band
    fallback.  Used to reject noise-only windows before any chi path (the
    known-epsilon integral or an MLE Batchelor fit) can shape a curve to the
    noise floor and emit a spurious finite chi whose figure of merit (model
    fitted to obs) sits near 1. Defined once so all three chi paths share the
    identical detection limit, over the same bins they may use.
    """
    in_band = _usable_bins(K, first_bin) & (K <= K_AA)
    above_noise = (spec_obs > 2.0 * noise) & in_band
    need = detection_floor(int(np.sum(in_band)), dof, min_points)
    return int(np.sum(above_noise)) < need


# ---------------------------------------------------------------------------
# Method 1: Chi from known epsilon
# ---------------------------------------------------------------------------


def _chi_from_epsilon(
    spec_obs: np.ndarray,
    K: np.ndarray,
    epsilon: float,
    nu: float,
    noise_K: np.ndarray,
    H2: np.ndarray,
    tau0: float,
    _h2,
    f_AA: float,
    speed: float,
    spectrum_model: str,
    kappa_T: float = KAPPA_T,
    dof: float = 0.0,
    first_bin: int = FIRST_BIN,
    noise_subtraction: str = NOISE_SUBTRACTION,
) -> ChiEpsilonResult:
    """Compute chi for one probe in one window, given epsilon (Method 1).

    Parameters
    ----------
    spec_obs : ndarray
        Observed temperature gradient spectrum [(K/m)²/cpm].
    K : ndarray
        Wavenumber vector [cpm].
    epsilon : float
        TKE dissipation rate [W/kg] from shear probes.
    nu : float
        Kinematic viscosity [m²/s].
    noise_K : ndarray
        Pre-computed noise spectrum [(K/m)²/cpm].
    H2 : ndarray
        Pre-computed FP07 transfer function |H(f)|².
    tau0 : float
        Pre-computed FP07 time constant [s].
    _h2 : callable
        FP07 transfer function (fp07_transfer or fp07_double_pole).
    f_AA : float
        Anti-aliasing cutoff [Hz].
    speed : float
        Profiling speed [m/s].
    spectrum_model : str
        Theoretical spectrum model ('batchelor' or 'kraichnan').
    kappa_T : float
        Molecular thermal diffusivity [m²/s]. Per-window T/S/P value from
        :func:`odas_tpw.scor160.ocean.kappa_T`; defaults to the fixed
        ``batchelor.KAPPA_T`` for backward compatibility.
    dof : float
        Spectral degrees of freedom of the window, for the detection floor
        (:func:`detection_floor`); 0 = unknown.
    first_bin : int
        Lowest FFT bin used, DC = bin 0 (:data:`FIRST_BIN`). *K* is the full
        one-sided FFT grid, so ``K[i]`` is bin ``i``. The detection gate, the
        band, the variance correction's ``K_min``, ``fom``, ``mad_shape`` and
        ``var_resolved`` all start there.
    noise_subtraction : str
        ``"signed"`` (:data:`NOISE_SUBTRACTION`): signed noise subtraction over
        a model-chosen band (:func:`_signed_amplitude`); a result <= 0 in a
        window that passed the detection gate is NaN. ``"clipped"``: the
        estimator before issue #284 (bins above 2x noise, negative differences
        set to zero), which is biased high near the noise floor.

    Returns
    -------
    ChiEpsilonResult
        Named tuple: (chi, kB, K_max, spec_batch, fom, K_max_ratio, var_resolved,
        mad_shape).
    """
    signed = validate_noise_subtraction(noise_subtraction, "noise_subtraction") == "signed"
    grad_func, _q = _spectrum_func(spectrum_model)
    # Bind kappa_T into the spectrum shape so every grad_func(...) call here and
    # in _variance_correction uses the per-window value (its amplitude carries
    # chi/(kB*kappa_T)).
    grad_func = functools.partial(grad_func, kappa_T=kappa_T)

    kB = float(batchelor_kB(epsilon, nu, kappa_T))
    if kB < 1:
        warnings.warn(f"kB={kB:.1f} < 1 cpm; epsilon too low for chi estimation", stacklevel=2)
        return ChiEpsilonResult(np.nan, kB, np.nan, np.zeros_like(K), np.nan, np.nan)

    # Upper limit of the usable band. The integration limit below it is set
    # further down: clipped, the last bin of this window above 2x noise;
    # signed, the last bin where the MODEL signal is a quarter of the noise.
    K_AA = f_AA / speed

    # Signal-presence gate.  A window whose gradient spectrum never rises above
    # the FP07 electronics noise floor carries no resolvable thermal signal.
    # Without this gate the variance integral below still returns a small positive
    # chi from residual above-noise scatter, and the figure of merit cannot catch
    # it (fom = obs / model with the model amplitude derived from obs, so
    # fom ~= 1 for the noise floor itself).  Reject such windows as non-detections
    # here, at the source, so they become NaN and drop out of chiMean rather than
    # biasing its low tail and the derived mixing products.  (2026-07-03 review.)
    # Too few bins from first_bin up is said as such, not as a non-detection
    # (the same NaN result the gate would return).
    starved = _first_bin_starves(K, K_AA, first_bin, _MIN_BAND_BINS)
    if starved:
        warnings.warn(starved, stacklevel=2)
        return ChiEpsilonResult(np.nan, kB, np.nan, np.zeros_like(K), np.nan, np.nan)
    if _below_detection(spec_obs, noise_K, K, K_AA, dof=dof, first_bin=first_bin):
        warnings.warn(
            "No thermal signal above the FP07 noise floor; chi is a non-detection",
            stacklevel=2,
        )
        return ChiEpsilonResult(np.nan, kB, np.nan, np.zeros_like(K), np.nan, np.nan)

    valid = _valid_wavenumber_mask(spec_obs, noise_K, K, K_AA, min_points=3, first_bin=first_bin)
    if np.sum(valid) < 3:
        warnings.warn("Too few valid wavenumber points for chi integration", stacklevel=2)
        return ChiEpsilonResult(np.nan, kB, np.nan, np.zeros_like(K), np.nan, np.nan)

    # Integrate the CONTIGUOUS band the selection spans, on the original grid --
    # never the subset grid, which bridges every excluded interval (see
    # _band_slice, issue #180 F03).
    band = _band_slice(valid)
    amp: _Amplitude | None = None
    if signed:
        # The band the MODEL sets, from bin first_bin (issue #284 H1): which
        # bins of this window exceeded 2x noise decides only the gate above.
        in_band = np.flatnonzero(_usable_bins(K, first_bin) & (K <= K_AA))
        amp = _signed_amplitude(
            spec_obs, noise_K, K, H2, kB, int(in_band[0]), int(in_band[-1]),
            speed, tau0, _h2, grad_func, kappa_T,
        )
        if amp.hi < 0:
            warnings.warn("Too few valid wavenumber points for chi integration", stacklevel=2)
            return ChiEpsilonResult(np.nan, kB, np.nan, np.zeros_like(K), np.nan, np.nan)
        band = slice(int(in_band[0]), amp.hi + 1)
    K_band = K[band]
    K_max = float(K_band[-1])

    # Chi amplitude from the noise-subtracted resolved temperature-gradient
    # variance, with kB fixed from epsilon.  This is the linear-space
    # (method-of-moments) estimator: E[obs] = signal + noise, so subtracting the
    # noise floor and integrating recovers the in-band gradient variance, and the
    # analytic V_total / V_resolved correction (which also undoes the in-band FP07
    # |H|^2 attenuation) scales it to chi = 6 * kappa_T * <(dT/dz)^2>.
    #
    # It replaces the former log-space least-squares grid fit, which is biased low
    # by exactly exp(psi(d/2) - ln(d/2)) (-7.6% at dof 13, -6.2% at 16) because
    # for chi^2-distributed Welch spectra E[ln(obs)] = ln(signal) + (psi(d/2) -
    # ln(d/2)) < ln E[obs] (Jensen).  The variance integral is unbiased in linear
    # space, and it is the SAME estimator Method 2 already uses (_mle_fit_kB /
    # _iterative_fit), so the two methods now share one amplitude form.  A
    # Monte-Carlo bias test (test_chi) pins the ~1% high/moderate-SNR bias.
    # (issue #104 U3-C1.)  Near the detection floor the CLIPPED form of it
    # overshoots (1.5x at chi = 1e-11 on a VMP): that is the estimator's own
    # doing, half from setting negative differences to zero and half from
    # taking the band from this window's bins above 2x noise (issue #284 H1).
    # The SIGNED form (the default) does neither and is unbiased there given
    # kB (tests/test_chi_noise_floor.py).
    s = spec_obs[band]
    nv = noise_K[band]

    # Raw in-band variance (NO noise subtraction) — retained only for the figure
    # of merit below (matching the historical fom numerator).  The chi estimate
    # uses the noise-subtracted variance instead; do not conflate the two.
    obs_var = np.trapezoid(s, K_band)
    if obs_var <= 0:
        warnings.warn("Observed variance <= 0; chi is a non-detection", stacklevel=2)
        return ChiEpsilonResult(np.nan, kB, K_max, np.zeros_like(K), np.nan, np.nan)

    # V_resolved spans the SAME measured band [K_min, K_max] that the observed
    # integral covers, mirroring the Method-2 path so the unresolved-variance
    # correction is not double-counted. K_min is bin first_bin or above, so the
    # correction models all of [0, K_min], bin 1 included.
    K_min = float(K_band[0])
    if amp is not None:
        # Signed subtraction over [K_min, K_max], the band its correction used.
        if not (amp.chi > 0):
            warnings.warn(_SIGNED_NONPOSITIVE, stacklevel=2)
            return ChiEpsilonResult(np.nan, kB, K_max, np.zeros_like(K), np.nan, np.nan)
        chi = amp.chi
        correction = amp.correction
    else:
        correction = _variance_correction(kB, K_max, speed, tau0, _h2, grad_func, K_min=K_min)
        chi_var = np.trapezoid(np.maximum(s - nv, 0.0), K_band)
        chi = 6.0 * kappa_T * chi_var * (correction if np.isfinite(correction) else 1.0)

    # Compute fitted Batchelor spectrum for output
    spec_batch = grad_func(K, kB, chi)

    # Figure of merit: observed vs attenuated model (Batchelor * H2 + noise) over
    # the same contiguous band as obs_var, so numerator and denominator agree.
    # mad_shape compares the same two spectra bin by bin (see _shape_mad).
    mad_shape = np.nan
    if K_band.size >= 3 and np.isfinite(chi):
        model_band = spec_batch[band] * H2[band] + noise_K[band]
        mod_v = np.trapezoid(model_band, K_band)
        fom = obs_var / mod_v if mod_v > 0 else np.nan
        if np.isfinite(fom):
            mad_shape = _shape_mad(s, model_band)
    else:
        fom = np.nan

    K_max_ratio_val = K_max / kB if kB > 0 else np.nan

    # Batchelor variance-resolved fraction over the SAME [K_min, K_max] band the
    # correction/integral use — feeds the eq (18) chiLnSigma truncation (U4-F1).
    var_resolved_val = _batchelor_resolved_fraction(kB, K_max, grad_func, K_min=K_min)

    # The sensor-weighted fraction: the reciprocal of the correction applied
    # just above, over the same band. Reported beside var_resolved, not gated.
    return ChiEpsilonResult(
        chi, kB, K_max, spec_batch, fom, K_max_ratio_val, var_resolved_val, mad_shape,
        _sensor_resolved_fraction(correction, chi),
    )


# ---------------------------------------------------------------------------
# Method 2: MLE spectral fitting (Ruddick et al. 2000)
# ---------------------------------------------------------------------------


def _mle_find_kB(
    spec_obs: np.ndarray,
    K: np.ndarray,
    chi_obs: float,
    noise_K: np.ndarray,
    H2: np.ndarray,
    f_AA: float,
    speed: float,
    grad_func,
    first_bin: int = FIRST_BIN,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Core MLE grid search for kB (no chi correction or output spectra).

    The likelihood sums over bins at or above FFT bin *first_bin*
    (:data:`FIRST_BIN`).

    Returns
    -------
    kB_best : float
        Best-fit Batchelor wavenumber [cpm], or NaN if fit fails.
    fit_mask : ndarray of bool
        Valid wavenumber mask used for fitting.
    K_fit : ndarray
        Wavenumber vector at fit points.
    """
    K_AA = f_AA / speed
    fit_mask = _valid_wavenumber_mask(spec_obs, noise_K, K, K_AA, min_points=6, first_bin=first_bin)
    if np.sum(fit_mask) < 6:
        return np.nan, fit_mask, np.empty(0)

    fit_idx = np.where(fit_mask)[0]
    K_fit = K[fit_idx]
    spec_fit = spec_obs[fit_idx]
    H2_fit = H2[fit_idx]
    noise_fit = noise_K[fit_idx]

    # --- Coarse grid search (vectorized) ---
    spec_models = grad_func(K_fit, _KB_COARSE_2D, chi_obs) * H2_fit + noise_fit
    spec_models = np.maximum(spec_models, 1e-30)
    nll_coarse = np.sum(np.log(spec_models) + spec_fit / spec_models, axis=1)
    nll_coarse = np.where(np.isfinite(nll_coarse), nll_coarse, np.inf)

    if np.all(np.isinf(nll_coarse)):
        return np.nan, fit_mask, K_fit

    best_coarse = _KB_COARSE[np.argmin(nll_coarse)]

    # --- Fine grid search (vectorized) ---
    kB_lo = max(best_coarse * 0.5, 1.0)
    kB_hi = best_coarse * 2.0
    kB_fine = np.linspace(kB_lo, kB_hi, 100)
    kB_fine_2d = kB_fine[:, np.newaxis]
    spec_models = grad_func(K_fit, kB_fine_2d, chi_obs) * H2_fit + noise_fit
    spec_models = np.maximum(spec_models, 1e-30)
    nll_fine = np.sum(np.log(spec_models) + spec_fit / spec_models, axis=1)
    nll_fine = np.where(np.isfinite(nll_fine), nll_fine, np.inf)

    kB_best = best_coarse if np.all(np.isinf(nll_fine)) else kB_fine[np.argmin(nll_fine)]
    return kB_best, fit_mask, K_fit


def _mle_fit_kB(
    spec_obs: np.ndarray,
    K: np.ndarray,
    chi_obs: float,
    nu: float,
    noise_K: np.ndarray,
    H2: np.ndarray,
    tau0: float,
    _h2,
    f_AA: float,
    speed: float,
    spectrum_model: str,
    kappa_T: float = KAPPA_T,
    dof: float = 0.0,
    first_bin: int = FIRST_BIN,
    noise_subtraction: str = NOISE_SUBTRACTION,
) -> ChiFitResult:
    """Maximum-likelihood fit for Batchelor wavenumber kB (Ruddick et al. 2000).

    Performs a coarse+fine grid search over kB to minimize the MLE
    negative log-likelihood for chi-squared spectral estimates, over bins at
    or above FFT bin *first_bin* (:data:`FIRST_BIN`), which also starts the
    band of the chi integral, its variance correction, ``fom``, ``mad_shape``
    and ``var_resolved``.

    Parameters
    ----------
    spec_obs : ndarray
        Observed temperature gradient spectrum [(K/m)²/cpm].
    K : ndarray
        Wavenumber vector [cpm].
    chi_obs : float
        Initial chi estimate [K²/s] from integration.
    nu : float
        Kinematic viscosity [m²/s].
    noise_K, H2, tau0, _h2, f_AA, speed, spectrum_model, kappa_T, dof, first_bin
        Same as :func:`_chi_from_epsilon`.
    noise_subtraction : str
        Same as :func:`_chi_from_epsilon`; it sets the chi amplitude at the
        fitted kB and its band, never the kB likelihood, whose bins are still
        the ones above 2x noise.

    Returns
    -------
    ChiFitResult
        Named tuple: (kB, chi, epsilon, K_max, spec_batch, fom, K_max_ratio,
        var_resolved, mad_shape).
    """
    signed = validate_noise_subtraction(noise_subtraction, "noise_subtraction") == "signed"
    grad_func, _q = _spectrum_func(spectrum_model)
    grad_func = functools.partial(grad_func, kappa_T=kappa_T)

    # Signal-presence gate (mirrors Method 1): reject a noise-only window before
    # the MLE fits a Batchelor curve to noise and returns a spurious finite
    # chi/kB.  (2026-07-03 adversarial review of the Method-1 gate.)
    starved = _first_bin_starves(K, f_AA / speed, first_bin, 6)
    if starved:
        warnings.warn(starved, stacklevel=2)
        return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)
    if _below_detection(spec_obs, noise_K, K, f_AA / speed, dof=dof, first_bin=first_bin):
        warnings.warn(
            "No thermal signal above the FP07 noise floor; chi is a non-detection",
            stacklevel=2,
        )
        return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)

    kB_best, fit_mask, K_fit = _mle_find_kB(
        spec_obs,
        K,
        chi_obs,
        noise_K,
        H2,
        f_AA,
        speed,
        grad_func,
        first_bin=first_bin,
    )

    if not np.isfinite(kB_best):
        if len(K_fit) == 0:
            warnings.warn("Too few valid points for MLE fit", stacklevel=2)
        else:
            warnings.warn("All NLL values infinite; MLE fit failed", stacklevel=2)
        return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)

    K_max_fit = K_fit[-1]

    # Recover epsilon from kB
    epsilon = (2 * np.pi * kB_best) ** 4 * nu * kappa_T**2

    # Re-estimate chi with unresolved-variance correction (like Method 1).
    # Pass the same lower band edge that obs_var uses (K[fit_mask][0]) so
    # V_resolved spans the identical [K_fit_low, K_max] band: with the prior
    # default K_min=0 the correction included model variance in [0, K_fit_low]
    # that obs_var excludes, inflating V_resolved and biasing chi low for
    # low-epsilon windows (audit finding) — matching the _iterative_fit path.
    # K_fit_low is bin first_bin or above.
    K_fit_low = float(K[fit_mask][0])
    if signed:
        # The amplitude at the fitted kB: signed subtraction over a band the
        # MODEL sets, from bin first_bin (issue #284 H1). K_fit_low / K_max_fit
        # become that band's edges for everything below.
        in_band = np.flatnonzero(_usable_bins(K, first_bin) & (f_AA / speed >= K))
        amp = _signed_amplitude(
            spec_obs, noise_K, K, H2, kB_best, int(in_band[0]), int(in_band[-1]),
            speed, tau0, _h2, grad_func, kappa_T,
        )
        if amp.hi < 0:
            warnings.warn("Too few valid points for MLE fit", stacklevel=2)
            return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)
        band = slice(int(in_band[0]), amp.hi + 1)
        K_band = K[band]
        K_fit_low = float(K_band[0])
        K_max_fit = float(K_band[-1])
        correction = amp.correction
        if amp.chi > 0:
            chi = amp.chi
        else:
            warnings.warn(_SIGNED_NONPOSITIVE, stacklevel=2)
            chi = np.nan
    else:
        correction = _variance_correction(
            kB_best,
            K_max_fit,
            speed,
            tau0,
            _h2,
            grad_func,
            K_min=K_fit_low,
        )
        # The kB LIKELIHOOD above is a sum over selected bins and is unaffected by
        # mask gaps, but every INTEGRAL below runs on the contiguous band on the
        # original grid: trapezoid over the subset grid bridges each excluded
        # interval (see _band_slice, issue #180 F03). The band's endpoints are the
        # same K_fit_low / K_max_fit the correction already assumes.
        band = _band_slice(fit_mask)
        K_band = K[band]
        if np.isfinite(correction):
            obs_var = np.trapezoid(np.maximum(spec_obs[band] - noise_K[band], 0), K_band)
            chi = 6 * kappa_T * obs_var * correction
        else:
            chi = chi_obs

    # Fitted spectrum for output
    no_chi = signed and not np.isfinite(chi)
    spec_batch = np.zeros_like(K) if no_chi else grad_func(K, kB_best, chi)

    # Figure of merit: observed vs attenuated model (Batchelor * H2 + noise);
    # mad_shape compares the same two spectra bin by bin (see _shape_mad).
    mad_shape = np.nan
    if np.isfinite(chi) and K_band.size >= 3:
        model_band = spec_batch[band] * H2[band] + noise_K[band]
        mod_v = np.trapezoid(model_band, K_band)
        obs_v = np.trapezoid(spec_obs[band], K_band)
        fom = obs_v / mod_v if mod_v > 0 else np.nan
        if np.isfinite(fom):
            mad_shape = _shape_mad(spec_obs[band], model_band)
    else:
        fom = np.nan

    K_max_ratio_val = K_max_fit / kB_best if kB_best > 0 else np.nan
    var_resolved_val = _batchelor_resolved_fraction(
        kB_best, K_max_fit, grad_func, K_min=K_fit_low
    )

    return ChiFitResult(
        kB_best,
        chi,
        epsilon,
        K_max_fit,
        spec_batch,
        fom,
        K_max_ratio_val,
        var_resolved_val,
        mad_shape,
        _sensor_resolved_fraction(correction, chi),
    )


def _iterative_fit(
    spec_obs: np.ndarray,
    K: np.ndarray,
    nu: float,
    noise_K: np.ndarray,
    H2: np.ndarray,
    tau0: float,
    _h2,
    f_AA: float,
    speed: float,
    spectrum_model: str,
    kappa_T: float = KAPPA_T,
    dof: float = 0.0,
    first_bin: int = FIRST_BIN,
    noise_subtraction: str = NOISE_SUBTRACTION,
) -> ChiFitResult:
    """Iterative MLE fitting (Method 2), after Peterson & Fer (2014).

    What is theirs (Methods in Oceanography 10, secs. 5.2-5.3): chi from the
    integral of the observed spectrum up to a noise-limited ``k_u``, corrected
    for the unresolved variance above it; then an MLE fit of ``kB`` alone with
    chi held at that value; the response correction; a minimum number of
    points.  Their procedure is ONE pass.  Their ``k_u`` is the lowest
    wavenumber where the spectrum equals 1.5 times an empirical noise spectrum
    (200 cpm at most) and they require at least 5 points.

    What is this package's: the iteration (up to three passes, stopping at a
    1% change in ``kB``), the lower limit ``k_l`` and the correction for the
    variance below it, limits set against the electronics noise MODEL rather
    than a measured noise spectrum (the ``2x`` threshold of
    :func:`_valid_wavenumber_mask` for the detection gate and the kB
    likelihood; ``k_u`` as described below), and the minimum of 6 points.

    Three iterations refining the LOWER integration limit
    ``k_l = max(K[first_bin], 3*k_star)`` (with ``k_star = 0.04*kB*sqrt(kappa/nu)``,
    the inertial-convective to viscous-convective transition; source below)
    and applying a model-based correction for the variance
    outside [``k_l``, ``k_u``] and for in-band FP07 attenuation (see
    :func:`_variance_correction`).  Under ``noise_subtraction="signed"`` the
    UPPER limit ``k_u`` is set by the model at each iteration's kB
    (:func:`_signed_amplitude`: the last bin where the model signal is at
    least a quarter of the noise model) and the noise is subtracted with its sign; under
    ``"clipped"`` (before issue #284) ``k_u`` is fixed at the last bin of this
    window above 2x noise and negative differences are set to zero, which is
    biased high near the noise floor.  The kB likelihood is the same in both
    and still sums over the bins above 2x noise; the chi that seeds the first
    kB fit is the clipped integral in both.

    Note: ``k_l`` is only the lower edge of the *integration* band, not a hard
    clip — :func:`_variance_correction` adds back the modeled variance below
    ``k_l``, so the recovered chi is insensitive to the exact 0.04 value when
    the model matches the observed spectrum.  A 2026-07-03 review confirmed
    numerically that ``chi`` is invariant (to <0.001%) across coefficients
    0.02-0.16 for a model-consistent spectrum; only a model-vs-observed shape
    mismatch in the low-k sliver below ``k_l`` makes it matter, a second-order
    effect.  So this is a documented-provenance note, not a correctness risk.

    Source of the 0.04: ``kB*sqrt(kappa/nu) = kB*Pr**-0.5`` is the Kolmogorov
    wavenumber ``k_K``, so ``k_star = 0.04*k_K``.  Gibson et al. (1970) found
    k*/k_K = 0.03-0.04 (0.01-0.02 of kB) in the laboratory, and Steinbuck et
    al. (2009) proposed k* = 0.04 k_K (~0.02 kB) as the lowest wavenumber of a
    Batchelor fit, both as quoted by Sanchez et al. (2011, section 2b, p. 2159;
    doi:10.1175/JPO-D-11-025.1), who also start their chi integral there (their
    eq. 12).  The factor 3 in ``k_l`` is not in that account and is unsourced
    here; Steinbuck et al. was not read directly.

    No bin below FFT bin *first_bin* (:data:`FIRST_BIN`) enters the detection
    gate, the MLE, the initial or refined chi integral, ``fom``, ``mad_shape``
    or ``var_resolved``.

    Parameters
    ----------
    spec_obs : ndarray
        Observed temperature gradient spectrum [(K/m)²/cpm].
    K : ndarray
        Wavenumber vector [cpm].
    nu : float
        Kinematic viscosity [m²/s].
    noise_K, H2, tau0, _h2, f_AA, speed, spectrum_model, kappa_T, dof, first_bin
        Same as :func:`_chi_from_epsilon`.
    noise_subtraction : str
        Same as :func:`_chi_from_epsilon`.

    Returns
    -------
    ChiFitResult
        Named tuple: (kB, chi, epsilon, K_max, spec_batch, fom, K_max_ratio,
        var_resolved, mad_shape).
    """
    signed = validate_noise_subtraction(noise_subtraction, "noise_subtraction") == "signed"
    grad_func, _q = _spectrum_func(spectrum_model)
    grad_func = functools.partial(grad_func, kappa_T=kappa_T)

    # Initial integration limits
    K_AA = f_AA / speed

    # Signal-presence gate (mirrors Method 1's _chi_from_epsilon): a window with
    # fewer than 3 bins above 2x the noise floor is a non-detection. Without it
    # the MLE below fits a Batchelor curve to noise and, together with the weak
    # band_has_signal check (spec_obs > 1x noise), emits a spurious finite
    # chi/kB. Reject at the source -> NaN, dropping it from chiMean rather than
    # biasing the low tail.  (2026-07-03 adversarial review of the Method-1 gate.)
    starved = _first_bin_starves(K, K_AA, first_bin, 6)
    if starved:
        warnings.warn(starved, stacklevel=2)
        return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)
    if _below_detection(spec_obs, noise_K, K, K_AA, dof=dof, first_bin=first_bin):
        warnings.warn(
            "No thermal signal above the FP07 noise floor; chi is a non-detection",
            stacklevel=2,
        )
        return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)

    usable = _usable_bins(K, first_bin)
    valid = _valid_wavenumber_mask(spec_obs, noise_K, K, K_AA, min_points=6, first_bin=first_bin)

    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 6:
        warnings.warn("Too few valid points for iterative fit", stacklevel=2)
        return ChiFitResult(np.nan, np.nan, np.nan, np.nan, np.zeros_like(K), np.nan, np.nan)

    k_u = K[valid_idx[-1]]
    # Signed amplitude (issue #284 H1): the band runs from k_l up to an edge the
    # model sets, no higher than the last usable bin below K_AA.
    top = int(np.flatnonzero(usable & (K <= K_AA))[-1])

    def _amplitude(kB: float, k_l: float) -> _Amplitude:
        return _signed_amplitude(
            spec_obs, noise_K, K, H2, kB, int(np.searchsorted(K, k_l, side="left")), top,
            speed, tau0, _h2, grad_func, kappa_T,
        )

    # The refined band's floor: bin first_bin's wavenumber (K[1] before
    # FIRST_BIN). `valid` is a subset of `usable`, so it is non-empty here.
    k_first = K[usable][0]

    # Initial chi estimate, integrated over the CONTIGUOUS band the selection
    # spans (see _band_slice, #180 F03): the subset grid bridges every excluded
    # interval. mask_refined / mask_final below are range conditions on a
    # monotone K, hence already contiguous, and are left alone.
    mask_init = valid & (spec_obs > noise_K)
    if np.sum(mask_init) < 3:
        mask_init = valid
    band_init = _band_slice(mask_init)
    chi_obs = (
        6
        * kappa_T
        * np.trapezoid(
            np.maximum(spec_obs[band_init] - noise_K[band_init], 0), K[band_init]
        )
    )

    if chi_obs <= 0:
        chi_obs = 1e-14

    # Iterative refinement (up to 3 iterations, with convergence check)
    kB_best = np.nan
    kB_prev = np.nan
    epsilon = np.nan
    # True once the refined integration band carries above-noise variance.
    # If it never does (every in-band bin has Phi_obs <= Phi_noise), the
    # window is below the detection limit and chi must be NaN, NOT the
    # 1e-14 sentinel that chi_obs falls back to for model shaping.
    band_has_signal = False
    # Clipped path: the variance correction behind the current chi_obs.
    correction_loop = np.nan

    for iteration in range(3):
        # MLE fit for kB (core search only — no variance correction)
        kB_best, _, _ = _mle_find_kB(
            spec_obs,
            K,
            chi_obs,
            noise_K,
            H2,
            f_AA,
            speed,
            grad_func,
            first_bin=first_bin,
        )

        if not np.isfinite(kB_best) or kB_best < 1:
            break

        # Check convergence
        if iteration > 0 and abs(kB_best - kB_prev) / kB_prev < 0.01:
            break
        kB_prev = kB_best

        # Refine integration limits
        k_star = 0.04 * kB_best * np.sqrt(kappa_T / nu)
        k_l_new = max(k_first, 3 * k_star)
        k_u_new = k_u

        if signed:
            amp = _amplitude(kB_best, k_l_new)
            if amp.hi < 0:
                break
            # <= 0: the 1e-14 sentinel shapes the next kB fit, as below.
            chi_obs = amp.chi if amp.chi > 0 else 1e-14
            continue

        # Recompute chi_obs with refined limits
        mask_refined = (k_l_new <= K) & (k_u_new >= K)
        if np.sum(mask_refined) < 3:
            break

        chi_band = (
            6
            * kappa_T
            * np.trapezoid(
                np.maximum(spec_obs[mask_refined] - noise_K[mask_refined], 0), K[mask_refined]
            )
        )

        # Model-based correction for variance outside [k_l, k_u] AND for
        # in-band FP07 attenuation (the observed spectrum is never divided
        # by |H|², so V_resolved in the ratio includes |H|² instead).
        # Peterson & Fer (2014) instead correct the measured spectrum by
        # the response function before integrating (their sec. 5.2).
        correction = _variance_correction(
            kB_best, k_u_new, speed, tau0, _h2, grad_func, K_min=k_l_new
        )
        if chi_band > 0 and np.isfinite(correction):
            chi_obs = chi_band * correction
            band_has_signal = True
            correction_loop = correction
        elif chi_band > 0:
            chi_obs = chi_band
            band_has_signal = True
            correction_loop = np.nan
        else:
            chi_obs = 1e-14
            correction_loop = np.nan

    # Recompute chi_obs once from the *final* kB_best so the returned kB,
    # epsilon, chi and spec_batch are mutually consistent. On the convergence
    # break the loop exits before re-deriving chi_obs for the newly-converged
    # kB_best, leaving chi tied to the prior iteration's kB (audit finding:
    # k_l_new and the variance correction both depend on kB).
    var_resolved_val = np.nan
    # The correction behind the chi that is returned (NaN if it applied none).
    # Signed: the final amplitude's. Clipped: the final band's where it gives
    # the chi, else that of the last refinement, whose chi_obs is then kept.
    correction_final = np.nan if signed else correction_loop
    if np.isfinite(kB_best) and kB_best >= 1:
        k_star = 0.04 * kB_best * np.sqrt(kappa_T / nu)
        k_l_final = max(k_first, 3 * k_star)
        # Lower edge of V_f. Clipped: k_l itself, which generally falls between
        # two bins, while its integral and correction use the bins at or above
        # it and K_min = k_l (left as it was: clipped reproduces main).
        k_min_vf = k_l_final
        if signed:
            # The final band and amplitude at the final kB. Its sign decides:
            # a result <= 0 is NaN, never an earlier iteration's value.
            amp = _amplitude(kB_best, k_l_final)
            if amp.hi >= 0:
                k_u = float(K[amp.hi])
                correction_final = amp.correction
                # Signed: the first BIN at or above k_l, where the amplitude's
                # integral and its correction start (_signed_amplitude's lo),
                # so chi, the correction and V_f share one band.
                k_min_vf = float(K[int(np.searchsorted(K, k_l_final, side="left"))])
                band_has_signal = bool(amp.chi > 0)
                if band_has_signal:
                    chi_obs = amp.chi
                else:
                    warnings.warn(_SIGNED_NONPOSITIVE, stacklevel=2)
        # Batchelor V_f over the final [k_min_vf, k_u] band (eq (18); U4-F1).
        var_resolved_val = _batchelor_resolved_fraction(
            kB_best, k_u, grad_func, K_min=k_min_vf
        )
        mask_final = (k_l_final <= K) & (k_u >= K)
        if not signed and np.sum(mask_final) >= 3:
            chi_band = (
                6
                * kappa_T
                * np.trapezoid(
                    np.maximum(spec_obs[mask_final] - noise_K[mask_final], 0),
                    K[mask_final],
                )
            )
            correction = _variance_correction(
                kB_best, k_u, speed, tau0, _h2, grad_func, K_min=k_l_final
            )
            if chi_band > 0 and np.isfinite(correction):
                chi_obs = chi_band * correction
                band_has_signal = True
                correction_final = correction
            elif chi_band > 0:
                chi_obs = chi_band
                band_has_signal = True
                correction_final = np.nan

    # Final values
    if np.isfinite(kB_best):
        epsilon = (2 * np.pi * kB_best) ** 4 * nu * kappa_T**2
    # A finite chi requires BOTH a converged Batchelor/kB fit AND above-noise
    # variance in the integration band. A failed fit (kB NaN) leaks the initial
    # noise-dominated band integral; a below-detection window (band_has_signal
    # False) leaks the 1e-14 model-shaping sentinel. Either way fom=NaN and no
    # downstream QC cut can reach it, so return NaN — excluding it from
    # chi_final/chiMean (and thus K_T/Gamma), mirroring the epsilon side where a
    # failed shear fit yields NaN epsilon.
    chi = chi_obs if (np.isfinite(kB_best) and band_has_signal) else np.nan
    spec_batch = grad_func(K, kB_best, chi) if np.isfinite(kB_best) else np.zeros_like(K)

    # Figure of merit: observed vs attenuated model (Batchelor * H2 + noise).
    # Restrict to above-noise bins (spec_obs > 2*noise) bounded by the
    # integration limit k_u, so the FOM is computed over the same band the chi
    # was integrated over; otherwise noise-dominated bins dilute the ratio
    # toward 1.0. This band is intentionally NOT identical to Method 1 / the MLE
    # path (which use _valid_wavenumber_mask with a K_AA bound and a min-points
    # fallback): those affect only this diagnostic FOM, never chi/kB (#48).
    # mad_shape compares the same two spectra bin by bin (see _shape_mad).
    mad_shape = np.nan
    if np.isfinite(kB_best) and np.isfinite(chi):
        valid_fom = (spec_obs > 2 * noise_K) & usable & (k_u >= K)
        if signed:
            # Every usable bin up to k_u: no bin is chosen by its own value.
            # Wider than the integral's [k_l, k_u] by the bins below k_l, as
            # the clipped band is.
            valid_fom = usable & (k_u >= K)
        band_fom = _band_slice(valid_fom)
        K_fom = K[band_fom]
        if K_fom.size >= 3:
            obs_v = np.trapezoid(spec_obs[band_fom], K_fom)
            model_fom = spec_batch[band_fom] * H2[band_fom] + noise_K[band_fom]
            mod_v = np.trapezoid(model_fom, K_fom)
            fom = obs_v / mod_v if mod_v > 0 else np.nan
            if np.isfinite(fom):
                mad_shape = _shape_mad(spec_obs[band_fom], model_fom)
        else:
            fom = np.nan
    else:
        fom = np.nan

    K_max_ratio_val = k_u / kB_best if np.isfinite(kB_best) and kB_best > 0 else np.nan

    return ChiFitResult(
        kB_best, chi, epsilon, k_u, spec_batch, fom, K_max_ratio_val, var_resolved_val, mad_shape,
        _sensor_resolved_fraction(correction_final, chi),
    )


def _bilinear_correction(F: np.ndarray, diff_gain: float, fs: float) -> np.ndarray:
    """Bilinear transform correction for deconvolution filter.

    Matches ODAS get_scalar_spectra_odas.m lines 264-270:
    corrects for the difference between the ideal analog LP filter
    H = 1/(1+(2*pi*f*diff_gain)^2) and the actual digital Butterworth
    used in deconvolution.
    """
    # Evaluate at the frequency points
    n = len(F)
    bl = np.ones(n)
    if n < 3:
        return bl
    # Normalized cutoff for the digital Butterworth. butter() requires
    # 0 < Wn < 1; a tiny diff_gain (e.g. a corrupt/patched .p config value)
    # pushes Wn >= 1 and scipy raises, aborting chi for the whole cast (audit
    # finding). Degrade to no bilinear correction (all-ones) instead.
    wn = 1 / (2 * np.pi * diff_gain * fs / 2)
    if not (0 < wn < 1):
        warnings.warn(
            f"bilinear cutoff Wn={wn:.3g} out of (0,1) for diff_gain={diff_gain:.3g}; "
            "skipping bilinear correction",
            stacklevel=2,
        )
        return bl
    # Digital Butterworth used in deconvolution
    b, a = butter(1, wn)
    # Compute for indices 1..N-2 (exclude DC and Nyquist), matching ODAS
    idx = np.arange(1, n - 1)
    F_eval = F[idx]
    # freqz expects normalized frequency (0 to pi)
    w_norm = 2 * np.pi * F_eval / fs
    _, h = freqz(b, a, worN=w_norm)
    H_digital = np.abs(h) ** 2
    # Ideal analog response
    H_analog = 1.0 / (1 + (2 * np.pi * F_eval * diff_gain) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        bl[idx] = H_analog / H_digital
    bl = np.where(np.isfinite(bl), bl, 1.0)
    # Copy second-to-last value to Nyquist bin (ODAS convention)
    bl[-1] = bl[-2]
    return bl
