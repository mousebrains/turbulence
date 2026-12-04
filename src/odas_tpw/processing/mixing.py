# Jun-2026, Claude and Pat Welch, pat@mousebrains.com
"""Derived mixing quantities from co-located epsilon and chi estimates.

Microstructure profilers measure two dissipation rates — epsilon (TKE,
from shear probes) and chi (thermal variance, from FP07 thermistors).
The quantities oceanographers ultimately want are usually the derived
ones:

- ``K_T``    — Osborn-Cox eddy diffusivity of heat,
  ``K_T = chi / (2 * (dT/dz)^2)``  [m^2/s]
- ``Gamma``  — dimensionless mixing coefficient (flux coefficient),
  ``Gamma = N^2 * chi / (2 * epsilon * (dT/dz)^2)``  (Oakey 1982)
- ``K_rho``  — Osborn diapycnal diffusivity with a constant mixing
  coefficient, ``K_rho = Gamma_0 * epsilon / N^2`` (Osborn 1980,
  canonical ``Gamma_0 = 0.2``)

Note the algebraic identity ``Gamma * epsilon / N^2 == K_T``: when the
mixing coefficient is *measured* via Oakey's method, the Osborn
diffusivity computed with it reproduces the Osborn-Cox diffusivity by
construction.  ``K_rho`` here therefore uses the canonical constant
``Gamma_0`` so that comparing ``K_rho`` with ``K_T`` (equivalently,
``Gamma`` with ``Gamma_0``) is a physically meaningful consistency
check, not a tautology.

Both ``Gamma`` and the diffusivities divide by background gradients that
can vanish in weakly stratified water, so estimates are masked where
``N^2`` or ``|dT/dz|`` fall below configurable floors.

References
----------
Osborn, T.R. and C.S. Cox, 1972: Oceanic fine structure.
    Geophys. Fluid Dyn., 3, 321-345.
    https://doi.org/10.1080/03091927208236085
Osborn, T.R., 1980: Estimates of the local rate of vertical diffusion
    from dissipation measurements. J. Phys. Oceanogr., 10, 83-89.
    https://doi.org/10.1175/1520-0485(1980)010<0083:EOTLRO>2.0.CO;2
Oakey, N.S., 1982: Determination of the rate of dissipation of
    turbulent energy from simultaneous temperature and velocity shear
    microstructure measurements. J. Phys. Oceanogr., 12, 256-271.
    https://doi.org/10.1175/1520-0485(1982)012<0256:DOTROD>2.0.CO;2
Gregg, M.C., E.A. D'Asaro, J.J. Riley, and E. Kunze, 2018: Mixing
    efficiency in the ocean. Annu. Rev. Mar. Sci., 10, 443-473.
    https://doi.org/10.1146/annurev-marine-121916-063643
"""

from __future__ import annotations

import re
import warnings
from typing import Any, NamedTuple

import gsw
import numpy as np
import numpy.typing as npt

# Stratification floor [s^-2]. Below ~1e-9 s^-2 (N ~ 0.02 cph) the Osborn
# estimate diverges (division-by-zero guard). A 1e-9 floor prevents the divide
# but not unphysical inflation: a window whose N^2 sits just above it still
# yields an absurd K_rho = Gamma_0 * epsilon / N^2. Rather than raise the floor
# (which would NaN genuinely weakly-stratified bins without benchmark support),
# K_rho is bounded from above by DEFAULT_K_RHO_MAX below (audit #30).
DEFAULT_N2_MIN = 1e-9

# Upper sanity bound on K_rho [m^2/s] (audit #30). The N2_min floor stops the
# divide-by-zero but not magnitude inflation: K_rho = Gamma_0 * epsilon / N2 grows
# without bound as N^2 shrinks toward the floor, so the artifact produces values
# of tens to thousands of m^2/s. Windows above this bound are masked (set to NaN).
# 10 m^2/s sits above even the most energetic real diapycnal mixing — overflows
# and hydraulic jumps reach ~0.1-1 m^2/s, and energetic near-surface mixing on
# ARCTERX VMP casts was observed up to a few m^2/s — so genuine signal is kept
# and only physically implausible magnitudes are removed (the unbounded
# near-floor-N^2 artifact, or extreme contaminated near-surface windows where
# epsilon is itself spurious). (A 1 m^2/s bound was tried first but clipped real
# energetic near-surface mixing.) Configurable via K_rho_max.
DEFAULT_K_RHO_MAX = 10.0

# Upper sanity bound on K_T [m^2/s]. K_T = chi/(2*(dT/dz)^2) is a turbulent
# thermal diffusivity on the same physical scale as K_rho (by the module
# identity K_T = 5*Gamma*K_rho, so K_T ~ K_rho when Gamma ~ 0.2). It has no N^2
# in it, so it does NOT blow up on the near-floor-N^2 artifact — but a weak
# dT/dz combined with a contaminated chi can still push it past any real ocean
# value, so it gets its OWN ceiling (not K_rho's mask). 10 m^2/s sits above the
# most energetic real thermal mixing. Configurable via K_T_max.
DEFAULT_K_T_MAX = 10.0

# Upper sanity bound on the measured mixing coefficient Gamma [1]. Gamma is
# dimensionless with a canonical value ~0.2 and rarely exceeds ~1-2 even in
# energetic mixing (flux Richardson number Rf < ~0.5 => Gamma = Rf/(1-Rf) < ~1);
# values of tens to hundreds arise only when a near-zero shear epsilon lands in
# the denominator (Gamma = N2*chi/(2*epsilon*(dT/dz)^2)). 5.0 keeps all
# physically plausible mixing efficiency while removing those gross artifacts.
# Configurable via Gamma_max.
DEFAULT_GAMMA_MAX = 5.0

# Background temperature-gradient floor [K/m].  chi/(dT/dz)^2 diverges
# as the mean gradient vanishes (well-mixed layers). This absolute floor is a
# secondary lower bound only: over a production chi window (2 s, ~2 m, 128
# samples of a JAC_T with ~2 mK of white noise per sample) the fitted slope
# has a standard error of ~2.9e-4 K/m, so 1e-4 K/m is inside the noise there
# (it would suit a ~0.1 mK FP07: ~1.5e-5 K/m). The test that decides is the
# significance gate below, on each window's own standard error. The same
# holds for DEFAULT_N2_MIN (N2 standard error ~6e-6 s^-2 on such a window).
DEFAULT_DTDZ_MIN = 1e-4

# Significance gate for the mixing coefficients (issue #284 H3): K_T and Gamma
# need |dT/dz| >= k * se(dT/dz), Gamma and K_rho need N2 >= k * se(N2), with
# the standard errors each stratification window reports (see _stable_window).
# 0 turns the gate off (products made before 2026-12 had none).
DEFAULT_SIGNIFICANCE = 3.0

# Canonical Osborn (1980) mixing coefficient.
GAMMA_OSBORN = 0.2

# Minimum pressure span [dbar] within a window for gradient estimates;
# below this (stalled instrument) vertical gradients are unconstrained.
DEFAULT_MIN_DP = 0.2

# Default background vertical window [dbar] for profile/CTD stratification.
DEFAULT_STRAT_WINDOW = 2.0

# Hard ceiling [s] on the AUTOMATIC epsilon<->chi pairing tolerance. Epsilon and
# chi windows sit seconds apart by construction (a 4096-sample dissipation
# window at 512 Hz is 8 s), so a pairing wider than this is not "the nearest
# estimate" but a different piece of water. Only the max_dt=None default is
# capped -- an explicit max_dt is the caller's declared choice (#180 F05).
MAX_PAIR_DT = 120.0

# How a window's parcels are reordered before its gradients are taken (see
# _stable_window). "density" is the adiabatic leveling the module did until
# 2026-10; "temperature" orders by conservative temperature alone (the
# sorted-scalar background of Winters & D'Asaro 1996, which is what chi works
# against); "none" keeps the measured order.
SORT_MODES = ("density", "temperature", "none")

# The default is "temperature" (since 2026-10; "density" before). A temperature
# sensor is a steadier observation than a salinity derived from a conductivity
# cell, and the salinity's noise scrambles a density order. On stored VMP-250
# products with unpumped JAC CTDs, the density-sorted chi-window dT/dz was
# 0.70-0.97 of the temperature-sorted value across five campaigns (K_T 1.06-2x
# high; 2-s windows worst) and N2 1.12-1.48x the unsorted value; on an unpumped
# SBE4 the ratio was 0.28-0.46. (Measured against the raw-sample temperature
# sort, which sensor noise itself inflated at weak gradients -- see
# SORT_RESOLUTIONS -- so those ratios overstate the density sort's bias there.)
DEFAULT_SORT = "temperature"

# Sort-agreement diagnostic (sort_kappa). Whatever the product's sort, kappa is
# the median over windows of dTdz(density order) / dTdz(temperature order), both
# from the per-sample conservative temperature. A
# temperature-monotonic order gives the steepest least-squares slope of any
# ordering, so kappa < 1 means salinity is reordering the parcels: salinity noise
# (unpumped or mismatched T/C sensors) or density-compensated structure. Below
# KAPPA_WARN a density-sorted background gradient -- and K_T, which goes as its
# inverse square -- is off by more than 1/0.8^2 = 1.56x; under the other sorts
# dT/dz is spared, but N2 carries the same salinity. Windows whose temperature-sorted
# |dT/dz| is under KAPPA_MIN_DTDZ [K/m] are too weakly stratified to vote, and
# fewer than KAPPA_MIN_WINDOWS voting windows leave kappa undefined (NaN).
# On stored products from the (unpumped) JAC CTDs of VMP-250s (2-dbar windows, 2026-10) the
# per-campaign median kappa ran 0.67-0.88; on an unpumped SBE4 0.28-0.46.
KAPPA_WARN = 0.8
KAPPA_MIN_DTDZ = 1e-3
KAPPA_MIN_WINDOWS = 5
# A window votes only where its MEASURED-order gradient is resolved: the
# temperature-sorted slope cannot be the gate, because sorting noise inflates it
# (a 4e-4 K/m mixed-layer window sorts to ~5e-3), and mixed layers would vote.
# A salinity failure can be confined to part of a cast, so kappa is also taken
# per KAPPA_BAND_DBAR band (with at least KAPPA_BAND_MIN_WINDOWS voting windows).
# The worst of several noisy band medians is biased low, so a band warns only
# below KAPPA_BAND_WARN. Calibrated on stored products (2026-10, 30 casts each,
# chi windows): warnings on 0-3 of 30 casts where stored K_T is 1.06-1.18x high
# (ASTRAL, CASPER-West, ARCTERX-2023 Wake; 4-s windows) and 13-20 of 30 where
# it is ~2x high (ARCTERX-2025 Interior, Taiwan17; 2-s windows); the band rule
# alone at 0.8 warned on 11-29 of 30 everywhere.
KAPPA_BAND_DBAR = 50.0
KAPPA_BAND_MIN_WINDOWS = 10
KAPPA_BAND_WARN = 0.6

# Temperature-sort direction (see _trend): a quadratic fit over a span
# TSORT_TREND_SPAN times the window, centered on it. Where its gradient at the
# window center is below TSORT_MIN_TREND [K/m] -- the K_T well-mixed floor --
# or its extremum falls inside the window, the measured order is kept.
TSORT_TREND_SPAN = 5.0
TSORT_MIN_TREND = DEFAULT_DTDZ_MIN
# ...and where the fitted temperature change across the window is under
# TSORT_SNR times the scatter about the fit (MAD-based sigma over the span):
# there a full sort would order noise and inflate the gradient (on ASTRAL's
# weak-gradient windows, median |dT/dz| 4.4e-4 K/m unsorted, ~5e-3 sorted).
TSORT_SNR = 2.0

# What the temperature sort orders (issue #284 H3). A sort turns white sensor
# noise into a monotonic ramp: sorting the raw 64 Hz samples of a JAC_T (2 mK
# per sample) on a 2-s window inflated dT/dz 1.11x at 1e-2 K/m and 1.73x at
# 3e-3 K/m at a fall speed of 0.67 m/s, and 1.05x and 1.45x at 1.0 m/s (the
# faster the profiler, the larger the temperature step per sample against the
# same noise; linear synthetic profile, mean of 600 windows each, standard
# error <= 0.013). "noise" (the default since 2026-12) sorts on the temperature
# box-car averaged over the smallest number of samples m at which the trend's
# change across them, |trend| * m * dz, reaches TSORT_RESOLVE_SNR times the
# noise of their mean, sigma / sqrt(m):
#     m = ceil((TSORT_RESOLVE_SNR * sigma / (|trend| * dz)) ** (2/3)), made odd,
# with sigma the per-sample noise measured in the data (_noise_sigma) and the
# trend from _trend. The measured samples are placed in that key's order, so
# an overturn larger than m samples is still sorted out, and a smaller one --
# which this sensor cannot tell from noise -- stays as measured. Fewer than two
# such lengths in the window keep the measured order (reached by windows of a
# few samples, e.g. 9 samples of a 4 Hz record; at 129 samples the trend gate
# of _trend has already kept the measured order). m = 1 (a quiet sensor or
# a strong gradient) is the plain sample sort. "sample" always sorts the raw
# samples, as products made before 2026-12 did.
# What is left (Monte Carlo of sinusoidal overturns in a linear gradient with
# white noise, 0.15-1 m/s, 1- to 4-s windows, 3e-4 to 3e-2 K/m, 0.5-5 mK,
# 400 windows per configuration; the 116 configurations where >= 95% of windows
# pass the 3-sigma gate): the median dT/dz is within 3% of the noise-free
# sorted field in 108, never high, and low in 8. In 7 of those the sort did
# not run (the trend is unresolved, or the window lies inside the overturn), so
# the value is the measured-order one, as it was with the raw-sample sort
# (0.77-0.95). In the other the box-car (22 samples, 0.21 m at 0.6 m/s) is
# near the Thorpe scale (0.33 m; 1e-2 K/m, 5 mK): 0.88 +- 0.01, where the
# raw-sample sort read 0.92 and the measured order 0.77. On the same 116 the
# raw-sample sort is within 3% in 48 and high in 60 (up to 1.75x).
SORT_RESOLUTIONS = ("noise", "sample")
DEFAULT_SORT_RESOLUTION = "noise"
TSORT_RESOLVE_SNR = 2.0

# When a series carries no measurable sample-to-sample noise (see
# sample_independence). The noise-resolved sort and the standard errors both
# read the sensor noise from second differences and count every sample as an
# independent draw. A slow channel interpolated onto a faster grid, or a
# low-passed one, has neither property: its second differences are ~0 (8x
# linear interpolation of a 2 mK JAC_T reads 1e-15 K), the sort key length is
# 1, and a line fitted to k-times interpolated samples claims k times the data.
# Three statistics of the finite samples in measured order:
#   R     = sigma(second differences) / sigma(first differences), both
#           MAD-based and scaled to a white noise's (sqrt(6), sqrt(2)): 1 for
#           white noise, 0.82 for a random walk, -> 0 for a smooth series;
#   rho   = lag-1 autocorrelation of the second differences: -2/3 for white
#           noise, ~0 for a linear interpolation, > 0 for a low-pass;
#   held  = fraction of first differences that are exactly zero.
# A series is refused when held > SE_MAX_HELD, or when R < SE_MIN_NOISE_RATIO
# and rho > SE_MAX_D2_RHO (small second differences that are not white noise
# either: a quiet sensor on strong smooth structure has a small R but
# rho = -0.62, its noise IS what the second differences hold, and it passes).
# Measured on 29 VMP-250 .p files of one campaign (2026-12; each file's record
# from its first to its last descending sample, one value per file, min-max):
# JAC_T R 0.78-0.94, rho -0.66 to -0.64, held 0.10-0.12; the slow FP07 channels
# R 0.50-0.82, rho -0.47 to -0.26; an FP07 box-car averaged to 64 Hz R
# 0.46-0.75, rho -0.32 to -0.10; JAC_C R 0.95-1.02. The same JAC_T linearly
# interpolated 8x, 2x, or from 1 Hz: R 0.000, rho 0.00; pchip from 1 Hz: R
# 0.007-0.016, rho +0.98; a 2nd-order low-pass at 0.25 Nyquist: R 0.21-0.30,
# rho +0.68 to +0.80; held two samples: held 0.55; rounded to 10 mK (five times
# its noise): held 0.71. Verdicts on those files: every degraded copy above is
# refused in 29 of 29, and JAC_T, JAC_C and their salinity in 0 of 29. Per
# detected cast (465 casts of 11-245 s): JAC_T 0 of 465, a slow FP07 channel 8
# of 930, an FP07 box-car averaged to 64 Hz 24 of 930 -- casts where the bead
# resolves real structure at 64 Hz, so its samples are not independent draws
# either. NOT caught: a low-pass at 0.5 Nyquist or above (R 0.48-0.56, inside
# the FP07s' range; the errors are then low by up to ~sqrt(2)), or at 0.25
# Nyquist of ideal white noise (R 0.39, 0 of 20 seeds; 0.2 and below 20 of 20:
# the JAC_T's own response is what put its copy under the threshold), a 1.5x
# resampling, and red noise that is rough at the sample scale (an AR(1) series
# with phi = 0.9: R 0.83, rho -0.50). Refused though its errors are honest: a
# sensor quantized at twice its noise in a mixed layer (held 0.53; z-score sd
# 0.94). At five times its noise the errors are wrong by orders of magnitude.
# A noise-free synthetic curve is refused too: it cannot be told from a pchip
# record, and has no noise to measure (test fixtures need sensor noise).
SE_MIN_NOISE_RATIO = 0.35
SE_MAX_D2_RHO = -0.5
SE_MAX_HELD = 0.5
SE_MIN_SAMPLES = 64  # fewer finite second differences give no verdict

# Real samples a window must hold INSIDE it for a standard error propagated
# from an interpolated reference's real samples (_real_sample_errors); with
# the nearest one on each side, four then set its values. Evidence, by the
# number INSIDE, z = error / reported error (sd 1 when honest):
# - a review Monte Carlo (2026-12; guard off, ~2-9k windows a group, 1 mK,
#   pchip, linear profiles): 3 inside z sd 0.58-0.99, 2 inside 0.51-1.01,
#   1 inside 1.72-1.77;
# - ours (2026-12; guard off, linear profiles under the temperature sort, 180
#   configurations of 0.2-1 Hz, 0.5-5 mK, 0.1 and 0.3 m/s, pchip and linear;
#   30-34k windows in each group): 1 inside 1.22 pooled, 1.01-1.42 (dT/dz) and
#   1.11-1.53 (N2) by configuration; 2 inside 0.91, 0.81-1.17 and 0.80-1.09;
#   3 inside 0.92, 0.85-1.05 and 0.84-1.04.
# An earlier version required 4, on a Monte Carlo that had grouped windows by
# the real samples SETTING them (inside plus the two outside): its "three or
# fewer" were windows with ONE inside. Two inside is honest on a profile the
# real samples resolve. It is NOT where they do not: with 1.5 mK of smooth
# structure at 2-10 m, windows with 2 inside (samples 1.5 m apart) read
# 0.89-1.56 and 0.91-1.65, above 1.3 in 14 and 20 of 30 configurations, where
# 3 inside read 0.78-1.03 and 0.84-1.13 (_real_sample_errors, Scope).
SE_MIN_REAL_SAMPLES = 2


class StratificationResult(NamedTuple):
    """Per-window background stratification."""

    N2: np.ndarray  # buoyancy frequency squared [s^-2]
    dTdz: np.ndarray  # background conservative-temperature (θ) gradient vs depth [K/m]
    # The per-sample CT gradient with the parcels in temperature order and in
    # density order, for the sort_kappa diagnostic. Computed under every sort
    # when the salinity is per-sample; NaN otherwise, and where the window is
    # too weakly stratified to vote.
    dTdz_T: np.ndarray
    dTdz_rho: np.ndarray
    # One-sigma standard errors of N2 and dTdz (see _stable_window); NaN where
    # the value is, and from window_stratification, which does not compute them.
    N2_se: np.ndarray
    dTdz_se: np.ndarray
    # Why a standard error is NaN throughout (sample_independence), "" when it
    # stands. N2's names the temperature and/or the salinity, dTdz's the
    # temperature.
    N2_se_note: str = ""
    dTdz_se_note: str = ""
    # What the standard errors rest on when *T* is an interpolated series and
    # its real samples were given (_real_sample_errors); "" for a real sensor.
    se_basis: str = ""
    # Then also ``(windows with a value but fewer than SE_MIN_REAL_SAMPLES real
    # samples inside, so no standard error; windows with a value)``.
    se_short: tuple[int, int] = (0, 0)


class ProfileStratification(NamedTuple):
    """Per-target-pressure background stratification for one cast."""

    target_P: np.ndarray  # window-center pressures [dbar]
    N2: np.ndarray  # [s^-2]
    dTdz: np.ndarray  # [K/m vs depth, positive down]
    dTdz_T: np.ndarray  # temperature-order dT/dz for sort_kappa (NaN when not voting)
    dTdz_rho: np.ndarray  # density-order dT/dz for sort_kappa (NaN when not voting)
    N2_se: np.ndarray  # one-sigma standard error of N2 [s^-2]
    dTdz_se: np.ndarray  # one-sigma standard error of dTdz [K/m]
    N2_se_note: str = ""  # why N2_se is all NaN ("" when it stands)
    dTdz_se_note: str = ""  # why dTdz_se is all NaN ("" when it stands)
    se_basis: str = ""  # see StratificationResult
    se_short: tuple[int, int] = (0, 0)  # see StratificationResult


class MixingResult(NamedTuple):
    """Per-window derived mixing quantities."""

    K_T: np.ndarray  # Osborn-Cox heat diffusivity [m^2/s]
    Gamma: np.ndarray  # measured mixing coefficient [1]
    K_rho: np.ndarray  # Osborn diffusivity with Gamma_0 [m^2/s]


def window_stratification(
    win_times: npt.ArrayLike,
    win_half_width: float,
    t: npt.ArrayLike,
    P: npt.ArrayLike,
    T: npt.ArrayLike,
    S: float | npt.ArrayLike | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    min_samples: int = 4,
    min_dp: float = DEFAULT_MIN_DP,
) -> StratificationResult:
    """Background N² and dT/dz for each dissipation window.

    For each window (center time ± half width):

    - ``dTdz`` is the slope of a least-squares fit of *conservative*
      temperature (θ, TEOS-10) against depth (positive down), i.e. the
      *background* gradient at the window scale — the same quantity whose
      square normalizes chi in the Osborn-Cox model. Conservative (not
      in-situ) temperature is used so the adiabatic lapse rate, which
      produces no thermal variance, does not enter the gradient.
    - ``N2`` is gsw.Nsquared (TEOS-10) evaluated between the mean
      (SA, CT, p) of the shallow and deep halves of the window, which
      averages out microstructure fluctuations.

    Parameters
    ----------
    win_times : array_like, shape (n_win,)
        Window center times [s] (same time base as ``t``).
    win_half_width : float
        Half the window duration [s].
    t, P, T : array_like, shape (n,)
        Sample times [s], pressure [dbar], in-situ temperature [degC].
    S : float, array_like, or None
        Practical salinity: scalar, per-sample array, or None.
        None assumes 35 PSU — N² then reflects temperature
        stratification only, which can be badly wrong where salinity
        stratification matters (the integrating callers record which case
        applied in a free-text ``sal_note`` on the output variables).
    lat, lon : float
        Position for TEOS-10 conversions (defaults 0/0 introduce only
        small absolute-salinity-anomaly and gravity errors).
    min_samples : int
        Minimum samples in a window; fewer gives NaN.
    min_dp : float
        Minimum pressure span [dbar] in a window; less gives NaN
        (vertical gradients unconstrained, e.g. stalled instrument).

    Returns
    -------
    StratificationResult
        ``N2`` [s^-2] and ``dTdz`` [K/m vs depth, positive down] per
        window; NaN where the window has too few samples or span.
        ``N2 > 0`` is stable stratification.
    """
    win_times = np.asarray(win_times, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    n_win = len(win_times)

    if S is None or np.ndim(S) == 0:
        S_const = 35.0 if S is None else float(S)  # type: ignore[arg-type]
        S_arr = None
    else:
        S_const = np.nan
        S_arr = np.asarray(S, dtype=np.float64)

    N2 = np.full(n_win, np.nan)
    dTdz = np.full(n_win, np.nan)

    # Depth (positive down) from pressure; lat=0 underestimates gravity
    # by <0.3%, negligible against the gradient-estimation noise.
    depth = -gsw.z_from_p(P, lat)

    for j, tau in enumerate(win_times):
        sel = np.abs(t - tau) <= win_half_width
        if not np.any(sel):
            continue
        Pw = P[sel]
        Tw = T[sel]
        zw = depth[sel]
        Sw = S_arr[sel] if S_arr is not None else None

        good = np.isfinite(Pw) & np.isfinite(Tw) & np.isfinite(zw)
        if Sw is not None:
            good &= np.isfinite(Sw)
        if np.sum(good) < min_samples:
            continue
        Pw, Tw, zw = Pw[good], Tw[good], zw[good]
        if Sw is not None:
            Sw = Sw[good]

        if np.ptp(Pw) < min_dp:
            continue

        # Background conservative-temperature gradient vs depth (least
        # squares). Osborn-Cox variance production is against the
        # adiabatically-referenced (conservative) temperature gradient; fitting
        # in-situ T folds in the adiabatic lapse rate (~2.4e-4 K/m in warm
        # water), which biases K_T/Gamma and defeats the well-mixed mask
        # (audit r1-1). chi itself is a microstructure quantity and is
        # unaffected — in-situ and conservative temperature *fluctuations*
        # coincide at those scales.
        Sw_vals = Sw if Sw is not None else np.full(len(Pw), S_const)
        SA_w = gsw.SA_from_SP(Sw_vals, Pw, lon, lat)
        CT_w = gsw.CT_from_t(SA_w, Tw, Pw)
        dTdz[j] = np.polyfit(zw, CT_w, 1)[0]

        # N² between the shallow- and deep-half means (TEOS-10)
        order = np.argsort(Pw)
        half = len(order) // 2
        sh, dp = order[:half], order[half:]
        p_pair = np.array([np.mean(Pw[sh]), np.mean(Pw[dp])])
        t_pair = np.array([np.mean(Tw[sh]), np.mean(Tw[dp])])
        if Sw is not None:
            s_pair = np.array([np.mean(Sw[sh]), np.mean(Sw[dp])])
        else:
            s_pair = np.array([S_const, S_const])
        if p_pair[1] - p_pair[0] < min_dp / 2:
            continue
        SA = gsw.SA_from_SP(s_pair, p_pair, lon, lat)
        CT = gsw.CT_from_t(SA, t_pair, p_pair)
        n2_val, _ = gsw.Nsquared(SA, CT, p_pair, lat)
        N2[j] = float(n2_val[0])

    return StratificationResult(
        N2=N2,
        dTdz=dTdz,
        dTdz_T=np.full(n_win, np.nan),
        dTdz_rho=np.full(n_win, np.nan),
        N2_se=np.full(n_win, np.nan),
        dTdz_se=np.full(n_win, np.nan),
    )


def sorted_stratification(
    win_times: npt.ArrayLike,
    win_half_width: float,
    t: npt.ArrayLike,
    P: npt.ArrayLike,
    T: npt.ArrayLike,
    S: float | npt.ArrayLike | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    min_samples: int = 4,
    min_dp: float = DEFAULT_MIN_DP,
    sort: str = DEFAULT_SORT,
    resolution: str = DEFAULT_SORT_RESOLUTION,
    T_measured: npt.ArrayLike | None = None,
    S_measured: npt.ArrayLike | None = None,
) -> StratificationResult:
    """Background N² and dT/dz per window from a sorted profile.

    Like :func:`window_stratification`, but within each window the parcels are
    reordered before differencing, so the gradients reflect the *background*
    stratification rather than the instantaneous profile with its overturns:

    - The window's (SA, CT, p) are formed via TEOS-10 and put in the order
      *sort* picks (:data:`SORT_MODES`; see :func:`_stable_window`): by
      conservative temperature alone (``"temperature"``, the default
      :data:`DEFAULT_SORT`), by potential density (``"density"``, ``gsw.sigma0``,
      the i-th densest parcel at the i-th deepest pressure: Thorpe-sorted to
      static stability), or as measured (``"none"``).
    - ``N2`` is ``gsw.Nsquared`` between the shallow- and deep-half means of
      the reordered profile. Under the density sort it is ≥ 0 for ordinary
      stratification, but can be slightly negative in strongly
      density-compensated water: ``gsw.Nsquared`` averages SA and CT separately
      and re-evaluates the nonlinear equation of state, which (via cabbeling) is
      not guaranteed monotone under the sigma0 sort. Under the other sorts
      nothing orders the density, so N² is negative wherever the reordered
      half-means are unstable (salinity noise, density-compensated structure,
      an overturn left in measured order). Such windows are treated as
      effectively unstratified by the downstream Osborn scaling.
    - ``dTdz`` is the least-squares slope of the reordered *conservative*
      temperature (θ) against depth (positive down); see
      :func:`window_stratification` for why conservative, not in-situ.

    A salinity whose noise is large against its gradient scrambles the density
    order; ``"temperature"`` is immune to that in dT/dz, but its N² still
    carries the salinity, and it also removes real density-compensated
    inversions.

    Parameters match :func:`window_stratification`, and NaN is returned for
    windows with fewer than *min_samples* valid samples or a pressure span below
    *min_dp*. With a per-sample salinity, the result's ``dTdz_rho`` and
    ``dTdz_T`` carry the density- and temperature-order gradients for
    :func:`sort_kappa`, whatever *sort* is.

    *resolution* (:data:`SORT_RESOLUTIONS`) is what the temperature sort
    orders: ``"noise"`` (default) a key averaged to the sensor's noise-limited
    vertical resolution, so sensor noise is not ordered into a gradient;
    ``"sample"`` the raw samples, as before 2026-12. It does not touch the
    other sorts or the sort_kappa gradients. ``N2_se`` and ``dTdz_se`` are
    one-sigma standard errors (:func:`_stable_window`). They are NaN
    throughout, with the reason in ``N2_se_note`` / ``dTdz_se_note``, when *T*
    (both) or a per-sample *S* (``N2_se``) carries no measurable
    sample-to-sample noise
    (:func:`sample_independence`): pass the sensor's own samples, never a
    series interpolated onto a faster grid.

    Unless its real samples are known. *T_measured* (and *S_measured*, for a
    per-sample *S*) are boolean arrays aligned with *T* and *S*, True at the
    samples that stand for a real measurement (perturb's hotel merge records
    them). A mask is PROVENANCE: a series that has one is interpolated and
    takes the real-sample path whatever :func:`sample_independence` says of
    it, so pass none for a real sensor (perturb never does). With only
    *S_measured* (a real temperature, an interpolated salinity) ``dTdz_se``
    stays the sensor's own and ``N2_se`` comes from the salinity's real
    samples; with both, on different samples (ct_align moves a merged
    conductivity), ``N2_se`` is the larger of the two propagations. N² and
    dT/dz
    are still those of the full interpolated series, but under
    ``sort="temperature"`` with ``resolution="noise"`` its order comes from a
    key averaged over the real samples (:func:`_real_key`; ``"sample"`` is
    the plain sample sort, as before); the standard errors are then
    propagated from the real samples
    (:func:`_real_sample_errors`), ``se_basis`` says so and the notes are
    empty. A refused *S* without *S_measured* leaves ``N2_se`` void, with its
    note, while ``dTdz_se`` is computed; a window holding fewer than
    SE_MIN_REAL_SAMPLES real samples has NaN errors (``se_short`` counts them).
    """
    _check_sort(sort)
    _check_resolution(resolution)
    win_times = np.asarray(win_times, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    n_win = len(win_times)
    T_real = _as_mask(T_measured, len(T), "T_measured")
    S_real = _as_mask(S_measured, len(T), "S_measured")
    # An interpolated temperature whose real samples are marked: the sort key
    # and the standard errors come from those (_real_key, _real_sample_errors).
    # Provenance, not a statistic, says a series is interpolated: float32
    # storage alone gives an interpolated series enough rounding noise to pass
    # sample_independence.
    wins: list[tuple[int, np.ndarray, np.ndarray]] = []

    if S is None or np.ndim(S) == 0:
        S_const = 35.0 if S is None else float(S)  # type: ignore[arg-type]
        S_arr = None
        S_real = None  # a fixed salinity has no samples to mark
    else:
        S_const = np.nan
        S_arr = np.asarray(S, dtype=np.float64)
    hotel = T_real is not None
    masked = hotel or S_real is not None

    N2 = np.full(n_win, np.nan)
    dTdz = np.full(n_win, np.nan)
    dTdz_T = np.full(n_win, np.nan)
    dTdz_rho = np.full(n_win, np.nan)
    N2_se = np.full(n_win, np.nan)
    dTdz_se = np.full(n_win, np.nan)

    depth = -gsw.z_from_p(P, lat)
    # Conservative temperature over the whole series, for what looks beyond the
    # window: _trend's fit over TSORT_TREND_SPAN windows (the temperature sort's
    # direction, and kappa's temperature order) and the real samples' noise.
    # Each window's own SA/CT are still formed from its samples below, so the
    # density path's arithmetic is unchanged.
    # kappa needs a salinity that varies sample to sample: with a constant one
    # the density and temperature orders coincide.
    want_kappa = S_arr is not None
    CT_all = None
    if sort == "temperature" or want_kappa:
        S_all = S_arr if S_arr is not None else np.full(len(P), S_const)
        CT_all = gsw.CT_from_t(gsw.SA_from_SP(S_all, P, lon, lat), T, P)
    ext_half = TSORT_TREND_SPAN * win_half_width
    fin = np.isfinite(P) & np.isfinite(T) & np.isfinite(depth)
    if S_arr is not None:
        fin &= np.isfinite(S_arr)
    r_all = np.flatnonzero(T_real & fin) if hotel and T_real is not None else None
    sigma_real = float("nan")
    if r_all is not None and CT_all is not None:
        sigma_real = _noise_sigma(CT_all[r_all])
    numbers = np.arange(len(T))

    for j, tau in enumerate(win_times):
        sel = np.abs(t - tau) <= win_half_width
        if not np.any(sel):
            continue
        Pw = P[sel]
        Tw = T[sel]
        zw = depth[sel]
        Sw = S_arr[sel] if S_arr is not None else None

        good = np.isfinite(Pw) & np.isfinite(Tw) & np.isfinite(zw)
        if Sw is not None:
            good &= np.isfinite(Sw)
        if np.sum(good) < min_samples:
            continue
        Pw, Tw, zw = Pw[good], Tw[good], zw[good]
        Sw = Sw[good] if Sw is not None else None
        if np.ptp(Pw) < min_dp:
            continue

        Sw_vals = Sw if Sw is not None else np.full(len(Pw), S_const)
        SA = gsw.SA_from_SP(Sw_vals, Pw, lon, lat)
        CT = gsw.CT_from_t(SA, Tw, Pw)
        sigma = gsw.sigma0(SA, CT)

        direction = trend_dir = 0
        key = None
        if CT_all is not None:
            ext = np.abs(t - tau) <= ext_half
            trend_dir, c1 = _trend(depth[ext], CT_all[ext], float(zw.min()), float(zw.max()))
            direction = trend_dir
            if sort == "temperature" and resolution == "noise" and direction != 0:
                if r_all is not None:
                    idx = np.flatnonzero(sel)[good]
                    direction, key = _real_key(
                        direction, c1, sigma_real, float(np.median(SA)), T, P, depth,
                        numbers, idx, r_all[ext[r_all]], r_all[sel[r_all]],
                    )
                else:
                    # The key is CT at the window's median SA (as in
                    # _stable_window) over the span, so salinity noise stays out.
                    idx_ext = np.flatnonzero(ext)
                    key_ext = gsw.CT_from_t(
                        np.full(idx_ext.size, np.median(SA)), T[ext], P[ext]
                    )
                    where = np.searchsorted(idx_ext, np.flatnonzero(sel)[good])
                    direction, key = _resolved_key(key_ext, where, c1, zw, direction)

        applied: list[np.ndarray] | None = [] if masked else None
        N2[j], dTdz[j], dTdz_rho[j], dTdz_T[j], N2_se[j], dTdz_se[j] = _stable_window(
            Pw, zw, Tw, SA, CT, sigma, lat, min_dp, sort=sort, direction=direction,
            want_kappa=want_kappa, key=key, kappa_direction=trend_dir, order_out=applied,
        )
        if applied:
            wins.append((j, np.flatnonzero(sel)[good], applied[0]))

    # Standard errors count every sample as an independent draw: void them for
    # an input that has no measurable sample noise (sample_independence), or
    # propagate them from the real samples of one whose real samples are marked.
    basis = ""
    short = (0, 0)
    if masked:
        at = np.cumsum(fin) - 1  # a sample's place among the finite ones
        S_fin = S_arr[fin] if S_arr is not None else np.full(int(fin.sum()), S_const)
        SA_fin = gsw.SA_from_SP(S_fin, P[fin], lon, lat)
        N2_se, dTdz_se, n2_note, dtdz_note, basis, short = _masked_errors(
            N2, dTdz, N2_se, dTdz_se,
            [(j, at[idx], order) for j, idx, order in wins],
            np.flatnonzero(fin), depth[fin], P[fin], SA_fin,
            gsw.CT_from_t(SA_fin, T[fin], P[fin]), lat,
            None if T_real is None else T_real[fin],
            None if S_real is None else S_real[fin], T, S_arr,
        )
    else:
        n2_note, dtdz_note = _se_notes(T, S_arr)
        if n2_note:
            N2_se[:] = np.nan
        if dtdz_note:
            dTdz_se[:] = np.nan
    return StratificationResult(
        N2=N2, dTdz=dTdz, dTdz_T=dTdz_T, dTdz_rho=dTdz_rho, N2_se=N2_se, dTdz_se=dTdz_se,
        N2_se_note=n2_note, dTdz_se_note=dtdz_note, se_basis=basis, se_short=short,
    )


def _check_sort(sort: str, allowed: tuple[str, ...] = SORT_MODES) -> None:
    """Raise ValueError unless *sort* is one of *allowed*."""
    if sort not in allowed:
        raise ValueError(f"sort={sort!r}: expected one of {list(allowed)}")


def _check_resolution(resolution: str) -> None:
    """Raise ValueError unless *resolution* is one of :data:`SORT_RESOLUTIONS`."""
    if resolution not in SORT_RESOLUTIONS:
        raise ValueError(
            f"resolution={resolution!r}: expected one of {list(SORT_RESOLUTIONS)}"
        )


def _slope(z: np.ndarray, x: np.ndarray) -> float:
    """Least-squares slope of *x* against *z*."""
    return float(np.polyfit(z, x, 1)[0])


def _noise_sigma(x: np.ndarray) -> float:
    """Per-sample white-noise standard deviation of a series, from the data.

    1.4826 * MAD of the second differences of *x* (in its measured order),
    over sqrt(6): a second difference removes a trend and its variance is six
    times a white noise's. Resolved ocean structure is smooth from one sample
    to the next, so it adds little (a 64 Hz JAC_T reads 2.0-2.2 mK, an FP07 in
    the same water ~0.1 mK); the MAD keeps sheets and spikes out. Differences
    across a non-finite sample are dropped. 0 for a series quantized more
    coarsely than its noise (a stable sort keeps its ties in measured order, so
    there is nothing to protect). NaN with fewer than eight differences.
    """
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    d2 = d2[np.isfinite(d2)]
    if d2.size < 8:
        return float("nan")
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    return float(1.4826 * mad / np.sqrt(6.0))


def sample_independence(x: npt.ArrayLike) -> str | None:
    """Why a series' samples cannot be counted as independent, or None.

    None means the sample-to-sample noise is measurable (or the series is too
    short, or too exactly a polynomial, to say): the noise-resolved sort and
    the standard errors of :func:`_stable_window` apply. Otherwise a short
    reason: the series is interpolated, low-passed, held, or quantized more
    coarsely than its noise (the ``SE_*`` constants give the rule and what it
    measured on real channels). The stratification functions then return NaN
    standard errors, which fail :func:`mixing_coefficients`' significance
    gate, and callers report the reason; unless the series is an interpolated
    one whose real samples the caller marks (``T_measured``), from which the
    errors are then propagated (:func:`_real_sample_errors`). N2 and dT/dz themselves are returned
    as computed; under ``resolution="noise"`` their sort key then has length 1
    (the plain sample sort), because no noise was measured to resolve.
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    d1 = np.diff(v)
    d1 = d1[np.isfinite(d1)]
    d2_all = v[2:] - 2.0 * v[1:-1] + v[:-2] if v.size >= 3 else np.empty(0)
    d2 = d2_all[np.isfinite(d2_all)]
    if d2.size < SE_MIN_SAMPLES:
        return None
    held = float(np.count_nonzero(d1 == 0.0)) / d1.size
    if held > SE_MAX_HELD:
        return (
            f"{100 * held:.0f}% of its samples repeat the one before (held, constant, "
            "or quantized more coarsely than its noise)"
        )
    s1 = float(np.median(np.abs(d1 - np.median(d1)))) / np.sqrt(2.0)
    c2 = d2_all - np.median(d2)
    s2 = float(np.median(np.abs(c2[np.isfinite(c2)]))) / np.sqrt(6.0)
    if not s1 > 0.0:
        return None
    ratio = s2 / s1
    if ratio >= SE_MIN_NOISE_RATIO:
        return None
    pair = np.isfinite(c2[1:]) & np.isfinite(c2[:-1])
    a, b = c2[:-1][pair], c2[1:][pair]
    den = 0.5 * (float(a @ a) + float(b @ b))
    if a.size < SE_MIN_SAMPLES // 2 or not den > 0.0:
        return None
    rho = float(a @ b) / den
    if rho <= SE_MAX_D2_RHO:
        return None
    return (
        "no measurable sample-to-sample noise (interpolated or low-passed: second "
        f"differences {ratio:.2f} of a white noise's against the first, lag-1 "
        f"correlation {rho:+.2f} where white noise gives -0.67)"
    )


def _se_notes(T: np.ndarray, S_arr: np.ndarray | None) -> tuple[str, str]:
    """``(N2_se note, dTdz_se note)`` for a stratification input (see above).

    Each is empty when that standard error stands. A refused temperature
    voids both; a refused per-sample salinity voids N2's only. A per-sample
    salinity that is one value throughout is a fixed salinity, not a series
    without noise, and is not judged.
    """
    t_note = _temperature_note(T)
    s_note = _salinity_note(S_arr)
    return "; ".join(x for x in (t_note, s_note) if x), t_note


def _temperature_note(T: np.ndarray) -> str:
    """``"temperature: <why>"`` when :func:`sample_independence` refuses *T*, else ""."""
    t_why = sample_independence(T)
    return f"temperature: {t_why}" if t_why else ""


def _salinity_note(S_arr: np.ndarray | None) -> str:
    """The same for a per-sample salinity (a constant one is not judged)."""
    s_why = None
    if S_arr is not None:
        finite = S_arr[np.isfinite(S_arr)]
        if finite.size and np.ptp(finite) > 0.0:
            s_why = sample_independence(S_arr)
    return f"salinity: {s_why}" if s_why else ""


def _as_mask(mask: npt.ArrayLike | None, n: int, name: str) -> np.ndarray | None:
    """A ``*_measured`` argument as a boolean array of length *n*, or None."""
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != (n,):
        raise ValueError(f"{name} has shape {arr.shape}; expected ({n},)")
    return arr


def _interp_weights(c: np.ndarray, at: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Weights of the real samples in ``sum(c * x)`` for a linear interpolant *x*.

    *at* are the sample numbers of the summed samples and *real* (increasing)
    those of the real samples; between two real samples the interpolant is
    their straight line in sample number (uniform sampling, so in time), and
    before the first or after the last it is that sample's value. Returns one
    weight per real sample; those of the samples that do not touch *at* are 0.
    """
    nr = real.size
    j = np.searchsorted(real, at, side="right") - 1
    lo = np.clip(j, 0, nr - 1)
    hi = np.clip(j + 1, 0, nr - 1)
    span = (real[hi] - real[lo]).astype(np.float64)
    frac = np.zeros(at.size)
    inner = (j >= 0) & (span > 0)
    frac[inner] = (at[inner] - real[lo[inner]]) / span[inner]
    w: np.ndarray = np.bincount(lo, c * (1.0 - frac), nr) + np.bincount(hi, c * frac, nr)
    return w


def _bracket_scatter(z: np.ndarray, x: np.ndarray, sigma: float) -> float:
    """Per-real-sample scatter of a window: *sigma*, or the bracket's misfit if larger.

    *z*, *x* are the depths and values of the real samples that set the
    interpolant inside the window. With three or more, the rms residual of
    their least-squares line (m - 2 degrees of freedom) replaces *sigma* when
    it is the larger, as in :func:`_line_se`. Three, not four: one degree of
    freedom is a poor estimate, but it is only ever used to RAISE the error,
    and a window with three real samples is where structure the samples do
    not resolve hurts most (see :func:`_real_sample_errors`).
    """
    m = z.size
    if m < 3:
        return sigma
    zc = z - np.mean(z)
    sxx = float(zc @ zc)
    if not sxx > 0.0:
        return sigma
    xc = x - np.mean(x)
    resid = xc - (float(zc @ xc) / sxx) * zc
    return max(sigma, float(np.sqrt(float(resid @ resid) / (m - 2))))


def _real_sample_errors(
    wins: list[tuple[int, np.ndarray, np.ndarray]],
    n_win: int,
    sample: np.ndarray,
    z: np.ndarray,
    P: np.ndarray,
    SA: np.ndarray,
    CT: np.ndarray,
    lat: float,
    T_real: np.ndarray | None,
    b_real: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, str, str, tuple[int, int]]:
    """Standard errors of N² and dT/dz for an interpolated temperature.

    For a series whose real samples the caller marked (*T_real*; perturb's
    hotel merge records them), whatever :func:`sample_independence` says of
    it (float32 storage alone lets an interpolated series pass). With *T_real*
    None only ``N2_se`` is computed, from *b_real* (an interpolated salinity
    beside a real temperature sensor). The 64 Hz
    samples of such a series are not draws: between two real samples they are
    a line (or a pchip curve) through them. So the error is propagated from
    the real samples: a window's dT/dz is, the sort aside, a linear
    combination ``sum_i c_i x_i`` of its samples (the least-squares slope:
    ``c_i = (z_i - mean z) / Sxx``), each ``x_i`` a linear interpolation of
    the two real samples around it, hence ``sum_j w_j y_j`` over the real
    samples ``y_j`` that set the interpolant inside the window: those inside
    it and the nearest one on each side (the bracket). Then

        ``dTdz_se = s_T * sqrt(sum_j w_j^2)``

    and, for the difference of the deep- and shallow-half means *dz* apart
    (``c_i = +1/n2`` and ``-1/n1``),

        ``N2_se = g * s_b * sqrt(sum_j w_j^2) / dz``

    with the buoyancy variable ``b = beta*SA - alpha*CT`` of
    :func:`_stable_window`. A window between two real samples a depth ``D``
    apart gives ``sqrt(2) * s_T / D``, the error of a two-point difference.

    ``s_T`` (``s_b``) is the per-real-sample scatter, the larger of

    - :func:`_noise_sigma` of the cast's real samples in measured order. At a
      real CTD's 1-5 s spacing the second differences hold ocean structure as
      well as sensor noise, so in expectation this is no smaller than the
      sensor noise. That does NOT make the errors conservative: the MAD keeps
      sheets out of it, and the Monte Carlo below finds them too small
      wherever the real samples do not resolve the structure;
    - with three or more real samples in the bracket, the rms residual of
      their least-squares line (:func:`_bracket_scatter`).

    A formula that treats the bracket as the fitted points (``s_T /
    sqrt(Sxx)`` over the bracket's depths, ``sqrt(1/n1 + 1/n2)`` over its
    halves) was tried first and is TOO SMALL, by 1.0-2.0x (z-score sd, 72
    configurations of a linear profile; worst with one real sample in the
    window): the two outer samples enter only through the part of their
    intervals inside the window, and the bracket's depth span is wider than
    the window the gradient was fitted in.

    Scope, from a Monte Carlo (2026-12; 2-dbar windows at 0.1 and 0.3 m/s,
    real samples at 0.2, 0.5 and 1 Hz with 0.5-5 mK of white noise, pchip and
    linear to 64 Hz, 3e-4 to 3e-2 K/m; 2,000 windows in each of 180
    configurations per case; z = error / reported error, sd 1 when honest):

    By the number of real samples INSIDE a window, under the temperature sort
    (:func:`_real_key`), pooled and (by configuration with >= 300 windows):

    - linear profile: 2 inside, dT/dz 0.90 (0.78-1.01), N² 0.88 (0.78-0.97);
      3 inside 0.93 (0.84-1.01) and 0.92 (0.83-1.00); 5 or more 0.95
      (0.88-1.09) and 0.94 (0.86-1.09); mean z within 0.07 throughout. One
      inside (refused, SE_MIN_REAL_SAMPLES): 1.22 (1.01-1.42) and 1.32
      (1.11-1.53);
    - smooth structure (1.5 mK at 2, 4.5 and 10 m): 2 inside 1.25 (0.89-1.56)
      and 1.31 (0.91-1.65), TOO SMALL (above 1.3) in 14 and 20 of 30
      configurations: real samples 1.5 m apart do not resolve the 2-m scale;
      3 inside 0.93 (0.78-1.03) and 0.97 (0.84-1.13); 5 or more 0.94
      (0.61-1.21) and 0.98 (0.64-1.38);
    - a staircase (3-m steps, 0.3-m interfaces): TOO SMALL at every count: 2
      inside 2.35 (0.78-6.48) and 1.58 (0.77-2.47); 4 inside 1.88 (to 6.29)
      and 1.57 (to 4.75); 5 or more 1.21 (to 4.88) and 1.06 (to 3.61); above
      1.3 in 52 (dT/dz) and 48 (N²) of 240 groups. The MAD keeps sheets out of
      the scatter, so steps the real samples under-sample are not in the error.

    With 2e-3 of salinity noise on a linear profile N² read 0.92 (0.80-1.15)
    with 2 inside and 0.95 (0.84-1.07) with 5 or more (dT/dz mean z to +0.34
    there, which is not noise: the sort fits CT at the window's median SA, the
    unsorted truth CT at each sample's, 6e-5 K/m apart on the noise-free field
    with 2e-3 /m of salinity gradient).

    Arguments are the cast's finite samples: *sample* their sample numbers
    (increasing; gaps where samples were dropped), *z*, *P*, *SA*, *CT*;
    *wins* the ``(k, indices, order)`` of each window that holds a value,
    *order* the order :func:`_stable_window` applied (the parcel each
    position holds); *b_real*
    the real samples of the buoyancy variable (*T_real* and the salinity's
    real samples), or None when the salinity's are unknown: N2_se is then
    not computed. Returns ``(N2_se, dTdz_se, basis, why_not, short)``: NaN
    where a window holds fewer than SE_MIN_REAL_SAMPLES real samples
    (*short* counts those, and the windows); *why_not* says why
    nothing could be computed at all (then *basis* is "").

    The sort. The fitted series is the measured one placed in the order
    applied, so each sample's coefficient is that of the position it was put
    in (``c[order] = c_position``), and the weights follow: the error is that
    of the value actually computed, GIVEN the order. What is left out is the
    order's own dependence on the noise. Under ``resolution="noise"`` the
    order comes from :func:`_real_key`, a key averaged over real samples
    until it resolves the trend, and the Monte Carlo above (which sorts)
    shows the omission does not matter there: mean z within 0.08 and a
    fraction of windows 3 errors from zero within 0.05 of that under
    ``sort="none"`` in every one of 150 configurations (windows with four or
    more inside). Under
    ``resolution="sample"`` the raw samples are ordered, real-sample noise is
    sorted into the VALUE where it rivals the gradient across the real
    samples' spacing (mean z to -1.5 and up to 0.96 of windows passing where
    0.49 do unsorted in our grid; -1.76 and 0.98 in a review's), and the
    error does not contain that bias.

    Also not in it: the interpolant's own shape. The weights assume a linear
    interpolation in sample number, whatever ``hotel.interpolation`` was:
    for pchip and cubic the true weights (brute force) have a norm 0.96x and
    0.90x of these and reach further real samples, with z sd 0.93-1.01 in a
    review Monte Carlo; quadratic and slinear are treated the same. A held
    interpolation (nearest, previous, next, zero) is treated as a linear one
    too, though the series is stepped: untested. And as everywhere here,
    these are errors of the window's own line, not of its gradient as an
    estimate of a larger-scale background (:func:`_stable_window`).
    """
    N2_se = np.full(n_win, np.nan)
    dTdz_se = np.full(n_win, np.nan)
    # Windows are counted short on the series that is marked: the temperature,
    # or the buoyancy variable when only the salinity is.
    count_on = T_real if T_real is not None else b_real
    r_t = np.flatnonzero(T_real) if T_real is not None else np.empty(0, dtype=np.intp)
    sigma_t = float("nan")
    if T_real is not None:
        sigma_t = _noise_sigma(CT[r_t]) if r_t.size else float("nan")
        if not np.isfinite(sigma_t):
            return N2_se, dTdz_se, "", (
                f"its {r_t.size} real sample(s) in the cast are too few to measure "
                "their scatter (ten are needed)"
            ), (0, len(wins))
    r_b = np.flatnonzero(b_real) if b_real is not None else np.empty(0, dtype=np.intp)
    d2 = np.zeros((2, 0))
    if r_b.size >= 3:
        d2 = np.stack([x[2:] - 2.0 * x[1:-1] + x[:-2] for x in (SA[r_b], CT[r_b])])
    counts: list[int] = []
    n_short = 0
    for k, idx, order in wins:
        if count_on is None or int(np.count_nonzero(count_on[idx])) < SE_MIN_REAL_SAMPLES:
            n_short += 1
            continue
        n = idx.size
        zs = z[idx[np.argsort(P[idx], kind="stable")]]  # the positions' depths
        zc = zs - np.mean(zs)
        sxx = float(zc @ zc)
        if T_real is not None and sxx > 0.0:
            # Position j holds parcel order[j]: that parcel's coefficient in
            # the slope is the position's.
            c = np.empty(n)
            c[order] = zc / sxx
            w = _interp_weights(c, sample[idx], sample[r_t])
            used = np.flatnonzero(w != 0.0)
            # (A window held at one real sample has no gradient: its weight is
            # the sum of the centered depths, zero to rounding.)
            if used.size >= 2:
                br = r_t[used]
                dTdz_se[k] = _bracket_scatter(z[br], CT[br], sigma_t) * float(np.sqrt(w @ w))
                counts.append(int(used.size))
        half = n // 2
        if r_b.size < 2 or half < 1 or d2.shape[1] < 8:
            continue
        if b_real is None or int(np.count_nonzero(b_real[idx])) < SE_MIN_REAL_SAMPLES:
            continue
        dz_pair = float(np.mean(zs[half:]) - np.mean(zs[:half]))
        if not dz_pair > 0.0:
            continue
        c = np.empty(n)
        c[order[:half]] = -1.0 / half
        c[order[half:]] = 1.0 / (n - half)
        w = _interp_weights(c, sample[idx], sample[r_b])
        used = np.flatnonzero(w != 0.0)
        if used.size < 2:
            continue
        sa_m, ct_m, p_m = float(np.mean(SA[idx])), float(np.mean(CT[idx])), float(np.mean(P[idx]))
        alpha, beta = float(gsw.alpha(sa_m, ct_m, p_m)), float(gsw.beta(sa_m, ct_m, p_m))
        db = beta * d2[0] - alpha * d2[1]
        sigma_b = 1.4826 * float(np.median(np.abs(db - np.median(db)))) / np.sqrt(6.0)
        br = r_b[used]
        s_b = _bracket_scatter(z[br], beta * SA[br] - alpha * CT[br], sigma_b)
        N2_se[k] = float(gsw.grav(lat, p_m)) * s_b * float(np.sqrt(w @ w)) / dz_pair
        if T_real is None:
            counts.append(int(used.size))
    short = (n_short, len(wins))
    if not counts:
        if T_real is None and r_b.size < 10:
            return N2_se, dTdz_se, "", (
                f"its {r_b.size} real sample(s) in the cast are too few to measure "
                "their scatter (ten are needed)"
            ), short
        return N2_se, dTdz_se, "", (
            f"none of its {len(wins)} window(s) holds {SE_MIN_REAL_SAMPLES} of its real "
            "samples, the fewest a standard error is propagated from"
        ), short
    if T_real is None:
        return N2_se, dTdz_se, (
            f"{SALINITY_BASIS}: N2_se propagated from its {r_b.size} real samples "
            f"(median {int(np.median(counts))} set each window's value); {short[0]} of "
            f"{short[1]} windows hold fewer than {SE_MIN_REAL_SAMPLES} real samples and "
            "have none"
        ), "", short
    basis = se_basis_text(r_t.size, int(np.median(counts)), sigma_t, short)
    return N2_se, dTdz_se, basis, "", short


def se_basis_text(n_real: int, per_window: int, sigma: float, short: tuple[int, int]) -> str:
    """The ``se_basis`` sentence of :func:`_real_sample_errors`."""
    return (
        f"interpolated reference: standard errors propagated from its {n_real} real "
        f"samples (median {per_window} set each window's values), per-sample scatter "
        f"{1e3 * sigma:.3g} mK (sensor noise plus structure at the real samples' "
        f"spacing); {short[0]} of {short[1]} windows hold fewer than "
        f"{SE_MIN_REAL_SAMPLES} real samples and have none"
    )


def _real_key(
    direction: int,
    c1: float,
    sigma: float,
    sa_med: float,
    T: np.ndarray,
    P: np.ndarray,
    z: np.ndarray,
    sample: np.ndarray,
    idx: np.ndarray,
    r_ext: np.ndarray,
    r_in: np.ndarray,
) -> tuple[int, np.ndarray | None]:
    """:func:`_resolved_key` for an interpolated temperature, counted in REAL samples.

    The 64 Hz samples of an interpolated series carry no noise of their own
    (:func:`sample_independence`), so :func:`_resolved_key` finds nothing to
    resolve and the raw samples are sorted: the real samples' noise, which the
    interpolant carries from one to the next, is ordered into a gradient
    exactly as a real sensor's was before the noise-resolved sort. Here the
    same rule is applied where the noise lives. The box-car length is
    ``m = ceil((TSORT_RESOLVE_SNR * sigma / (|c1| * dz))^(2/3))`` made odd,
    with *sigma* the real samples' scatter (:func:`_noise_sigma` over the
    cast's real samples) and ``dz`` their spacing in depth inside the window;
    the real samples' temperature (CT at the window's median SA, *sa_med*) is
    averaged over m of them and carried to the window's samples by linear
    interpolation in sample number, the interpolation
    :func:`_real_sample_errors` assumes. The measured (interpolated) values
    are then placed in that key's order.

    *idx* are the window's samples, *r_ext* the real samples of the trend span
    and *r_in* those inside the window (all indices into *T*, *P*, *z*,
    *sample*). Returns ``(direction, key)`` as :func:`_resolved_key` does:
    ``(direction, None)`` when m is 1 or the scatter is unknown (sort the raw
    samples), ``(0, None)`` when fewer than two lengths m of real samples fit
    in the window, or it holds fewer than two real samples (keep the measured
    order).

    Sorting the real samples and re-interpolating was considered instead and
    rejected: it changes the values between real samples (the product's own
    profile), where this only reorders the samples the series already has, as
    every other sort here does.
    """
    n_in = r_in.size
    if n_in < 2:
        return 0, None
    dz = float(np.ptp(z[r_in])) / (n_in - 1)
    if not (np.isfinite(sigma) and sigma > 0.0 and dz > 0.0 and abs(c1) > 0.0):
        return direction, None
    m_raw = (TSORT_RESOLVE_SNR * sigma / (abs(c1) * dz)) ** (2.0 / 3.0)
    if m_raw <= 1.0:
        return direction, None
    if m_raw > n_in:
        return 0, None
    m = int(np.ceil(m_raw)) | 1
    if n_in // m < 2:
        return 0, None
    key_real = gsw.CT_from_t(np.full(r_ext.size, sa_med), T[r_ext], P[r_ext])
    ref = float(np.median(key_real))
    kernel = np.ones(m)
    smooth = ref + np.convolve(key_real - ref, kernel, mode="same") / np.convolve(
        np.ones(r_ext.size), kernel, mode="same"
    )
    return direction, np.interp(sample[idx], sample[r_ext], smooth)


#: In a void note: the series IS marked as interpolated, and says why its real
#: samples gave no error (perturb words its warning by this).
MARKED_NOTE = "interpolated onto this grid with its real samples marked"
#: How ``se_basis`` starts when only the salinity is interpolated: it then
#: covers ``N2_se`` alone (``dTdz_se`` is the real temperature sensor's own).
SALINITY_BASIS = "interpolated salinity"


def _masked_errors(
    N2: np.ndarray,
    dTdz: np.ndarray,
    N2_se: np.ndarray,
    dTdz_se: np.ndarray,
    wins: list[tuple[int, np.ndarray, np.ndarray]],
    sample: np.ndarray,
    z: np.ndarray,
    P: np.ndarray,
    SA: np.ndarray,
    CT: np.ndarray,
    lat: float,
    T_real: np.ndarray | None,
    S_real: np.ndarray | None,
    T: np.ndarray,
    S_arr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, str, str, str, tuple[int, int]]:
    """The standard errors when a mask says which samples of T and/or S are real.

    Returns ``(N2_se, dTdz_se, N2_se note, dTdz_se note, se_basis, se_short)``.
    A series with a mask is interpolated BY PROVENANCE and takes the
    real-sample path (:func:`_real_sample_errors`) whatever
    :func:`sample_independence` says of it; one without a mask is judged by
    that statistic as before.

    - *T_real* given: both errors from the real samples. ``N2_se`` is
      propagated from the temperature's real samples and, when the salinity
      is marked on different ones, from those too, the larger of the two
      being kept: each set of knots carries its own series' noise whole and
      the other's interpolated between its knots. A refused S without a mask
      leaves ``N2_se`` void, with its note.
    - only *S_real* given (a real temperature sensor with an interpolated
      salinity): ``dTdz_se`` stays the sensor's own; ``N2_se`` is propagated
      from the salinity's real samples, with the buoyancy scatter measured at
      those (it then counts the temperature's noise at one sample in 64 or so
      as if it were all of them: slightly too large). A refused, unmarked T
      voids both, as without masks.
    - Nothing computable (*why_not* of :func:`_real_sample_errors`): void, and
      the note says the series is marked and why that did not help.
    """
    nan = np.full(N2_se.shape, np.nan)
    t_note = "" if T_real is not None else _temperature_note(T)
    s_note = "" if S_real is not None else _salinity_note(S_arr)
    if t_note:
        return nan, nan.copy(), "; ".join(x for x in (t_note, s_note) if x), t_note, "", (0, 0)
    live = [w for w in wins if np.isfinite(dTdz[w[0]])]
    b_real: np.ndarray | None = None
    if not s_note:
        b_real = T_real if T_real is not None else S_real
    n2_r, dt_r, basis, why_not, short = _real_sample_errors(
        live, N2_se.size, sample, z, P, SA, CT, lat, T_real, b_real
    )
    if (
        not s_note
        and T_real is not None
        and S_real is not None
        and not np.array_equal(T_real, S_real)
    ):
        # The salinity's real samples are not the temperature's (a conductivity
        # shifted by ct_align, a hotel salinity with refilled samples): the
        # buoyancy variable has two sets of knots. Each set carries its own
        # series' noise whole and the other's interpolated, so the larger of
        # the two propagations is taken (NaN where either has none).
        n2_s = _real_sample_errors(live, N2_se.size, sample, z, P, SA, CT, lat, None, S_real)[0]
        n2_r = np.maximum(n2_r, n2_s)
    n2_r[~np.isfinite(N2)] = np.nan
    if T_real is None:
        if why_not:
            return nan, dTdz_se, f"salinity: {MARKED_NOTE}, but {why_not}", "", "", short
        return n2_r, dTdz_se, "", "", basis, short
    if why_not:
        note = f"temperature: {MARKED_NOTE}, but {why_not}"
        return nan, nan.copy(), note, note, "", short
    if b_real is None:
        note = s_note + " (and no S_measured says which of its samples are real)"
        return nan, dt_r, note, "", basis, short
    if np.isfinite(N2).any() and not np.isfinite(n2_r).any():
        note = (
            f"salinity: {MARKED_NOTE}, but no window holds {SE_MIN_REAL_SAMPLES} of its "
            "real samples and enough of them to measure their scatter"
        )
        return nan, dt_r, note, "", basis, short
    return n2_r, dt_r, "", "", basis, short


_SHORT_RE = re.compile(r"(\d+) of (\d+) windows hold fewer")
_SCATTER_RE = re.compile(r"scatter (\S+?)(?: to (\S+))? mK")
# The two pooled sentences, each anchored on its own opening words: an
# interpolated reference's (or salinity's), and real sensors' when some of them
# were refused. " in N of M profiles" searched for anywhere also matched the
# real-sensor sentence, whose profiles were then counted as interpolated.
_POOLED_RE = re.compile(
    rf"^(?:interpolated reference: standard errors|{re.escape(SALINITY_BASIS)}: N2_se) "
    r"propagated from its real samples in (\d+) of (\d+) profiles"
)
_REAL_POOLED_RE = re.compile(r"^standard errors stand in \d+ of (\d+) profiles; ")
_POOLED_VOID_RE = re.compile(r"; (\d+) of \d+ profiles have no standard error \((.*)\)$")
_ALL_VOID_RE = re.compile(r" \(all (\d+) profiles\)$")


def pool_se_basis(
    bases: list[str], voids: list[str], counts: list[int] | None = None
) -> tuple[str, str]:
    """``(se_basis, se_void)`` of a product that pools several profiles.

    *bases* and *voids* hold each profile's ``se_basis`` and void note (""
    where it has none; both "" for a real sensor, whose errors stand on their
    own). An entry may itself be a pooled text (a combo pools binned files):
    its counts are read back and summed, so pooling pooled products gives the
    text of pooling their profiles at once. A pooled text states its own
    counts, and a single profile's text stands for one profile; an entry with
    no text at all states nothing, and stands for *counts[i]* profiles (1
    when *counts* is None: a binned file's caller passes its profile count).
    The product is void only when EVERY profile is: then the first reason,
    with the count. Otherwise the basis says in how many profiles the errors
    were propagated from real samples, the range of their scatter, the windows
    without an error summed over them, and how many profiles have none and
    why (the first reason). Real sensors with none refused say nothing. One
    entry alone keeps its own text.
    """
    if counts is None:
        counts = [1] * len(bases)
    if not len(bases) == len(voids) == len(counts):
        raise ValueError(
            f"pool_se_basis: {len(bases)} bases, {len(voids)} voids, {len(counts)} counts"
        )
    if len(bases) == 1:
        return (bases[0], "") if bases[0] else ("", voids[0])
    n = n_basis = n_void = k = w = 0
    first_void = ""
    scatter: list[float] = []
    heads: list[str] = []
    for b, v, count in zip(bases, voids, counts, strict=True):
        if b:
            mv = _POOLED_VOID_RE.search(b)
            if mv:
                n_void += int(mv.group(1))
                first_void = first_void or mv.group(2)
            mr = _REAL_POOLED_RE.match(b)
            if mr:
                # Real sensors, some refused: profiles, and the refusals above.
                n += int(mr.group(1))
                continue
            body = b[: mv.start()] if mv else b  # never parse a void reason
            m = _POOLED_RE.match(body)
            n_basis += int(m.group(1)) if m else 1
            n += int(m.group(2)) if m else 1
            ms = _SHORT_RE.search(body)
            if ms:
                k, w = k + int(ms.group(1)), w + int(ms.group(2))
            msc = _SCATTER_RE.search(body)
            scatter.extend(float(g) for g in (msc.groups() if msc else ()) if g)
            heads.append(b)
        elif v:
            ma = _ALL_VOID_RE.search(v)
            c = int(ma.group(1)) if ma else 1
            n, n_void = n + c, n_void + c
            first_void = first_void or _ALL_VOID_RE.sub("", v)
        else:
            n += int(count)
    if n_void == n:
        return "", f"{first_void} (all {n} profiles)"
    tail = f"; {n_void} of {n} profiles have no standard error ({first_void})" if n_void else ""
    if not n_basis:
        # Real sensors, some of them refused.
        return (f"standard errors stand in {n - n_void} of {n} profiles" + tail) if tail else "", ""
    head = (
        f"{SALINITY_BASIS}: N2_se propagated from its real samples"
        if all(h.startswith(SALINITY_BASIS) for h in heads)
        else "interpolated reference: standard errors propagated from its real samples"
    )
    sc = ""
    if scatter:
        sc = (
            f", per-sample scatter {min(scatter):.3g} to {max(scatter):.3g} mK (sensor noise "
            "plus structure at the real samples' spacing)"
        )
    return (
        f"{head} in {n_basis} of {n} profiles{sc}; {k} of {w} windows hold fewer than "
        f"{SE_MIN_REAL_SAMPLES} real samples and have none" + tail
    ), ""


def _resolved_key(
    key_ext: np.ndarray, where: np.ndarray, c1: float, zw: np.ndarray, direction: int
) -> tuple[int, np.ndarray | None]:
    """Sort key averaged to the noise-limited resolution (see SORT_RESOLUTIONS).

    *key_ext* is the temperature over the trend span in measured order and
    *where* the window's samples in it; *c1* the trend [K/m] and *zw* the
    window's depths. Returns ``(direction, key)``: the box-car mean of
    *key_ext* over m samples at the window's samples, ``(direction, None)``
    when m is 1 or the noise cannot be measured (sort the raw samples), and
    ``(0, None)`` when fewer than two lengths m fit in the window (the trend
    is not resolved above the noise: keep the measured order).
    """
    n = len(zw)
    sigma = _noise_sigma(key_ext)
    dz = float(np.ptp(zw)) / max(n - 1, 1)
    if not (np.isfinite(sigma) and sigma > 0.0 and dz > 0.0 and abs(c1) > 0.0):
        return direction, None
    m_raw = (TSORT_RESOLVE_SNR * sigma / (abs(c1) * dz)) ** (2.0 / 3.0)
    if m_raw <= 1.0:
        return direction, None
    if m_raw > n:  # also keeps the integer below finite
        return 0, None
    m = int(np.ceil(m_raw)) | 1  # odd, so the mean is centered on its sample
    if n // m < 2:
        return 0, None
    ok = np.isfinite(key_ext)
    kernel = np.ones(m)
    # Offset by the median so the running sums keep the mK digits.
    ref = float(np.median(key_ext[ok]))
    num = np.convolve(np.where(ok, key_ext - ref, 0.0), kernel, mode="same")
    den = np.convolve(ok.astype(np.float64), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = ref + num / den
    return direction, smooth[where]


def _trend(
    z_ext: np.ndarray, ct_ext: np.ndarray, z_lo: float, z_hi: float
) -> tuple[int, float]:
    """Which way a temperature sort runs across the window ``[z_lo, z_hi]``.

    +1 where conservative temperature rises with depth, -1 where it falls, and 0
    -- keep the measured order -- where that is not resolved. Decided from a
    quadratic fit over a span :data:`TSORT_TREND_SPAN` times the window
    (*z_ext*, *ct_ext*), not from the window itself, for two reasons:

    - an overturn larger than about half the window reverses the window's own
      trend, and sorting along it would keep the overturn unstable;
    - at a temperature extremum there is no monotonic background, and any sort
      would invent a gradient of the window's temperature range. The vertex of
      the quadratic marks the extremum: inside the window, the result is 0.

    Also 0 where the fitted gradient at the window center is below
    :data:`TSORT_MIN_TREND`, where the fitted change across the window is below
    :data:`TSORT_SNR` times the scatter about the fit (a sort would order noise),
    or where there are fewer than six finite samples. 0 is always safe: the
    measured order is immune to salinity and invents nothing.

    Returns ``(direction, c1)`` with *c1* the fitted gradient at the window
    center [K/m] (0.0 where no fit was made).
    """
    ok = np.isfinite(z_ext) & np.isfinite(ct_ext)
    if int(np.count_nonzero(ok)) < 6:
        return 0, 0.0
    zc = 0.5 * (z_lo + z_hi)
    zz = z_ext[ok] - zc
    if np.ptp(zz) <= 0:
        return 0, 0.0
    coef = np.polyfit(zz, ct_ext[ok], 2)
    c2, c1 = float(coef[0]), float(coef[1])
    if c2 != 0.0:
        vertex = -c1 / (2.0 * c2)
        if z_lo - zc <= vertex <= z_hi - zc:
            return 0, c1
    if not abs(c1) >= TSORT_MIN_TREND:
        return 0, c1
    resid = ct_ext[ok] - np.polyval(coef, zz)
    sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    if abs(c1) * (z_hi - z_lo) < TSORT_SNR * sigma:
        return 0, c1
    return (1 if c1 > 0 else -1), c1


def _temperature_order(ct_key: np.ndarray, direction: int, pos_order: np.ndarray) -> np.ndarray:
    """Parcel order for a temperature sort of one window.

    The k-th shallowest position gets the k-th coldest parcel for *direction*
    +1, the k-th warmest for -1, and the measured order (*pos_order*) for 0
    (see :func:`_trend`). *ct_key* is the temperature itself or its
    noise-resolved average (:func:`_resolved_key`).
    """
    if direction == 0:
        return pos_order
    ascending = np.argsort(ct_key, kind="stable")
    return ascending if direction > 0 else ascending[::-1]


def _line_se(z: np.ndarray, x: np.ndarray, sigma: float) -> tuple[float, float]:
    """``(s, Sxx)`` for the standard error of a line through *x* against *z*.

    *s* is the per-sample scatter: the rms residual of the least-squares line
    (n - 2 degrees of freedom), but not less than the sensor noise *sigma*. A
    sort can take noise out of the residuals (noise sorted along a weak trend
    lies on a smooth curve), so the residuals alone could understate the error
    of a sorted profile. NaN with fewer than three samples.

    ``s / sqrt(Sxx)`` is the standard error of the slope when the residuals are
    independent draws about a line, and only then. Structure the line does not
    fit raises *s*, which makes the error conservative where the structure is
    resolved inside a strong gradient, but it does NOT make it honest in
    general: correlated residuals carry fewer independent samples than n, and a
    window lying inside one overturn fits a tight line to the wrong gradient.
    :func:`_stable_window` gives the measured scope.
    """
    n = len(z)
    if n < 3:
        return float("nan"), float("nan")
    zc = z - np.mean(z)
    sxx = float(zc @ zc)
    if not sxx > 0.0:
        return float("nan"), float("nan")
    xc = x - np.mean(x)
    resid = xc - (float(zc @ xc) / sxx) * zc
    s = float(np.sqrt(float(resid @ resid) / (n - 2)))
    if np.isfinite(sigma):
        s = max(s, sigma)
    return s, sxx


def _stable_window(
    Pw, zw, Tw, SAw, CTw, sigmaw, lat, min_dp, sort=DEFAULT_SORT, direction=0, want_kappa=True,
    key=None, kappa_direction=None, order_out=None,
):
    """N², dT/dz, the two sort_kappa gradients and two standard errors for one window.

    Reconstructs a reference profile in which the k-th shallowest position holds
    the k-th parcel of the chosen order:

    - ``"density"``: least dense first (Thorpe-sorted to static stability);
    - ``"temperature"``: by conservative temperature, the way *direction* says
      (:func:`_temperature_order`; 0 keeps the measured order);
    - ``"none"``: the measured order.

    Returns ``(N2, dTdz, dTdz_rho, dTdz_T, N2_se, dTdz_se)``: N² from
    ``gsw.Nsquared`` between the shallow/deep-half means of the reference
    profile's (SA, CT) (NaN if the half-mean pressure separation is below
    ``min_dp/2``), dT/dz as the least-squares slope of its *conservative*
    temperature (θ) vs depth, the two sort_kappa gradients, and the one-sigma
    standard errors of N² and dT/dz.

    Under ``"temperature"`` the parcels are ordered by *key* when one is given
    (:func:`_resolved_key`: the temperature at the sensor's noise-limited
    resolution, aligned with the samples), else by the temperature itself.
    The sort_kappa gradients always order the raw samples, along
    *kappa_direction* (default *direction*), so that diagnostic and its
    thresholds do not depend on the sort resolution. *order_out*, when a list,
    receives the order applied (the parcel index each position holds).

    Standard errors (:func:`_line_se`): ``dTdz_se = s_T / sqrt(Sxx)`` with
    ``s_T`` the rms residual of the fitted line through the reordered
    temperature, not less than the temperature's per-sample noise
    (:func:`_noise_sigma` on the window in measured order). ``N2_se = g * s_b *
    sqrt(1/n1 + 1/n2) / dz`` for the two half-means *dz* apart, with ``s_b`` the
    same for the buoyancy variable ``b = beta*SA - alpha*CT`` (alpha, beta at
    the window mean), whose measured noise carries the temperature's, the
    conductivity's and their correlation. An error common to the window
    (calibration, a salinity bias) is not in them.

    Scope, from a Monte Carlo against the noise-free sorted field (2026-12;
    0.15-1 m/s, 1- to 4-s windows of 64 Hz samples, 3e-4 to 3e-2 K/m, noise
    0.5-5 mK, 400 windows per configuration; z = error / reported standard
    error, whose standard deviation is 1 for an honest error):

    - white noise on a linear profile: honest. z sd 0.89-1.06 for dT/dz and
      0.90-1.08 for N² over 100 configurations;
    - white noise on a staircase or on overturns smaller than the window:
      honest to conservative (too large). 0.24-1.06 (staircase) and 0.47-1.08
      (0.09 m Thorpe scale), the low end at 1e-2 K/m and above, where the
      structure's misfit dwarfs the noise;
    - red noise, AR(1) with phi = 0.9 and the same total variance: TOO SMALL,
      by 4.2-8.5x on a linear profile (median 5.4x, 100 configurations).
      Nothing here detects it (:func:`sample_independence` passes it), and
      the sort's inflation mostly survives it too (1.18-1.55x where the
      raw-sample sort read 1.25-1.67x, 22 configurations);
    - a window lying inside one overturn (0.6-m windows in overturns of 1-m
      wavelength): TOO SMALL, z sd 3.6-26 at 1e-3 K/m and above with 0.5 mK of
      noise, and the same under ``resolution="sample"`` and ``sort="none"``.
      The line fits the overturn's limb tightly; the background gradient is
      not in the window to compare with.

    So the standard errors are sensor-noise errors of the window's own line.
    They are not the error of the window's gradient as an estimate of a
    larger-scale background.

    The temperature order is keyed on CT formed with the window's median SA, so
    salinity noise cannot reorder it (dCT/dSA is about -0.01 to -0.03 K per
    g/kg at fixed in-situ temperature, so a 0.5 g/kg spike moves a parcel's CT
    by 5-15 mK). Under ``"temperature"`` that same CT gives dT/dz. With
    *want_kappa*, the last two values are the slopes of the per-sample CT in
    density order and in temperature order, whatever *sort* is, so
    :func:`sort_kappa` compares the two orders on the same values and gives the
    same kappa under every sort. They are NaN otherwise, and also where the
    measured-order slope is under :data:`KAPPA_MIN_DTDZ` (such a window does not
    vote). Inputs must be finite with length ≥ 2.
    """
    _check_sort(sort)
    pos_order = np.argsort(Pw, kind="stable")
    p_stable = Pw[pos_order]
    z_stable = zw[pos_order]
    den_order = np.argsort(sigmaw, kind="stable")
    ct_key = gsw.CT_from_t(np.full(len(Pw), np.median(SAw)), Tw, Pw)
    t_order = _temperature_order(ct_key if key is None else key, direction, pos_order)
    dTdz_rho = dTdz_T = np.nan
    if want_kappa and abs(_slope(z_stable, CTw[pos_order])) >= KAPPA_MIN_DTDZ:
        dTdz_rho = _slope(z_stable, CTw[den_order])
        if key is None and kappa_direction in (None, direction):
            kappa_order = t_order
        else:
            kappa_order = _temperature_order(
                ct_key, direction if kappa_direction is None else kappa_direction, pos_order
            )
        dTdz_T = _slope(z_stable, CTw[kappa_order])
    # Fit the conservative-temperature gradient (not in-situ T): the adiabatic
    # lapse rate is a reversible gradient that produces no thermal variance, so
    # the Osborn-Cox K_T/Gamma denominator must use dCT/dz (audit r1-1).
    if sort == "density":
        applied = den_order
        t_fit, t_meas = CTw[applied], CTw
    elif sort == "temperature":
        applied = t_order
        t_fit, t_meas = ct_key[applied], ct_key
    else:  # "none"
        applied = pos_order
        t_fit, t_meas = CTw[applied], CTw
    SA_stable = SAw[applied]
    CT_stable = CTw[applied]
    if order_out is not None:
        # The parcel each position holds: _real_sample_errors propagates
        # through the order actually used.
        order_out.append(applied)
    dTdz = _slope(z_stable, t_fit)
    s_t, sxx = _line_se(z_stable, t_fit, _noise_sigma(t_meas))
    dTdz_se = s_t / np.sqrt(sxx)

    half = len(p_stable) // 2
    p_pair = np.array([np.mean(p_stable[:half]), np.mean(p_stable[half:])])
    if p_pair[1] - p_pair[0] < min_dp / 2:
        return np.nan, dTdz, dTdz_rho, dTdz_T, np.nan, dTdz_se
    sa_pair = np.array([np.mean(SA_stable[:half]), np.mean(SA_stable[half:])])
    ct_pair = np.array([np.mean(CT_stable[:half]), np.mean(CT_stable[half:])])
    n2_val, _ = gsw.Nsquared(sa_pair, ct_pair, p_pair, lat)

    sa_m, ct_m, p_m = float(np.mean(SAw)), float(np.mean(CTw)), float(np.mean(Pw))
    alpha, beta = float(gsw.alpha(sa_m, ct_m, p_m)), float(gsw.beta(sa_m, ct_m, p_m))
    s_b, _ = _line_se(
        z_stable, beta * SA_stable - alpha * CT_stable, _noise_sigma(beta * SAw - alpha * CTw)
    )
    n = len(p_stable)
    dz_pair = float(np.mean(z_stable[half:]) - np.mean(z_stable[:half]))
    N2_se = np.nan
    if half >= 1 and dz_pair > 0.0:
        N2_se = float(gsw.grav(lat, p_m)) * s_b * np.sqrt(1.0 / half + 1.0 / (n - half)) / dz_pair
    return float(n2_val[0]), dTdz, dTdz_rho, dTdz_T, N2_se, dTdz_se


def profile_stratification(
    P: npt.ArrayLike,
    T: npt.ArrayLike,
    S: float | npt.ArrayLike | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    window: float = DEFAULT_STRAT_WINDOW,
    min_samples: int = 4,
    min_dp: float = DEFAULT_MIN_DP,
    sort: str = DEFAULT_SORT,
    resolution: str = DEFAULT_SORT_RESOLUTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(target_P, N2, dTdz)`` of :func:`profile_stratification_full`."""
    res = profile_stratification_full(
        P, T, S, lat=lat, lon=lon, window=window, min_samples=min_samples, min_dp=min_dp,
        sort=sort, resolution=resolution,
    )
    return res.target_P, res.N2, res.dTdz


def profile_stratification_full(
    P: npt.ArrayLike,
    T: npt.ArrayLike,
    S: float | npt.ArrayLike | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    window: float = DEFAULT_STRAT_WINDOW,
    min_samples: int = 4,
    min_dp: float = DEFAULT_MIN_DP,
    sort: str = DEFAULT_SORT,
    resolution: str = DEFAULT_SORT_RESOLUTION,
    T_measured: npt.ArrayLike | None = None,
    S_measured: npt.ArrayLike | None = None,
) -> ProfileStratification:
    """Sorted N²/dT/dz vs pressure for one cast, on a coarse depth grid.

    The background (profile- and CTD-product) analog of
    :func:`sorted_stratification`: instead of dissipation-window *times*, it
    evaluates at target pressures spaced by ``window/2`` over the cast's
    pressure range. Within each ``±window/2`` pressure window the samples are
    sorted and differenced by the same :func:`_stable_window` method, so the two
    paths report consistent stratification.

    Evaluating on the coarse target grid (rather than every slow sample) keeps
    the cost to ~``range/window`` windows per cast; callers interpolate onto
    their own grid (e.g. the slow grid for the profile product, depth bins for
    CTD).

    Parameters
    ----------
    P, T : array_like, shape (n,)
        Pressure [dbar] and in-situ temperature [degC] for one cast.
    S : float, array_like, or None
        Practical salinity (scalar, per-sample, or None → 35 PSU).
    lat, lon : float
        Position for TEOS-10 conversions.
    window : float
        Background vertical window [dbar].
    min_samples, min_dp : int, float
        A window with fewer samples or a smaller pressure span yields NaN.
    sort, resolution : str
        Parcel order and what the temperature sort orders, as in
        :func:`sorted_stratification`.
    T_measured, S_measured : array_like of bool, shape (n,), or None
        For an interpolated *T* (and a per-sample *S*): which samples stand
        for a real measurement. Read only when
        :func:`sample_independence` refuses *T*; see
        :func:`sorted_stratification`.

    Returns
    -------
    ProfileStratification
        Target pressures [dbar], the per-target N² [s^-2] and dT/dz [K/m vs
        depth], the temperature- and density-order dT/dz for
        :func:`sort_kappa` (NaN without a per-sample salinity), and the
        standard errors of N² and dT/dz (all NaN, with ``N2_se_note`` /
        ``dTdz_se_note`` saying why, for an input without measurable sample
        noise and no *T_measured*; from the real samples, with ``se_basis``
        saying so, when it is given; see
        :func:`sorted_stratification`). All empty when the cast has too few
        valid samples.
    """
    _check_sort(sort)
    _check_resolution(resolution)
    # Explicit ndarray locals (not reassignments of the ArrayLike params) so
    # mypy keeps the concrete type through .min()/.max(), indexing, and the
    # scalar subtraction below.
    P_arr: np.ndarray = np.asarray(P, dtype=np.float64)
    T_arr: np.ndarray = np.asarray(T, dtype=np.float64)

    S_arr: np.ndarray | None
    if S is None or np.ndim(S) == 0:
        S_const = 35.0 if S is None else float(S)  # type: ignore[arg-type]
        S_arr = None
    else:
        S_arr = np.asarray(S, dtype=np.float64)

    T_real = _as_mask(T_measured, len(P_arr), "T_measured")
    S_real = _as_mask(S_measured, len(P_arr), "S_measured")
    good = np.isfinite(P_arr) & np.isfinite(T_arr)
    if S_arr is not None:
        good &= np.isfinite(S_arr)
    sample = np.flatnonzero(good)  # sample numbers, for the real-sample errors
    P_arr, T_arr = P_arr[good], T_arr[good]
    S_arr = S_arr[good] if S_arr is not None else None
    empty = np.empty(0, dtype=np.float64)
    if len(P_arr) < min_samples or np.ptp(P_arr) < min_dp:
        return ProfileStratification(empty, empty, empty, empty, empty, empty, empty)

    S_vals = S_arr if S_arr is not None else np.full(len(P_arr), S_const)
    SA = gsw.SA_from_SP(S_vals, P_arr, lon, lat)
    CT = gsw.CT_from_t(SA, T_arr, P_arr)
    sigma = gsw.sigma0(SA, CT)
    depth = -gsw.z_from_p(P_arr, lat)

    target_P = _profile_targets(P_arr, window, min_dp)
    half_w = window / 2.0
    ext_half = TSORT_TREND_SPAN * half_w
    want_kappa = S_arr is not None  # see sorted_stratification
    N2 = np.full(len(target_P), np.nan)
    dTdz = np.full(len(target_P), np.nan)
    dTdz_T = np.full(len(target_P), np.nan)
    dTdz_rho = np.full(len(target_P), np.nan)
    N2_se = np.full(len(target_P), np.nan)
    dTdz_se = np.full(len(target_P), np.nan)
    # An interpolated temperature whose real samples are marked: the sort key
    # and the standard errors come from those (_real_key, _real_sample_errors).
    if S_arr is None:
        S_real = None
    hotel = T_real is not None  # provenance, not a statistic (sorted_stratification)
    masked = hotel or S_real is not None
    r_all = np.flatnonzero(T_real[good]) if hotel and T_real is not None else None
    sigma_real = _noise_sigma(CT[r_all]) if r_all is not None else float("nan")
    wins: list[tuple[int, np.ndarray, np.ndarray]] = []
    for k, pt in enumerate(target_P):
        sel = np.abs(P_arr - pt) <= half_w
        if np.sum(sel) < min_samples:
            continue
        Pw = P_arr[sel]
        if np.ptp(Pw) < min_dp:
            continue
        zw = depth[sel]
        direction = trend_dir = 0
        key = None
        if sort == "temperature" or want_kappa:
            ext = np.abs(P_arr - pt) <= ext_half
            trend_dir, c1 = _trend(depth[ext], CT[ext], float(zw.min()), float(zw.max()))
            direction = trend_dir
            if sort == "temperature" and resolution == "noise" and direction != 0:
                if r_all is not None:
                    direction, key = _real_key(
                        direction, c1, sigma_real, float(np.median(SA[sel])), T_arr, P_arr,
                        depth, sample, np.flatnonzero(sel), r_all[ext[r_all]],
                        r_all[sel[r_all]],
                    )
                else:
                    idx_ext = np.flatnonzero(ext)
                    key_ext = gsw.CT_from_t(
                        np.full(idx_ext.size, np.median(SA[sel])), T_arr[ext], P_arr[ext]
                    )
                    where = np.searchsorted(idx_ext, np.flatnonzero(sel))
                    direction, key = _resolved_key(key_ext, where, c1, zw, direction)
        applied: list[np.ndarray] | None = [] if masked else None
        N2[k], dTdz[k], dTdz_rho[k], dTdz_T[k], N2_se[k], dTdz_se[k] = _stable_window(
            Pw, zw, T_arr[sel], SA[sel], CT[sel], sigma[sel], lat, min_dp,
            sort=sort, direction=direction, want_kappa=want_kappa,
            key=key, kappa_direction=trend_dir, order_out=applied,
        )
        if applied:
            wins.append((k, np.flatnonzero(sel), applied[0]))

    basis = ""
    short = (0, 0)
    if masked:  # see sorted_stratification
        N2_se, dTdz_se, n2_note, dtdz_note, basis, short = _masked_errors(
            N2, dTdz, N2_se, dTdz_se, wins, sample, depth, P_arr, SA, CT, lat,
            None if T_real is None else T_real[good],
            None if S_real is None else S_real[good], T_arr, S_arr,
        )
    else:
        n2_note, dtdz_note = _se_notes(T_arr, S_arr)
        if n2_note:
            N2_se[:] = np.nan
        if dtdz_note:
            dTdz_se[:] = np.nan
    return ProfileStratification(
        target_P, N2, dTdz, dTdz_T, dTdz_rho, N2_se, dTdz_se, n2_note, dtdz_note, basis,
        short,
    )


def _profile_targets(P_arr: np.ndarray, window: float, min_dp: float) -> np.ndarray:
    """Window-center pressures for :func:`profile_stratification_full` and twins.

    Spaced by ``max(window/2, min_dp)`` from the shallowest to past the deepest
    finite sample. The caller has checked ``ptp(P_arr) >= min_dp``, so with a
    positive step this always yields at least one target.
    """
    step = max(window / 2.0, min_dp)
    p_lo, p_hi = float(P_arr.min()), float(P_arr.max())
    return np.arange(p_lo, p_hi + step, step)


def _window_salinity(S_win: np.ndarray | None, S_fallback: float) -> float:
    """One practical salinity for a window: the median of its finite samples.

    Falls back to *S_fallback* when the window holds none. Used to convert a
    temperature that has no co-registered salinity (an FP07) to conservative
    temperature, so salinity noise cannot reach the gradient (see
    :func:`_stable_window` for the size of that effect).
    """
    if S_win is not None:
        finite = S_win[np.isfinite(S_win)]
        if finite.size:
            return float(np.median(finite))
    return S_fallback


def _gradient_window(Pw, zw, Tw, S_scalar, lat, lon, sort, direction, key=None):
    """``(dCT/dz, its standard error)`` of one window, temperature-sorted or as measured.

    *key*, when given, is the sort key (:func:`_resolved_key`); the standard
    error is :func:`_stable_window`'s ``dTdz_se``.
    """
    SA = gsw.SA_from_SP(np.full(len(Pw), S_scalar), Pw, lon, lat)
    CT = gsw.CT_from_t(SA, Tw, Pw)
    pos_order = np.argsort(Pw, kind="stable")
    order = pos_order
    if sort == "temperature":
        order = _temperature_order(CT if key is None else key, direction, pos_order)
    z_stable = zw[pos_order]
    s_t, sxx = _line_se(z_stable, CT[order], _noise_sigma(CT))
    return _slope(z_stable, CT[order]), s_t / np.sqrt(sxx)


def _gradient_key(ct_ext, ext, sel, c1, zw, direction, sort, resolution):
    """``(direction, key)`` for :func:`_gradient_window` (see :func:`_resolved_key`)."""
    if sort != "temperature" or resolution != "noise" or direction == 0:
        return direction, None
    where = np.searchsorted(np.flatnonzero(ext), np.flatnonzero(sel))
    return _resolved_key(ct_ext, where, c1, zw, direction)


def _salinity_inputs(S, n: int) -> tuple[np.ndarray | None, float]:
    """``(per-sample array or None, fallback scalar)`` from a salinity argument."""
    if S is None:
        return None, 35.0
    if np.ndim(S) == 0:
        return None, float(S)
    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.shape != (n,):
        raise ValueError(f"S has shape {S_arr.shape}; expected a scalar or shape ({n},)")
    finite = S_arr[np.isfinite(S_arr)]
    return S_arr, (float(np.median(finite)) if finite.size else 35.0)


def _fallback_ct(P_arr, T_arr, S_fallback, lat, lon):
    """CT of a whole temperature series at one salinity (trend direction only)."""
    SA = gsw.SA_from_SP(np.full(len(P_arr), S_fallback), P_arr, lon, lat)
    return gsw.CT_from_t(SA, T_arr, P_arr)


def window_temperature_gradient(
    win_times: npt.ArrayLike,
    win_half_width: float,
    t: npt.ArrayLike,
    P: npt.ArrayLike,
    T: npt.ArrayLike,
    S: float | npt.ArrayLike | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    sort: str = "temperature",
    min_samples: int = 4,
    min_dp: float = DEFAULT_MIN_DP,
    resolution: str = DEFAULT_SORT_RESOLUTION,
    return_se: bool = False,
) -> Any:
    """Background dCT/dz per window from a temperature alone (e.g. an FP07).

    The temperature-only twin of :func:`sorted_stratification`, for a sensor with
    no co-registered salinity. Conservative temperature is formed with one
    salinity per window (:func:`_window_salinity`; *S* may be a scalar, a
    per-sample array on *t*, or None for 35 PSU), so salinity noise cannot enter
    the gradient. *sort* is ``"temperature"`` (direction from
    :func:`_trend`) or ``"none"``; a density order is not defined
    without a co-registered salinity.

    Returns dT/dz [K/m vs depth, positive down] per window; NaN where the window
    has fewer than *min_samples* finite samples or a pressure span below
    *min_dp*. *resolution* is as in :func:`sorted_stratification`. With
    *return_se*, returns ``(dTdz, dTdz_se)``; the errors are all NaN when
    :func:`sample_independence` refuses *T*.
    """
    _check_sort(sort, ("temperature", "none"))
    _check_resolution(resolution)
    win_t = np.asarray(win_times, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    P_arr = np.asarray(P, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    S_arr, S_fallback = _salinity_inputs(S, len(P_arr))
    depth = -gsw.z_from_p(P_arr, lat)
    finite = np.isfinite(P_arr) & np.isfinite(T_arr)
    CT_all = _fallback_ct(P_arr, T_arr, S_fallback, lat, lon) if sort == "temperature" else None
    ext_half = TSORT_TREND_SPAN * win_half_width
    dTdz = np.full(len(win_t), np.nan)
    dTdz_se = np.full(len(win_t), np.nan)
    for j, tau in enumerate(win_t):
        sel = (np.abs(t_arr - tau) <= win_half_width) & finite
        if np.sum(sel) < min_samples or np.ptp(P_arr[sel]) < min_dp:
            continue
        zw = depth[sel]
        direction = 0
        key = None
        if CT_all is not None:
            ext = (np.abs(t_arr - tau) <= ext_half) & finite
            direction, c1 = _trend(depth[ext], CT_all[ext], float(zw.min()), float(zw.max()))
            direction, key = _gradient_key(
                CT_all[ext], ext, sel, c1, zw, direction, sort, resolution
            )
        S_w = _window_salinity(S_arr[sel] if S_arr is not None else None, S_fallback)
        dTdz[j], dTdz_se[j] = _gradient_window(
            P_arr[sel], zw, T_arr[sel], S_w, lat, lon, sort, direction, key
        )
    if return_se and sample_independence(T_arr) is not None:
        dTdz_se[:] = np.nan  # see sorted_stratification
    return (dTdz, dTdz_se) if return_se else dTdz


def profile_temperature_gradient(
    P: npt.ArrayLike,
    T: npt.ArrayLike,
    S: float | npt.ArrayLike | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    window: float = DEFAULT_STRAT_WINDOW,
    sort: str = "temperature",
    min_samples: int = 4,
    min_dp: float = DEFAULT_MIN_DP,
    resolution: str = DEFAULT_SORT_RESOLUTION,
    return_se: bool = False,
) -> Any:
    """``(target_P, dTdz)`` for one cast from a temperature alone (e.g. an FP07).

    The temperature-only twin of :func:`profile_stratification_full`, with the
    salinity and *sort* handling of :func:`window_temperature_gradient`. The
    target pressures follow the same rule as the N² path but from this
    temperature's own finite samples, so the two grids can differ; callers
    interpolate each onto their own grid. With *return_se*, returns
    ``(target_P, dTdz, dTdz_se)``; the errors are all NaN when
    :func:`sample_independence` refuses *T*.
    """
    _check_sort(sort, ("temperature", "none"))
    _check_resolution(resolution)
    P_arr = np.asarray(P, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    S_arr, S_fallback = _salinity_inputs(S, len(P_arr))
    good = np.isfinite(P_arr) & np.isfinite(T_arr)
    P_arr, T_arr = P_arr[good], T_arr[good]
    S_arr = S_arr[good] if S_arr is not None else None
    empty = np.empty(0, dtype=np.float64)
    if len(P_arr) < min_samples or np.ptp(P_arr) < min_dp:
        return (empty, empty, empty) if return_se else (empty, empty)
    depth = -gsw.z_from_p(P_arr, lat)
    CT_all = _fallback_ct(P_arr, T_arr, S_fallback, lat, lon) if sort == "temperature" else None
    target_P = _profile_targets(P_arr, window, min_dp)
    half_w = window / 2.0
    ext_half = TSORT_TREND_SPAN * half_w
    dTdz = np.full(len(target_P), np.nan)
    dTdz_se = np.full(len(target_P), np.nan)
    for k, pt in enumerate(target_P):
        sel = np.abs(P_arr - pt) <= half_w
        if np.sum(sel) < min_samples or np.ptp(P_arr[sel]) < min_dp:
            continue
        zw = depth[sel]
        direction = 0
        key = None
        if CT_all is not None:
            ext = np.abs(P_arr - pt) <= ext_half
            direction, c1 = _trend(depth[ext], CT_all[ext], float(zw.min()), float(zw.max()))
            direction, key = _gradient_key(
                CT_all[ext], ext, sel, c1, zw, direction, sort, resolution
            )
        S_w = _window_salinity(S_arr[sel] if S_arr is not None else None, S_fallback)
        dTdz[k], dTdz_se[k] = _gradient_window(
            P_arr[sel], zw, T_arr[sel], S_w, lat, lon, sort, direction, key
        )
    if return_se and sample_independence(T_arr) is not None:
        dTdz_se[:] = np.nan  # see sorted_stratification
    return (target_P, dTdz, dTdz_se) if return_se else (target_P, dTdz)


class KappaSummary(NamedTuple):
    """:func:`sort_kappa` over a whole cast and in its worst depth band."""

    overall: float  # NaN when undefined
    worst: float  # lowest band kappa (= overall when no band qualifies)
    worst_P: float  # center pressure of that band [dbar]; NaN when none


def sort_kappa(
    dTdz_rho: npt.ArrayLike,
    dTdz_T: npt.ArrayLike,
    min_abs: float = KAPPA_MIN_DTDZ,
    min_windows: int = KAPPA_MIN_WINDOWS,
) -> float:
    """Median of density-order over temperature-order dT/dz (see KAPPA_WARN).

    Takes a stratification result's ``dTdz_rho`` and ``dTdz_T``, over windows
    where both are finite and ``|dTdz_T| >= min_abs``; the stratification
    functions already leave them NaN where the measured-order gradient is under
    :data:`KAPPA_MIN_DTDZ`, which is the gate that keeps mixed layers from
    voting. NaN when fewer than *min_windows* windows qualify. ~1 means salinity
    leaves the temperature order alone; well below 1 means it scrambles it.
    """
    d = np.asarray(dTdz_rho, dtype=np.float64)
    d_T = np.asarray(dTdz_T, dtype=np.float64)
    ok = np.isfinite(d) & np.isfinite(d_T) & (np.abs(d_T) >= min_abs)
    if int(np.count_nonzero(ok)) < min_windows:
        return float("nan")
    return float(np.median(d[ok] / d_T[ok]))


def kappa_summary(
    dTdz_rho: npt.ArrayLike,
    dTdz_T: npt.ArrayLike,
    P_win: npt.ArrayLike,
    band: float = KAPPA_BAND_DBAR,
    band_min_windows: int = KAPPA_BAND_MIN_WINDOWS,
) -> KappaSummary:
    """:func:`sort_kappa` for the whole set of windows and per depth band.

    A salinity failure can be confined to part of a cast (on the motivating
    VMP-5500 casts it was worst at 150-250 dbar of 1000), where a cast-wide
    median would dilute it. Bands are *band* dbar wide from 0; a band votes
    with at least *band_min_windows* qualifying windows.
    """
    d = np.asarray(dTdz_rho, dtype=np.float64)
    d_T = np.asarray(dTdz_T, dtype=np.float64)
    pw = np.asarray(P_win, dtype=np.float64)
    overall = sort_kappa(d, d_T)
    worst_band: tuple[float, float] | None = None
    finite_p = np.flatnonzero(np.isfinite(pw))
    band_idx = np.maximum(np.floor(pw[finite_p] / band).astype(int), 0)  # P < 0 -> top band
    for b in np.unique(band_idx):
        members = finite_p[band_idx == b]
        k = sort_kappa(d[members], d_T[members], min_windows=band_min_windows)
        if np.isfinite(k) and (worst_band is None or k < worst_band[0]):
            worst_band = (k, (b + 0.5) * band)
    worst, worst_P = worst_band if worst_band is not None else (overall, float("nan"))
    return KappaSummary(overall, worst, worst_P)


def kappa_is_low(summary: KappaSummary) -> bool:
    """True when the cast's kappa is below KAPPA_WARN or a band's below KAPPA_BAND_WARN."""
    over = np.isfinite(summary.overall) and summary.overall < KAPPA_WARN
    band = (
        np.isfinite(summary.worst_P)
        and np.isfinite(summary.worst)
        and summary.worst < KAPPA_BAND_WARN
    )
    return bool(over or band)


def kappa_warning(summary: KappaSummary, label: str, sort: str = DEFAULT_SORT) -> str | None:
    """Warning text when :func:`kappa_is_low`, else None.

    *sort* is the order the product's dT/dz used (an FP07 gradient is
    temperature-sorted even under ``stratification.sort: density``): kappa is the
    same under every sort, but only a density-sorted dT/dz is the one it says is
    biased.
    """
    _check_sort(sort)
    if not kappa_is_low(summary):
        return None
    band_is_low = (
        np.isfinite(summary.worst_P)
        and summary.worst < KAPPA_BAND_WARN
        and not (np.isfinite(summary.overall) and summary.overall <= summary.worst)
    )
    if band_is_low:
        low = summary.worst
        lo_p = summary.worst_P - KAPPA_BAND_DBAR / 2
        where = (
            f" in the {lo_p:g}-{lo_p + KAPPA_BAND_DBAR:g} dbar band "
            f"({summary.overall:.2f} over the cast); a band warns below "
            f"{KAPPA_BAND_WARN:g}"
        )
    else:
        low = summary.overall
        where = f" over the cast; warning below {KAPPA_WARN:g}"
    cause = (
        "Salinity is reordering the parcels: salinity noise (an unpumped or "
        "T/C-mismatched conductivity cell) or density-compensated structure."
    )
    if sort == "density":
        return (
            f"{label}: the density-sorted dT/dz is {low:.2f} of the "
            f"temperature-sorted value{where}. {cause} If it is noise, dT/dz "
            "is biased low and N2 high, so K_T and Gamma are biased high. "
            "stratification.sort: temperature (or dTdz_source: fp07) fixes dT/dz; N2 "
            "still carries the salinity, so for N2 use a fixed salinity or one from a "
            "T-S relation."
        )
    order = "temperature-sorted" if sort == "temperature" else "in measured order"
    return (
        f"{label}: a density-sorted dT/dz would be {low:.2f} of the "
        f"temperature-sorted value{where}. {cause} dT/dz here is {order}, so the "
        "salinity does not reorder it, but N2 carries the salinity, and Gamma and "
        "K_rho with it. If it is noise, use a fixed salinity or one from a T-S "
        "relation for N2."
    )


def mixing_coefficients(
    epsilon: npt.ArrayLike,
    chi: npt.ArrayLike,
    N2: npt.ArrayLike,
    dTdz: npt.ArrayLike,
    *,
    N2_min: float = DEFAULT_N2_MIN,
    dTdz_min: float = DEFAULT_DTDZ_MIN,
    gamma_osborn: float = GAMMA_OSBORN,
    K_rho_max: float = DEFAULT_K_RHO_MAX,
    K_T_max: float = DEFAULT_K_T_MAX,
    Gamma_max: float = DEFAULT_GAMMA_MAX,
    N2_se: npt.ArrayLike | None = None,
    dTdz_se: npt.ArrayLike | None = None,
    significance: float = DEFAULT_SIGNIFICANCE,
) -> MixingResult:
    """Derived mixing quantities from epsilon, chi, and stratification.

    .. math::

        K_T = \\frac{\\chi}{2 (\\partial T/\\partial z)^2}, \\qquad
        \\Gamma = \\frac{N^2 \\chi}{2 \\varepsilon
                  (\\partial T/\\partial z)^2}, \\qquad
        K_\\rho = \\Gamma_0 \\frac{\\varepsilon}{N^2}

    Masking (NaN):

    - ``K_T`` and ``Gamma`` where ``|dT/dz| < dTdz_min`` (well-mixed:
      the temperature-variance budget no longer constrains a
      diffusivity).
    - ``Gamma`` and ``K_rho`` where ``N2 < N2_min`` (unstratified or
      statically unstable at the window scale: the Osborn scaling does
      not apply).
    - With *dTdz_se*: ``K_T`` and ``Gamma`` where ``|dT/dz| < significance *
      dTdz_se``; with *N2_se*: ``Gamma`` and ``K_rho`` where ``N2 <
      significance * N2_se`` (the gradient is not distinguishable from zero,
      and dividing by it reports noise; a non-finite standard error fails).
      The absolute floors above stay as a secondary lower bound: on a 2-s
      window of a 2 mK sensor they sit inside the noise.
    - Each coefficient where it exceeds its OWN upper sanity bound —
      ``K_rho`` > ``K_rho_max`` (near-floor-``N2`` artifact), ``K_T`` >
      ``K_T_max`` (weak ``dT/dz`` with contaminated ``chi``), ``Gamma`` >
      ``Gamma_max`` (near-zero ``epsilon`` in the denominator). Gating each on
      its own ceiling (rather than masking all three wherever ``K_rho`` is
      masked) keeps a legitimately large ``K_T`` in low-``N2`` water. The masked
      count per variable is reported via :mod:`warnings`.
    - Any output where the corresponding ``chi`` or ``epsilon`` is
      non-finite or non-positive (a positive dissipation rate is required
      for every quantity).

    Parameters
    ----------
    epsilon : array_like
        TKE dissipation rate [W/kg].
    chi : array_like
        Thermal variance dissipation rate [K^2/s].
    N2 : array_like
        Buoyancy frequency squared [s^-2].
    dTdz : array_like
        Background temperature gradient [K/m] (sign irrelevant; only
        its square is used).
    N2_min, dTdz_min : float
        Validity floors (see module constants).
    N2_se, dTdz_se : array_like, optional
        One-sigma standard errors of *N2* and *dTdz* (a stratification
        result's). None (the default) applies no significance gate to that
        quantity, as for products that do not carry them.
    significance : float
        The multiple k of the standard error a gradient must reach
        (:data:`DEFAULT_SIGNIFICANCE`); 0 turns the gate off.
    gamma_osborn : float
        Constant mixing coefficient for ``K_rho`` (default 0.2).
    K_rho_max : float
        Upper sanity bound on ``K_rho`` [m^2/s]; windows exceeding it are
        masked as physically implausible (see ``DEFAULT_K_RHO_MAX``).
    K_T_max : float
        Upper sanity bound on ``K_T`` [m^2/s] (see ``DEFAULT_K_T_MAX``,
        default 10).
    Gamma_max : float
        Upper sanity bound on the measured ``Gamma`` [1] (see
        ``DEFAULT_GAMMA_MAX``, default 5).

    Returns
    -------
    MixingResult
        ``K_T`` [m^2/s], ``Gamma`` [1], ``K_rho`` [m^2/s].
    """
    epsilon = np.asarray(epsilon, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    N2 = np.asarray(N2, dtype=np.float64)
    dTdz = np.asarray(dTdz, dtype=np.float64)

    if not (np.isfinite(significance) and significance >= 0):
        raise ValueError(f"significance={significance!r}: expected a finite number >= 0")
    grad_ok = np.isfinite(dTdz) & (np.abs(dTdz) >= dTdz_min)
    strat_ok = np.isfinite(N2) & (N2_min <= N2)
    if significance > 0:
        with np.errstate(invalid="ignore"):
            if dTdz_se is not None:
                grad_ok &= np.abs(dTdz) >= significance * np.asarray(dTdz_se, dtype=np.float64)
            if N2_se is not None:
                strat_ok &= significance * np.asarray(N2_se, dtype=np.float64) <= N2
    chi_ok = np.isfinite(chi) & (chi > 0)
    eps_ok = np.isfinite(epsilon) & (epsilon > 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        K_T = np.where(grad_ok & chi_ok, chi / (2.0 * dTdz**2), np.nan)
        Gamma = np.where(
            grad_ok & strat_ok & chi_ok & eps_ok,
            N2 * chi / (2.0 * epsilon * dTdz**2),
            np.nan,
        )
        K_rho = np.where(strat_ok & eps_ok, gamma_osborn * epsilon / N2, np.nan)

    # Mask physically implausible magnitudes per variable (audit #30, r-2026-07):
    # each coefficient is gated on its OWN ceiling, not on K_rho's, because they
    # blow up in different regimes — K_rho on near-floor N^2, K_T on a weak dT/dz
    # with contaminated chi, Gamma on a near-zero shear epsilon. A NaN compares
    # False, so only finite over-ceiling windows are masked/counted.
    for name, arr, ceiling, unit in (
        ("K_rho", K_rho, K_rho_max, "m^2/s"),
        ("K_T", K_T, K_T_max, "m^2/s"),
        ("Gamma", Gamma, Gamma_max, ""),
    ):
        over = arr > ceiling
        n_over = int(np.count_nonzero(over))
        if n_over:
            arr[over] = np.nan
            unit_str = f" {unit}" if unit else ""
            warnings.warn(
                f"mixing_coefficients: masked {n_over} {name} value(s) exceeding "
                f"{ceiling}{unit_str} (physically implausible)",
                stacklevel=2,
            )

    return MixingResult(K_T=K_T, Gamma=Gamma, K_rho=K_rho)


def pair_nearest(
    src_times: npt.ArrayLike,
    src_values: npt.ArrayLike,
    dst_times: npt.ArrayLike,
    max_dt: float | None = None,
) -> np.ndarray:
    """Pair each destination time with the nearest source value.

    Used to align epsilon estimates onto the chi window grid when the
    two were computed with different window lengths.  ``max_dt`` (None
    = one median source spacing) rejects pairings with no temporally
    co-located source estimate.
    """
    # Fresh ndarray-typed names (params are npt.ArrayLike; reusing them keeps
    # mypy's declared type as ArrayLike and flags every later index/len).
    src_t = np.asarray(src_times, dtype=np.float64)
    src_v = np.asarray(src_values, dtype=np.float64)
    dst_t = np.asarray(dst_times, dtype=np.float64)

    out = np.full(len(dst_t), np.nan)
    # The tolerance describes the SOURCE SAMPLING GEOMETRY, so it comes from the
    # full time base BEFORE the finite filter below. Taking the median spacing of
    # the SURVIVING estimates let QC gaps redefine the cadence: with sources
    # every 1 s from 0..1000 but only t=0 and t=1000 finite, the median spacing
    # became 1000 s and a query at t=500 paired to an estimate 500 s away
    # (issue #180 F05). It is also capped, so a source series that is sparse by
    # construction cannot pair across an arbitrary span.
    if max_dt is None:
        # Defect (audit): a zero/negative median spacing (duplicate or
        # clamped source times) would collapse the tolerance to <= 0 and
        # silently drop every pairing that is not an exact time match;
        # fall back to a usable positive floor instead.
        med = float(np.median(np.diff(np.sort(src_t)))) if len(src_t) > 1 else 0.0
        max_dt = min(med if med > 0 else 30.0, MAX_PAIR_DT)

    # Only finite source estimates are candidates: a NaN (QC-rejected) epsilon
    # window must not shadow a valid epsilon at an adjacent window within max_dt
    # (else Gamma/K_rho are silently dropped while K_T survives).
    finite = np.isfinite(src_v)
    if not finite.all():
        src_t = src_t[finite]
        src_v = src_v[finite]
    if len(src_t) == 0:
        return out
    order = np.argsort(src_t)
    st = src_t[order]
    sv = src_v[order]
    if len(st) == 1:
        ok = np.abs(st[0] - dst_t) <= max_dt
        out[ok] = sv[0]
        return out
    idx = np.clip(np.searchsorted(st, dst_t), 1, len(st) - 1)
    left = idx - 1
    pick = np.where(np.abs(st[idx] - dst_t) < np.abs(st[left] - dst_t), idx, left)
    dt = np.abs(st[pick] - dst_t)
    ok = dt <= max_dt
    out[ok] = sv[pick[ok]]
    return out
