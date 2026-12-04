"""L3 -> L4: dissipation rate estimation from wavenumber spectra.

Implements Sec. 3.4 of Lueck et al. (2024).

Steps:
  1. For each dissipation window, estimate epsilon from shear wavenumber spectrum.
  2. Use variance method (low epsilon) or ISR method (high epsilon).
  3. Iterative variance correction for unresolved spectral tail.
  4. Compute QC metrics: FOM, MAD, VAR_RESOLVED.
  5. Apply QC flags and compute EPSI_FINAL (geometric mean of passing probes).
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import digamma, gammaln

from odas_tpw.scor160.io import BAD_MAX_INTERP_FRACTION, L3Data, L4Data
from odas_tpw.scor160.nasmyth import X_95, e10_to_e1, nasmyth_grid
from odas_tpw.scor160.ocean import visc, visc35

# ---------------------------------------------------------------------------
# Constants (matching rsi.dissipation)
# ---------------------------------------------------------------------------

EPSILON_FLOOR = 1e-15
E_ISR_THRESHOLD = 1.5e-5
K_LIMIT_MIN = 7
K_LIMIT_MAX = 150
K_INITIAL_CUTOFF = 10
ISOTROPY_FACTOR = 7.5
# Upper limit of the inertial-subrange fit, as a fraction of the
# Kolmogorov wavenumber k_s = (epsilon/nu^3)^(1/4).  ODAS used 0.01 for
# years; v4.5.1 experimentally doubles it ("test pushing this upward",
# get_diss_odas.m:434-436).  The ATOMIX benchmark reference values match
# 0.01 distinctly better (verified by rerunning the L2->L4 comparison
# with 0.02: per-probe mean log10 errors on MR1000 Minas Passage grow
# from ~+0.02 to +0.05..+0.08), so we keep 0.01.
# NB: tuned on the same ATOMIX benchmark later used to validate the pipeline,
# so its benchmark agreement is partly circular (not an independent test); see
# docs/atomix_benchmark.md.  Re-checked with the eq. 19 e/e_10 model (issue
# #284, reference L3 -> L4): the Haro Strait log10 RMSD is 0.042, 0.014,
# 0.034 and 0.048 at X_ISR = 0.0075, 0.01, 0.015 and 0.02, and Minas Passage
# goes from bias +0.029 / RMSD 0.029 at 0.01 to +0.055 / 0.075 at 0.02.  A
# minimum that sharp says the reference was made with 0.01; it does not say
# 0.01 is the better estimator.
X_ISR = 0.01

# Margin applied to the variance->ISR method-switch threshold:
# use_isr = e_1 >= e_isr_threshold * isr_margin.  1.0 is no margin: the
# switch of Lueck et al. (2024) and of ODAS, at e_isr_threshold (1.5e-5
# W/kg).  It was 1.6 until 2026-12, a value fitted to the ATOMIX benchmark
# while e_1 came from the viscosity-independent ODAS constant
# (``e10_model="odas"``), which reads 1.2-1.9x high at the benchmark's
# viscosities; the margin absorbed that.  With eq. 19 the method agrees with
# the reference in 100% of the spectra of the five ODAS-processed records at
# 1.0, untuned.  Both epsilon estimates are always computed, so the margin
# only affects which one is reported.  ``isr_margin=LEGACY_ISR_MARGIN`` with
# ``e10_model="odas"`` reproduces the older products.
DEFAULT_ISR_MARGIN = 1.0
LEGACY_ISR_MARGIN = 1.6
DEFAULT_E10_MODEL = "lueck2024"

# Equivalent degrees of freedom per FFT segment of a cosine-windowed,
# half-overlapped spectral estimate (Nuttall 1971; ODAS get_diss_odas.m:447).
# The spectral DOF is DOF_NUTTALL * (num_ffts - n_v): each vibration signal
# removed by Goodman cleaning costs one segment (Lueck et al. 2024, eq. 17).
DOF_NUTTALL = 1.9

VARIANCE_TANH_COEFF = 48
VARIANCE_EXP_COEFF = 2.9
VARIANCE_EXP_DECAY = 22.3
VARIANCE_CONVERGENCE = 1.02
LOW_K_CORRECTION_THRESHOLD = 1.1
LOW_K_CORRECTION_FACTOR = 0.25

ISR_FLYER_THRESHOLD = 0.5
ISR_FLYER_FRAC = 0.2


# ---------------------------------------------------------------------------
# Log bias of the inertial-subrange fit
# ---------------------------------------------------------------------------
#
# The ISR fit moves the Nasmyth level until the MEAN OF THE LOG of
# observed/model is zero (Lueck et al. 2024, eq. 20; get_diss_odas.m:781,804).
# A spectral estimate with d degrees of freedom is the true value times
# X = chi2_d / d, and E[ln X] = psi(d/2) - ln(d/2) < 0 (about -1/d), so the
# fitted level sits below the true one and epsilon ~ level^(3/2) is low by
# exp(1.5 (psi(d/2) - ln(d/2))): 0.85 at d = 9.5 (7 segments, 2 vibration
# signals), 0.89 at d = 13.3.  ODAS has the same line, so the ATOMIX reference
# values carry the bias too and the benchmark cannot see it.  The correction
# subtracts that expectation inside the fit.  The flyer rule then keeps only
# the bins within ISR_FLYER_THRESHOLD decades of the fitted model, which
# truncates the same distribution, so the refit subtracts the expectation of
# the truncated one instead -- nothing here is fitted to data.


def estimator_attrs(
    hp_cut: float,
    hp_correction: bool,
    e10_model: str,
    isr_margin: float,
    isr_log_bias_correction: bool,
) -> dict[str, Any]:
    """The estimator's conventions as product attributes (issue #284).

    One builder for every epsilon product (``rsi-tpw eps``, perturb and
    ``rsi-tpw pipeline``), so none can omit them: a product WITHOUT these
    attributes predates them, i.e. no high-pass correction, the ODAS e/e_10
    constant, a 1.6 margin and no ISR log-bias correction.  Booleans are
    stored as 0/1 (NetCDF has no boolean attribute).
    """
    return {
        "HP_cut": float(hp_cut),
        "hp_correction": int(bool(hp_correction)),
        "e10_model": str(e10_model),
        "isr_margin": float(isr_margin),
        "isr_log_bias_correction": int(bool(isr_log_bias_correction)),
    }


def spectral_dof(num_ffts: int, n_v: int = 0) -> float:
    """Degrees of freedom of a spectral estimate: ``1.9 * (num_ffts - n_v)``."""
    return float(DOF_NUTTALL * max(num_ffts - n_v, 1))


@lru_cache(maxsize=256)
def isr_log_bias(dof: float) -> tuple[float, float]:
    """Expected ``log10(chi2_dof / dof)``: overall, and inside the flyer band.

    Returns ``(all, kept)``: the expectation over the whole distribution,
    ``(psi(d/2) - ln(d/2)) / ln 10``, and the conditional expectation for a
    value within ``ISR_FLYER_THRESHOLD`` decades of the mean. *kept* is always
    inside that band: as dof -> 0 it tends to 0 (the band's density flattens),
    and as dof -> inf to *all* (the band holds the whole distribution). The
    estimator's dof is ``spectral_dof``, never below 1.9.
    """
    if not np.isfinite(dof) or dof <= 0:
        raise ValueError(f"dof must be positive and finite, got {dof!r}")
    k = dof / 2.0
    ln10 = np.log(10.0)
    overall = float((digamma(k) - np.log(k)) / ln10)

    # X = chi2_dof/dof is Gamma(shape k, scale 1/k); integrate in y = ln X,
    # where the density k^k/Gamma(k) exp(k (y - e^y)) is smooth for every k.
    log_norm = k * np.log(k) - gammaln(k)

    def pdf(y: float) -> float:
        with np.errstate(over="ignore"):  # exp(y) -> inf gives density 0
            return float(np.exp(log_norm + k * (y - np.exp(y))))

    def cond(lo: float, hi: float) -> float:
        mass = quad(pdf, lo, hi)[0]
        if not mass > 1e-12:
            # Too little mass to divide by, in one of two regimes. dof < 2: the
            # band holds ~edge*dof of the distribution (dof below ~9e-13 here),
            # and its density exp(k (y - e^y)) flattens to uniform on the
            # symmetric band, so the conditional mean tends to 0; the computed
            # value is -0.027*k decades, -1.3e-14 at dof 1e-12. Returning the
            # overall expectation instead put kept at -8.7e12 decades at dof
            # 1e-13, far outside the band it is conditioned on. dof >= 2: the
            # band holds at least 0.68 of the distribution and all of it as dof
            # grows; a zero is quad missing a peak 1/sqrt(k) wide (dof >~ 1e9),
            # where nothing is truncated and the conditional mean is *all*.
            return 0.0 if k < 1.0 else overall
        return float(quad(lambda y: y * pdf(y), lo, hi)[0] / mass / ln10)

    edge = ISR_FLYER_THRESHOLD * ln10
    return overall, cond(-edge, edge)

FM_SIGMA_COEFF = 1.25
FM_SIGMA_EXPONENT = -7 / 9
FM_TM_OFFSET = 0.8
FM_TM_COEFF = 1.56

# Default QC thresholds (from ATOMIX benchmark file attributes;
# VMP250_TidalChannel_024.nc L4_dissipation group)
DEFAULT_FOM_LIMIT = 1.15
DEFAULT_VAR_RESOLVED_LIMIT = 0.5
DEFAULT_DESPIKE_FRACTION_LIMIT = 0.05  # despike_shear_fraction_limit
DEFAULT_DESPIKE_PASSES_LIMIT = 8  # despike_shear_iterations_limit
# z-factor on the expected sigma_ln for the inter-probe consistency
# test: ln(e_i/e_min) > diss_ratio_limit * mean(sigma_ln) flags probe i.
# The benchmark stores exactly 1.96*sqrt(2) (95% CI for the difference
# of two equal-variance lognormal estimates).
DEFAULT_DISS_RATIO_LIMIT = 1.96 * np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def process_l4(
    l3: L3Data,
    *,
    temp: np.ndarray | None = None,
    salinity: np.ndarray | float | None = None,
    f_AA: float = 98.0,
    fit_order: int = 3,
    fom_limit: float = DEFAULT_FOM_LIMIT,
    var_resolved_limit: float = DEFAULT_VAR_RESOLVED_LIMIT,
    num_ffts: int = 0,
    n_v: int = 0,
    diss_length_s: float = 0.0,
    despike_fraction_limit: float = DEFAULT_DESPIKE_FRACTION_LIMIT,
    despike_passes_limit: int = DEFAULT_DESPIKE_PASSES_LIMIT,
    diss_ratio_limit: float = DEFAULT_DISS_RATIO_LIMIT,
    mask_bad_buffers: bool = True,
    isr_margin: float = DEFAULT_ISR_MARGIN,
    e10_model: str = DEFAULT_E10_MODEL,
    isr_log_bias_correction: bool = True,
) -> L4Data:
    """Compute L4 dissipation estimates from L3 wavenumber spectra.

    Parameters
    ----------
    l3 : L3Data
        Level-3 wavenumber spectra (clean spectra used for epsilon).
    temp : ndarray, optional
        Per-window temperature for viscosity. If None, uses 10 C default.
    salinity : ndarray or float, optional
        Per-window practical salinity [PSU] for viscosity.  When supplied,
        viscosity is ``visc(temp, salinity, l3.pres)`` (salinity- and
        pressure-aware), matching the deprecated ``dissipation.py`` path
        and keeping epsilon on the same viscosity basis as chi/N2 in a
        field run.  Defect when omitted: epsilon viscosity defaults to
        ``visc35`` (S=35, P=0), which silently diverges from the measured
        salinity used by chi/stratification in the same pipeline run.
        ``None`` keeps the S=35 default to preserve ATOMIX benchmark parity.
    f_AA : float
        Anti-alias filter cutoff [Hz].
    fit_order : int
        Polynomial order for spectral minimum detection.
    fom_limit : float
        QC threshold for the figure of merit.  Applied to the Lueck
        (2022a,b) MAD-based FM statistic when ``num_ffts > 0`` (the
        ATOMIX convention; recommended limit ~1.15), otherwise to the
        observed/Nasmyth variance ratio ``fom``.
    var_resolved_limit : float
        QC threshold for fraction of variance resolved.
    num_ffts : int
        Number of FFT segments per dissipation window,
        ``2 * (diss_length // fft_length) - 1`` for 50 % overlap.
        Required for the Lueck FM statistic; 0 skips FM.
    n_v : int
        Number of coherent-noise (vibration) signals removed by Goodman
        cleaning (reduces the effective degrees of freedom in FM).
        Pass 0 when Goodman cleaning was not applied.
    diss_length_s : float
        Dissipation window duration [s] (``diss_length / fs_fast``).
        Required for the inter-probe consistency flag (bit 4, via the
        Lueck 2022 variance model); 0 skips that flag.
    despike_fraction_limit : float
        Flag bit 2 when the fraction of shear samples replaced by
        despiking in a window exceeds this (ATOMIX
        ``despike_shear_fraction_limit``).
    despike_passes_limit : int
        Flag bit 8 when despiking needed more than this many passes
        (ATOMIX ``despike_shear_iterations_limit``).
    diss_ratio_limit : float
        z-factor for the inter-probe consistency test (bit 4):
        ``ln(e_i/e_min) > diss_ratio_limit * mean(sigma_ln)`` flags
        probe i.  The ATOMIX benchmark value is 1.96*sqrt(2).
    isr_margin, e10_model, isr_log_bias_correction
        Estimator conventions, passed to :func:`_estimate_epsilon` (see
        there).  ``isr_log_bias_correction=False`` is the convention of ODAS
        and of the ATOMIX reference values; ``num_ffts`` must be given for
        the correction to be applied.
    """
    n_spec = l3.n_spectra
    n_shear = l3.n_shear

    if n_spec == 0:
        return _empty_l4(n_shear)

    # Temperature for viscosity
    if temp is None:
        temp = l3.temp if l3.temp.size == n_spec else np.full(n_spec, 10.0)
    temp = np.asarray(temp, dtype=np.float64)
    if not np.all(np.isfinite(temp)):
        warnings.warn(
            "Non-finite window temperature(s); using 10 degC for viscosity in those windows",
            stacklevel=2,
        )
        temp = np.where(np.isfinite(temp), temp, 10.0)

    # Per-window salinity for viscosity.  When provided, epsilon viscosity
    # becomes salinity/pressure aware (visc); when None it stays at the
    # S=35/P=0 visc35 reference (ATOMIX benchmark parity).
    sal: np.ndarray | None = None
    if salinity is not None:
        if np.ndim(salinity) > 0:
            sal = np.asarray(salinity, dtype=np.float64)
            if sal.size != n_spec:
                sal = np.full(n_spec, float(np.nanmean(sal)))
        else:
            sal = np.full(n_spec, float(salinity))
        if not np.all(np.isfinite(sal)):
            sal = np.where(np.isfinite(sal), sal, 35.0)
    pres_arr = np.asarray(l3.pres, dtype=np.float64) if l3.pres.size == n_spec else np.zeros(n_spec)

    # Output arrays
    epsi = np.full((n_shear, n_spec), np.nan)
    fom = np.full((n_shear, n_spec), np.nan)
    mad = np.full((n_shear, n_spec), np.nan)
    kmax = np.full((n_shear, n_spec), np.nan)
    method_arr = np.full((n_shear, n_spec), np.nan)
    var_resolved = np.full((n_shear, n_spec), np.nan)
    FM = np.full((n_shear, n_spec), np.nan)
    nu_arr = np.full(n_spec, np.nan)

    for j in range(n_spec):
        # Per-window wavenumber grid: kcyc is (N_WAVENUMBER, N_SPECTRA)
        K = l3.kcyc[:, j]  # cpm
        W = l3.pspd_rel[j]
        if sal is not None:
            nu = float(visc(temp[j], sal[j], pres_arr[j]))
        else:
            nu = float(visc35(temp[j]))
        nu_arr[j] = nu

        # Anti-alias wavenumber limit.  Defect: pspd_rel holds the
        # un-floored per-window mean speed, which is NaN for an all-NaN
        # window (l3.py records NaN there).  max(NaN, 0.05) keeps the NaN,
        # so K_AA -> NaN and the integration limits silently widen to the
        # full spectrum (searchsorted(K, NaN)=len(K)), yielding a wrong-but-
        # finite over-integrated epsilon.  Mirror the L3 wavenumber-axis
        # floor so a degenerate window gives a clean, floored estimate.
        K_AA = 0.9 * f_AA / max(np.nan_to_num(W, nan=0.05), 0.05)

        for i in range(n_shear):
            # Use cleaned spectra
            spec = l3.sh_spec_clean[i, :, j]

            if not np.any(np.isfinite(spec) & (spec > 0)):
                continue

            e, km, md, meth, fom_val, var_res, _nas, _kmr, fm, _eisr, _evar = _estimate_epsilon(
                K,
                spec,
                nu,
                K_AA,
                fit_order,
                num_ffts=num_ffts,
                n_v=n_v,
                isr_margin=isr_margin,
                e10_model=e10_model,
                isr_log_bias_correction=isr_log_bias_correction,
            )

            epsi[i, j] = e
            fom[i, j] = fom_val
            mad[i, j] = md
            kmax[i, j] = km
            method_arr[i, j] = meth
            var_resolved[i, j] = var_res
            FM[i, j] = fm

    # RDL bad-buffer dropouts (TN-051 s3.2) on a channel this probe depends on.
    # L3 carries the provenance but process_l4 used to ignore it entirely, while
    # BOTH sibling routes -- rsi/dissipation.py and chi/l4_chi.py -- enforce it:
    # a window with 50% of its samples interpolated produced epsi_flags = 0 and a
    # finite epsilon, because repaired samples are finite and FFT finiteness
    # cannot see the declared 5% ceiling (issue #180 F01). Same constant, same
    # rule, same warning as the other two, so one L3 object cannot mean different
    # things depending on which L4 you call.
    bad_frac_out = np.zeros((n_shear, n_spec))
    interp_frac_out = np.zeros((n_shear, n_spec))
    if l3.bad_fraction.shape == (n_shear, n_spec):
        bad_frac_out = np.asarray(l3.bad_fraction, dtype=np.float64)
        if l3.interp_fraction.shape == (n_shear, n_spec):
            interp_frac_out = np.asarray(l3.interp_fraction, dtype=np.float64)
        if mask_bad_buffers:
            hit = (bad_frac_out > 0) | (interp_frac_out > BAD_MAX_INTERP_FRACTION)
            if hit.any():
                epsi[hit] = np.nan
                warnings.warn(
                    f"{int(hit.sum())} of {n_shear * n_spec} epsilon estimate(s) "
                    "rejected: bad-buffer gaps (RDL markers or records rebuilt "
                    "after mis-framing) too long to interpolate, or "
                    f"more than {100 * BAD_MAX_INTERP_FRACTION:.0f}% of the window "
                    "interpolated",
                    stacklevel=2,
                )

    # Expected sigma_ln per probe/window (Lueck 2022a variance model)
    # for the inter-probe consistency flag.
    sigma_ln = None
    if diss_length_s > 0:
        sigma_ln = _sigma_ln_epsilon(epsi, nu_arr, diss_length_s * l3.pspd_rel)

    # QC flags and EPSI_FINAL.  Flag on the MAD-based FM statistic when
    # available (the ATOMIX convention the fom_limit default of 1.15 was
    # written for); fall back to the variance-ratio fom otherwise.
    fom_for_flags = FM if num_ffts > 0 else fom
    epsi_flags = _compute_flags(
        epsi,
        fom_for_flags,
        var_resolved,
        fom_limit,
        var_resolved_limit,
        despike_fraction=l3.despike_fraction if l3.despike_fraction.size > 0 else None,
        despike_passes=l3.despike_passes if l3.despike_passes.size > 0 else None,
        despike_fraction_limit=despike_fraction_limit,
        despike_passes_limit=despike_passes_limit,
        sigma_ln=sigma_ln,
        diss_ratio_limit=diss_ratio_limit,
        method=method_arr,
    )
    epsi_final = _compute_epsi_final(epsi, epsi_flags)

    return L4Data(
        time=l3.time.copy(),
        pres=l3.pres.copy(),
        pspd_rel=l3.pspd_rel.copy(),
        section_number=l3.section_number.copy(),
        epsi=epsi,
        epsi_final=epsi_final,
        epsi_flags=epsi_flags,
        fom=fom,
        mad=mad,
        kmax=kmax,
        method=method_arr,
        var_resolved=var_resolved,
        FM=FM,
        despike_fraction=(l3.despike_fraction.copy() if l3.despike_fraction.size > 0 else None),
        bad_fraction=bad_frac_out,
        interp_fraction=interp_frac_out,
    )


def _empty_l4(n_shear: int) -> L4Data:
    return L4Data(
        time=np.array([]),
        pres=np.array([]),
        pspd_rel=np.array([]),
        section_number=np.array([]),
        epsi=np.zeros((n_shear, 0)),
        epsi_final=np.array([]),
        epsi_flags=np.zeros((n_shear, 0)),
        fom=np.zeros((n_shear, 0)),
        mad=np.zeros((n_shear, 0)),
        kmax=np.zeros((n_shear, 0)),
        method=np.zeros((n_shear, 0)),
        var_resolved=np.zeros((n_shear, 0)),
        FM=np.zeros((n_shear, 0)),
    )


# ---------------------------------------------------------------------------
# Core epsilon estimation (per-spectrum)
# ---------------------------------------------------------------------------


def _estimate_epsilon(
    K: np.ndarray,
    shear_spectrum: np.ndarray,
    nu: float,
    K_AA: float,
    fit_order: int,
    e_isr_threshold: float = E_ISR_THRESHOLD,
    num_ffts: int = 0,
    n_v: int = 0,
    isr_margin: float = DEFAULT_ISR_MARGIN,
    e10_model: str = DEFAULT_E10_MODEL,
    isr_log_bias_correction: bool = True,
) -> tuple[float, float, float, int, float, float, np.ndarray, float, float, float, float]:
    """Estimate epsilon from a single shear wavenumber spectrum.

    This is the canonical implementation used by both the scor160 pipeline
    and the RSI ``get_diss()`` function.

    Parameters
    ----------
    K : ndarray
        Wavenumber vector [cpm].
    shear_spectrum : ndarray
        Observed shear spectrum [s^-2 cpm^-1].
    nu : float
        Kinematic viscosity [m^2/s].
    K_AA : float
        Anti-aliasing wavenumber limit [cpm].
    fit_order : int
        Polynomial order for spectral minimum detection.
    e_isr_threshold : float
        Epsilon threshold for switching to ISR method [W/kg].
    num_ffts : int
        Number of FFT segments (for Lueck FM statistic). 0 to skip FM.
    n_v : int
        Number of vibration signals removed by Goodman cleaning (for the
        Lueck FM statistic). Pass 0 when Goodman was not applied.
    isr_margin : float
        Multiplier on ``e_isr_threshold`` for the method switch (see
        ``DEFAULT_ISR_MARGIN``); 1.0 is no margin.
    e10_model : str
        ``"lueck2024"`` (Lueck et al. 2024 eq. 19, with this window's
        viscosity) or ``"odas"`` (the viscosity-independent ODAS constant)
        for the first estimate ``e_1``.
    isr_log_bias_correction : bool
        Remove the log bias of the inertial-subrange fit (see
        :func:`isr_log_bias`), using the spectral degrees of freedom
        ``1.9 * (num_ffts - n_v)``.  Without ``num_ffts`` the degrees of
        freedom are unknown and nothing is corrected.  False is the
        convention of ODAS and of the ATOMIX reference values, which read
        low by ``exp(1.5 (psi(d/2) - ln(d/2)))``.

    Returns
    -------
    epsilon : float
        Dissipation rate [W/kg].
    K_max : float
        Upper integration limit [cpm].
    mad : float
        Mean absolute deviation of spectral fit (log10).
    method : int
        0 = variance, 1 = inertial subrange.
    fom : float
        Figure of merit (observed/Nasmyth variance ratio).
    var_resolved : float
        Fraction of Nasmyth variance resolved.
    nasmyth_spectrum : ndarray
        Nasmyth spectrum at final epsilon.
    K_max_ratio : float
        K_max / K_95 spectral resolution ratio.
    FM : float
        Lueck (2022a,b) figure of merit (NaN if num_ffts == 0).
    epsilon_isr : float
        Inertial subrange epsilon estimate [W/kg].
    epsilon_var : float
        Variance method epsilon estimate [W/kg].
    """
    n_freq = len(K)

    # Corrupted spectral bins (ODAS get_diss_odas.m:577-587 convention):
    # a single interior NaN/Inf bin is interpolated from its neighbors;
    # multiple bad bins invalidate the estimate.  Zeroing bad bins (the
    # previous behavior) silently removes variance, biasing epsilon low
    # and corrupting the log-space polynomial minimum search.
    bad = np.where(~np.isfinite(shear_spectrum))[0]
    spec_safe = shear_spectrum
    if len(bad) > 0:
        spec_safe = shear_spectrum.copy()
        # The DC bin (index 0, K=0) is excluded from the log-spectrum polynomial
        # fit (ODAS fits log10(shear_spectrum(2:Index_limit))) but IS included in
        # the variance trapezoid below, so repairing it from a finite neighbor
        # keeps that integral finite (a repaired DC shifts a variance-regime
        # estimate by ~5%, immaterial vs the factor-2 epsilon uncertainty). A
        # non-finite DC value is common in externally Goodman-cleaned L3 spectra
        # (the ATOMIX Epsifish set is NaN@DC in every spectrum). NOTE: ODAS
        # itself voids a DC-NaN spectrum; this repair deliberately IMPROVES on it
        # so such externally-cleaned spectra remain usable. (issue #104 U8-1.)
        if bad[0] == 0 and n_freq > 1 and np.isfinite(shear_spectrum[1]):
            spec_safe[0] = shear_spectrum[1]
            bad = bad[1:]
        # A single remaining interior bad bin is interpolated from its neighbors;
        # anything else (>=2 bad, or an un-repairable boundary bin) invalidates
        # the estimate — but WARN rather than dropping it silently.
        if len(bad) == 1 and 0 < bad[0] < n_freq - 1:
            spec_safe[bad[0]] = 0.5 * (spec_safe[bad[0] - 1] + spec_safe[bad[0] + 1])
        elif len(bad) > 0:
            warnings.warn(
                f"{len(bad)} non-finite shear-spectrum bin(s) at {bad.tolist()}; "
                "epsilon set to NaN",
                stacklevel=2,
            )
            nan_spec = np.full(n_freq, np.nan)
            nan = np.nan
            return (nan, nan, nan, 0, nan, nan, nan_spec, nan, nan, nan, nan)

    # Initial estimate: integrate to K_INITIAL_CUTOFF cpm.  K is monotone
    # nondecreasing (it's an FFT wavenumber grid divided by a positive
    # speed), so ``np.where(K <= cutoff)[0]`` is equivalent to
    # ``np.arange(searchsorted(K, cutoff, 'right'))`` — and slicing with
    # the count avoids building both the boolean and the index array.
    n_init = int(np.searchsorted(K, K_INITIAL_CUTOFF, side="right"))
    if n_init < 3:
        n_init = min(3, n_freq)

    e_10 = ISOTROPY_FACTOR * nu * np.trapezoid(spec_safe[:n_init], K[:n_init])
    if e_10 <= 0:
        e_10 = EPSILON_FLOOR
    e_1 = e10_to_e1(e_10, nu, e10_model)

    use_isr = e_1 >= e_isr_threshold * isr_margin

    # Spectral degrees of freedom for the ISR log-bias correction; None
    # leaves the fit as ODAS has it.
    dof = spectral_dof(num_ffts, n_v) if isr_log_bias_correction and num_ffts > 0 else None

    # Always compute both estimates so viewers can show the alternative
    K_limit = min(K_AA, K_LIMIT_MAX)
    isr_e, isr_km, isr_range = _inertial_subrange(K, spec_safe, e_1, nu, K_limit, dof)
    var_e, var_km, n_var = _variance_method(
        K,
        spec_safe,
        e_1,
        nu,
        K_AA,
        fit_order,
        n_freq,
        dof,
    )

    # qc_idx is the wavenumber-bin index set the MAD/FOM/FM statistics
    # are computed over, excluding the DC bin (K[0]=0 by construction;
    # F starts at 0 in csd_matrix_batch and K=F/W with W>0).
    if use_isr:
        method = 1
        # Use the flyer-pruned ISR fit range, as ODAS computes MAD over
        # the flyer-reduced Range (get_diss_odas.m:660-671); a contiguous
        # range would re-include the excluded flyer bins.
        qc_idx = isr_range[K[isr_range] > 0]
        e_4, k_max = isr_e, isr_km
    else:
        method = 0
        e_4, k_max = var_e, var_km
        qc_idx = np.arange(1, max(n_var, 1))

    # Nasmyth spectrum at final epsilon
    nas_spec = nasmyth_grid(max(e_4, EPSILON_FLOOR), nu, K + 1e-30)

    if len(qc_idx) > 0:
        K_pos = K[qc_idx]
        spec_safe_pos = spec_safe[qc_idx]
        nas_spec_pos = nas_spec[qc_idx]
        spec_ratio = spec_safe_pos / (nas_spec_pos + 1e-30)
        spec_ratio = spec_ratio[spec_ratio > 0]
        mad_val = float(np.mean(np.abs(np.log10(spec_ratio)))) if len(spec_ratio) > 0 else np.nan
        obs_var = np.trapezoid(spec_safe_pos, K_pos)
        nas_var = np.trapezoid(nas_spec_pos, K_pos)
        fom_val = obs_var / nas_var if nas_var > 0 else np.nan
    else:
        mad_val = np.nan
        fom_val = np.nan
        spec_ratio = np.array([])

    # Variance resolved fraction
    var_res = _variance_resolved_fraction(k_max, e_4, nu)

    # K_max / K_95 spectral resolution ratio
    K_95 = X_95 * (max(e_4, EPSILON_FLOOR) / nu**3) ** 0.25
    K_max_ratio_val = k_max / K_95 if K_95 > 0 else np.nan

    # Lueck (2022a,b) figure of merit
    FM_val = np.nan
    if num_ffts > 0 and len(spec_ratio) > 0:
        N_s = len(spec_ratio)
        mad_ln = np.mean(np.abs(np.log(spec_ratio)))  # natural log
        N_eff = max(num_ffts - n_v, 1)
        sigma_ln = np.sqrt(FM_SIGMA_COEFF * N_eff**FM_SIGMA_EXPONENT)
        T_M = FM_TM_OFFSET + np.sqrt(FM_TM_COEFF / N_s)
        FM_val = mad_ln / (T_M * sigma_ln)

    return (
        e_4,
        k_max,
        mad_val,
        method,
        fom_val,
        var_res,
        nas_spec,
        K_max_ratio_val,
        FM_val,
        isr_e,
        var_e,
    )


def _variance_method(
    K: np.ndarray,
    spec_safe: np.ndarray,
    e_1: float,
    nu: float,
    K_AA: float,
    fit_order: int,
    n_freq: int,
    dof: float | None = None,
) -> tuple[float, float, int]:
    """Variance integration method for epsilon estimation.

    Returns (epsilon, K_max, n_range), where ``n_range`` is the count
    of leading wavenumber bins used for the integration; the caller
    treats it as an implicit ``np.arange(n_range)``.
    """
    isr_limit = X_ISR * (e_1 / nu**3) ** 0.25
    # K is monotone nondecreasing — use searchsorted to count points
    # below isr_limit instead of building a bool+index array.
    if int(np.searchsorted(K, isr_limit, side="right")) >= 20:
        e_2, _, _ = _inertial_subrange(K, spec_safe, e_1, nu, min(K_LIMIT_MAX, K_AA), dof)
    else:
        e_2 = e_1

    K_95 = X_95 * (e_2 / nu**3) ** 0.25
    valid_K_limit = min(K_AA, K_95)
    # Plain min/max on scalars produces the same float64 result as
    # ``np.clip`` here without the numpy dispatch overhead — and
    # ``np.clip`` was being called per spectrum in the cProfile hot-list.
    valid_K_limit = min(max(valid_K_limit, K_LIMIT_MIN), K_LIMIT_MAX)
    index_limit = int(np.searchsorted(K, valid_K_limit, side="right"))

    if index_limit <= 1:
        index_limit = min(3, n_freq)

    # Polynomial fit to find spectral minimum.  Zero bins (possible after
    # Goodman cleaning) are excluded: log10(0 + 1e-30) = -30 would enter
    # the fit as an extreme outlier and drag the fitted minimum.
    y = np.log10(spec_safe[1:index_limit] + 1e-30)
    x = np.log10(K[1:index_limit] + 1e-30)

    fit_order_eff = min(max(fit_order, 3), 8)
    K_limit_log = np.log10(K_95)

    if index_limit > fit_order_eff + 2:
        valid = np.isfinite(y) & np.isfinite(x) & (spec_safe[1:index_limit] > 0)
        if np.sum(valid) > fit_order_eff + 2:
            p = np.polyfit(x[valid], y[valid], fit_order_eff)
            pd1 = np.polyder(p)
            roots = np.roots(pd1)
            roots = roots[np.isreal(roots)].real
            pd2 = np.polyder(pd1)
            roots = roots[np.polyval(pd2, roots) > 0]
            roots = roots[roots >= np.log10(K_INITIAL_CUTOFF)]
            # np.roots returns eigenvalues in no particular order; take
            # the LOWEST qualifying minimum, as ODAS does via
            # ``pr1 = sort(roots(pd1))`` (get_diss_odas.m:590,597).
            K_limit_log = np.min(roots) if len(roots) > 0 else np.log10(K_95)

    # Final integration limit
    K_limit_log = min(K_limit_log, np.log10(K_95), np.log10(K_AA))
    K_limit_log = min(max(K_limit_log, np.log10(K_LIMIT_MIN)), np.log10(K_LIMIT_MAX))
    # K_AA is a HARD ceiling, applied last.  The K_LIMIT_MIN clip above (and the
    # minimum-bin fallbacks below) can raise the limit back above the anti-alias
    # wavenumber, readmitting untrusted bins into the variance integral: with
    # K_AA = 2 cpm, corrupting only the excluded band 2 < k <= 7 moved epsilon
    # 7.3x while the variance-ratio fom IMPROVED, 0.987 -> 0.998 (issue #180
    # F13).  Unreachable at the default f_AA = 98 Hz, which needs W > 12.6 m/s
    # to put K_AA below 7 cpm, but f_AA is user-settable in both rsi and perturb.
    K_limit_log = min(K_limit_log, np.log10(K_AA))

    # K is monotone nondecreasing — searchsorted gives the count.  The
    # implicit Range is ``np.arange(n_var)``; we use ``[:n_var]`` slicing
    # below to avoid building the index array (slicing returns a view).
    n_var = int(np.searchsorted(K, 10**K_limit_log, side="right"))
    n_trusted = int(np.searchsorted(K, K_AA, side="right"))
    if n_var > 0 and K[n_var - 1] < K_LIMIT_MIN:
        n_var = min(n_var + 1, n_freq)
    if n_var < 3:
        n_var = min(3, n_freq)
    if n_var > n_trusted:
        # Fewer than three trusted bins exist: refuse rather than integrate past
        # the anti-alias filter, where the spectrum is the filter's roll-off and
        # not the flow's.
        warnings.warn(
            f"anti-alias limit K_AA={K_AA:.3g} cpm leaves only {n_trusted} trusted "
            "wavenumber bin(s) (need 3): the variance-method epsilon is a "
            "non-estimate for this window (the ISR estimate, if selected, is "
            "unaffected). Check f_AA against the profiling speed.",
            stacklevel=3,
        )
        return float("nan"), float("nan"), 0

    e_3 = ISOTROPY_FACTOR * nu * np.trapezoid(spec_safe[:n_var], K[:n_var])
    e_3 = max(e_3, EPSILON_FLOOR)

    K_last = K[n_var - 1]

    # Iterative variance correction
    e_4 = _variance_correction(e_3, K_last, nu)

    # Low-wavenumber correction
    if len(K) > 2:
        e_4_vc = e_4
        phi_low = nasmyth_grid(e_4, nu, K[1:3])
        e_4 = e_4 + LOW_K_CORRECTION_FACTOR * ISOTROPY_FACTOR * nu * K[1] * phi_low[0]
        if e_4 / e_4_vc > LOW_K_CORRECTION_THRESHOLD:
            e_4 = _variance_correction(e_4, K_last, nu)

    return e_4, K_last, n_var


def _compute_mad(
    K: np.ndarray,
    spec_safe: np.ndarray,
    epsilon: float,
    nu: float,
    Range: np.ndarray,
) -> float:
    """Compute MAD (log10) for a given epsilon estimate over a spectral range."""
    nas = nasmyth_grid(max(epsilon, EPSILON_FLOOR), nu, K + 1e-30)
    Range_noDC = Range[K[Range] > 0]
    if len(Range_noDC) == 0:
        return np.inf
    ratio = spec_safe[Range_noDC] / (nas[Range_noDC] + 1e-30)
    ratio = ratio[ratio > 0]
    if len(ratio) == 0:
        return np.inf
    return float(np.mean(np.abs(np.log10(ratio))))


def _variance_correction(e_3: float, K_upper: float, nu: float, max_iter: int = 50) -> float:
    """Iterative variance correction using Lueck's resolved-variance model."""
    e_new = e_3
    for _ in range(max_iter):
        x_limit = K_upper * (nu**3 / e_new) ** 0.25
        x_limit = x_limit ** (4 / 3)
        variance_resolved = np.tanh(
            VARIANCE_TANH_COEFF * x_limit
        ) - VARIANCE_EXP_COEFF * x_limit * np.exp(-VARIANCE_EXP_DECAY * x_limit)
        if variance_resolved <= 0:
            break
        e_old = e_new
        e_new = e_3 / variance_resolved
        if e_new / e_old < VARIANCE_CONVERGENCE:
            break
    return e_new


def _variance_resolved_fraction(K_upper: float, epsilon: float, nu: float) -> float:
    """Fraction of Nasmyth variance resolved up to K_upper."""
    epsilon = max(epsilon, EPSILON_FLOOR)
    x_limit = K_upper * (nu**3 / epsilon) ** 0.25
    x_limit = x_limit ** (4 / 3)
    vr = np.tanh(VARIANCE_TANH_COEFF * x_limit) - VARIANCE_EXP_COEFF * x_limit * np.exp(
        -VARIANCE_EXP_DECAY * x_limit
    )
    return float(np.clip(vr, 0, 1))


def _inertial_subrange(
    K: np.ndarray,
    shear_spectrum: np.ndarray,
    e: float,
    nu: float,
    K_limit: float,
    dof: float | None = None,
) -> tuple[float, float, np.ndarray]:
    """Fit to the inertial subrange to estimate epsilon.

    ``dof`` is the spectral degrees of freedom; when given, the expected log
    of a chi-squared estimate is removed from the fit (see
    :func:`isr_log_bias`).  ``None`` is the ODAS fit, which reads low.

    Returns (epsilon, K_max, fit_range) where ``fit_range`` is the index
    array of wavenumber bins retained after flyer removal (used by the
    caller for the MAD/FOM/FM statistics).
    """
    bias_all, bias_kept = isr_log_bias(float(dof)) if dof is not None else (0.0, 0.0)
    isr_limit = min(X_ISR * (e / nu**3) ** 0.25, K_limit)
    # K is monotone nondecreasing — searchsorted is equivalent to
    # ``np.where(isr_limit >= K)[0]`` while skipping the bool array.
    n_fit = int(np.searchsorted(K, isr_limit, side="right"))
    if n_fit < 3:
        n_fit = min(3, len(K))
    fit_range = np.arange(n_fit)

    k_max = K[n_fit - 1]

    # Cache the post-DC slices that the iterative loops actually need.
    # The previous code computed nas at K_safe[0] = K[0]+1e-30 ≈ 0 and
    # threw it away via ``nas[1:]``; passing K_inner = K[1:n_fit]+1e-30
    # to nasmyth_grid trims that wasted element from each interp call
    # (8138 spectra * 6 calls each = ~49k calls).  fit_range[0] = 0
    # always (the flyer loop never marks keep[0] = False), so
    # fit_range[1:] is the contiguous K[1:n_fit] view here.
    K_inner = K[1:n_fit] + 1e-30
    shear_tail = shear_spectrum[1:n_fit]

    # Iterative fitting (3 passes)
    for _ in range(3):
        nas = nasmyth_grid(max(e, EPSILON_FLOOR), nu, K_inner)
        ratio = shear_tail / (nas + 1e-30)
        ratio = ratio[ratio > 0]
        if len(ratio) == 0:
            break
        fit_error = float(np.mean(np.log10(ratio))) - bias_all
        e = e * 10 ** (3 * fit_error / 2)

    # Remove flyers.  The error vector keeps full length (non-positive
    # ratio bins become NaN, which compares False below) so that index i
    # in ``fit_error_vec`` always corresponds to ``fit_range[i+1]`` —
    # compressing the array first (the previous behavior) misaligned
    # the flyer indices whenever a zero bin was present.  Note: ODAS
    # itself has an off-by-one here (get_diss_odas.m:790-797 deletes
    # ``fit_range(index)`` where ``index`` refers to ``fit_range(2:end)``);
    # the ``keep[b + 1]`` mapping below is the corrected version.
    #
    # Worked example: fit_range = bins [1..10]; fit_error runs over
    # fit_range(2:end) = bins [2..10] (length 9). A single flyer at
    # fit_error position 5 is really bin fit_range(5+1) = bin 6.
    #   ODAS  (1-based): index=5 -> ``fit_range(5)=[]`` removes bin 5 — one
    #                    below the flyer (wrong); k_max/refit then use a
    #                    mis-trimmed range.
    #   here  (0-based): same flyer at fit_error_vec[4] -> ``keep[4+1]`` =
    #                    keep[5] = False -> removes fit_range[5] = bin 6, the
    #                    actual flyer (correct).
    # This deliberate DEVIATION from the RSI reference is what the ATOMIX
    # scor160 L2->L4 benchmark is validated against, so it is correct-by-test,
    # not merely asserted.
    nas = nasmyth_grid(max(e, EPSILON_FLOOR), nu, K_inner)
    # Expected log10 of each bin the refit averages: every bin, until the
    # flyer rule has sorted them by where they sit about the fitted model.
    expected = np.full(len(K_inner), bias_all)
    if len(fit_range) > 2:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_full = shear_tail / (nas + 1e-30)
            fit_error_vec = np.where(ratio_full > 0, np.log10(ratio_full), np.nan)
        with np.errstate(invalid="ignore"):
            bad = np.where(np.abs(fit_error_vec) > ISR_FLYER_THRESHOLD)[0]
        # The bins inside the flyer band are draws from the distribution
        # truncated to it, whether or not any bin fell outside.  A flyer the
        # 20% cap leaves in the fit keeps the untruncated expectation: giving
        # it the expectation of the tail it sits in is right for chi-squared
        # noise at dof < 4 (0.82 of truth at dof 1.9 against 0.58 this way),
        # but at dof >= 5.7 noise puts < 2% of bins out there, so a spectrum
        # with more is a misfit, and the tail expectation multiplied such
        # windows of three real VMP files by up to 2.3 (1.5 this way).
        expected = np.full(len(fit_error_vec), bias_kept)
        with np.errstate(invalid="ignore"):
            expected[np.abs(fit_error_vec) > ISR_FLYER_THRESHOLD] = bias_all
        if len(bad) > 0:
            bad_limit = max(1, int(np.ceil(ISR_FLYER_FRAC * len(fit_range))))
            if len(bad) > bad_limit:
                order = np.argsort(fit_error_vec[bad])[::-1]
                bad = bad[order[:bad_limit]]
            keep = np.ones(len(fit_range), dtype=bool)
            for b in bad:
                if b + 1 < len(keep):
                    keep[b + 1] = False
            fit_range = fit_range[keep]
            k_max = K[fit_range[-1]]
            # fit_range may now be non-contiguous — fancy index.
            K_inner = K[fit_range[1:]] + 1e-30
            shear_tail = shear_spectrum[fit_range[1:]]
            expected = expected[keep[1:]]

    # Re-fit (2 more passes)
    for _ in range(2):
        nas = nasmyth_grid(max(e, EPSILON_FLOOR), nu, K_inner)
        ratio = shear_tail / (nas + 1e-30)
        positive = ratio > 0
        if not positive.any():
            break
        fit_error = float(np.mean(np.log10(ratio[positive]) - expected[positive]))
        e = e * 10 ** (3 * fit_error / 2)

    return e, k_max, fit_range


# ---------------------------------------------------------------------------
# QC flags and EPSI_FINAL
# ---------------------------------------------------------------------------


def _sigma_ln_epsilon(epsi: np.ndarray, nu: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Expected sigma of ln(epsilon) per probe/window (Lueck 2022a).

    var(ln eps) = 5.5 / (1 + (L_hat/4)^(7/9)) with L_hat = L/L_K and
    L_K = (nu^3/eps)^(1/4) — the same model used by mk_epsilon_mean.

    Parameters
    ----------
    epsi : (n_shear, n_spec)
    nu : (n_spec,)
        Kinematic viscosity per window [m^2/s].
    L : (n_spec,)
        Physical dissipation-window length [m] (duration * speed).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        L_K = (nu[np.newaxis, :] ** 3 / epsi) ** 0.25
        L_hat = L[np.newaxis, :] / L_K
        var_ln = 5.5 / (1.0 + (L_hat / 4.0) ** (7.0 / 9.0))
    return np.asarray(np.sqrt(var_ln))


def _compute_flags(
    epsi: np.ndarray,
    fom: np.ndarray,
    var_resolved: np.ndarray,
    fom_limit: float,
    var_resolved_limit: float,
    despike_fraction: np.ndarray | None = None,
    despike_passes: np.ndarray | None = None,
    despike_fraction_limit: float = DEFAULT_DESPIKE_FRACTION_LIMIT,
    despike_passes_limit: int = DEFAULT_DESPIKE_PASSES_LIMIT,
    sigma_ln: np.ndarray | None = None,
    diss_ratio_limit: float = DEFAULT_DISS_RATIO_LIMIT,
    method: np.ndarray | None = None,
) -> np.ndarray:
    """Compute ATOMIX QC flags (conventions: shear probes group).

    Bit flags (matching the benchmark EPSI_FLAGS flag_meanings):
      0 = good
      1 = FOM > limit
      2 = despike fraction > limit
      4 = inter-probe consistency: ln(e_i/e_min) > limit * mean(sigma_ln)
          — only the larger (suspect) estimates are flagged, never the
          window minimum, matching the benchmark convention
      8 = too many despike passes
      16 = variance resolved < limit — applied only to variance-method
          estimates (method 0): the ISR fit never integrates the
          dissipation range, so the criterion is not applicable there
          (matching the benchmark, which leaves ISR estimates with
          var_resolved ~ 0.1 unflagged)
      255 = invalid estimate

    ORDER MATTERS.  Bits 1, 2, 8 and 16 are independent per-probe tests and are
    computed FIRST; the inter-probe ratio test (bit 4) then draws its reference
    minimum only from probes that passed all of them.  The bits themselves are
    additive and order-free — the ordering exists solely so the ratio test can
    see the others (issue #180 F02).
    """
    flags = np.zeros_like(epsi, dtype=np.float64)
    flags[fom > fom_limit] += 1

    if despike_fraction is not None and despike_fraction.shape == epsi.shape:
        with np.errstate(invalid="ignore"):
            flags[despike_fraction > despike_fraction_limit] += 2

    if despike_passes is not None:
        passes = np.asarray(despike_passes)
        if passes.ndim == 1 and len(passes) == epsi.shape[0]:
            # Per-channel counts: broadcast across all windows
            flags[passes > despike_passes_limit, :] += 8
        elif passes.shape == epsi.shape:
            # Per-window counts (each window's section pass count —
            # the benchmark PASS_COUNT_SH(probe, section) semantics)
            flags[passes > despike_passes_limit] += 8

    under_resolved = var_resolved < var_resolved_limit
    if method is not None:
        under_resolved &= method == 0
    flags[under_resolved] += 16

    if sigma_ln is not None and epsi.shape[0] > 1:
        with np.errstate(invalid="ignore", divide="ignore"):
            epsi_pos = np.where(np.isfinite(epsi) & (epsi > 0), epsi, np.nan)
            # The reference minimum comes from probes that have not ALREADY
            # failed an independent test.  Taking it over every finite estimate
            # let a probe rejected for poor FOM set the yardstick and flag the
            # good one: epsilon [1e-12, 1e-7] with FOM [10, 0.5] returned flags
            # [1, 4] and a NaN combined value, dropping a window whose second
            # probe had no failure of its own (issue #180 F02). Lueck et al.
            # (2024) s3.4.5 excludes poor-FOM probes from the dissipation-ratio
            # test for exactly this reason.
            #
            # NB the ATOMIX reference files do not settle the convention: they
            # disagree with each other. MSS_Baltic window 37 flags the
            # FOM-PASSING probe against a FOM-failing minimum (and flags the
            # minimum too, which this package never does), while epsifish does
            # not. The choice therefore rests on the paper and on the principle
            # that a probe already declared untrustworthy must not be the
            # reference; it does not affect benchmark parity, which compares
            # epsilon, not flags.
            eligible = epsi_pos.copy()
            already_failed = flags > 0
            if already_failed.any():
                candidates = np.where(already_failed, np.nan, epsi_pos)
                # Degrade, never switch off: a window in which EVERY probe has
                # already failed keeps the old all-finite candidate set, so the
                # ratio test still reports which of them are mutually
                # inconsistent instead of vanishing.
                keep_old = ~np.any(np.isfinite(candidates), axis=0)
                eligible = np.where(keep_old[np.newaxis, :], epsi_pos, candidates)
            e_min = np.nanmin(eligible, axis=0)  # (n_spec,)
            ln_ratio = np.log(epsi_pos / e_min[np.newaxis, :])
            mu_sigma = np.nanmean(np.where(np.isfinite(epsi_pos), sigma_ln, np.nan), axis=0)
            inconsistent = ln_ratio > diss_ratio_limit * mu_sigma[np.newaxis, :]
        flags[inconsistent] += 4
    flags[~np.isfinite(epsi)] = 255
    return flags


def _compute_epsi_final(epsi: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Compute EPSI_FINAL: geometric mean of the probes with ``flags == 0``.

    A window in which *no* probe is clean (all flagged) returns ``NaN`` — it is
    dropped, not silently backfilled. Averaging QC-failed probes would emit a
    value indistinguishable from a clean estimate while contradicting Lueck et
    al. 2024 §3.4.5 (average over Q=0 estimates only). NaN is also the safer
    output for the Method-1 chi coupling: a finite-but-wrong epsilon rescales
    chi ~linearly while the chi FOM stays ≈1 (so the FOM cut cannot reject it),
    whereas NaN self-excludes at the ``l4_chi`` finiteness guard. (#104 U2-F2.)
    """
    _n_shear, n_spec = epsi.shape
    epsi_final = np.full(n_spec, np.nan)
    for j in range(n_spec):
        good = (flags[:, j] == 0) & np.isfinite(epsi[:, j]) & (epsi[:, j] > 0)
        if good.any():
            epsi_final[j] = np.exp(np.mean(np.log(epsi[good, j])))
        # else: no clean probe -> leave NaN (all-failed windows drop out).
    return epsi_final
