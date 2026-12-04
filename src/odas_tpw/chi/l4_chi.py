"""L4 chi: chi estimation from L3 temperature gradient spectra.

Two methods:
1. Chi from known epsilon (L4Data from shear probes) — Method 1
2. Chi from spectral fitting (MLE or iterative) — Method 2

Both call existing, tested chi fitting functions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from odas_tpw.chi.chi import (
    FIRST_BIN,
    NOISE_SUBTRACTION,
    _chi_from_epsilon,
    _iterative_fit,
    _mle_fit_kB,
    _usable_bins,
    check_first_bin_fits,
    validate_first_bin,
    validate_noise_subtraction,
)
from odas_tpw.chi.fp07 import fp07_double_pole, fp07_transfer
from odas_tpw.chi.fp07_pair import signal_weighted
from odas_tpw.chi.l3_chi import L3ChiData
from odas_tpw.scor160.io import BAD_MAX_INTERP_FRACTION as MAX_INTERP_FRACTION
from odas_tpw.scor160.io import L4Data

logger = logging.getLogger(__name__)


def _to_float64_seconds(arr: np.ndarray) -> np.ndarray:
    """Convert time array to float64, handling datetime64 from xarray."""
    if np.issubdtype(arr.dtype, np.datetime64):
        # Convert datetime64 → float64 seconds since epoch
        return arr.astype("datetime64[ns]").astype("int64") / 1e9
    return np.asarray(arr, dtype=np.float64)


@dataclass
class L4ChiData:
    """Level-4 chi (thermal variance dissipation) estimates."""

    time: np.ndarray  # (N_SPECTRA,)
    pres: np.ndarray  # (N_SPECTRA,)
    pspd_rel: np.ndarray  # (N_SPECTRA,)
    section_number: np.ndarray  # (N_SPECTRA,)
    chi: np.ndarray  # (N_GRADT, N_SPECTRA)
    chi_final: np.ndarray  # (N_SPECTRA,)
    epsilon_T: np.ndarray  # (N_GRADT, N_SPECTRA)
    kB: np.ndarray  # (N_GRADT, N_SPECTRA)
    K_max: np.ndarray  # (N_GRADT, N_SPECTRA)
    fom: np.ndarray  # (N_GRADT, N_SPECTRA)
    K_max_ratio: np.ndarray  # (N_GRADT, N_SPECTRA)
    var_resolved: np.ndarray  # (N_GRADT, N_SPECTRA) Batchelor V_f (#104 U4-F1)
    method: str  # "epsilon" or "fit"
    # (N_SPECTRA,) bool — True where NO probe passed the fom band with the
    # resolution criterion (``qc_criterion``) and ``chi_final`` is the soft-QC
    # fallback geometric mean of failed probes. Never silently mixed with a
    # passing window again (#180 F04).
    chi_qc_fallback: np.ndarray | None = None
    # (N_GRADT, N_SPECTRA) spread of log10(observed/model) across the fom band
    # [dex] -- the SHAPE diagnostic fom cannot be (chi._shape_mad, issue #191).
    # A diagnostic only: nothing gates on it. None only from a caller that
    # built the dataclass itself.
    mad_shape: np.ndarray | None = None
    # The lowest FFT bin the estimates used (chi.chi.FIRST_BIN, issue #191),
    # so a writer can record it. None only from a caller that built the
    # dataclass itself.
    first_bin: int | None = None
    # How the noise was subtracted (chi.chi.NOISE_SUBTRACTION, issue #284), so
    # a writer can record it. None only from a caller that built the dataclass
    # itself.
    noise_subtraction: str | None = None
    # (N_GRADT, N_SPECTRA) sensor-weighted resolved fraction V_s = 1 / (the
    # total correction the estimate applied): the fraction of the true gradient
    # variance the FP07-attenuated, band-limited measurement contains
    # (chi._sensor_resolved_fraction). Reported, never gated. None only from a
    # caller that built the dataclass itself.
    var_resolved_sensor: np.ndarray | None = None
    # The resolution criterion chi_final's soft QC APPLIED ("var_resolved" or
    # "k_max_ratio"; resolve_qc_criterion) and its limits, so a writer can
    # record them. None only from a caller that built the dataclass itself.
    qc_criterion: str | None = None
    qc_fom_limit: float | None = None
    qc_var_resolved_min: float | None = None
    qc_k_max_ratio_min: float | None = None

    @property
    def n_spectra(self) -> int:
        """Number of spectral windows."""
        return int(self.time.shape[0])

    @property
    def n_gradt(self) -> int:
        """Number of temperature gradient channels."""
        return int(self.chi.shape[0])


def _dof_at(l3_chi, j: int) -> float:
    """Spectral DOF for window *j*.

    dof_spec is PER WINDOW: with a BBL group the near-bed windows are shorter
    and average fewer FFT segments, so a single value would mis-gate the
    non-detection floor for exactly those estimates. A scalar or an empty array
    is accepted for callers that predate the change.
    """
    import numpy as np

    dof = getattr(l3_chi, "dof_spec", 0.0)
    arr = np.atleast_1d(np.asarray(dof, dtype=float))
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr[0])
    return float(arr[j]) if 0 <= j < arr.size else 0.0


def _process_l4_chi(
    l3_chi: L3ChiData,
    chi_func,
    method_name: str,
    f_AA: float,
    mask_bad_buffers: bool = True,
    first_bin: int = FIRST_BIN,
    noise_subtraction: str = NOISE_SUBTRACTION,
    qc_criterion: str = "auto",
    var_resolved_min: float | None = None,
    k_max_ratio_min: float | None = None,
    warn_fallback: bool = True,
) -> L4ChiData:
    """Shared L4 chi processing loop.

    ``warn_fallback=False`` silences the WARNING that counts this object's own
    ``chi_qc_fallback`` windows. A caller that writes the per-probe arrays only
    and gates them itself under its own settings (``rsi.chi_io``: perturb's
    ``chiMean`` in ``mk_chi_mean``) passes it, so its log never states a gate
    or a count its product does not hold.

    Parameters
    ----------
    l3_chi : L3ChiData
        Level-3 temperature gradient spectra.
    chi_func : callable
        ``chi_func(j, ci, spec_obs, noise_K, K, W, nu, kappa_T, tau0, H2, _h2,
        f_AA_eff)`` returns ``(chi_val, eps_val, kB_val, K_max_val, fom_val,
        K_max_ratio_val, var_resolved_val, mad_shape_val,
        var_resolved_sensor_val)`` or None to skip.
    method_name : str
        "epsilon" or "fit".
    f_AA : float
        Anti-aliasing filter cutoff [Hz].
    first_bin : int
        Lowest FFT bin chi uses (:data:`odas_tpw.chi.chi.FIRST_BIN`). It also
        limits the S/N running mean that weights a measured response factor.
    qc_criterion, var_resolved_min, k_max_ratio_min
        The resolution criterion of ``chi_final``'s soft QC and its limits
        (:func:`resolve_qc_criterion`; None = the module defaults). The
        per-probe arrays do not depend on them.
    """
    criterion = resolve_qc_criterion(qc_criterion, method_name)
    var_resolved_min = validate_qc_minimum(
        _CHI_VAR_RESOLVED_MIN if var_resolved_min is None else var_resolved_min,
        "var_resolved_min",
    )
    k_max_ratio_min = validate_qc_minimum(
        _CHI_K_MAX_RATIO_MIN if k_max_ratio_min is None else k_max_ratio_min,
        "k_max_ratio_min",
    )
    n_spec = l3_chi.n_spectra
    n_gradt = l3_chi.n_gradt
    f_AA_eff = 0.9 * f_AA

    _h2 = fp07_transfer if l3_chi.fp07_model == "single_pole" else fp07_double_pole

    chi_out = np.full((n_gradt, n_spec), np.nan)
    eps_out = np.full((n_gradt, n_spec), np.nan)
    kB_out = np.full((n_gradt, n_spec), np.nan)
    K_max_out = np.full((n_gradt, n_spec), np.nan)
    fom_out = np.full((n_gradt, n_spec), np.nan)
    K_max_ratio_out = np.full((n_gradt, n_spec), np.nan)
    var_resolved_out = np.full((n_gradt, n_spec), np.nan)
    mad_shape_out = np.full((n_gradt, n_spec), np.nan)
    var_resolved_sensor_out = np.full((n_gradt, n_spec), np.nan)

    # A bead's slow response path (chi.fp07_slow), per probe: F -> |H_slow|^2,
    # independent of the window, so evaluated once.
    slow_e = [
        np.asarray(fac(l3_chi.freq), dtype=np.float64) if fac is not None else None
        for fac in l3_chi.slow_factor[:n_gradt]
    ]

    for j in range(n_spec):
        K = l3_chi.kcyc[:, j]
        W = l3_chi.pspd_rel[j]
        nu = l3_chi.nu[j]
        kappa_T = float(l3_chi.kappa_T[j])
        for ci in range(n_gradt):
            # tau/H2 are per THERMISTOR: two beads on one instrument can have
            # different response, so these must be read inside the ci loop.
            # The accessors also take the legacy shared-across-probes layout.
            tau0 = l3_chi.tau0_for(ci, j)
            H2 = l3_chi.H2_for(ci, j)
            spec_obs = l3_chi.gradt_spec[ci, :, j]
            noise_K = l3_chi.noise_spec[ci, :, j]
            # A bead's slow parallel path (chi.fp07_slow) is divided out of the
            # DATA in every bin, unweighted: the noise is unattenuated
            # electronics noise, so S/e = B*H2 + N/e is exact, and 1/e is at
            # most (1-beta)^-2 and nearly flat in band. Each bin keeps its S/N.
            es = slow_e[ci] if ci < len(slow_e) else None
            if es is not None:
                spec_obs = spec_obs / es
                noise_K = noise_K / es
            # A measured per-probe response factor (fp07_pair) equalizes the
            # DATA onto the default model's response. Dividing S and N alike
            # rescales each bin's S = B*H2*e + N to S/e = B*H2 + N/e, so the
            # fit and the band selection are unchanged in kind; H2 and _h2
            # stay on the model (see chi.fp07_pair for why not the model
            # side). The factor is applied only where the bin is signal-
            # dominated (fp07_pair.signal_weighted).
            fac = l3_chi.response_factor[ci] if ci < len(l3_chi.response_factor) else None
            if fac is not None:
                # Its S/N running mean sees only the bins chi may use, so bin 1
                # cannot reach a neighbor's weight. At first_bin 1 every bin
                # (DC too) enters, as before first_bin existed.
                usable = _usable_bins(K, first_bin) if first_bin > 1 else None
                e = signal_weighted(fac(l3_chi.freq, W), spec_obs, noise_K, usable=usable)
                spec_obs = spec_obs / e
                noise_K = noise_K / e

            result = chi_func(
                j, ci, spec_obs, noise_K, K, W, nu, kappa_T, tau0, H2, _h2, f_AA_eff
            )
            if result is None:
                continue
            # A chi_func from before var_resolved_sensor returns 8 values.
            if len(result) == 8:
                result = (*result, np.nan)

            (
                chi_out[ci, j],
                eps_out[ci, j],
                kB_out[ci, j],
                K_max_out[ci, j],
                fom_out[ci, j],
                K_max_ratio_out[ci, j],
                var_resolved_out[ci, j],
                mad_shape_out[ci, j],
                var_resolved_sensor_out[ci, j],
            ) = result

    # U3-C3: drop Method-2 windows whose fitted kB reaches past the anti-alias
    # band (kB > _CHI_KB_KAA_MAX * K_AA). Applied BEFORE _compute_chi_final so
    # the dropped windows also leave chi_final. Method 1 ("epsilon") fixes kB
    # from the shear epsilon rather than fitting it, so this can never fire
    # there and is skipped by construction. K_max_ratio (= k_u/kB) divides by
    # the biased-low kB and so cannot catch these on its own — see U3-C3 grounding.
    if method_name == "fit":
        with np.errstate(divide="ignore", invalid="ignore"):
            K_AA_w = f_AA_eff / l3_chi.pspd_rel  # (n_spec,) anti-alias wavenumber
        under_resolved = np.isfinite(kB_out) & (kB_out > _CHI_KB_KAA_MAX * K_AA_w[None, :])
        n_dropped = int(under_resolved.sum())
        if n_dropped:
            logger.warning(
                "%d Method-2 chi window(s) dropped: fitted kB > %.1f*K_AA "
                "(Batchelor rolloff beyond the anti-alias band; chi and "
                "epsilon_T under-resolved, biased low)",
                n_dropped,
                _CHI_KB_KAA_MAX,
            )
        chi_out[under_resolved] = np.nan
        eps_out[under_resolved] = np.nan
        # Keep var_resolved consistent with the NaN'd chi (dropped window carries
        # no valid uncertainty input either).
        var_resolved_out[under_resolved] = np.nan
        var_resolved_sensor_out[under_resolved] = np.nan

    # RDL bad-buffer dropouts (TN-051 s3.2) on a channel this thermistor
    # depends on. Short gaps were already repaired by interpolation upstream, so
    # they only cost a window once they accumulate past MAX_INTERP_FRACTION;
    # gaps too long to interpolate through reject it outright. Dropped here,
    # before _compute_chi_final, for the same reason as the kB rejection above —
    # otherwise chi_final would average a rejected probe back in.
    if mask_bad_buffers and l3_chi.bad_fraction.shape == chi_out.shape:
        contaminated = l3_chi.bad_fraction > 0
        if l3_chi.interp_fraction.shape == chi_out.shape:
            contaminated = contaminated | (l3_chi.interp_fraction > MAX_INTERP_FRACTION)
        n_bad = int(contaminated.sum())
        if n_bad:
            logger.warning(
                "%d chi window(s) dropped: bad-buffer gap (RDL marker, TN-051 "
                "s3.2, or a record rebuilt after mis-framing) too long to "
                "interpolate, or more than %.0f%% of the window interpolated, "
                "on a channel the thermistor depends on",
                n_bad,
                100 * MAX_INTERP_FRACTION,
            )
            chi_out[contaminated] = np.nan
            eps_out[contaminated] = np.nan
            var_resolved_out[contaminated] = np.nan
            var_resolved_sensor_out[contaminated] = np.nan

    chi_res = chi_final_and_fallback(
        chi_out,
        fom_out,
        K_max_ratio_out,
        _CHI_FOM_LIMIT,
        k_max_ratio_min,
        var_resolved=var_resolved_out,
        criterion=criterion,
        var_resolved_min=var_resolved_min,
    )
    chi_final = chi_res.chi_final
    n_fallback = int(chi_res.qc_fallback.sum())
    if n_fallback and warn_fallback:
        # This object's own chi_final. perturb forms chiMean from the per-probe
        # arrays under its own chi.spectral_qc_* settings (mk_chi_mean).
        logger.warning(
            "%d chi window(s) kept by the soft-QC fallback: NO probe passed the "
            "fom band [%.3g, %.3g] with %s. They are reported "
            "and flagged in chi_qc_fallback, and are excluded from K_T / Gamma "
            "by default (#180 F04)",
            n_fallback,
            1.0 / _CHI_FOM_LIMIT,
            _CHI_FOM_LIMIT,
            qc_limit_text(criterion, var_resolved_min, k_max_ratio_min),
        )

    return L4ChiData(
        time=l3_chi.time.copy(),
        pres=l3_chi.pres.copy(),
        pspd_rel=l3_chi.pspd_rel.copy(),
        section_number=l3_chi.section_number.copy(),
        chi=chi_out,
        chi_final=chi_final,
        epsilon_T=eps_out,
        kB=kB_out,
        K_max=K_max_out,
        fom=fom_out,
        K_max_ratio=K_max_ratio_out,
        var_resolved=var_resolved_out,
        method=method_name,
        chi_qc_fallback=chi_res.qc_fallback,
        mad_shape=mad_shape_out,
        first_bin=int(first_bin),
        noise_subtraction=str(noise_subtraction),
        var_resolved_sensor=var_resolved_sensor_out,
        qc_criterion=criterion,
        qc_fom_limit=float(_CHI_FOM_LIMIT),
        qc_var_resolved_min=float(var_resolved_min),
        qc_k_max_ratio_min=float(k_max_ratio_min),
    )


def process_l4_chi_epsilon(
    l3_chi: L3ChiData,
    l4_diss: L4Data,
    *,
    spectrum_model: str = "kraichnan",
    f_AA: float = 98.0,
    mask_bad_buffers: bool = True,
    first_bin: int = FIRST_BIN,
    noise_subtraction: str = NOISE_SUBTRACTION,
    qc_criterion: str = "auto",
    var_resolved_min: float | None = None,
    k_max_ratio_min: float | None = None,
    warn_fallback: bool = True,
) -> L4ChiData:
    """Compute chi from known epsilon (Method 1).

    Parameters
    ----------
    l3_chi : L3ChiData
        Level-3 temperature gradient spectra.
    l4_diss : L4Data
        Level-4 dissipation estimates (epsilon from shear probes).
    spectrum_model : str
        'batchelor' or 'kraichnan'.
    f_AA : float
        Anti-aliasing filter cutoff [Hz].
    first_bin : int
        Lowest FFT bin chi uses, DC = bin 0 (:data:`odas_tpw.chi.chi.FIRST_BIN`,
        issue #191). 1 reproduces a product from before bin 1 was dropped.
    noise_subtraction : str
        ``"signed"`` (:data:`odas_tpw.chi.chi.NOISE_SUBTRACTION`, issue #284)
        or ``"clipped"``, which reproduces a product from before the change.
    qc_criterion : str
        Resolution criterion of ``chi_final``'s soft QC
        (:data:`CHI_QC_CRITERIA`). ``"auto"`` is ``"var_resolved"`` here
        (Method 1); ``"k_max_ratio"`` reproduces a ``chi_final`` from before
        2026-12. The per-probe arrays do not depend on it.
    var_resolved_min, k_max_ratio_min : float or None
        The criterion's limit (None = 0.5 for either).

    Returns
    -------
    L4ChiData
    """
    first_bin = validate_first_bin(first_bin)
    check_first_bin_fits(first_bin, l3_chi.n_wavenumber)
    noise_subtraction = validate_noise_subtraction(noise_subtraction)
    # Pre-compute time matching
    epsi_final = l4_diss.epsi_final
    epsi_times = _to_float64_seconds(l4_diss.time)
    chi_times = _to_float64_seconds(l3_chi.time)
    # Maximum |Δt| for pairing a chi window with an epsilon estimate: one
    # epsilon-window spacing.  Without this, a chi window with no nearby
    # epsilon (failed estimates, different window grids) silently pairs
    # with an estimate arbitrarily far away.
    max_dt = float(np.median(np.diff(np.sort(epsi_times)))) if len(epsi_times) > 1 else 30.0

    def _chi_eps_func(j, _ci, spec_obs, noise_K, K, W, nu, kappa_T, tau0, H2, _h2, f_AA_eff):
        if len(epsi_times) > 0:
            idx_eps = int(np.argmin(np.abs(epsi_times - chi_times[j])))
            if abs(epsi_times[idx_eps] - chi_times[j]) > max_dt:
                return None
            epsilon_val = float(epsi_final[idx_eps])
        else:
            epsilon_val = np.nan
        if not np.isfinite(epsilon_val) or epsilon_val <= 0:
            return None
        er = _chi_from_epsilon(
            spec_obs,
            K,
            epsilon_val,
            nu,
            noise_K,
            H2,
            tau0,
            _h2,
            f_AA_eff,
            W,
            spectrum_model,
            kappa_T,
            _dof_at(l3_chi, j),
            first_bin=first_bin,
            noise_subtraction=noise_subtraction,
        )
        return (
            er.chi,
            epsilon_val,
            er.kB,
            er.K_max,
            er.fom,
            er.K_max_ratio,
            er.var_resolved,
            er.mad_shape,
            er.var_resolved_sensor,
        )

    return _process_l4_chi(
        l3_chi, _chi_eps_func, "epsilon", f_AA, mask_bad_buffers, first_bin, noise_subtraction,
        qc_criterion, var_resolved_min, k_max_ratio_min, warn_fallback,
    )


def process_l4_chi_fit(
    l3_chi: L3ChiData,
    *,
    spectrum_model: str = "kraichnan",
    fit_method: str = "iterative",
    f_AA: float = 98.0,
    mask_bad_buffers: bool = True,
    first_bin: int = FIRST_BIN,
    noise_subtraction: str = NOISE_SUBTRACTION,
    qc_criterion: str = "auto",
    var_resolved_min: float | None = None,
    k_max_ratio_min: float | None = None,
    warn_fallback: bool = True,
) -> L4ChiData:
    """Compute chi by spectral fitting (Method 2).

    Parameters
    ----------
    l3_chi : L3ChiData
        Level-3 temperature gradient spectra.
    spectrum_model : str
        'batchelor' or 'kraichnan'.
    fit_method : str
        'iterative' (after Peterson & Fer 2014; the iteration is this
        package's, see ``chi._iterative_fit``) or 'mle' (Ruddick et al. 2000).
    f_AA : float
        Anti-aliasing filter cutoff [Hz].
    first_bin : int
        Lowest FFT bin chi uses, DC = bin 0 (:data:`odas_tpw.chi.chi.FIRST_BIN`,
        issue #191). 1 reproduces a product from before bin 1 was dropped.
    noise_subtraction : str
        ``"signed"`` (:data:`odas_tpw.chi.chi.NOISE_SUBTRACTION`, issue #284)
        or ``"clipped"``, which reproduces a product from before the change.
        It sets the chi amplitude at each fitted kB; the chi that seeds the
        first kB fit is the clipped integral in both.
    qc_criterion : str
        Resolution criterion of ``chi_final``'s soft QC
        (:data:`CHI_QC_CRITERIA`). ``"auto"`` is ``"k_max_ratio"`` here
        (Method 2), as before 2026-12. The per-probe arrays do not depend on it.
    var_resolved_min, k_max_ratio_min : float or None
        The criterion's limit (None = 0.5 for either). ``k_max_ratio_min = 1``
        is the stricter choice where the spectral peak can leave the band.

    Returns
    -------
    L4ChiData
    """
    first_bin = validate_first_bin(first_bin)
    check_first_bin_fits(first_bin, l3_chi.n_wavenumber)
    noise_subtraction = validate_noise_subtraction(noise_subtraction)

    def _chi_fit_func(j, _ci, spec_obs, noise_K, K, W, nu, kappa_T, tau0, H2, _h2, f_AA_eff):
        if fit_method == "iterative":
            result = _iterative_fit(
                spec_obs,
                K,
                nu,
                noise_K,
                H2,
                tau0,
                _h2,
                f_AA_eff,
                W,
                spectrum_model,
                kappa_T,
                _dof_at(l3_chi, j),
                first_bin=first_bin,
                noise_subtraction=noise_subtraction,
            )
        else:
            # The MLE's seed chi, over the same bins the fit may use.
            mask = _usable_bins(K, first_bin) & (f_AA_eff / W >= K)
            if np.sum(mask) < 3:
                return None
            chi_obs = (
                6
                * kappa_T
                * np.trapezoid(
                    np.maximum(spec_obs[mask] - noise_K[mask], 0),
                    K[mask],
                )
            )
            if chi_obs <= 0:
                chi_obs = 1e-14
            # Iterate the MLE: chi_obs starts as the attenuation-uncorrected,
            # band-limited variance (several times too small). _mle_fit_kB
            # recomputes a |H|^2- and unresolved-variance-corrected chi after
            # each kB fit; feed that back as the NLL's fixed chi so kB isn't
            # inflated to compensate (a ~22% high kB -> ~2.2x high epsilon).
            # Mirrors _iterative_fit's convergence loop. (M-6)
            result = _mle_fit_kB(
                spec_obs,
                K,
                chi_obs,
                nu,
                noise_K,
                H2,
                tau0,
                _h2,
                f_AA_eff,
                W,
                spectrum_model,
                kappa_T,
                _dof_at(l3_chi, j),
                first_bin=first_bin,
                noise_subtraction=noise_subtraction,
            )
            kB_prev = result.kB
            for _ in range(2):
                if not (np.isfinite(result.kB) and np.isfinite(result.chi) and result.chi > 0):
                    break
                result = _mle_fit_kB(
                    spec_obs,
                    K,
                    result.chi,
                    nu,
                    noise_K,
                    H2,
                    tau0,
                    _h2,
                    f_AA_eff,
                    W,
                    spectrum_model,
                    kappa_T,
                    _dof_at(l3_chi, j),
                    first_bin=first_bin,
                    noise_subtraction=noise_subtraction,
                )
                if (
                    np.isfinite(result.kB)
                    and np.isfinite(kB_prev)
                    and kB_prev > 0
                    and abs(result.kB - kB_prev) / kB_prev < 0.01
                ):
                    break
                kB_prev = result.kB
        return (
            result.chi,
            result.epsilon,
            result.kB,
            result.K_max,
            result.fom,
            result.K_max_ratio,
            result.var_resolved,
            result.mad_shape,
            result.var_resolved_sensor,
        )

    return _process_l4_chi(
        l3_chi, _chi_fit_func, "fit", f_AA, mask_bad_buffers, first_bin, noise_subtraction,
        qc_criterion, var_resolved_min, k_max_ratio_min, warn_fallback,
    )


# Chi spectral-QC thresholds shared by chi_final and the mixing products, so the
# reported chi and the chi that drives K_T/Gamma are filtered identically.
_CHI_FOM_LIMIT = 1.15          # two-sided obs/model variance-ratio band [1/x, x]
_CHI_K_MAX_RATIO_MIN = 0.5     # default K_max/kB minimum (the k_max_ratio criterion)
_CHI_VAR_RESOLVED_MIN = 0.5    # default var_resolved minimum (the var_resolved criterion)

# The RESOLUTION criterion of the soft spectral QC (the fom band applies under
# every one). Which statistic says a probe's spectrum is resolved well enough:
#
# "var_resolved"  V_k = var_resolved >= var_resolved_min: at least that fraction
#                 of the model gradient variance lies inside the band the
#                 estimate integrated (chi._batchelor_resolved_fraction; no
#                 sensor response).
# "k_max_ratio"   K_max / kB >= k_max_ratio_min. The only criterion before
#                 2026-12.
# "auto"          "var_resolved" for Method 1, "k_max_ratio" for Method 2.
#
# Why the method decides (docs/chi_mathematics.md, "What the resolution
# criterion selects"). Method 1 takes kB from the shear epsilon, and under the signed
# noise subtraction K_max is an edge the MODEL sets, so K_max/kB >= 0.5 is an
# upper limit on epsilon and a cut on chi at a given epsilon, while the
# estimate itself is unbiased at every resolved fraction when the model
# matches. Method 2 FITS kB: when the spectral peak leaves the band the fit
# returns a kB that is too low and reports a var_resolved of 0.7-0.9 AT that
# kB, and on a slow platform var_resolved at the fitted kB is capped by the
# band's LOW edge, so a var_resolved limit would remove quiet water for a
# geometric reason. Method 2 therefore keeps K_max/kB.
CHI_QC_CRITERIA: tuple[str, ...] = ("auto", "var_resolved", "k_max_ratio")
CHI_QC_CRITERION = "auto"
# L4ChiData.method / the chi products' chi_method attribute.
CHI_METHOD_EPSILON = "epsilon"  # Method 1: kB from the shear epsilon
CHI_METHOD_FIT = "fit"  # Method 2: kB fitted to the temperature spectrum


def validate_qc_criterion(value, where: str = "spectral_qc_criterion") -> str:
    """Return *value* as one of :data:`CHI_QC_CRITERIA`, or raise ``ValueError``."""
    if not isinstance(value, str) or value not in CHI_QC_CRITERIA:
        raise ValueError(f"{where}: expected one of {list(CHI_QC_CRITERIA)}, got {value!r}")
    return value


def validate_qc_minimum(value, where: str) -> float:
    """A soft-QC minimum (``var_resolved_min`` or ``k_max_ratio_min``) as a float.

    A positive finite number. ``var_resolved_min`` (recognized by the end of
    *where*) is a fraction and may not exceed 1, which no window could meet.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    out = float(value)
    if not (np.isfinite(out) and out > 0):
        raise ValueError(f"{where}: must be a positive finite number, got {value!r}")
    if where.endswith("var_resolved_min") and out > 1:
        raise ValueError(
            f"{where}: a fraction of the model variance, at most 1, got {value!r}"
        )
    return out


def resolve_qc_criterion(criterion: str, method: str | None) -> str:
    """The criterion APPLIED (``"var_resolved"`` or ``"k_max_ratio"``).

    *method* is the product's own record of how kB was obtained
    (``L4ChiData.method`` / the ``chi_method`` attribute): ``"epsilon"`` is
    Method 1, ``"fit"`` Method 2. Under ``"auto"`` a product that does not say
    keeps ``"k_max_ratio"``, the criterion every product had before 2026-12;
    :func:`qc_method_known` tells a caller to say so.
    """
    criterion = validate_qc_criterion(criterion)
    if criterion != "auto":
        return criterion
    return "var_resolved" if method == CHI_METHOD_EPSILON else "k_max_ratio"


def qc_method_known(method: str | None) -> bool:
    """Does *method* say whether chi is Method 1 or Method 2?"""
    return method in (CHI_METHOD_EPSILON, CHI_METHOD_FIT)


def qc_limit_text(criterion: str, var_resolved_min: float, k_max_ratio_min: float) -> str:
    """``"var_resolved >= 0.5"`` / ``"K_max_ratio >= 0.5"`` for the applied criterion."""
    if criterion == "var_resolved":
        return f"var_resolved >= {float(var_resolved_min):.4g}"
    return f"K_max_ratio >= {float(k_max_ratio_min):.4g}"

# Method-2 (spectral-fit) applicability limit. The Batchelor wavenumber kB is
# recovered from in-band spectrum only (K <= K_AA = f_AA_eff / speed); when the
# true rolloff lies beyond K_AA the fit is under-constrained and kB is pulled
# LOW, so chi and (∝kB⁴) epsilon_T are underestimated. A fitted kB that itself
# exceeds this multiple of K_AA proves the rolloff is unresolved -> drop the
# window. (issue #104 U3-C3; kB/K_AA ≈ 1.8 -> ~13% low eps, ≈ 2.1 -> ~59% low.)
_CHI_KB_KAA_MAX = 1.5


def _compute_chi_final(
    chi: np.ndarray,
    fom: np.ndarray | None = None,
    k_max_ratio: np.ndarray | None = None,
    fom_limit: float = _CHI_FOM_LIMIT,
    k_max_ratio_min: float = _CHI_K_MAX_RATIO_MIN,
    *,
    var_resolved: np.ndarray | None = None,
    criterion: str = "k_max_ratio",
    var_resolved_min: float = _CHI_VAR_RESOLVED_MIN,
) -> np.ndarray:
    """Per-window geometric mean of chi over probes, with optional spectral QC.

    Averages the probes with finite ``chi > 0``.  When per-probe ``fom`` and
    ``k_max_ratio`` are supplied (both shape ``(n_probe, n_window)``), the
    average is restricted to probes inside the two-sided fom band
    ``[1/fom_limit, fom_limit]`` with ``k_max_ratio >= k_max_ratio_min`` — the
    same QC that gates the mixing products — falling back to all finite probes
    for a window where none pass, so a window is never silently lost.  With
    ``criterion="var_resolved"`` the resolution test is instead
    ``var_resolved >= var_resolved_min`` (see :func:`chi_final_and_fallback`).

    Without ``fom``/``k_max_ratio`` it is the plain finite-chi geometric mean
    (backward compatible).  ``L4ChiData.chi_final`` is what the **rsi** pipeline
    reports and what gates its K_T / Gamma, so there the reported chi is filtered
    consistently with the mixing products.  The **perturb** pipeline does NOT
    report ``chi_final``: it reports ``chiMean`` from
    :func:`odas_tpw.processing.chi_combine.mk_chi_mean`, which applies the SAME
    soft QC (issue #104 U3-C2) so its chiMean/K_T/Gamma are filtered identically
    — via a different code path, not via ``chi_final``.  Both take the fom band
    from ``_CHI_FOM_LIMIT`` and their default resolution limits from
    ``_CHI_VAR_RESOLVED_MIN`` / ``_CHI_K_MAX_RATIO_MIN`` above; the criterion and
    the two minima are configuration (perturb ``chi.spectral_qc_criterion``,
    ``chi.var_resolved_min``, ``chi.k_max_ratio_min``; the same ``[chi]`` keys
    of ``rsi-tpw pipeline``).  ``_CHI_FOM_LIMIT`` is not a key of the perturb
    config signature, but editing it is a source edit, and
    every stage signature folds in
    :func:`odas_tpw.perturb.config.engine_fingerprint`, a hash of every non-plot
    ``.py`` under ``odas_tpw``: perturb therefore re-versions EVERY stage
    directory, ``chi_NN`` included, and recomputes (#284: an edit of
    ``_CHI_FOM_LIMIT`` re-versioned all 11 stages of a test run).  The cache is
    blind to such an edit only when ``$ODAS_TPW_ENGINE_FINGERPRINT`` pins the
    fingerprint or the install carries no ``.py`` source.  The raw per-probe
    ``chi`` array is retained separately for traceability.  (2026-07-03 review;
    2026-07 #104.)
    """
    return chi_final_and_fallback(
        chi,
        fom,
        k_max_ratio,
        fom_limit,
        k_max_ratio_min,
        var_resolved=var_resolved,
        criterion=criterion,
        var_resolved_min=var_resolved_min,
    ).chi_final


class ChiFinalResult(NamedTuple):
    """Combined chi plus the per-window flag saying how it was formed."""

    chi_final: np.ndarray  # (n_window,)
    qc_fallback: np.ndarray  # (n_window,) bool — True where NO probe passed QC


def chi_final_and_fallback(
    chi: np.ndarray,
    fom: np.ndarray | None = None,
    k_max_ratio: np.ndarray | None = None,
    fom_limit: float = _CHI_FOM_LIMIT,
    k_max_ratio_min: float = _CHI_K_MAX_RATIO_MIN,
    *,
    var_resolved: np.ndarray | None = None,
    criterion: str = "k_max_ratio",
    var_resolved_min: float = _CHI_VAR_RESOLVED_MIN,
) -> ChiFinalResult:
    """:func:`_compute_chi_final`, plus the flag that says it fell back.

    The soft-QC fallback is deliberate — a window is never lost — but before
    issue #180 F04 it was also INVISIBLE: chi [1e-7, 4e-7] with fom [100, 100]
    and K_max_ratio [0.01, 0.01] returned a finite 2e-7 that no consumer could
    distinguish from a value every probe had passed, and the rsi pipeline fed
    exactly that to K_T / Gamma. ``qc_fallback`` marks those windows so a
    consumer can exclude them; the value itself is unchanged and still reported.

    *criterion* is the APPLIED resolution criterion (``"k_max_ratio"``, the
    default here and the only one before 2026-12, or ``"var_resolved"``; resolve
    ``"auto"`` with :func:`resolve_qc_criterion` first, since this function does
    not know the method). Under ``"var_resolved"`` a probe passes with ``fom``
    inside the band and ``var_resolved >= var_resolved_min``; *k_max_ratio* is
    then not read (it may be None) and *var_resolved* is required.
    """
    if criterion not in ("k_max_ratio", "var_resolved"):
        raise ValueError(
            f"criterion: expected 'k_max_ratio' or 'var_resolved' (resolve 'auto' with "
            f"resolve_qc_criterion), got {criterion!r}"
        )
    resolution: np.ndarray | None
    if criterion == "var_resolved":
        if fom is not None and var_resolved is None:
            raise ValueError("criterion 'var_resolved' needs the var_resolved array")
        resolution, resolution_min = var_resolved, var_resolved_min
    else:
        resolution, resolution_min = k_max_ratio, k_max_ratio_min
    _n_gradt, n_spec = chi.shape
    chi_final = np.full(n_spec, np.nan)
    fallback = np.zeros(n_spec, dtype=bool)
    valid = np.isfinite(chi) & (chi > 0)
    if fom is not None and resolution is not None:
        with np.errstate(invalid="ignore"):
            passes = (
                valid
                & np.isfinite(fom)
                & (fom <= fom_limit)
                & (fom >= 1.0 / fom_limit)
                & np.isfinite(resolution)
                & (resolution >= resolution_min)
            )
    else:
        passes = valid
    for j in range(n_spec):
        good = passes[:, j]
        if not good.any():
            good = valid[:, j]  # fall back to all finite probes; never lose a window
            fallback[j] = bool(good.any())
        if good.any():
            chi_final[j] = np.exp(np.mean(np.log(chi[good, j])))
    return ChiFinalResult(chi_final, fallback)
