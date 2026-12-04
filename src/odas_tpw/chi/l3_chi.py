"""L3 chi: temperature gradient spectra for chi estimation.

Computes Welch-method spectra of temperature gradient, applies Goodman
coherent-noise removal, first-difference and bilinear corrections, and
converts to wavenumber units.

Reads cleaned temperature gradient and HP-filtered vibration from L2ChiData.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from odas_tpw.chi.chi import _bilinear_correction
from odas_tpw.chi.fp07 import (
    default_tau_model,
    fp07_tau_batch,
    fp07_transfer_batch,
    gradT_noise_batch,
)
from odas_tpw.chi.l2_chi import L2ChiData
from odas_tpw.scor160.goodman import clean_shear_spec_batch
from odas_tpw.scor160.io import BAD_DROPPED, BAD_INTERPOLATED, L3Params
from odas_tpw.scor160.l3 import window_groups
from odas_tpw.scor160.ocean import kappa_T as kappa_T_TSP
from odas_tpw.scor160.ocean import visc, visc35
from odas_tpw.scor160.spectral import csd_matrix_batch, n_segments

# Nuttall (1971) DOF factor for cosine-windowed overlapped FFTs. Duplicated from
# rsi.dissipation.DOF_NUTTALL rather than imported: odas_tpw.rsi depends on
# odas_tpw.chi, not the other way round.
_DOF_NUTTALL = 1.9

# The therm_cal keys the noise model takes. beta_3 and exact_inversion come only
# with an in-situ fit's coefficients (rsi.chi_io, #245).
_NOISE_CAL_KEYS = (
    "e_b", "gain", "b", "beta_1", "beta_2", "beta_3", "T_0", "adc_fs", "adc_bits",
    "exact_inversion",
)


@dataclass
class _SectionResult:
    """Accumulator for per-window results within a section."""

    times: list = field(default_factory=list)
    pres: list = field(default_factory=list)
    temp: list = field(default_factory=list)
    speed: list = field(default_factory=list)
    section: list = field(default_factory=list)
    gradt_spec: list = field(default_factory=list)
    noise_spec: list = field(default_factory=list)
    kcyc: list = field(default_factory=list)
    H2: list = field(default_factory=list)
    tau0: list = field(default_factory=list)
    nu: list = field(default_factory=list)
    kappa_T: list = field(default_factory=list)
    bad_frac: list = field(default_factory=list)
    interp_frac: list = field(default_factory=list)
    # Per-window spectral DOF. A list, not a scalar, because a BBL group's
    # shorter window averages fewer FFT segments than the regular group's.
    dof: list = field(default_factory=list)
    # Per-window length [samples], for the same reason (#284 M3).
    length: list = field(default_factory=list)


@dataclass
class L3ChiData:
    """Level-3 temperature gradient spectra for chi estimation."""

    time: np.ndarray  # (N_SPECTRA,), center time per window
    pres: np.ndarray  # (N_SPECTRA,), mean pressure per window
    temp: np.ndarray  # (N_SPECTRA,), mean temperature per window
    pspd_rel: np.ndarray  # (N_SPECTRA,), mean speed per window
    section_number: np.ndarray  # (N_SPECTRA,)
    nu: np.ndarray  # (N_SPECTRA,), kinematic viscosity
    kappa_T: np.ndarray  # (N_SPECTRA,), molecular thermal diffusivity [m^2/s]

    kcyc: np.ndarray  # (N_WAVENUMBER, N_SPECTRA)
    freq: np.ndarray  # (N_FREQ,), frequency vector [Hz]
    gradt_spec: np.ndarray  # (N_GRADT, N_WAVENUMBER, N_SPECTRA)
    noise_spec: np.ndarray  # (N_GRADT, N_WAVENUMBER, N_SPECTRA)
    # FP07 response. Since per-probe time constants were introduced these are
    # emitted PER THERMISTOR -- H2 (N_GRADT, N_SPECTRA, N_FREQ) and tau0
    # (N_GRADT, N_SPECTRA) -- because two beads on one instrument can have
    # materially different response (ARCTERX-2022 SN194: 3.1 vs 7.7 ms).
    # The older shared-across-probes layout, H2 (N_SPECTRA, N_FREQ) and tau0
    # (N_SPECTRA,), is still accepted on input; read both through
    # :meth:`H2_for` / :meth:`tau0_for` rather than indexing directly.
    H2: np.ndarray
    tau0: np.ndarray

    diff_gains: list[float] = field(default_factory=list)
    fp07_model: str = "single_pole"
    # Spectral degrees of freedom per wavenumber bin, this package's convention
    # (rsi.dissipation.DOF_NUTTALL * effective segments, minus the vibration
    # signals Goodman removed). Feeds the bandwidth/DOF-aware non-detection
    # floor in chi.detection_floor: a FIXED "3 bins above 2x noise" ignores how
    # many bins were searched and how tight each one is (issue #180 F03).
    # PER WINDOW (N_SPECTRA,), because a BBL group's shorter window averages
    # fewer FFT segments than the regular group's. 0.0 means "unknown" and
    # keeps the pre-#180 fixed floor; a scalar is broadcast on read for callers
    # that still construct one.
    dof_spec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Per-window length [samples], (N_SPECTRA,): the group's diss_length, so a
    # near-bed window laid out with bbl_diss_length carries its own (#284 M3).
    # The sigma_ln model's L is this length. Empty on an object built without
    # it; readers then fall back to the file's one diss_length.
    diss_length_window: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Per-window fractions of RDL bad-buffer samples, from L2ChiData.bad_mask:
    # bad_fraction counts BAD_DROPPED (rejects the window), interp_fraction
    # counts BAD_INTERPOLATED (rejects it only above MAX_INTERP_FRACTION).
    # Both (N_GRADT, N_SPECTRA); empty when no mask was supplied.
    bad_fraction: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    interp_fraction: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    # Per-probe measured response factors (chi.fp07_pair.apply_to_l3): None or
    # a callable (F, W) -> e. l4_chi divides the probe's observed and noise
    # spectra by it; H2 and everything stored here stay on the default model.
    response_factor: list = field(default_factory=list)
    # Per-probe slow-path factors (chi.fp07_slow.apply_to_l3): None or a
    # callable F -> |H_slow(F)|^2. l4_chi divides the probe's observed and
    # noise spectra by it in every bin, before response_factor.
    slow_factor: list = field(default_factory=list)

    def tau0_for(self, ci: int, j: int) -> float:
        """FP07 time constant for thermistor *ci*, window *j* [s].

        Accepts both the per-probe ``(N_GRADT, N_SPECTRA)`` layout and the
        legacy shared ``(N_SPECTRA,)`` one, so an ``L3ChiData`` built by older
        code (or by a test) keeps working.
        """
        return float(self.tau0[ci, j] if self.tau0.ndim == 2 else self.tau0[j])

    def H2_for(self, ci: int, j: int) -> np.ndarray:
        """FP07 transfer function |H|^2 for thermistor *ci*, window *j*.

        Accepts the per-probe ``(N_GRADT, N_SPECTRA, N_FREQ)`` layout and the
        legacy shared ``(N_SPECTRA, N_FREQ)`` one. See :meth:`tau0_for`.
        """
        row = self.H2[ci, j] if self.H2.ndim == 3 else self.H2[j]
        return np.asarray(row)

    @property
    def n_spectra(self) -> int:
        """Number of spectral windows."""
        return int(self.time.shape[0])

    @property
    def n_wavenumber(self) -> int:
        """Number of wavenumber bins."""
        return int(self.kcyc.shape[0])

    @property
    def n_gradt(self) -> int:
        """Number of temperature gradient channels."""
        return int(self.gradt_spec.shape[0])


def _process_section_chi(
    l2_chi: L2ChiData,
    sec_id: float,
    starts: np.ndarray,
    diss_length: int,
    dof_win: float,
    nfft: int,
    fs: float,
    n_temp: int,
    n_freq: int,
    do_goodman: bool,
    fd_correction: np.ndarray,
    bl_corrections: list[np.ndarray],
    F_const: np.ndarray,
    fp07_model: str,
    salinity: float | np.ndarray | None,
    diff_gains: list[float],
    therm_cal: list[dict] | None,
    tau_scales: np.ndarray,
    acc: _SectionResult,
) -> None:
    """Process ONE window group, appending results to *acc*.

    A group is ``(sec_id, starts, diss_length)`` from
    :func:`odas_tpw.scor160.l3.window_groups`, the SAME helper the shear path
    uses, so chi and epsilon cannot drift apart on where their windows sit. With
    ``bbl_diss_length`` set a section yields two groups of DIFFERENT length, so
    *diss_length* and *dof_win* are per-group, not per-file.
    """
    n_windows = len(starts)
    if n_windows < 1:
        return

    indices = starts[:, np.newaxis] + np.arange(diss_length)[np.newaxis, :]

    gradt_windows = np.stack(
        [l2_chi.gradt[ci][indices] for ci in range(n_temp)],
        axis=-1,
    )

    # Goodman cleaning
    n_vib = l2_chi.n_vib
    if do_goodman:
        vib_windows = np.stack(
            [l2_chi.vib[vi][indices] for vi in range(n_vib)],
            axis=-1,
        )
        clean_TT, _ = clean_shear_spec_batch(vib_windows, gradt_windows, nfft, fs)
        clean_spectra = np.real(np.diagonal(clean_TT, axis1=2, axis2=3)).copy()
    else:
        TT, _, _, _ = csd_matrix_batch(
            gradt_windows,
            None,
            nfft,
            fs,
            overlap=nfft // 2,
            detrend="linear",
        )
        clean_spectra = np.real(np.diagonal(TT, axis1=2, axis2=3)).copy()

    # Per-window means. nanmean (not mean) so a window with a few NaN samples
    # (routine near the surface) averages its finite samples instead of
    # collapsing the whole window: np.mean returns NaN on a single NaN, which
    # for speed then floored the window to 0.01 m/s (#58) and for temperature
    # NaN'd its viscosity. An ALL-NaN window then needs a deliberate fallback
    # rather than numpy's NaN + "Mean of empty slice" warning (#60), so the
    # nanmeans run under suppressed RuntimeWarnings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # nan_to_num before the floor: an all-NaN speed window -> 0.01 m/s floor
        # instead of propagating NaN into fp07_tau and the wavenumber axis.
        speed_means = np.maximum(
            np.nan_to_num(
                np.nanmean(np.abs(l2_chi.pspd_rel[indices]), axis=1), nan=0.01
            ),
            0.01,
        )
        T_means = np.nanmean(l2_chi.temp[indices], axis=1)
    P_means = np.mean(l2_chi.pres[indices], axis=1)
    t_means = np.mean(l2_chi.time[indices], axis=1)
    # All-NaN-temperature windows: substitute 10 degC for viscosity (mirrors the
    # epsilon side, scor160/l4.py) so chi is computed rather than silently
    # dropped to NaN; warn once if any window needed it (#57).
    if not np.all(np.isfinite(T_means)):
        warnings.warn(
            "Non-finite window temperature(s); using 10 degC for viscosity "
            "in those chi windows",
            stacklevel=2,
        )
        T_means = np.where(np.isfinite(T_means), T_means, 10.0)

    # Viscosity
    if salinity is not None:
        if np.ndim(salinity) > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sal_means = np.nanmean(np.asarray(salinity)[indices], axis=1)
            # All-NaN-salinity windows: fall back to 35 PSU (the visc35 reference
            # salinity) so viscosity -> chi is not silently NaN'd, mirroring the
            # 10 degC temperature fallback above (#57, #60).
            sal_means = np.where(np.isfinite(sal_means), sal_means, 35.0)
        else:
            sal_means = np.full(n_windows, float(salinity))
        nu_all = np.asarray(
            [visc(T_means[i], sal_means[i], P_means[i]) for i in range(n_windows)],
            dtype=np.float64,
        )
        # Molecular thermal diffusivity per window from the same T/S/P. chi is
        # linear in kappa_T (chi = 6*kappa_T*I) and epsilon_T ∝ kappa_T², so the
        # T-dependence (~+8% warm vs the old fixed 1.4e-7) propagates directly.
        kappa_T_all = np.asarray(
            kappa_T_TSP(T_means, sal_means, P_means), dtype=np.float64
        )
    else:
        nu_all = np.asarray(
            [visc35(T_means[i]) for i in range(n_windows)],
            dtype=np.float64,
        )
        # No salinity supplied: use the S=35, P=0 reference (matches visc35).
        kappa_T_all = np.asarray(kappa_T_TSP(T_means), dtype=np.float64)

    K_all = F_const[:, np.newaxis] / speed_means[np.newaxis, :]

    # Apply corrections
    for ci in range(n_temp):
        clean_spectra[:, :, ci] *= (
            speed_means[:, np.newaxis]
            * fd_correction[np.newaxis, :]
            * bl_corrections[ci][np.newaxis, :]
        )

    # FP07 transfer function, one time constant per thermistor.
    # tau_scale multiplies the tau MODEL rather than replacing it, so the
    # model's speed dependence is preserved -- which is what is actually
    # measurable from the data (a scale factor on tau(U), not an absolute tau).
    tau_model = default_tau_model(fp07_model)
    tau0_base = fp07_tau_batch(speed_means, model=tau_model)
    tau0_all = np.empty((n_temp, n_windows), dtype=np.float64)
    H2_all = np.empty((n_temp, n_windows, n_freq), dtype=np.float64)
    for ci in range(n_temp):
        tau0_all[ci] = tau0_base * tau_scales[ci]
        H2_all[ci] = fp07_transfer_batch(F_const, tau0_all[ci], model=fp07_model)

    # Noise spectra
    noise_all = np.empty((n_temp, n_windows, n_freq))
    for ci in range(n_temp):
        cal_ci = therm_cal[ci] if therm_cal and ci < len(therm_cal) else {}
        noise_kwargs = {k: v for k, v in cal_ci.items() if k in _NOISE_CAL_KEYS}
        noise_all[ci] = gradT_noise_batch(
            F_const,
            T_means,
            speed_means,
            fs=fs,
            diff_gain=diff_gains[ci],
            **noise_kwargs,
        )

    # Append results
    for w in range(n_windows):
        acc.times.append(t_means[w])
        acc.pres.append(P_means[w])
        acc.temp.append(T_means[w])
        acc.speed.append(speed_means[w])
        acc.section.append(sec_id)
        acc.dof.append(dof_win)
        acc.length.append(diss_length)
        acc.nu.append(nu_all[w])
        acc.kappa_T.append(kappa_T_all[w])
        acc.kcyc.append(K_all[:, w])
        acc.H2.append(H2_all[:, w, :])      # (n_temp, n_freq)
        acc.tau0.append(tau0_all[:, w])      # (n_temp,)
        acc.gradt_spec.append(clean_spectra[w].T)
        acc.noise_spec.append(noise_all[:, w, :])
        # Fractions of this window hit by RDL bad-buffer dropouts on a channel
        # this thermistor depends on (TN-051 s3.2), split by repairability.
        if l2_chi.bad_mask.shape == (n_temp, l2_chi.n_time):
            seg = l2_chi.bad_mask[:, indices[w]]
            acc.bad_frac.append((seg == BAD_DROPPED).mean(axis=1))
            acc.interp_frac.append((seg == BAD_INTERPOLATED).mean(axis=1))
        else:
            acc.bad_frac.append(np.zeros(n_temp))
            acc.interp_frac.append(np.zeros(n_temp))


def process_l3_chi(
    l2_chi: L2ChiData,
    params: L3Params,
    *,
    fp07_model: str = "single_pole",
    salinity: float | np.ndarray | None = None,
    therm_cal: list[dict] | None = None,
    tau_scale: Sequence[float] | None = None,
) -> L3ChiData:
    """Compute L3 temperature gradient spectra from L2ChiData.

    Parameters
    ----------
    l2_chi : L2ChiData
        Level-2 cleaned chi data (despiked temperature gradient,
        HP-filtered vibration, section info).
    params : L3Params
        Spectral parameters (fft_length, diss_length, overlap).
    fp07_model : str
        FP07 transfer function model ('single_pole' or 'double_pole').
    salinity : float or array or None
        Practical salinity for viscosity.
    therm_cal : list of dict, optional
        Per-thermistor calibration for noise model.
    tau_scale : sequence of float, optional
        Per-thermistor multiplier on the FP07 time constant from the selected
        tau model, one entry per gradient channel. ``None`` (the default) is
        all ones and reproduces the previous behaviour exactly.

        Two beads on one instrument can have materially different response,
        which biases chi by more than the bead-to-bead scatter suggests: chi
        goes as the gradient SQUARED, and where the Batchelor rolloff is only
        partly resolved the assumed tau drives the extrapolation. On
        ARCTERX-2022 the two FP07s disagreed by 1.77x (SN194) and 0.72x
        (SN428), and a per-bead tau collapsed both to 1.03x. It multiplies the
        model rather than replacing it so the model's speed dependence
        survives -- a scale factor on tau(U) is what the data constrain.

    Returns
    -------
    L3ChiData

    Raises
    ------
    ValueError
        If ``tau_scale`` has the wrong length or a non-positive entry.
    """
    fs = params.fs_fast
    nfft = params.fft_length
    # Window LENGTH and STEP are per-group now and come from
    # scor160.l3.window_groups, together with the rest of the layout.
    n_freq = nfft // 2 + 1
    n_temp = l2_chi.n_temp
    diff_gains = l2_chi.diff_gains

    # Per-thermistor tau multiplier. Validate loudly: a silently-dropped or
    # mis-ordered scale would bias chi by the square of the response error,
    # and nothing downstream could tell.
    if tau_scale is None:
        scales = np.ones(n_temp, dtype=np.float64)
    else:
        scales = np.asarray(tau_scale, dtype=np.float64)
        if scales.shape != (n_temp,):
            raise ValueError(
                f"tau_scale must have one entry per gradient channel "
                f"({n_temp}), got {scales.shape}"
            )
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
            raise ValueError(f"tau_scale entries must be finite and > 0, got {tau_scale!r}")

    # Frequency vector (constant)
    F_const = np.arange(n_freq) * fs / nfft

    # First-difference correction (constant across windows/probes)
    fd_correction = np.ones(n_freq)
    with np.errstate(divide="ignore", invalid="ignore"):
        fd_correction[1:] = (np.pi * F_const[1:] / (fs * np.sin(np.pi * F_const[1:] / fs))) ** 2
    fd_correction = np.where(np.isfinite(fd_correction), fd_correction, 1.0)

    # Bilinear corrections per probe
    bl_corrections = [_bilinear_correction(F_const, dg, fs) for dg in diff_gains]

    do_goodman = params.goodman and l2_chi.n_vib > 0
    _n_v = l2_chi.n_vib if do_goodman else 0

    def _dof_for(group_diss_length: int) -> float:
        """Spectral DOF per bin for a group of this window length.

        Same convention as rsi.dissipation/chi_io: the Nuttall factor times the
        segments actually averaged, minus the vibration signals Goodman removed
        (Lueck 2022b). n_segments() is the estimator's own count, so this cannot
        drift from what csd_matrix_batch did (#180 F16).

        PER GROUP, not per file: a BBL group's shorter window averages fewer
        segments, and this value gates the non-detection floor in l4_chi. Using
        the long window's DOF for a short window would mis-gate exactly the
        near-bed estimates the BBL analysis exists to measure.
        """
        return _DOF_NUTTALL * max(n_segments(group_diss_length, nfft) - _n_v, 1)

    acc = _SectionResult()

    # One layout helper for both L3 paths -- see scor160.l3.window_groups.
    for sec_id, starts, group_diss_length in window_groups(l2_chi.section_number, params):
        _process_section_chi(
            l2_chi,
            sec_id,
            starts,
            group_diss_length,
            _dof_for(group_diss_length),
            nfft,
            fs,
            n_temp,
            n_freq,
            do_goodman,
            fd_correction,
            bl_corrections,
            F_const,
            fp07_model,
            salinity,
            diff_gains,
            therm_cal,
            scales,
            acc,
        )

    if not acc.times:
        return L3ChiData(
            time=np.array([]),
            pres=np.array([]),
            temp=np.array([]),
            pspd_rel=np.array([]),
            section_number=np.array([]),
            nu=np.array([]),
            kappa_T=np.array([]),
            kcyc=np.zeros((n_freq, 0)),
            freq=F_const,
            gradt_spec=np.zeros((n_temp, n_freq, 0)),
            noise_spec=np.zeros((n_temp, n_freq, 0)),
            H2=np.zeros((n_temp, 0, n_freq)),
            tau0=np.zeros((n_temp, 0)),
            diff_gains=diff_gains,
            fp07_model=fp07_model,
            bad_fraction=np.zeros((0, 0)),
            interp_fraction=np.zeros((0, 0)),
        )

    # Assemble output arrays
    time_out = np.array(acc.times)
    pres_out = np.array(acc.pres)
    temp_out = np.array(acc.temp)
    speed_out = np.array(acc.speed)
    section_out = np.array(acc.section)
    dof_out = np.array(acc.dof, dtype=float)
    nu_out = np.array(acc.nu)
    kappa_T_out = np.array(acc.kappa_T)
    tau0_out = np.stack(acc.tau0, axis=-1)  # (n_temp, n_spec)

    kcyc_out = np.column_stack(acc.kcyc)  # (n_freq, n_spec)
    H2_out = np.stack(acc.H2, axis=1)  # (n_temp, n_spec, n_freq)

    gradt_spec_out = np.stack(acc.gradt_spec, axis=-1)  # (n_temp, n_freq, n_spec)
    noise_spec_out = np.stack(acc.noise_spec, axis=-1)  # (n_temp, n_freq, n_spec)

    return L3ChiData(
        time=time_out,
        pres=pres_out,
        temp=temp_out,
        pspd_rel=speed_out,
        section_number=section_out,
        nu=nu_out,
        kappa_T=kappa_T_out,
        kcyc=kcyc_out,
        freq=F_const,
        gradt_spec=gradt_spec_out,
        noise_spec=noise_spec_out,
        H2=H2_out,
        tau0=tau0_out,
        diff_gains=diff_gains,
        fp07_model=fp07_model,
        bad_fraction=(
            np.column_stack(acc.bad_frac) if acc.bad_frac else np.zeros((0, 0))
        ),
        interp_fraction=(
            np.column_stack(acc.interp_frac) if acc.interp_frac else np.zeros((0, 0))
        ),
        dof_spec=dof_out,
        diss_length_window=np.array(acc.length, dtype=np.int64),
    )
