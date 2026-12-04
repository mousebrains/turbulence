# May-2026, Claude and Pat Welch, pat@mousebrains.com
"""Multi-probe chi combining (mk_chi_mean).

Mirrors :func:`odas_tpw.processing.epsilon_combine.mk_epsilon_mean` for
chi: splits the 2-D ``chi(probe, time)`` from get_chi into per-probe
1-D ``chi_1``, ``chi_2``, ... variables, then combines them into
``chiMean`` (geometric mean of surviving probes) and ``chiLnSigma``
(expected ``sigma_ln(chi)``) using the same variance / 95% CI
machinery as the epsilon path. The 1-D split is what lets the depth
binner pick chi up; without it chi vanishes between chi_NN/ and
chi_combo_NN/.

The variance model is Lueck-style ``5.5 / (1 + (L_hat/4)^(7/9))``
borrowed from the dissipation pipeline. For chi this is a reasonable
first-order estimate when the FFT segments are long compared to the
Batchelor scale, but the chi-specific theoretical variance differs
from the shear case; refine here if a chi-tuned model becomes
available. The eq (18) spectral-truncation input, however, IS
chi-specific: ``L_hat`` is multiplied by ``V_f**0.75`` using the
Batchelor gradient-variance-resolved fraction stored as ``var_resolved``
(chi.py::_batchelor_resolved_fraction), not the Nasmyth shear V_f
(issue #104 U4-F1).
"""

import warnings

import numpy as np
import xarray as xr

# chiQCFallbackReason bits: why a window has no probe that passed the soft
# spectral QC (issue #284 H2). A uint8 bitfield, so the binners OR-pool it.
#
# Bit 2 is the RESOLUTION criterion, whichever was applied (the product's
# chi_spectral_qc_criterion attribute): "no probe with var_resolved >= its
# minimum" under var_resolved, "no probe with K_max_ratio >= its minimum" under
# k_max_ratio. A file with no criterion attribute was written before 2026-12
# and is K_max_ratio. The bit VALUE is the same under both.
QC_NO_FOM = np.uint8(1)
QC_NO_RESOLUTION = np.uint8(2)
QC_NO_K_MAX_RATIO = QC_NO_RESOLUTION  # the name from before the criterion existed
QC_NO_SINGLE_PROBE = np.uint8(4)
QC_REASON_MEANINGS = "no_probe_in_fom_band no_probe_with_K_max_ratio no_single_probe_passed_both"
QC_REASON_MEANINGS_BY_CRITERION = {
    "k_max_ratio": QC_REASON_MEANINGS,
    "var_resolved": (
        "no_probe_in_fom_band no_probe_with_var_resolved no_single_probe_passed_both"
    ),
}
# Name of the statistic each criterion tests, as the products spell it.
QC_CRITERION_VARIABLE = {"k_max_ratio": "K_max_ratio", "var_resolved": "var_resolved"}
# Bit 2 where no one criterion can be named: the soft QC was not applied (the
# variable is then 0 throughout), or an aggregate's inputs used different ones.
QC_NO_RESOLUTION_NEUTRAL = "no_probe_with_resolution_criterion"
QC_REASON_MEANINGS_NEUTRAL = (
    f"no_probe_in_fom_band {QC_NO_RESOLUTION_NEUTRAL} no_single_probe_passed_both"
)


def neutral_flag_meanings(meanings: str) -> str:
    """*meanings* with bit 2's criterion-specific name made neutral (also the
    ``chi_qc_``-prefixed names of perturb's ``mixing_flag``)."""
    for name in QC_CRITERION_VARIABLE.values():
        meanings = meanings.replace(f"no_probe_with_{name}", QC_NO_RESOLUTION_NEUTRAL)
    return meanings


def _probe_sort_key(name: str) -> tuple[int, str]:
    """Order probe variables by their trailing integer so chi_2 sorts before
    chi_10 (plain lexicographic order puts chi_10 first). Names without a
    numeric suffix sort last, by name (#24)."""
    suffix = name.rsplit("_", 1)[-1]
    return (int(suffix), "") if suffix.isdigit() else (2**31, name)


def _stack_probe_var(ds: xr.Dataset, var: str, n_probe: int) -> np.ndarray | None:
    """Stack a per-probe ``(probe, time)`` variable into ``(time, n_probe)``,
    column-aligned with the chi probes; ``None`` when the variable or a matching
    ``probe`` dim is absent.

    The perturb pipeline always feeds ``chi(probe, time)`` (no pre-existing
    ``chi_N``), so column ``i`` corresponds to probe index ``i`` (both from the
    same ``probe`` dim).  Older / hand-built datasets that supply per-probe
    ``chi_N`` as 1-D vars WITHOUT a matching ``probe`` dim return ``None`` here,
    so the spectral QC is skipped rather than misaligned.
    """
    if var in ds and "probe" in ds[var].dims and ds.sizes.get("probe", 0) == n_probe:
        return np.column_stack([ds[var].isel(probe=i).values for i in range(n_probe)])
    return None


def mk_chi_mean(
    ds: xr.Dataset,
    chi_minimum: float = 1e-13,
    fom_limit: float | None = None,
    k_max_ratio_min: float | None = None,
    criterion: str = "auto",
    var_resolved_min: float | None = None,
) -> xr.Dataset:
    """Combine per-probe chi into a mean estimate with CI filtering.

    Steps (mirroring :func:`mk_epsilon_mean`):

      1. If only ``chi(probe, time)`` is present, split into 1-D
         ``chi_1``, ``chi_2``, ...
      2. Floor small values (``<= chi_minimum``) to NaN.
      3. Kolmogorov length ``L_K = (nu^3 / epsilon_T)^(1/4)`` when
         ``epsilon_T`` is available, else fall back to the chi values
         themselves so the CI machinery still has something to work
         with.
      4. Physical segment length ``L = speed * diss_length / fs``.
      5. ``var_ln_chi = 5.5 / (1 + (L_hat/4)^(7/9))``; same Lueck-style
         expression used for epsilon.
      6. 95% CI range ``1.96 * sqrt(2) * mean(sigma_ln_chi)``.
      7. Iteratively remove the probe FURTHEST from the cross-probe
         ln-mean (symmetric — a low outlier is dropped as readily as a
         high one) on rows whose min/max log-spread exceeds the CI range;
         requires >= 3 probes and never prunes below 2 survivors.
      8. ``chiMean`` = geometric mean of surviving probes; ``chiLnSigma``
         = mean ``sigma_ln_chi`` across probes.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``get_chi``. Should contain ``chi(probe, time)`` or
        per-probe ``chi_1``, ``chi_2``, ... 1-D vars; ``speed`` and
        ``nu`` along ``time``; ``diss_length`` / ``fs_fast`` as scalar
        attributes or variables; optionally ``epsilon_T(probe, time)``
        for the Kolmogorov length term.
    chi_minimum : float
        Floor — values at or below are set to NaN.
    fom_limit : float or None
        Two-sided figure-of-merit band ``[1/fom_limit, fom_limit]`` for the soft
        spectral QC.  ``None`` (default) disables the QC entirely (backward
        compatible). Supply together with ``k_max_ratio_min``.
    k_max_ratio_min : float or None
        Minimum ``K_max/kB`` spectral-resolution ratio for the soft spectral QC
        (the ``k_max_ratio`` criterion). ``None`` disables the QC. When both
        limits are set and the per-probe ``fom`` and resolution statistic are
        present, probes failing the band or the resolution floor are dropped
        from ``chiMean`` *unless* no probe in the window passes, in which case
        all are kept (no window is dropped).
    criterion : str
        The resolution criterion (:data:`odas_tpw.chi.l4_chi.CHI_QC_CRITERIA`).
        ``"auto"`` (default) reads the dataset's own ``chi_method`` attribute:
        ``var_resolved`` for Method 1 (``"epsilon"``), ``k_max_ratio`` for
        Method 2 (``"fit"``) and for a dataset that does not say (with a
        warning). ``"k_max_ratio"`` reproduces a chiMean from before 2026-12.
        A dataset without the per-probe ``var_resolved`` cannot apply that
        criterion and keeps ``k_max_ratio``, also with a warning. The criterion
        and limit APPLIED are written to ``chi_spectral_qc_criterion`` and
        ``chi_spectral_qc_var_resolved_min`` / ``chi_spectral_qc_K_max_ratio_min``.
    var_resolved_min : float or None
        Minimum ``var_resolved`` under the ``var_resolved`` criterion
        (None = 0.5).

    Returns
    -------
    xr.Dataset
        Input dataset with ``chi_1``, ``chi_2``, ... promoted to 1-D
        vars (when only ``chi`` was 2-D), plus ``chiMean`` and
        ``chiLnSigma`` added.
    """
    ds = ds.copy()

    probe_names = sorted(
        (str(k) for k in ds.data_vars if str(k).startswith("chi_")),
        key=_probe_sort_key,
    )

    if not probe_names and "chi" in ds and "probe" in ds.dims:
        for i in range(ds.sizes["probe"]):
            name = f"chi_{i + 1}"
            ds[name] = ds["chi"].isel(probe=i)
            probe_names.append(name)

    if not probe_names:
        warnings.warn("No per-probe chi variables (chi_1, chi_2, ...) found")
        return ds

    n_time = ds.sizes.get("time", 0)
    if n_time == 0:
        return ds

    chi = np.column_stack([ds[name].values.copy() for name in probe_names])

    chi[chi <= chi_minimum] = np.nan

    # Soft spectral QC (issue #104 U3-C2): when fom/K_max_ratio limits are supplied
    # and the per-probe fom / K_max_ratio arrays are present, prefer the probes
    # inside the two-sided fom band with sufficient spectral resolution — the SAME
    # thresholds `_compute_chi_final` uses for the rsi chi_final, so the perturb
    # chiMean (and the K_T / Gamma built from it) is filtered consistently with the
    # rsi pipeline.  It is SOFT: if no probe in a window passes, that window's
    # probes are all restored (no window is ever dropped), mirroring
    # `_compute_chi_final`'s fallback.  The K_max_ratio floor is NOT inert for
    # 2-probe Method-1 data: the probes share the epsilon-derived kB, but each
    # probe has its OWN K_max (chi._chi_from_epsilon), so one probe can pass
    # while the other fails.  Under chi.noise_subtraction "clipped" K_max is the
    # last bin of that probe's spectrum above 2x its noise.  Under "signed" (the
    # default, issue #284) it is the last bin where the model signal, at that
    # probe's own matched-filter amplitude, is a quarter of its noise: K_max/kB
    # is then a function of the probe's chi relative to epsilon, and the floor
    # removes low-chi windows at moderate-to-high epsilon from K_T / Gamma
    # (docs/chi_mathematics.md, "What the K_max_ratio floor selects").  That
    # window's chiMean is then the passing probe's chi alone instead of the
    # geometric mean of both, which matters wherever the probes disagree in
    # level.  In the float64 rebuild of #278 the passing set changed in 0.76% of
    # one SUNRISE deployment's windows, and across SUNRISE such flips made the
    # largest chiMean changes (x0.08-x2.9).
    #
    # The RESOLUTION criterion (2026-12): under Method 1 the default is now the
    # wavenumber-only resolved fraction, var_resolved >= var_resolved_min, which
    # admits the windows the K_max_ratio floor removed for a reason that is not
    # a bias of the estimate; Method 2 keeps K_max_ratio (chi.l4_chi,
    # CHI_QC_CRITERIA). `kmr` below is whichever statistic the criterion tests.
    qc_comment: str | None = None
    qc_fallback = np.zeros(n_time, dtype=bool)
    qc_reason = np.zeros(n_time, dtype=np.uint8)
    applied = "k_max_ratio"  # the criterion tested; recorded only if the QC runs
    if fom_limit is not None and k_max_ratio_min is not None:
        from odas_tpw.chi.l4_chi import (
            _CHI_VAR_RESOLVED_MIN,
            qc_limit_text,
            qc_method_known,
            resolve_qc_criterion,
            validate_qc_criterion,
            validate_qc_minimum,
        )

        criterion = validate_qc_criterion(criterion, "criterion")
        k_max_ratio_min = validate_qc_minimum(k_max_ratio_min, "k_max_ratio_min")
        var_resolved_min = validate_qc_minimum(
            _CHI_VAR_RESOLVED_MIN if var_resolved_min is None else var_resolved_min,
            "var_resolved_min",
        )
        method = ds.attrs.get("chi_method")
        method = None if method is None else str(method)
        applied = resolve_qc_criterion(criterion, method)
        criterion_note = ""
        n_probe = chi.shape[1]
        fom = _stack_probe_var(ds, "fom", n_probe)
        if applied == "var_resolved" and _stack_probe_var(ds, "var_resolved", n_probe) is None:
            # A chi dataset from before var_resolved was stored (#104).
            applied = "k_max_ratio"
            criterion_note = (
                "; the dataset carries no per-probe var_resolved, so the "
                "K_max_ratio criterion was applied instead of var_resolved"
            )
        elif criterion == "auto" and not qc_method_known(method):
            criterion_note = (
                "; the dataset does not record its chi_method (Method 1 or 2), "
                "so the K_max_ratio criterion was kept"
            )
        kmr = _stack_probe_var(ds, QC_CRITERION_VARIABLE[applied], n_probe)
        resolution_min = var_resolved_min if applied == "var_resolved" else k_max_ratio_min
        if fom is not None and kmr is not None:
            if criterion_note:
                warnings.warn(
                    "chi spectral QC" + criterion_note.replace("; ", ": ", 1), stacklevel=2
                )
            with np.errstate(invalid="ignore"):
                passes = (
                    np.isfinite(fom)
                    & (fom <= fom_limit)
                    & (fom >= 1.0 / fom_limit)
                    & np.isfinite(kmr)
                    & (kmr >= resolution_min)
                )
            finite_chi = np.isfinite(chi)
            # Restrict the drop to windows where at least one probe passes QC AND
            # still has a finite chi, so a window is never emptied.
            any_pass = np.any(passes & finite_chi, axis=1)
            drop = (~passes) & finite_chi & any_pass[:, np.newaxis]
            chi[drop] = np.nan
            # A window kept ONLY by the fallback is now marked. It used to be
            # indistinguishable from a window every probe passed, and perturb
            # feeds chiMean straight into K_T / Gamma (issue #180 F04).
            qc_fallback = (~any_pass) & np.any(finite_chi, axis=1)
            # WHICH limit left the window without a passing probe (issue #284
            # H2). Under Method 1 it is almost always the resolution limit: kB
            # comes from the shear epsilon while K_max is capped by the FP07
            # band, so either statistic falls as epsilon rises (K_max_ratio
            # sooner than var_resolved). Judged over the probes that hold a
            # chi, like `passes` above. Nothing here changes chiMean.
            with np.errstate(invalid="ignore"):
                fom_ok = np.isfinite(fom) & (fom <= fom_limit) & (fom >= 1.0 / fom_limit)
                kmr_ok = np.isfinite(kmr) & (kmr >= resolution_min)
            any_fom = np.any(fom_ok & finite_chi, axis=1)
            any_kmr = np.any(kmr_ok & finite_chi, axis=1)
            qc_reason[qc_fallback & ~any_fom] |= QC_NO_FOM
            qc_reason[qc_fallback & ~any_kmr] |= QC_NO_RESOLUTION
            qc_reason[qc_fallback & any_fom & any_kmr] |= QC_NO_SINGLE_PROBE
            # The criterion and the limit APPLIED. Only the applied limit is
            # written: a K_max_ratio_min beside a var_resolved criterion would
            # state a limit nothing was tested against. A file with the fom
            # limit and K_max_ratio_min but no criterion predates the key and
            # is K_max_ratio.
            ds.attrs["chi_spectral_qc_fom_limit"] = float(fom_limit)
            ds.attrs["chi_spectral_qc_criterion"] = applied
            ds.attrs.pop("chi_spectral_qc_K_max_ratio_min", None)
            ds.attrs.pop("chi_spectral_qc_var_resolved_min", None)
            if applied == "var_resolved":
                ds.attrs["chi_spectral_qc_var_resolved_min"] = float(var_resolved_min)
            else:
                ds.attrs["chi_spectral_qc_K_max_ratio_min"] = float(k_max_ratio_min)
            qc_comment = (
                f"soft spectral QC applied: probes preferred inside fom band "
                f"[{1.0 / fom_limit:.4g}, {fom_limit:.4g}] with "
                f"{qc_limit_text(applied, var_resolved_min, k_max_ratio_min)}; "
                f"windows with no passing probe keep all "
                f"probes (no window dropped)" + criterion_note
            )

    # Lueck (2022) eq (18) truncation-correction input, mirroring mk_epsilon_mean
    # (issue #104 U4-F1).  The chi diss product now stores a genuine Batchelor
    # variance-resolved fraction (chi.py::_batchelor_resolved_fraction, written to
    # `var_resolved` by chi_io) — the fraction of the model temperature-gradient
    # variance within [K_min, K_max], WITHOUT the FP07 |H|^2 (the chi-side analog
    # of the Nasmyth V_f, NOT the shear value).  When present it corrects
    # chiLnSigma for spectral truncation; older products lacking it keep the plain
    # L_hat (guarded no-op / backward compatible).
    var_resolved = _stack_probe_var(ds, "var_resolved", chi.shape[1])

    speed = ds["speed"].values if "speed" in ds else np.ones(n_time)
    nu = ds["nu"].values if "nu" in ds else np.full(n_time, 1e-6)

    # Per window where the product says so (diss_length_window, #284 M3): a
    # near-bed window laid out with bbl_diss_length is shorter than the file's
    # diss_length, and L below is THAT window's length. As mk_epsilon_mean.
    diss_length: float | np.ndarray
    if "diss_length_window" in ds:
        diss_length = np.asarray(ds["diss_length_window"].values, dtype=np.float64)
    elif "diss_length" in ds.attrs:
        diss_length = float(ds.attrs["diss_length"])
    elif "diss_length" in ds:
        diss_length = float(ds["diss_length"].values)
    else:
        diss_length = 512.0

    if "fs_fast" in ds.attrs:
        fs = float(ds.attrs["fs_fast"])
    elif "fs_fast" in ds:
        fs = float(ds["fs_fast"].values)
    else:
        fs = 512.0

    # Kolmogorov length: use epsilon_T(probe, time) when available; otherwise
    # fall back to chi itself so L_hat / sigma still vary smoothly with the
    # data.  The fallback is dimensionally invalid (chi is K^2/s, not W/kg),
    # so the resulting sigma magnitudes are only nominal — in that case the
    # CI-based probe removal below is DISABLED rather than discarding probes
    # on a meaningless threshold.
    have_eps_T = "epsilon_T" in ds and "probe" in ds["epsilon_T"].dims
    if have_eps_T:
        eps_T = np.column_stack(
            [ds["epsilon_T"].isel(probe=i).values for i in range(ds.sizes["probe"])]
        )
    else:
        eps_T = chi

    with np.errstate(invalid="ignore", divide="ignore"):
        L_K = (nu[:, np.newaxis] ** 3 / eps_T) ** 0.25

    L = speed * diss_length / fs
    L = L[:, np.newaxis]

    with np.errstate(invalid="ignore", divide="ignore"):
        L_hat = L / L_K
        if var_resolved is not None:
            # Lueck (2022) eq (18) L_hat_f = L_hat * V_f**0.75, using the Batchelor
            # variance-resolved fraction stored by the chi path (see note above).
            L_hat = L_hat * np.clip(var_resolved, 1e-6, 1.0) ** 0.75

    with np.errstate(invalid="ignore"):
        var_ln_chi = 5.5 / (1.0 + (L_hat / 4.0) ** (7.0 / 9.0))
    sigma_ln_chi = np.sqrt(var_ln_chi)

    mu_sigma = np.nanmean(sigma_ln_chi, axis=1)
    CF95_range = 1.96 * np.sqrt(2.0) * mu_sigma

    n_probes = chi.shape[1]
    if not have_eps_T:
        n_probes = 1  # skip the CI removal loop; sigma is only nominal
        warnings.warn(
            "epsilon_T not available: chiLnSigma is nominal (Kolmogorov "
            "length fallback uses chi, which is dimensionally invalid); "
            "CI-based probe removal disabled — all probes enter chiMean",
            stacklevel=2,
        )
    # Drop the probe FURTHEST from the cross-probe ln-mean on each outside row
    # (symmetric outlier rejection), and only with >= 3 probes where an outlier
    # is identifiable -- mirrors the epsilon side. The old code always dropped
    # the maximum, so a low junk probe survived and biased chiMean low; with 2
    # probes it now keeps both (unbiased) rather than coin-flipping a drop.
    if n_probes >= 3:
        for _ in range(n_probes - 1):
            with np.errstate(invalid="ignore", divide="ignore"):
                ln_c = np.log(chi)
                min_c = np.nanmin(chi, axis=1)
                max_c = np.nanmax(chi, axis=1)
                ratio = np.abs(np.log(max_c) - np.log(min_c))

            # Skip rows already all-NaN (nanargmax raises on them). Also never
            # prune below 2 surviving probes: with 2 left the pair is
            # equidistant from its mean (no identifiable outlier) and the
            # geometric mean is unbiased, so honor the documented "keep both"
            # rule per-row, not just at the dataset level (#23/#49).
            finite_count = np.sum(np.isfinite(chi), axis=1)
            any_finite = finite_count > 0
            outside = (ratio > CF95_range) & (finite_count > 2)
            if not np.any(outside):
                break

            with np.errstate(invalid="ignore"):
                ln_mean = np.nanmean(ln_c, axis=1, keepdims=True)
                dev = np.abs(ln_c - ln_mean)
            worst_idx = np.full(chi.shape[0], -1, dtype=np.int64)
            worst_idx[any_finite] = np.nanargmax(dev[any_finite], axis=1)
            for i in np.where(outside)[0]:
                chi[i, worst_idx[i]] = np.nan

    with np.errstate(invalid="ignore"):
        chi_mean = np.exp(np.nanmean(np.log(chi), axis=1))

    chi_mean_attrs = {"long_name": "combined chi (geometric mean)", "units": "K2 s-1"}
    if qc_comment is not None:
        chi_mean_attrs["comment"] = qc_comment
    ds["chiMean"] = xr.DataArray(
        chi_mean,
        dims=["time"],
        attrs=chi_mean_attrs,
    )
    sigma_attrs = {"long_name": "sigma of ln(chi)", "units": "1"}
    if not have_eps_T:
        sigma_attrs["comment"] = (
            "NOMINAL: computed with chi substituted for epsilon_T in the "
            "Kolmogorov length (dimensionally invalid); magnitudes are not "
            "quantitative and were not used for probe selection"
        )
    ds["chiLnSigma"] = xr.DataArray(
        mu_sigma,
        dims=["time"],
        attrs=sigma_attrs,
    )
    # What the two flag variables may say depends on whether the soft QC ran.
    # With it off (no limits passed, or the dataset lacks fom or the
    # criterion's statistic) NO criterion was applied: both are 0 throughout,
    # no chi_spectral_qc_criterion is written, and nothing below may name one.
    qc_on = qc_comment is not None
    if qc_on:
        stat = QC_CRITERION_VARIABLE[applied]
        fallback_comment = (
            "1 where NO probe passed the two-sided fom band with sufficient "
            f"{stat} (the resolution criterion applied, "
            "global attribute chi_spectral_qc_criterion), so chiMean is the "
            "geometric mean of probes that all "
            "failed spectral QC. The value is reported (no window is dropped) "
            "but it carries no spectral evidence: exclude it before building "
            "K_T / Gamma / K_rho. Companion to the rsi product's "
            "'chi_qc_fallback' (issue #180 F04)."
        )
        reason_meanings = QC_REASON_MEANINGS_BY_CRITERION[applied]
        reason_criterion = applied
        reason_comment = (
            "Nonzero exactly where chiQCFallback is 1. Bit 1: no probe's fom "
            f"was inside the band; bit 2: no probe's {stat} "
            "reached the minimum (both may be set); bit 4: each limit was met "
            "by some probe but by no single probe. Bit 2 is the resolution "
            "criterion that was applied (attribute criterion, global attribute "
            "chi_spectral_qc_criterion): var_resolved, the fraction of the "
            "model gradient variance inside the band, or K_max_ratio = "
            "K_max/kB; a file with chi_spectral_qc = 'true' and no criterion "
            "attribute is K_max_ratio. Under "
            "Method 1 kB comes from the shear epsilon and K_max is capped by "
            "the FP07 band, so bit 2 is a threshold on EPSILON, half a "
            "decade to a decade higher under var_resolved >= 0.5 than under "
            "K_max_ratio >= 0.5 on the instruments studied: see "
            "docs/mixing_efficiency.md."
        )
    else:
        fallback_comment = (
            "0 throughout: the soft spectral QC was NOT applied to this "
            "product (global attribute chi_spectral_qc = 'false'), so chiMean "
            "is the geometric mean of all probes in every window, no criterion "
            "is recorded, and no window is marked. Companion to the rsi "
            "product's 'chi_qc_fallback' (issue #180 F04)."
        )
        reason_meanings = QC_REASON_MEANINGS_NEUTRAL
        reason_criterion = "none"
        reason_comment = (
            "0 throughout: the soft spectral QC was NOT applied to this "
            "product (global attribute chi_spectral_qc = 'false'). No "
            "resolution criterion was applied (attribute criterion = 'none'; "
            "there is no global attribute chi_spectral_qc_criterion), so no "
            "bit is ever set. Where the QC is applied: bit 1, no probe's fom "
            "inside the band; bit 2, no probe reached the minimum of the "
            "resolution criterion (var_resolved or K_max_ratio); bit 4, each "
            "limit met by some probe but by no single probe."
        )
    ds["chiQCFallback"] = xr.DataArray(
        qc_fallback.astype(np.int8),
        dims=["time"],
        attrs={
            "units": "1",
            "long_name": "chiMean came from the soft-QC fallback",
            "flag_values": np.array([0, 1], dtype=np.int8),
            "flag_meanings": "at_least_one_probe_passed no_probe_passed",
            "comment": fallback_comment,
        },
    )

    ds["chiQCFallbackReason"] = xr.DataArray(
        qc_reason,
        dims=["time"],
        attrs={
            "units": "1",
            "long_name": "why no probe passed chi's soft spectral QC",
            "flag_masks": np.array(
                [QC_NO_FOM, QC_NO_K_MAX_RATIO, QC_NO_SINGLE_PROBE], dtype=np.uint8
            ),
            "flag_meanings": reason_meanings,
            "criterion": reason_criterion,
            "comment": reason_comment,
        },
    )
    if not qc_on:
        # A dataset gated once and combined again without the QC must not keep
        # the first pass's statement.
        for key in ("chi_spectral_qc_fom_limit", "chi_spectral_qc_criterion",
                    "chi_spectral_qc_var_resolved_min", "chi_spectral_qc_K_max_ratio_min"):
            ds.attrs.pop(key, None)
    ds.attrs["chi_spectral_qc"] = "true" if qc_comment is not None else "false"

    return ds
