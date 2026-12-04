# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Multi-probe epsilon combining (mk_epsilon_mean).

Combines dissipation estimates from multiple shear probes using
the expected variance of ln(epsilon), iteratively removing probes
outside the 95% confidence interval, then computing the geometric mean.

Reference: Code/calc_diss_shear.m lines 238-299
"""

import warnings

import numpy as np
import xarray as xr


def _probe_sort_key(name: str) -> tuple[int, str]:
    """Order probe variables by their trailing integer so e_2 sorts before e_10
    (plain lexicographic order puts e_10 first). Names without a numeric suffix
    sort last, by name (#24)."""
    suffix = name.rsplit("_", 1)[-1]
    return (int(suffix), "") if suffix.isdigit() else (2**31, name)


def mk_epsilon_mean(
    ds: xr.Dataset,
    epsilon_minimum: float = 1e-13,
) -> xr.Dataset:
    """Combine per-probe epsilon into a mean estimate with CI filtering.

    Port of Matlab ``mk_epsilon_mean``:
      1. Floor small values to NaN
      2. Kolmogorov length: L_K = (nu^3 / epsilon)^(1/4)
      3. Physical length: L = speed * diss_length / fs
      4. Normalized: L_hat = L / L_K
      5. var_ln_epsilon = 5.5 / (1 + (L_hat/4)^(7/9))
      6. 95% CI range: 1.96 * sqrt(2) * mean(sigma_ln_epsilon)
      7. Iteratively remove probes outside CI
      8. Geometric mean of surviving probes

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``get_diss``.  Must contain:
        - ``e_1``, ``e_2``, ... (per-probe epsilon, 1D along 'time')
        - ``speed`` (1D along 'time')
        - ``nu`` (1D along 'time')
        - ``diss_length`` (scalar attribute or variable)
        - ``fs_fast`` (scalar attribute)
    epsilon_minimum : float
        Floor: values <= this are set to NaN.

    Returns
    -------
    xr.Dataset
        Input dataset with ``epsilonMean`` and ``epsilonLnSigma`` added.
    """
    ds = ds.copy()

    # Find epsilon probe variables — either separate e_1/e_2/... or 2D epsilon(probe, time)
    probe_names = sorted(
        (str(k) for k in ds.data_vars if str(k).startswith("e_")),
        key=_probe_sort_key,
    )

    if not probe_names and "epsilon" in ds and "probe" in ds.dims:
        # Split 2D epsilon(probe, time) into per-probe variables
        for i in range(ds.sizes["probe"]):
            name = f"e_{i + 1}"
            ds[name] = ds["epsilon"].isel(probe=i)
            probe_names.append(name)

    if not probe_names:
        warnings.warn("No per-probe epsilon variables (e_1, e_2, ...) found")
        return ds

    n_time = ds.sizes.get("time", 0)
    if n_time == 0:
        return ds

    # Stack epsilon into 2D array [time x probes]
    epsilon = np.column_stack([ds[name].values.copy() for name in probe_names])

    # Floor small values
    epsilon[epsilon <= epsilon_minimum] = np.nan

    # Lueck (2022) eq (18) spectral-truncation correction input: the fraction of
    # Nasmyth variance resolved below K_max, per probe (issue #104 U4-F1). Written
    # by the diss build as var_resolved(probe, time); older diss NetCDFs lack it,
    # in which case we fall back to the plain L_hat below.
    var_resolved = None
    if (
        "var_resolved" in ds
        and "probe" in ds["var_resolved"].dims
        and ds.sizes.get("probe", 0) == len(probe_names)
    ):
        var_resolved = np.column_stack(
            [ds["var_resolved"].isel(probe=i).values for i in range(len(probe_names))]
        )

    # Get parameters
    speed = ds["speed"].values if "speed" in ds else np.ones(n_time)
    nu = ds["nu"].values if "nu" in ds else np.full(n_time, 1e-6)

    # Per window where the product says so (diss_length_window, #284 M3): a
    # near-bed window laid out with bbl_diss_length is shorter than the file's
    # diss_length, and L below is THAT window's length.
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

    # Kolmogorov length
    with np.errstate(invalid="ignore", divide="ignore"):
        L_K = (nu[:, np.newaxis] ** 3 / epsilon) ** 0.25

    # Physical length of the data segment
    L = speed * diss_length / fs  # [time]
    L = L[:, np.newaxis]  # [time x 1]

    # Normalized length
    with np.errstate(invalid="ignore", divide="ignore"):
        L_hat = L / L_K
        if var_resolved is not None:
            # Lueck (2022) Part I eq (18): truncating the spectrum at K_max
            # reduces the dof by V_f**(3/4), so reduce the nondimensional
            # averaging length accordingly (L_hat_f = L_hat * V_f**0.75).
            # Clip the floor so a zero/near-zero V_f cannot collapse L_hat.
            L_hat = L_hat * np.clip(var_resolved, 1e-6, 1.0) ** 0.75

    # Variance of ln(epsilon)
    with np.errstate(invalid="ignore"):
        var_ln_epsilon = 5.5 / (1.0 + (L_hat / 4.0) ** (7.0 / 9.0))
    sigma_ln_epsilon = np.sqrt(var_ln_epsilon)

    # Mean sigma across probes
    mu_sigma = np.nanmean(sigma_ln_epsilon, axis=1)  # [time]
    CF95_range = 1.96 * np.sqrt(2.0) * mu_sigma  # [time]

    # Iterative removal of probes outside the 95% CI. With >= 3 probes we can
    # identify an outlier and drop the probe whose ln(epsilon) is FURTHEST from
    # the cross-probe ln-mean (the Lueck/Rockland mk_diss_mean rule), rejecting
    # low and high outliers symmetrically. The old code unconditionally NaN'd
    # the MAXIMUM probe, so a low junk probe always survived and biased
    # epsilonMean low. With only 2 disagreeing probes there is no identifiable
    # outlier (both are equidistant from their mean), so we KEEP BOTH rather
    # than coin-flip a drop -- the geometric mean of the pair is unbiased,
    # whereas always-drop-max systematically kept the lower probe.
    n_probes = epsilon.shape[1]
    if n_probes >= 3:
        for _ in range(n_probes - 1):
            with np.errstate(invalid="ignore", divide="ignore"):
                ln_e = np.log(epsilon)
                min_e = np.nanmin(epsilon, axis=1)
                max_e = np.nanmax(epsilon, axis=1)
                ratio = np.abs(np.log(max_e) - np.log(min_e))

            # Skip rows already all-NaN (nanargmax raises on them). Also never
            # prune below 2 surviving probes: with 2 left the pair is
            # equidistant from its mean (no identifiable outlier) and the
            # geometric mean is unbiased, so honor the documented "keep both"
            # rule per-row, not just at the dataset level (#23/#49).
            finite_count = np.sum(np.isfinite(epsilon), axis=1)
            any_finite = finite_count > 0
            outside = (ratio > CF95_range) & (finite_count > 2)
            if not np.any(outside):
                break

            # Drop the probe furthest from the cross-probe ln-mean on each
            # outside row (symmetric: a low outlier is as removable as a high).
            with np.errstate(invalid="ignore"):
                ln_mean = np.nanmean(ln_e, axis=1, keepdims=True)
                dev = np.abs(ln_e - ln_mean)
            worst_idx = np.full(epsilon.shape[0], -1, dtype=np.int64)
            worst_idx[any_finite] = np.nanargmax(dev[any_finite], axis=1)
            for i in np.where(outside)[0]:
                epsilon[i, worst_idx[i]] = np.nan

    # Geometric mean of surviving probes
    with np.errstate(invalid="ignore"):
        epsilon_mean = np.exp(np.nanmean(np.log(epsilon), axis=1))

    ds["epsilonMean"] = xr.DataArray(
        epsilon_mean,
        dims=["time"],
        attrs={"long_name": "combined epsilon (geometric mean)", "units": "W/kg"},
    )
    ds["epsilonLnSigma"] = xr.DataArray(
        mu_sigma,
        dims=["time"],
        attrs={
            "long_name": "sigma of ln(epsilon)",
            "units": "1",
            "comment": (
                "Expected single-probe sigma_ln(epsilon) (Lueck 2022 "
                "variance model eq 11), averaged across probes — NOT the sigma "
                "of the combined epsilonMean (no sqrt(n) reduction applied). "
                "When var_resolved (V_f) is present the eq (18) spectral-"
                "truncation correction L_hat_f = L_hat * V_f**0.75 is applied."
            ),
        },
    )

    return ds
