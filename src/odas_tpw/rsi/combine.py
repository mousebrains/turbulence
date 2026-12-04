"""Combine binned profiles into a single dataset (L6)."""

from __future__ import annotations

import numpy as np
import xarray as xr

from odas_tpw._version_info import merged_input_attr

# Sub-bin tolerance (dbar) for collapsing ULP-distinct-but-equal bin centers.
# Far below any real bin spacing (>= ~0.1 dbar) yet far above float ULP noise
# (~1e-11 dbar at 100 dbar), so genuine bins stay distinct while accumulation
# error in per-profile np.arange grids is merged.
_DEPTH_ATOL = 1.0e-6


def _depth_key(d: float) -> int:
    """Quantize a depth-bin center onto the shared canonical grid."""
    return round(float(d) / _DEPTH_ATOL)


_GATE_ATTRS = (
    "chi_spectral_qc",
    "chi_spectral_qc_fom_limit",
    "chi_spectral_qc_criterion",
    "chi_spectral_qc_var_resolved_min",
    "chi_spectral_qc_K_max_ratio_min",
)

#: The soft-QC gate of an L5 file that holds chi and states none: the one
#: `rsi-tpw pipeline` applied, always, before the attributes existed (2026-12).
LEGACY_L5_GATE = {
    "chi_spectral_qc": "true",
    "chi_spectral_qc_fom_limit": 1.15,
    "chi_spectral_qc_criterion": "k_max_ratio",
    "chi_spectral_qc_K_max_ratio_min": 0.5,
}

def combine_profiles(
    binned_datasets: list[xr.Dataset],
    profile_metadata: list[dict] | None = None,
) -> xr.Dataset:
    """Combine binned profiles into a multi-profile dataset.

    Aligns all profiles to a common depth grid (union of bin centers).
    Output dimensions: ``(profile, depth_bin)``. NaN where a profile
    doesn't cover a depth.

    Parameters
    ----------
    binned_datasets : list of xr.Dataset
        Per-profile binned datasets (from ``bin_by_depth``).
    profile_metadata : list of dict, optional
        Metadata for each profile (start_time, file, etc.).

    Returns
    -------
    xr.Dataset with dimensions ``(profile, depth_bin)``.
    """
    if not binned_datasets:
        return xr.Dataset()

    # Build common depth grid (union of all bin centers). Each profile builds
    # its own np.arange center grid, so when bin_size is not binary-exact
    # (e.g. 0.1, 0.2) two profiles produce mathematically-equal centers that
    # differ by an ULP (0.35 vs 0.35000000000000003). Key the union on a
    # quantized center (sub-bin tolerance) so those collapse to one column
    # instead of splitting one physical depth into two half-NaN columns.
    canon: dict[int, float] = {}
    for ds in binned_datasets:
        if "depth_bin" in ds.coords:
            for d in ds.coords["depth_bin"].values.tolist():
                canon.setdefault(_depth_key(d), d)

    if not canon:
        return xr.Dataset()

    items = sorted(canon.items(), key=lambda kv: kv[1])
    common_depths = np.array([v for _, v in items])
    key_to_idx = {k: i for i, (k, _) in enumerate(items)}
    n_profiles = len(binned_datasets)
    n_depths = len(common_depths)

    # Collect all variable names
    var_names: set[str] = set()
    for ds in binned_datasets:
        var_names.update(str(v) for v in ds.data_vars)

    data_vars = {}
    for var in sorted(var_names):
        combined = np.full((n_profiles, n_depths), np.nan)
        var_attrs: dict = {}
        for i, ds in enumerate(binned_datasets):
            if var not in ds.data_vars:
                continue
            if not var_attrs:
                # Carry CF units/long_name/standard_name from the L5 binned
                # source so the L6 combined product is not metadata-free.
                var_attrs = dict(ds[var].attrs)
            ds_depths = ds.coords["depth_bin"].values
            ds_vals = ds[var].values
            for j, d in enumerate(ds_depths):
                idx = key_to_idx.get(_depth_key(d))
                if idx is not None:
                    combined[i, idx] = ds_vals[j]
        data_vars[var] = (["profile", "depth_bin"], combined, var_attrs)

    coords = {
        "profile": np.arange(n_profiles),
        "depth_bin": common_depths,
    }

    result = xr.Dataset(data_vars, coords=coords)
    result.coords["depth_bin"].attrs.update(
        {
            "units": "dbar",
            "long_name": "depth bin center pressure",
            "standard_name": "sea_water_pressure",
            "positive": "down",
        }
    )
    result.coords["profile"].attrs["long_name"] = "profile number"

    # CF/ACDD global attrs: the L6 headline product previously advertised no
    # convention conformance (empty .attrs), unlike every other writer, so a
    # CF/ACDD consumer could not validate it. L6 is a set of profiles on a
    # shared depth grid -> CF §9 featureType "profile" (audit: missing
    # Conventions/featureType on combined product).
    result.attrs["Conventions"] = "CF-1.13, ACDD-1.3"
    result.attrs["featureType"] = "profile"

    # How chi's noise was subtracted (issue #284), over the profiles that hold
    # chi: their common value, "mixed" when they differ or only some say, and
    # nothing when none says -- which, as in the L4/L5 files, means clipped.
    noise_subtraction = merged_input_attr(
        (ds.attrs for ds in binned_datasets if "chi" in ds.data_vars), "noise_subtraction"
    )
    if noise_subtraction is not None:
        result.attrs["noise_subtraction"] = noise_subtraction
    # The soft-QC gate behind chi, K_T and Gamma: ONE merge rule for both front
    # ends (perturb.binning._merge_global_attrs), so an L6 of profiles gated on
    # different criteria states criterion "mixed" and each limit as it was
    # applied where it applied, exactly as a perturb combo does.
    #
    # An L5 file with chi and none of these attributes was written before
    # 2026-12. `rsi-tpw pipeline` has no switch for the soft QC and its limits
    # were fixed in code then, so such a file WAS gated, on fom in
    # [1/1.15, 1.15] with K_max_ratio >= 0.5 (LEGACY_L5_GATE): beside newer
    # files it merges as that statement. (perturb's rule for its own
    # attribute-less inputs differs, and must: there the QC can be off.) An L6
    # of such files alone gains no attribute, and reads the same way.
    from odas_tpw.perturb.binning import _merge_global_attrs

    gates = [
        {k: ds.attrs[k] for k in _GATE_ATTRS if k in ds.attrs}
        for ds in binned_datasets
        if "chi" in ds.data_vars
    ]
    if any(gates):
        merged = _merge_global_attrs([g or dict(LEGACY_L5_GATE) for g in gates])
        result.attrs.update({k: merged[k] for k in _GATE_ATTRS if k in merged})

    # Attach metadata
    if profile_metadata:
        for i, meta in enumerate(profile_metadata):
            for key, val in meta.items():
                attr_name = f"profile_{i}_{key}"
                result.attrs[attr_name] = str(val)

    return result
