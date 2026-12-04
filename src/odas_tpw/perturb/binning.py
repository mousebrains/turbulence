# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Depth/time binning engine for profiles, dissipation, and chi.

Reference: Code/bin_by_real.m, Code/profile2binned.m, Code/diss2binned.m,
           Code/chi2binned.m
"""

import functools
import json
import logging
import re
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from odas_tpw._version_info import INPUTS_ATTR, SOFTWARE_ATTR, input_versions, merged_input_attr
from odas_tpw.perturb.logging_setup import stage_log
from odas_tpw.perturb.netcdf_schema import ALTITUDE_DATUM_COMMENT, N_SAMPLES_LONG_NAME

logger = logging.getLogger(__name__)

#: Binning methods whose product is VERTICAL — a ``(bin, profile)`` grid.
#: ``altitude`` is depth-like in every *structural* respect (same gluing, same
#: ``featureType``, same profile handling) and differs only in which coordinate
#: each sample is assigned to.
#:
#: This set exists because testing ``method == "depth"`` instead of membership
#: here is a silent-wrong-answer defect, not a crash: every such test routes
#: ``altitude`` down the TIME branch. It did exactly that at four sites —
#: profiles were binned by *time*, combos were glued lengthwise, they gained a
#: spurious ``time: 1`` dimension and ``featureType="trajectory"``, and one
#: profile was dropped. The turbulence products were right, so nothing failed
#: loudly; on the campaign's largest deployment the time path then tried to
#: concatenate 7924 datasets and died with a bare SIGSEGV, which is the only
#: reason it was noticed at all. Add a vertical method HERE, never by widening
#: an equality test.
VERTICAL_BIN_METHODS = frozenset({"depth", "altitude"})
#: Every accepted ``binning.method``. Validated at config load so a typo fails
#: loudly instead of silently selecting time binning.
BIN_METHODS = VERTICAL_BIN_METHODS | {"time"}


def coordinate_for_method(method: str) -> str:
    """The per-sample coordinate that a vertical binning *method* bins on.

    One mapping, used by every call site, so ``altitude`` cannot be handled in
    one place and forgotten in another.
    """
    if method not in VERTICAL_BIN_METHODS:
        raise ValueError(
            f"{method!r} is not a vertical binning method; "
            f"expected one of {sorted(VERTICAL_BIN_METHODS)}"
        )
    return "altitude" if method == "altitude" else "depth"


# Per-profile NetCDFs are named ``<pfile_stem>_prof###.nc`` by
# :func:`odas_tpw.rsi.profile.extract_profiles`.  The binning step's
# per-input-file log scope groups them back by source .p file rather than
# splitting one log per profile, so we strip the suffix to recover the
# .p stem.  Inputs that don't match the pattern (third-party NetCDFs,
# already-binned outputs) keep their full stem.
_PROF_SUFFIX_RE = re.compile(r"_prof\d+$")


def _source_stem(profile_file: Path | str) -> str:
    """Return the source ``.p``-file stem for a per-profile NetCDF path."""
    return _PROF_SUFFIX_RE.sub("", Path(profile_file).stem)


def _bin_indices(coords: np.ndarray, bin_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bin indices plus an in-range mask.

    Samples with NaN coordinates (np.digitize returns len(edges)) or
    coordinates outside the bin range are EXCLUDED via the mask — the
    previous np.clip silently dumped them into the first/last bin.
    Bins are half-open [lo, hi) except the last, which includes its
    upper edge.
    """
    n_bins = len(bin_edges) - 1
    with np.errstate(invalid="ignore"):
        idx = np.digitize(coords, bin_edges) - 1
        idx = np.where(coords == bin_edges[-1], n_bins - 1, idx)
    in_range = np.isfinite(coords) & (idx >= 0) & (idx < n_bins)
    return idx, in_range


def _bin_std(values: np.ndarray, coords: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """NaN-aware std-per-bin via bincount (population std, ddof=0).

    Equivalent to a per-bin ``np.nanstd`` loop, but avoids the
    O(n_bins * n_samples) mask broadcast.

    Two-pass and CENTERED: the first pass accumulates the per-bin mean, the
    second the squared deviations from it.  The single-pass ``E[x^2] - E[x]^2``
    this replaced subtracted two nearly equal large numbers, and clipping the
    negative result to zero hid the cancellation without restoring the lost
    precision (and did nothing about positive roundoff).  On
    ``1000 + linspace(-1e-5, 1e-5, 1000)`` — ordinary float64 values — it
    returned 1.079e-5 against a true 5.779e-6, 86.7% high (issue #180 F14).
    The error scales with the coordinate's offset-to-spread ratio, so it is
    worst for epoch-time-like inputs.
    """
    n_bins = len(bin_edges) - 1
    idx, in_range = _bin_indices(coords, bin_edges)
    finite = in_range & np.isfinite(values)
    idx_f = idx[finite]
    vals_f = values[finite]
    if vals_f.size == 0:
        return np.full(n_bins, np.nan)
    # Pre-shift by the global mean before the grouped sums. bincount accumulates
    # sequentially (no pairwise compensation), so summing 500 samples of size
    # 1.7e9 leaves a mean error ~1e-6 that re-enters the variance as its square.
    # Shifting first keeps every accumulated magnitude near the spread, not near
    # the offset, and is exact for the variance (which is shift-invariant).
    shift = float(np.mean(vals_f))
    centered = vals_f - shift
    counts = np.bincount(idx_f, minlength=n_bins)
    sums = np.bincount(idx_f, weights=centered, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        dev = centered - means[idx_f]
        sums_dev2 = np.bincount(idx_f, weights=dev * dev, minlength=n_bins)
        var = sums_dev2 / np.maximum(counts, 1)
        var = np.maximum(var, 0.0)  # exact zero variance can land at -0.0
        std = np.where(counts > 1, np.sqrt(var), np.nan)
    return std


def _bin_array(
    values: np.ndarray,
    coords: np.ndarray,
    bin_edges: np.ndarray,
    agg_func,
) -> tuple[np.ndarray, np.ndarray]:
    """Core binning: assign values to bins and aggregate.

    Parameters
    ----------
    values : ndarray, 1D
    coords : ndarray, 1D (same length as values)
    bin_edges : ndarray, 1D (n_bins + 1)
    agg_func : callable (e.g. np.nanmean, np.nanmedian)

    Returns
    -------
    binned : ndarray, shape (n_bins,)
    counts : ndarray, shape (n_bins,) — int, in-range samples per bin
        (independent of value finiteness; see _bin_finite_counts).
    """
    n_bins = len(bin_edges) - 1
    idx, in_range = _bin_indices(coords, bin_edges)
    idx = idx[in_range]
    values = values[in_range]

    counts = np.bincount(idx, minlength=n_bins).astype(int)

    if agg_func is np.nanmean:
        # Vectorize the dominant case: NaN-aware mean via two bincounts.
        finite = np.isfinite(values)
        idx_f = idx[finite]
        vals_f = values[finite]
        sums = np.bincount(idx_f, weights=vals_f, minlength=n_bins)
        finite_counts = np.bincount(idx_f, minlength=n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            binned = np.where(finite_counts > 0, sums / finite_counts, np.nan)
        return binned, counts

    # General fallback (e.g. nanmedian): sort once, then each bin is a
    # contiguous slice — avoids the per-bin O(n_samples) mask broadcast.
    order = np.argsort(idx, kind="stable")
    sorted_idx = idx[order]
    sorted_vals = values[order]
    splits = np.searchsorted(sorted_idx, np.arange(n_bins + 1))
    binned = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sl = sorted_vals[splits[i] : splits[i + 1]]
        if sl.size > 0:
            binned[i] = agg_func(sl)
    return binned, counts


def _bin_finite_counts(
    values: np.ndarray, coords: np.ndarray, bin_edges: np.ndarray
) -> np.ndarray:
    """Per-bin count of finite values — the effective averaging N.

    After QC NaN'ing, the in-range sample count overstates how many
    values actually entered a bin mean; this is the honest N for
    weighting bins or building confidence intervals.
    """
    n_bins = len(bin_edges) - 1
    idx, in_range = _bin_indices(coords, bin_edges)
    finite = in_range & np.isfinite(values)
    return np.bincount(idx[finite], minlength=n_bins).astype(int)


def _bin_or(values: np.ndarray, coords: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Bitwise-OR pooling per bin for QC flag bitfields.

    Arithmetic averaging of flag bits produces meaningless fractional
    values; the OR of all in-bin flags preserves "any sample in this bin
    was flagged with bit X".  Empty bins are NaN.
    """
    n_bins = len(bin_edges) - 1
    idx, in_range = _bin_indices(coords, bin_edges)
    idx_v = idx[in_range]
    vals_v = values[in_range].astype(np.int64)
    pooled = np.zeros(n_bins, dtype=np.int64)
    np.bitwise_or.at(pooled, idx_v, vals_v)
    counts = np.bincount(idx_v, minlength=n_bins)
    return np.where(counts > 0, pooled.astype(float), np.nan)


def _get_agg_func(aggregation: str):
    """Return the aggregation function for the given method name."""
    if aggregation == "median":
        return np.nanmedian
    return np.nanmean


def _time_to_seconds(values: np.ndarray) -> np.ndarray:
    """Convert numeric or decoded CF time values to float seconds.

    Numeric arrays are already treated as seconds.  ``datetime64`` arrays are
    converted to Unix epoch seconds, giving CF time variables with different
    ``seconds since ...`` origins a common basis before bin-edge arithmetic.
    """
    arr = np.asarray(values)
    if arr.dtype.kind == "M":
        ns = arr.astype("datetime64[ns]").astype("int64")
        seconds = ns.astype(float) / 1e9
        seconds[ns == np.iinfo(np.int64).min] = np.nan
        return seconds
    if arr.dtype.kind in ("f", "i", "u"):
        return arr.astype(float)
    try:
        dt = arr.astype("datetime64[ns]")
    except (TypeError, ValueError):
        return np.full(arr.shape, np.nan, dtype=float)
    ns = dt.astype("int64")
    seconds = ns.astype(float) / 1e9
    seconds[ns == np.iinfo(np.int64).min] = np.nan
    return seconds


# "bottom_depth" rides this path so a binned/combo product carries the
# seabed datum each profile was measured against -- without it, altitude
# binning has nothing to reference and depth bins cannot be converted
# after the fact (the seabed moves 13 m between casts on one SUNRISE leg).
_SCALAR_NAMES = ("lat", "lon", "stime", "etime", "bottom_depth")


_DEPTH_CANDIDATES = ("depth", "P", "P_mean")

# Latitude used to convert pressure -> depth when a profile carries no ``lat``.
# gsw.z_from_p's latitude (gravity) dependence is ~3 m at 1000 dbar between the
# equator and the poles; a mid-latitude default halves that worst-case error
# (~+/-1.5 m) vs assuming the equator or a pole. Profiles from the perturb
# pipeline normally carry their GPS ``lat``, so this fallback is rarely used.
_DEFAULT_BIN_LATITUDE = 45.0


def _bin_latitude(scalars: dict) -> float:
    """The latitude every pressure -> depth conversion of one profile uses."""
    lat = scalars.get("lat")
    if lat is None or not np.isfinite(lat):
        return _DEFAULT_BIN_LATITUDE
    return float(lat)


def _depth_from_pressure(p, lat: float) -> np.ndarray:
    """Depth in meters (positive down) of sea pressure *p* in dbar."""
    import gsw

    return -np.asarray(gsw.z_from_p(np.asarray(p, dtype=float), lat), dtype=float)


# Units a stored ``bottom_depth`` may carry. Every perturb product writes the
# datum as a PRESSURE (dbar): it is detected on the pressure record. A file
# with no units attribute is read the same way. Meters are accepted so a
# product that stores a true depth is not converted twice.
_BOTTOM_PRESSURE_UNITS = ("dbar", "decibar", "decibars", "db")
_BOTTOM_DEPTH_UNITS = ("m", "meter", "meters", "metre", "metres")


def _decoded(var) -> np.ndarray:
    """Read a ``netCDF4`` variable applying CF mask + scale, fill/missing -> NaN.

    With CF decoding on (see :func:`_load_profile_snapshot`), ``var[:]`` returns a
    scaled, masked array whenever the variable carries ``_FillValue`` /
    ``missing_value`` or ``scale_factor`` / ``add_offset``.  We convert masked
    cells to NaN (``np.ma.filled``) so packed or sentinel-filled *float* data are
    decoded to physical values instead of being binned as raw counts / fill
    sentinels.  (2026-07-03 review, GPT-5.5 F2.)

    Exception — plain (non-packed) integer flag bitfields such as ``qc_drop_*``
    are read RAW, bypassing CF mask/scale.  netCDF4's auto-mask masks any cell
    equal to the type's *default* fill (255 for ``uint8``) even with no explicit
    ``_FillValue`` — but 255 is a legal bitfield value (all 8 flags set), and
    masking it would widen the array to float and defeat the uint OR-pool in
    :func:`_bin_snapshot` (a bitfield must never be averaged).  Reading these raw
    preserves the integer dtype and the exact pre-CF-decode values, so their
    binning is unchanged; only genuinely packed integers (which carry
    ``scale_factor`` / ``add_offset`` and decode to physical floats) fall through
    to the float path.  (2026-07-03 adversarial review of F2.)
    """
    attrs = var.ncattrs()
    packed = "scale_factor" in attrs or "add_offset" in attrs
    if var.dtype.kind in ("u", "i") and not packed:
        var.set_auto_maskandscale(False)  # per-var override of the dataset default
        return np.asarray(var[:])

    arr = var[:]
    # netCDF4 returns a MaskedArray under CF decoding even when nothing is
    # masked; only widen to float64+NaN when cells are actually filled.
    if np.ma.isMaskedArray(arr) and np.ma.count_masked(arr):
        return np.asarray(np.ma.filled(arr.astype(np.float64), np.nan))
    return np.asarray(arr)


# Data-variable attributes carried through binning to the combo. Binning
# otherwise drops all data-var attrs (they are recreated from the static schema
# at combo time), which would discard per-run provenance like the in-situ FP07
# calibration tag. Only this curated set survives, so the combo does not gain a
# flood of source attrs — schema-controlled keys (units/long_name/...) are
# unaffected. Extend when another provenance attr needs to reach the products.
#
# flag_meanings / flag_masks are the CF bitfield metadata written on the
# qc_drop_epsilon / qc_drop_chi flags (qc_gate.py); without them the combo's qc
# field is an attr-less integer whose bits cannot be decoded. combo's
# apply_schema only *adds* schema keys (it never clears existing attrs), so
# preserving them here carries them to the product. One caveat: make_combo's
# xr.concat uses the default combine_attrs="override" (per-variable attrs come
# from the FIRST binned file), so in the normal homogeneous case (every source
# QC'd identically) they survive, but a heterogeneous run whose first-sorted
# source lacks the flags would drop them combo-wide. (#104 U5-3.)
#
# stratification is the N2/dTdz provenance ("sort=...; dTdz_source=..."). With the
# same first-file caveat: a profile whose FP07 dT/dz fell back to the CT says so
# in its own file and in the run summary, not in the combo.
_PRESERVE_DATAVAR_ATTRS: frozenset[str] = frozenset(
    {
        "calibration",
        "flag_meanings",
        "flag_masks",
        "stratification",
        # stratification.sort_resolution on N2/dTdz and their standard errors;
        # stratification.significance on K_T/Gamma/K_rho (same first-file caveat).
        "sort_resolution",
        "significance",
        # why a standard error is NaN throughout (processing.mixing.sample_independence)
        "se_void",
        # what a standard error rests on for an interpolated (hotel) reference
        # (processing.mixing._real_sample_errors)
        "se_basis",
    }
)

# Global attributes of the per-profile inputs that say HOW a number was made
# and must therefore reach the binned and combo products (issue #284 review).
# Each is merged with _version_info.merged_input_attr: the inputs' common
# value, "mixed" when they disagree or only some carry it, nothing when none
# does.
#
# noise_subtraction: how the noise model was subtracted in the chi amplitude
# (chi.chi.NOISE_SUBTRACTION). Per-profile chi files carry it only when it is
# not "clipped", the estimator before the key existed, so a product WITHOUT the
# attribute -- made before the change, or with chi.noise_subtraction: clipped --
# is clipped, and "mixed" means signed and clipped inputs were aggregated.
MERGED_GLOBAL_ATTRS: tuple[str, ...] = ("noise_subtraction",)

# What a binning worker reads from each input's global attributes.
_INPUT_GLOBAL_ATTRS: tuple[str, ...] = (SOFTWARE_ATTR, INPUTS_ATTR, *MERGED_GLOBAL_ATTRS)


def _merge_input_attrs(input_attrs: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """The :data:`MERGED_GLOBAL_ATTRS` of an aggregate of *input_attrs*."""
    inputs = list(input_attrs)
    merged = {name: merged_input_attr(inputs, name) for name in MERGED_GLOBAL_ATTRS}
    return {name: value for name, value in merged.items() if value is not None}


# Variables whose per-bin contributing-window count (``<name>_n``) is ALWAYS
# written, with ``n_samples`` (all windows in the bin), not only under
# ``binning.diagnostics``: chi's spectral QC gates K_T and Gamma but not K_rho,
# so one bin's K_T and K_rho average different windows, and without the counts
# nothing in a binned product shows it (issue #284 H2).
#
# Only a product that carries one of these variables (a chi product with the
# mixing quantities) is affected. Any other product is as it was: no counts
# without ``binning.diagnostics``, and with it the same bare ``n_samples`` /
# ``<name>_n`` (no attributes) as before.
_ALWAYS_COUNT_VARS: tuple[str, ...] = ("K_T", "Gamma", "K_rho")
# n_samples carries netcdf_schema's long_name, the one the combo's CHI_SCHEMA
# applies, so the binned and combo products name it alike.
_COUNT_ATTRS: dict[str, dict] = {
    **{
        f"{v}_n": {"units": "1", "long_name": f"number of windows contributing to {v} in the bin"}
        for v in _ALWAYS_COUNT_VARS
    },
    "n_samples": {"units": "1", "long_name": N_SAMPLES_LONG_NAME},
}

#: How many profiles stand behind a variable that carries no standard-error
#: text, on a TIME-binned product: it has no profile dimension to count, and
#: pooling it with another product's text needs the number (combo).
SE_PROFILES_ATTR = "se_profiles"
#: The variables a standard-error text (``se_basis`` / ``se_void``) is put on.
SE_TEXT_VARS = frozenset({"N2", "N2_se", "dTdz", "dTdz_se"})
_SE_KEYS = frozenset({"se_basis", "se_void", SE_PROFILES_ATTR})


def pool_se_attrs(
    attrs: dict,
    per_input: list[dict],
    counts: list[int] | None = None,
    record_count: bool = False,
) -> None:
    """Set *attrs*' ``se_basis`` / ``se_void`` to the pool over *per_input*.

    *per_input* holds one variable's attributes in each profile (or binned
    file) the product pools, and *counts* how many profiles carrying it each
    input holds (None: one each). An input's own :data:`SE_PROFILES_ATTR`
    wins over its count. The first input's text would claim its own counts,
    or its own void, for the whole product
    (``processing.mixing.pool_se_basis``). Untouched when no input says
    anything, except that with *record_count* the number of profiles is then
    recorded as :data:`SE_PROFILES_ATTR` (and dropped wherever a text says it).
    """
    from odas_tpw.processing.mixing import pool_se_basis

    n_in = [1] * len(per_input) if counts is None else [int(c) for c in counts]
    n_in = [int(a.get(SE_PROFILES_ATTR, c)) for a, c in zip(per_input, n_in, strict=True)]
    bases = [str(a.get("se_basis", "")) for a in per_input]
    voids = [str(a.get("se_void", "")) for a in per_input]
    attrs.pop(SE_PROFILES_ATTR, None)
    if not any(bases) and not any(voids):
        if record_count:
            attrs[SE_PROFILES_ATTR] = sum(n_in)
        return
    basis, void = pool_se_basis(bases, voids, n_in)
    for key, text in (("se_basis", basis), ("se_void", void)):
        if text:
            attrs[key] = text
        else:
            attrs.pop(key, None)


def _profiles_carrying(var, dim: str | None) -> int:
    """How many profiles of *var* hold a value: slices along *dim* with a finite
    one, or 1/0 for a variable of one profile (no *dim*)."""
    finite = np.isfinite(np.asarray(var.values))
    if dim is None or dim not in var.dims:
        return int(finite.any())
    other = tuple(i for i, d in enumerate(var.dims) if d != dim)
    return int((finite.any(axis=other) if other else finite).sum())


def pool_se_attrs_dataset(
    out, datasets, count_dim: str | None = None, record_count: frozenset[str] = frozenset()
) -> None:
    """The same for every variable of a dataset concatenated from *datasets*.

    An input that carries no text stands for the profiles of it that hold a
    value (:func:`_profiles_carrying` along *count_dim*), as binning counts a
    profile only where its variable has one: then pooling pooled products
    gives the text of pooling their profiles at once. The variables named in
    *record_count* record their count where they carry no text.
    """
    for vname in out.data_vars:
        has = [ds[vname] for ds in datasets if vname in ds.data_vars]
        record = str(vname) in record_count
        # Counted only where a text or a recorded count needs it (the
        # stratification variables, all floats), not over every variable.
        if has and (record or any(_SE_KEYS & v.attrs.keys() for v in has)):
            pool_se_attrs(
                out[vname].attrs,
                [v.attrs for v in has],
                [_profiles_carrying(v, count_dim) for v in has],
                record_count=record,
            )


# Global attributes of the per-profile inputs carried onto the binned product
# (and from there the combo): the chi QC gate behind K_T / Gamma (#284 H2).
_PRESERVE_GLOBAL_ATTRS: tuple[str, ...] = (
    "chi_spectral_qc",
    "chi_spectral_qc_fom_limit",
    # The resolution criterion applied (var_resolved | k_max_ratio; 2026-12)
    # and the one limit that goes with it.
    "chi_spectral_qc_criterion",
    "chi_spectral_qc_var_resolved_min",
    "chi_spectral_qc_K_max_ratio_min",
    "chi_mixing_use_qc_fallback",
)


# The limits exist only where the QC ran: an input that says
# ``chi_spectral_qc = "false"`` legitimately carries none of them.
_QC_LIMIT_ATTRS: frozenset[str] = frozenset(
    {
        "chi_spectral_qc_fom_limit",
        "chi_spectral_qc_criterion",
        "chi_spectral_qc_var_resolved_min",
        "chi_spectral_qc_K_max_ratio_min",
    }
)
# Each resolution limit exists only under its own criterion: an input gated on
# the OTHER one legitimately does not carry it.
_QC_CRITERION_OF_LIMIT: dict[str, str] = {
    "chi_spectral_qc_var_resolved_min": "var_resolved",
    "chi_spectral_qc_K_max_ratio_min": "k_max_ratio",
}


def _with_implied_criterion(attrs: dict) -> dict:
    """*attrs* with the criterion a pre-2026-12 input implies made explicit.

    Before ``chi_spectral_qc_criterion`` existed the only resolution criterion
    was K_max_ratio, so an input that states a ``K_max_ratio_min`` and no
    criterion is ``k_max_ratio``: it says the same thing as a new input that
    spells it out, and must not turn an aggregate's criterion into ``mixed``.
    """
    if "chi_spectral_qc_criterion" in attrs or "chi_spectral_qc_K_max_ratio_min" not in attrs:
        return attrs
    return {**attrs, "chi_spectral_qc_criterion": "k_max_ratio"}


def _carries_mixing(names) -> bool:
    """Does an input with these variable names hold a gated mixing coefficient?"""
    return "K_T" in names or "Gamma" in names


def _merge_global_attrs(per_input: list[dict], carries_mixing: list[bool] | None = None) -> dict:
    """One value per :data:`_PRESERVE_GLOBAL_ATTRS` key over *per_input*, the
    preserved attributes of each contributing input (binning: per-profile
    files; combo: binned files).

    ``"mixed"`` when the inputs disagree, so a product never states one input's
    gate for all of them. An input WITHOUT the key disagrees with one that has
    it: saying nothing is not saying the same thing (a file written before the
    attributes existed was gated or not, and does not record which). The
    exceptions are the inputs with nothing to state:

    - a key no input carries is left out (a product with no chi in it gains
      nothing);
    - an input whose ``chi_spectral_qc`` is ``"false"`` has no limits and no
      criterion;
    - an input gated on one resolution criterion has no limit for the other
      (``chi_spectral_qc_var_resolved_min`` under ``k_max_ratio`` and the
      reverse), so an aggregate of both states ``chi_spectral_qc_criterion =
      "mixed"`` and each limit as it was applied where it applied;
    - an input from before the criterion attribute existed that states a
      ``K_max_ratio_min`` is ``k_max_ratio`` (:func:`_with_implied_criterion`);
    - an input with no K_T or Gamma (*carries_mixing* False for it; a profile
      whose mixing quantities could not be built) has no
      ``chi_mixing_use_qc_fallback``. Default: every input carries them.
    """
    if carries_mixing is None:
        carries_mixing = [True] * len(per_input)
    # Stated by some input itself? An aggregate of pre-2026-12 inputs alone
    # gains no criterion attribute (absent still means K_max_ratio).
    stated = {key for d in per_input for key in d}
    per_input = [_with_implied_criterion(d) for d in per_input]
    out: dict = {}
    for key in _PRESERVE_GLOBAL_ATTRS:
        vals = [d[key] for d in per_input if key in d]
        if not vals or key not in stated:
            continue
        silent = [
            d for d, has_mix in zip(per_input, carries_mixing)
            if key not in d
            and not (key in _QC_LIMIT_ATTRS and str(d.get("chi_spectral_qc")) == "false")
            and not (
                key in _QC_CRITERION_OF_LIMIT
                and str(d.get("chi_spectral_qc_criterion"))
                in (set(_QC_CRITERION_OF_LIMIT.values()) - {_QC_CRITERION_OF_LIMIT[key]})
            )
            and not (key == "chi_mixing_use_qc_fallback" and not has_mix)
        ]
        first = vals[0]
        agree = not silent and all(bool(v == first) for v in vals[1:])
        out[key] = first if agree else "mixed"
    return out


def neutralize_mixed_gate_flags(ds) -> None:
    """Make bit 2's name neutral on an aggregate of inputs gated differently.

    ``flag_meanings`` of ``chiQCFallbackReason`` and ``mixing_flag`` reach a
    binned or combo product from its FIRST input (:data:`_PRESERVE_DATAVAR_ATTRS`),
    and name that input's resolution criterion. Where the merged
    ``chi_spectral_qc_criterion`` or ``chi_spectral_qc`` is ``"mixed"`` that
    name is true of only some of the bins, so it becomes
    ``no_probe_with_resolution_criterion``; the per-profile files say which.
    Call after the merged global attributes are on *ds*.
    """
    from odas_tpw.processing.chi_combine import neutral_flag_meanings

    if "mixed" not in (
        str(ds.attrs.get("chi_spectral_qc_criterion")), str(ds.attrs.get("chi_spectral_qc"))
    ):
        return
    for name in ("chiQCFallbackReason", "mixing_flag"):
        if name in ds and "flag_meanings" in ds[name].attrs:
            ds[name].attrs["flag_meanings"] = neutral_flag_meanings(
                str(ds[name].attrs["flag_meanings"])
            )


#: Per-window METADATA of the diss and chi products, never binned (depth,
#: altitude or time) and so never in a combo: each window's own length in
#: samples and its spectral degrees of freedom (#284 M3). A bin mean of them
#: (658.3 samples, dof 4.07) describes no window, and their attributes do not
#: survive binning to say what they were.
NOT_BINNED: frozenset[str] = frozenset({"diss_length_window", "dof_spec_window"})


def _load_profile_snapshot(profile_file: Path) -> dict | None:
    """Read a profile NC once and return a snapshot for binning.

    Returned dict (or None when the file has no depth/P/P_mean variable):

    * ``depth`` — 1-D ndarray of the depth/P/P_mean coordinate
    * ``vars`` — ``{var_name: 1-D ndarray}`` for every numeric data var
      that aligns with depth
    * ``scalars`` — ``{lat|lon|stime|etime: float}`` (epoch seconds for time)
    * ``scalar_attrs`` — ``{name: attrs_dict}`` (units/calendar stripped — the
      combo's CF encoder re-emits them on write)
    * ``var_attrs`` — ``{var_name: attrs_dict}`` for the curated
      :data:`_PRESERVE_DATAVAR_ATTRS` carried through to the combo

    Implementation note: we open with raw ``netCDF4.Dataset`` rather
    than ``xr.open_dataset`` here.  xarray's per-open overhead
    (file-manager cache lookup, variable wrapping, dim/coord
    establishment) dominated the per-call cost and we don't need any
    of it — we read a fixed shape of float arrays plus four scalars.
    Time variables are filtered out via the CF ``units`` convention
    (' since ' substring).  CF mask + scale decoding is left ON (the
    ``netCDF4`` default): reads go through :func:`_decoded`, so
    ``_FillValue`` / ``missing_value`` cells become NaN and
    ``scale_factor`` / ``add_offset`` packing is applied.  This matches
    xarray's ``decode_cf=True`` path — external, packed, or
    partially-written files bin their physical values, not raw sentinels
    or packed integer counts.
    """
    import netCDF4 as nc

    from odas_tpw.perturb.atomic_io import retry_transient_io

    # The open is the single funnel for every profile READ in this module (scan
    # and compute both route through here), and it is where the SeaChest SMB
    # transient actually fires: both file-level failures in the 2026-09-23/24
    # three-analysis run raised here, in the binning scan, not on a write.
    ds = retry_transient_io(nc.Dataset, str(profile_file), "r", what=str(profile_file))
    try:
        ds.set_auto_maskandscale(True)  # CF decode; _decoded fills masked -> NaN

        depth_var = next((n for n in _DEPTH_CANDIDATES if n in ds.variables), None)
        if depth_var is None:
            return None
        depth = _decoded(ds.variables[depth_var])
        # The observation axis, by NAME. Matching on length alone binned any
        # 1-D variable that happened to be as long as the depth vector --
        # `calibration_coeff(coefficient)` of length 3 was averaged into depth
        # bins alongside `depth(time)` of length 3 (issue #180 F15).
        depth_dims = ds.variables[depth_var].dimensions
        obs_dim = depth_dims[0] if len(depth_dims) == 1 else None

        scalars: dict[str, float] = {}
        scalar_attrs: dict[str, dict] = {}
        bottom_units = "dbar"
        for sname in _SCALAR_NAMES:
            if sname not in ds.variables:
                continue
            sv = ds.variables[sname]
            if sv.shape != ():
                continue
            # Fill-safe: a masked/filled scalar becomes NaN rather than crashing
            # float() or reading a raw sentinel as a real lat/lon/time.
            scalars[sname] = float(np.ma.filled(np.ma.asarray(sv[()]), np.nan))
            if sname == "bottom_depth":
                # Kept beside the value: `scalar_attrs` drops units, and the
                # altitude conversion must know whether this is dbar or m.
                bottom_units = str(getattr(sv, "units", "dbar")).strip()
            scalar_attrs[sname] = {
                a: getattr(sv, a)
                for a in sv.ncattrs()
                if a not in ("units", "calendar")
            }

        # The bin coordinate must be depth in METERS. A true 'depth' variable is
        # already meters (TEOS-10, lat-aware) and used as-is; a pressure fallback
        # (dbar) is converted via gsw.z_from_p using the profile's own latitude
        # when present, else the mid-latitude default (see _DEFAULT_BIN_LATITUDE).
        if depth_var in ("P", "P_mean"):
            depth = _depth_from_pressure(depth, _bin_latitude(scalars))

        n_depth = len(depth)
        data: dict[str, np.ndarray] = {}
        var_attrs: dict[str, dict] = {}
        for vname, var in ds.variables.items():
            if vname == depth_var or vname in _SCALAR_NAMES or vname in NOT_BINNED:
                continue
            shape = var.shape
            if len(shape) != 1 or shape[0] != n_depth:
                continue
            # Same length is not the same axis (#180 F15). When the depth
            # variable is 1-D we know the observation dimension by name and
            # require it; a depth variable with no single dimension (shouldn't
            # happen for these products) falls back to the length test.
            if obs_dim is not None and var.dimensions[0] != obs_dim:
                continue
            # Skip CF coordinate variables (e.g. ``probe`` on the ``probe``
            # dim) — netCDF4 lists them alongside data vars, while xarray
            # promotes them to coords.  The previous xarray-based path
            # was filtering them implicitly via ``ds.data_vars``.
            if len(var.dimensions) == 1 and var.dimensions[0] == vname:
                continue
            # Skip time coordinate vars (t, t_slow) by CF units.
            try:
                units = var.getncattr("units")
            except (AttributeError, KeyError):
                units = ""
            if isinstance(units, str) and " since " in units:
                continue
            # Skip non-numeric variables (string-typed labels, etc.).
            if var.dtype.kind not in ("f", "i", "u"):
                continue
            data[str(vname)] = _decoded(var)
            preserved = {a: getattr(var, a) for a in var.ncattrs()
                         if a in _PRESERVE_DATAVAR_ATTRS}
            if preserved:
                var_attrs[str(vname)] = preserved
        # Which code wrote this input, for the aggregate's INPUTS_ATTR.
        provenance = {a: ds.getncattr(a) for a in _INPUT_GLOBAL_ATTRS if a in ds.ncattrs()}
        global_attrs = {a: ds.getncattr(a) for a in _PRESERVE_GLOBAL_ATTRS if a in ds.ncattrs()}
    finally:
        ds.close()

    return {
        "depth": depth,
        "vars": data,
        "scalars": scalars,
        "scalar_attrs": scalar_attrs,
        "bottom_depth_units": bottom_units,
        "var_attrs": var_attrs,
        "provenance": provenance,
        "global_attrs": global_attrs,
    }


def _bin_snapshot(snapshot: dict, bin_edges: np.ndarray, agg, diagnostics: bool) -> dict:
    """Bin a pre-loaded snapshot onto *bin_edges* — no file IO.

    Returns the same shape of dict that the previous ``_bin_one_profile``
    produced (``vars``, ``stds``, ``scalars``, ``scalar_attrs``).
    """
    out: dict = {
        "vars": {},
        "stds": {},
        "finite_counts": {},
        "counts": None,
        "scalars": snapshot["scalars"],
        "scalar_attrs": snapshot["scalar_attrs"],
        "var_attrs": snapshot.get("var_attrs", {}),
        "provenance": snapshot.get("provenance", {}),
        "global_attrs": snapshot.get("global_attrs", {}),
    }
    depth = snapshot["depth"]
    out["always_counts"] = {
        v: _bin_finite_counts(snapshot["vars"][v], depth, bin_edges)
        for v in _ALWAYS_COUNT_VARS
        if v in snapshot["vars"]
    }
    for vname, arr in snapshot["vars"].items():
        if arr.dtype.kind == "u":
            # QC flag bitfields (uint dtype): OR-pool, never average.
            out["vars"][vname] = _bin_or(arr, depth, bin_edges)
            if out["counts"] is None:
                _, counts = _bin_array(arr.astype(np.float64), depth, bin_edges, agg)
                out["counts"] = counts
            continue
        if vname.endswith("LnSigma"):
            # Standard deviations combine in quadrature: average the variances
            # (RMS of sigma), not the sigmas. Use np.nanmean explicitly, NOT
            # the dataset's `agg`: sqrt(mean(sigma^2)) is the RMS, but
            # sqrt(median(sigma^2)) is not -- under median binning that
            # square/root pair collapses to ~median(|sigma|) and silently
            # mis-states the combined log-uncertainty.
            binned_var, counts = _bin_array(
                arr.astype(np.float64) ** 2, depth, bin_edges, np.nanmean
            )
            out["vars"][vname] = np.sqrt(binned_var)
        else:
            binned, counts = _bin_array(arr, depth, bin_edges, agg)
            out["vars"][vname] = binned
        if out["counts"] is None:
            out["counts"] = counts
        if diagnostics:
            out["stds"][vname] = _bin_std(arr, depth, bin_edges)
            out["finite_counts"][vname] = _bin_finite_counts(arr, depth, bin_edges)
    return out


class MissingSeabedDatum(ValueError):
    """Raised when altitude binning is asked for but no seabed datum exists."""


def _coordinate_from_snapshot(snapshot: dict, coordinate: str) -> np.ndarray:
    """The coordinate to bin on: depth, or height above the seabed.

    ``altitude`` is NOT a relabelling of the depth axis. Within one SUNRISE
    leg the seabed moves from 21.5 to 34.5 m (p10-p90), so a fixed depth bin
    sits 12 m above the bed in one cast and 1 m above it in the next; binning
    in depth and converting afterwards averages across completely different
    heights and smears the boundary layer away. The conversion has to happen
    BEFORE the bin assignment, which is what this does.

    The datum is ``bottom_depth`` -- the DETECTED seabed, written per profile
    by the bottom stage before the ``bottom.height`` back-off. A file without
    it cannot be altitude-binned, and guessing from the deepest sample would
    be wrong by ``height`` plus the detector's own offset, so this refuses.

    ``bottom_depth`` is stored as a PRESSURE in dbar (it is detected on the
    pressure record), while the depth axis is in meters. The datum is
    therefore converted to meters here, with the same ``gsw.z_from_p`` and the
    same latitude as the depth axis, before the subtraction: height above the
    seabed = z(bottom_depth) - z(P). Subtracting meters from dbar (issue #284
    H4) put every window high by ~0.7% of the water depth: +0.13 m at 19 m,
    +0.7 m at 100 m. A datum whose units attribute says meters is used as is.
    """
    depth = np.asarray(snapshot["depth"], dtype=np.float64)
    if coordinate == "depth":
        return depth
    if coordinate != "altitude":
        raise ValueError(f"unknown binning coordinate {coordinate!r}")
    scalars = snapshot.get("scalars", {})
    if "bottom_depth" not in scalars:
        # The product predates the datum. Refuse rather than guess: the
        # deepest retained sample sits bottom.height above the seabed, not on
        # it, so a guess would be wrong by a fixed, invisible offset.
        raise MissingSeabedDatum(
            "altitude binning needs the per-profile `bottom_depth` scalar, "
            "which this file does not carry. Enable [bottom] and rebuild -- "
            "the datum is written at profile-extraction time and cannot be "
            "recovered afterwards."
        )
    bd = scalars["bottom_depth"]
    if bd is None or not np.isfinite(bd):
        # A real cast that never reached the seabed (too short to tell, or the
        # detector declined). It HAS no altitude, so it contributes nothing:
        # all-NaN falls outside every bin and the profile's column comes out
        # empty. Aborting the run instead would let one 3 m cast kill a
        # 78-file deployment.
        return np.full(np.shape(depth), np.nan, dtype=np.float64)
    units = str(snapshot.get("bottom_depth_units", "dbar")).strip().lower()
    if units in _BOTTOM_PRESSURE_UNITS:
        bd_m = float(_depth_from_pressure(float(bd), _bin_latitude(scalars)))
    elif units in _BOTTOM_DEPTH_UNITS:
        bd_m = float(bd)
    else:
        raise ValueError(
            f"altitude binning cannot use `bottom_depth` in units {units!r}: "
            "expected dbar (a pressure, converted to meters here) or m"
        )
    return bd_m - np.asarray(depth, dtype=np.float64)


def _bin_one_profile(
    profile_file: Path,
    bin_edges: np.ndarray,
    agg,
    diagnostics: bool,
    coordinate: str = "depth",
) -> dict:
    """Open + bin a single profile NetCDF onto *bin_edges*.

    Compatibility shim around :func:`_load_profile_snapshot` +
    :func:`_bin_snapshot` for callers that want the old "one open, one
    bin" behavior in a single function call.
    """
    snap = _load_profile_snapshot(profile_file)
    if snap is None:
        return {"vars": {}, "stds": {}, "scalars": {}, "scalar_attrs": {}, "var_attrs": {}}
    snap = dict(snap)
    snap["depth"] = _coordinate_from_snapshot(snap, coordinate)
    return _bin_snapshot(snap, bin_edges, agg, diagnostics)


# Top-level worker entrypoints — must be importable for spawn-style
# multiprocessing (macOS default).  The thin tuple signatures keep the
# Python pickle small: just file path + small numpy array + tiny config.


def _bin_scan_worker(
    profile_file: Path, coordinate: str = "depth"
) -> tuple[float, float] | None:
    """Worker: read just enough of the file to report the (min, max) coordinate."""
    snap = _load_profile_snapshot(profile_file)
    if snap is None:
        return None
    d = _coordinate_from_snapshot(snap, coordinate)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    return float(d.min()), float(d.max())


def _bin_compute_worker(args: tuple) -> dict:
    """Worker: load snapshot + bin onto pre-computed *bin_edges*."""
    profile_file, bin_edges, aggregation, diagnostics, coordinate = args
    return _bin_one_profile(
        profile_file, bin_edges, _get_agg_func(aggregation), diagnostics, coordinate
    )


def bin_by_depth(
    profile_files: list[Path],
    bin_width: float = 1.0,
    aggregation: str = "mean",
    diagnostics: bool = False,
    log_dir: Path | None = None,
    jobs: int = 1,
    coordinate: str = "depth",
) -> xr.Dataset:
    """Bin per-profile NetCDFs by depth into 2D (bin x profile).

    Parameters
    ----------
    profile_files : list of Path
        Paths to per-profile NetCDF files.
    bin_width : float
        Depth bin width [m].
    aggregation : str
        "mean" or "median".
    diagnostics : bool
        Include n_samples and, per variable, *_std and *_n per bin. A chi
        product with the mixing quantities carries n_samples, K_T_n, Gamma_n
        and K_rho_n whatever this is (``_ALWAYS_COUNT_VARS``).
    log_dir : Path, optional
        When supplied, the per-input-file binning loop is wrapped in
        :func:`~odas_tpw.perturb.logging_setup.stage_log` so each source
        file's records land in ``<log_dir>/<source_stem>.log`` (in
        addition to the worker/run logs).
    jobs : int, default 1
        When > 1, dispatch the per-profile depth scan and the per-profile
        load+bin onto a process pool of *jobs* workers. The two phases
        share one ``ProcessPoolExecutor`` so spawn-fork overhead is paid
        once.

    Returns
    -------
    xr.Dataset with dims (bin, profile).

    Notes
    -----
    Serial path (jobs <= 1): each file is read once into an in-memory
    snapshot, the global bin grid is computed from cached depths, then
    each snapshot is binned without further IO — single open per file.

    Parallel path (jobs > 1): workers each open their share of files
    twice (once for the scan, once for the bin); we accept that second
    open in exchange for shipping just (min,max) tuples through pickle
    in phase 1 instead of the full snapshot dicts.  For SN465-class
    workloads this is dominated by phase 2 (load + bin) which scales
    cleanly with worker count.
    """
    agg = _get_agg_func(aggregation)
    n_profiles = len(profile_files)

    # ---- Phase 1: scan depth ranges -------------------------------------
    scan = functools.partial(_bin_scan_worker, coordinate=coordinate)
    if jobs > 1 and n_profiles > 1:
        with ProcessPoolExecutor(max_workers=jobs) as exe:
            ranges = list(exe.map(scan, profile_files))
    else:
        ranges = [scan(f) for f in profile_files]

    g_min = np.inf
    g_max = -np.inf
    saw_any = False
    for r in ranges:
        if r is None:
            continue
        saw_any = True
        g_min = min(g_min, r[0])
        g_max = max(g_max, r[1])
    if not saw_any:
        return xr.Dataset()

    d_min = np.floor(g_min / bin_width) * bin_width
    d_max = np.ceil(g_max / bin_width) * bin_width
    # Defect fix: build edges from an integer bin count instead of
    # np.arange(d_min, d_max + bin_width, bin_width).  For non-binary-exact
    # bin_width (e.g. 0.7) np.arange's float accumulation can land the
    # penultimate edge just below the stop and emit a spurious extra trailing
    # bin past d_max, stealing the deepest boundary sample (round-then-arange).
    n_edges = round(float((d_max - d_min) / bin_width)) + 1
    bin_edges = d_min + np.arange(n_edges) * bin_width
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    n_bins = len(bin_centers)

    # ---- Phase 2: load + bin --------------------------------------------
    if jobs > 1 and n_profiles > 1:
        args_iter = (
            (f, bin_edges, aggregation, diagnostics, coordinate) for f in profile_files
        )
        with ProcessPoolExecutor(max_workers=jobs) as exe:
            results = list(exe.map(_bin_compute_worker, args_iter))
    else:
        results = [
            _bin_one_profile(f, bin_edges, agg, diagnostics, coordinate)
            for f in profile_files
        ]

    result_vars: dict = {}
    # Keyed off _SCALAR_NAMES, not a hand-written list: a scalar added there
    # (bottom_depth) would otherwise KeyError on the first profile carrying it.
    profile_scalars = {n: np.full(n_profiles, np.nan) for n in _SCALAR_NAMES}
    profile_scalar_attrs: dict[str, dict] = {}
    # Curated data-var attrs (e.g. the FP07 in-situ calibration tag) from the
    # first profile that carries them; concat keeps the first anyway.
    profile_var_attrs: dict[str, dict] = {}
    # ... except what a standard error rests on, which differs by profile:
    # pooled over all of them below (pool_se_attrs).
    se_attrs: dict[str, list[tuple[dict, int]]] = {}  # (attrs, profile column)

    for pi, (pfile, res) in enumerate(zip(profile_files, results)):
        with stage_log(log_dir, _source_stem(pfile)):
            if not res["vars"] and not res["scalars"]:
                continue
            for sname, val in res["scalars"].items():
                profile_scalars[sname][pi] = val
                if sname not in profile_scalar_attrs:
                    profile_scalar_attrs[sname] = res["scalar_attrs"].get(sname, {})
            for vname, binned in res["vars"].items():
                if vname not in profile_var_attrs and res.get("var_attrs", {}).get(vname):
                    profile_var_attrs[vname] = dict(res["var_attrs"][vname])
                se_attrs.setdefault(vname, []).append(
                    (res.get("var_attrs", {}).get(vname, {}), pi)
                )
                if vname not in result_vars:
                    result_vars[vname] = np.full((n_bins, n_profiles), np.nan)
                    if diagnostics:
                        result_vars[f"{vname}_std"] = np.full(
                            (n_bins, n_profiles), np.nan
                        )
                        result_vars[f"{vname}_n"] = np.full(
                            (n_bins, n_profiles), np.nan
                        )
                result_vars[vname][:, pi] = binned
            if diagnostics:
                for vname, std_arr in res["stds"].items():
                    result_vars[f"{vname}_std"][:, pi] = std_arr
                for vname, n_arr in res.get("finite_counts", {}).items():
                    key = f"{vname}_n"
                    if key in result_vars:
                        result_vars[key][:, pi] = n_arr

    # Contributing-window counts for the mixing coefficients, diagnostics or not
    # (_ALWAYS_COUNT_VARS). Same definition as the diagnostics' `<name>_n`.
    always_count = any(res.get("always_counts") for res in results)
    for pi, res in enumerate(results):
        for vname, n_arr in res.get("always_counts", {}).items():
            key = f"{vname}_n"
            if key not in result_vars:
                result_vars[key] = np.full((n_bins, n_profiles), np.nan)
            result_vars[key][:, pi] = n_arr
            profile_var_attrs[key] = dict(_COUNT_ATTRS[key])

    if diagnostics or always_count:
        counts = np.zeros((n_bins, n_profiles), dtype=float)
        for pi, res in enumerate(results):
            if res.get("counts") is not None:
                counts[:, pi] = res["counts"]
        result_vars["n_samples"] = counts
        if always_count:
            # Attributes only on a chi product's: a diagnostics-only n_samples
            # (profiles, diss) stays bare, as it was.
            profile_var_attrs["n_samples"] = dict(_COUNT_ATTRS["n_samples"])

    for vname, per_profile in se_attrs.items():
        if vname in profile_var_attrs:
            # A profile without a text counts where its column holds a value,
            # as the combo counts a binned file's columns.
            pool_se_attrs(
                profile_var_attrs[vname],
                [a for a, _ in per_profile],
                [int(np.isfinite(result_vars[vname][:, pi]).any()) for _, pi in per_profile],
            )

    data_vars: dict = {}
    for vname, arr in result_vars.items():
        attrs = profile_var_attrs.get(vname, {})
        data_vars[str(vname)] = (
            (["bin", "profile"], arr, attrs) if attrs else (["bin", "profile"], arr)
        )

    # Emit per-profile scalars as 1-D vars on the profile dim, only when at
    # least one profile actually carried them (preserves backward
    # compatibility with older per-profile NCs that lack lat/lon/stime/etime).
    for sname, sarr in profile_scalars.items():
        if np.any(np.isfinite(sarr)):
            data_vars[sname] = (["profile"], sarr, profile_scalar_attrs.get(sname, {}))

    ds_out = xr.Dataset(
        data_vars,
        coords={
            "bin": bin_centers,
            "profile": np.arange(n_profiles),
        },
    )
    # Name the vertical coordinate so a consumer cannot mistake one for the
    # other: they run in OPPOSITE directions (depth increases downward,
    # altitude upward) and a plot that inverts the wrong one is silently
    # upside down.
    ds_out["bin"].attrs.update(
        {
            "units": "m",
            "positive": "down" if coordinate == "depth" else "up",
            "long_name": (
                "depth bin center"
                if coordinate == "depth"
                else "height above seabed, bin center"
            ),
            "coordinate_kind": coordinate,
        }
    )
    if coordinate == "altitude":
        ds_out["bin"].attrs["comment"] = ALTITUDE_DATUM_COMMENT
    # Over the inputs that put something in the product, like the provenance.
    contributing = [res for res in results if res["vars"] or res["scalars"]]
    contributing_provenance = [res.get("provenance", {}) for res in contributing]
    ds_out.attrs[INPUTS_ATTR] = input_versions(contributing_provenance)
    ds_out.attrs.update(_merge_input_attrs(contributing_provenance))
    ds_out.attrs.update(
        _merge_global_attrs(
            [res.get("global_attrs", {}) for res in contributing],
            [_carries_mixing(res["vars"]) for res in contributing],
        )
    )
    neutralize_mixed_gate_flags(ds_out)
    return ds_out


# Names a per-profile product gives its time axis, in order of preference:
# profile files (t_slow before t_fast: the binned variables are the slow ones),
# a plain ``time`` variable, then the diss/chi layout (``t`` on dim ``time``).
_TIME_NAMES = ("t_slow", "t_fast", "time", "t")


#: Global attribute of a time-binned product: a JSON list of the per-profile
#: input files :func:`bin_by_time` could not place and left out. It travels
#: with the product, so a later run that finds the product up to date (and
#: bins nothing) can still say which inputs are not in it.
TIME_BIN_SKIPPED_ATTR = "time_bin_skipped_inputs"


def _binnable(var) -> bool:
    """True for a variable :func:`bin_by_time` would bin: 1-D and numeric."""
    return var.ndim == 1 and var.dtype.kind in ("f", "i", "u")


def _find_time_values(ds: xr.Dataset) -> np.ndarray | None:
    """The time axis of a per-profile product, or None when it has none.

    Candidates, in order of preference: a 1-D variable or coordinate named in
    :data:`_TIME_NAMES`, then every 1-D variable that xarray decoded from CF
    time units (``... since ...``), whatever it is called. The first candidate
    that some other binnable data variable shares (same dimension) wins: a
    file may carry more than one time-like variable, and the first one found
    need not be the axis its data sit on. When no candidate is shared the
    first is returned, and :func:`bin_by_time` reports the file as unplaceable.
    """
    names = [n for n in _TIME_NAMES if n in ds.variables and ds[n].ndim == 1]
    names += [
        str(n)
        for n, var in ds.variables.items()
        if n not in names and var.ndim == 1 and var.dtype.kind == "M"
    ]
    if not names:
        return None
    for name in names:
        dim = ds[name].dims[0]
        if any(
            str(v) != name and _binnable(ds[v]) and ds[v].dims[0] == dim for v in ds.data_vars
        ):
            return np.asarray(ds[name].values)
    return np.asarray(ds[names[0]].values)


def bin_by_time(
    profile_files: list[Path],
    bin_width: float = 1.0,
    aggregation: str = "mean",
    diagnostics: bool = False,
    log_dir: Path | None = None,
    skipped: list[str] | None = None,
) -> xr.Dataset:
    """Bin per-profile NetCDFs by time.

    Returns a concatenated dataset along a time dimension.

    See :func:`bin_by_depth` for the meaning of *log_dir*.

    The time axis of a file is found by :func:`_find_time_values`: perturb's
    profile files carry ``t_slow``/``t_fast``, its diss and chi files carry
    ``t`` on the dimension ``time`` (#284 M17: ``t`` was not looked for, so
    ``binning.method: time`` wrote no diss or chi product, silently). A file
    that cannot be placed --- no time coordinate, no finite time, or no
    variable on the time axis that was found --- is dropped with an ERROR-level
    log. Its name is appended to *skipped* when a list is given, so the caller
    can put it in the run summary, and the names are stored (a JSON list) in
    the result's :data:`TIME_BIN_SKIPPED_ATTR` attribute, so the product itself
    says which inputs are not in it.

    .. note::
       Unlike :func:`bin_by_depth`, the *diagnostics* outputs
       (``*_std`` / ``*_n`` / ``n_samples``) are not implemented for time
       binning; only the binned means are written.  A one-time warning is
       emitted when *diagnostics* is requested so the absence is not silent.
    """
    agg = _get_agg_func(aggregation)
    if diagnostics:
        # Time binning does not (yet) emit the per-bin std / finite-count /
        # n_samples diagnostics that the depth path does. Warn once rather than
        # silently honoring the flag with mean-only output (#40/#53).
        logger.warning(
            "bin_by_time: diagnostics outputs (*_std, *_n, n_samples) are not "
            "produced for time binning; only the binned means are written"
        )
    all_binned = []
    inputs: list[dict] = []  # the contributing files' provenance attributes
    dropped: list[str] = []  # inputs that could not be placed on a time axis

    def _drop(name: str) -> None:
        dropped.append(name)
        if skipped is not None:
            skipped.append(name)
    gate_attrs: list[dict] = []  # ... and their _PRESERVE_GLOBAL_ATTRS
    gate_mixing: list[bool] = []

    for f in profile_files:
        with stage_log(log_dir, _source_stem(f)):
            with xr.open_dataset(f) as ds:
                provenance = {a: ds.attrs[a] for a in _INPUT_GLOBAL_ATTRS if a in ds.attrs}
                file_gate = {a: ds.attrs[a] for a in _PRESERVE_GLOBAL_ATTRS if a in ds.attrs}
                # Use the time coordinate
                t_raw = _find_time_values(ds)
                if t_raw is None:
                    logger.error(
                        "bin_by_time: %s has no time coordinate (%s, or a 1-D "
                        "variable with CF time units); it is NOT in the binned output",
                        f.name,
                        "/".join(_TIME_NAMES),
                    )
                    _drop(f.name)
                    continue

                t = _time_to_seconds(t_raw)
                finite_t = np.isfinite(t)
                if not finite_t.any():
                    logger.error(
                        "bin_by_time: %s has no finite times; it is NOT in the "
                        "binned output",
                        f.name,
                    )
                    _drop(f.name)
                    continue
                t_min = float(np.nanmin(t[finite_t]))
                t_max = float(np.nanmax(t[finite_t]))
                # Integer-first edge count via CEIL (not round): avoids the
                # np.arange float-stop spurious trailing bin while still
                # guaranteeing the last edge >= t_max, so the final partial bin's
                # samples are never silently dropped (round() truncated the span
                # when its fractional part was < 0.5).
                n_edges = int(np.ceil((t_max - t_min) / bin_width)) + 1
                bin_edges = t_min + np.arange(n_edges) * bin_width
                if len(bin_edges) < 2:
                    bin_edges = np.array([t_min, t_min + bin_width])
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

                binned_data = {"time": bin_centers}
                # What each variable's standard errors rest on, pooled below
                # as in the depth path (a time-binned N2_se otherwise read as a
                # real sensor's, whatever its profile said).
                se_text = {
                    str(v): {k: ds[v].attrs[k] for k in ("se_basis", "se_void") if k in ds[v].attrs}
                    for v in ds.data_vars
                }
                for vname in ds.data_vars:
                    if str(vname) in NOT_BINNED:
                        continue  # per-window metadata: a mean of it means nothing
                    arr = ds[vname].values
                    if arr.ndim != 1 or len(arr) != len(t):
                        continue
                    if arr.dtype.kind == "M":  # skip datetime64 variables
                        continue
                    if arr.dtype.kind not in ("f", "i", "u"):
                        continue
                    # Match the depth-binning dispatch (_bin_snapshot): QC flag
                    # bitfields OR-pool, LnSigma combines in quadrature, the rest
                    # aggregate normally. Plain nanmean here would average flags
                    # into fractional garbage and underestimate the sigmas.
                    if arr.dtype.kind == "u":
                        binned_data[str(vname)] = _bin_or(arr, t, bin_edges)
                        continue
                    if str(vname).endswith("LnSigma"):
                        # Quadrature RMS requires the arithmetic mean of the
                        # variances regardless of the dataset's `agg` (median
                        # would break the sqrt(mean(sigma^2)) identity).
                        bvar, _ = _bin_array(
                            arr.astype(np.float64) ** 2, t, bin_edges, np.nanmean
                        )
                        binned_data[str(vname)] = np.sqrt(bvar)
                        continue
                    b, n_in_bin = _bin_array(arr, t, bin_edges, agg)
                    binned_data[str(vname)] = b
                    if str(vname) in _ALWAYS_COUNT_VARS:
                        # See _ALWAYS_COUNT_VARS: float, like the depth path's.
                        binned_data[f"{vname}_n"] = _bin_finite_counts(
                            arr, t, bin_edges
                        ).astype(float)
                        binned_data["n_samples"] = n_in_bin.astype(float)

            if len(binned_data) > 1:
                bds = xr.Dataset(
                    {
                        k: (["time"], v, {**_COUNT_ATTRS.get(k, {}), **se_text.get(k, {})})
                        for k, v in binned_data.items()
                        if k != "time"
                    },
                    coords={"time": binned_data["time"]},
                )
                all_binned.append(bds)
                inputs.append(provenance)
                gate_attrs.append(file_gate)
                gate_mixing.append(_carries_mixing(binned_data))
            else:
                # A time axis was found, but nothing sits on it: the file's
                # data are on another dimension (or it has none to bin). Until
                # #284 M17's follow-up this file left no trace at all.
                logger.error(
                    "bin_by_time: %s has a time axis of %d sample(s) but no numeric "
                    "variable of that length; it is NOT in the binned output",
                    f.name,
                    len(t),
                )
                _drop(f.name)

    if not all_binned:
        return xr.Dataset()
    out = xr.concat(all_binned, dim="time")
    # Each input is one profile; one without a value of a variable does not count.
    pool_se_attrs_dataset(out, all_binned, record_count=SE_TEXT_VARS)
    out.attrs[INPUTS_ATTR] = input_versions(inputs)
    if dropped:
        out.attrs[TIME_BIN_SKIPPED_ATTR] = json.dumps(dropped)
    out.attrs.update(_merge_input_attrs(inputs))
    out.attrs.update(_merge_global_attrs(gate_attrs, gate_mixing))
    neutralize_mixed_gate_flags(out)
    return out


def bin_diss(
    diss_files: list[Path],
    bin_width: float = 1.0,
    aggregation: str = "mean",
    method: str = "depth",
    diagnostics: bool = False,
    log_dir: Path | None = None,
    jobs: int = 1,
    skipped: list[str] | None = None,
) -> xr.Dataset:
    """Bin dissipation estimates by depth or time.

    Handles per-probe (e_1, e_2) and combined (epsilonMean) variables.
    *skipped* is :func:`bin_by_time`'s (time binning only).
    """
    if method not in VERTICAL_BIN_METHODS:
        return bin_by_time(
            diss_files, bin_width, aggregation, diagnostics, log_dir=log_dir, skipped=skipped
        )
    return bin_by_depth(
        diss_files,
        bin_width,
        aggregation,
        diagnostics,
        log_dir=log_dir,
        jobs=jobs,
        coordinate=coordinate_for_method(method),
    )


def bin_chi(
    chi_files: list[Path],
    bin_width: float = 1.0,
    aggregation: str = "mean",
    method: str = "depth",
    diagnostics: bool = False,
    log_dir: Path | None = None,
    jobs: int = 1,
    skipped: list[str] | None = None,
) -> xr.Dataset:
    """Bin chi estimates by depth or time (*skipped*: see :func:`bin_by_time`)."""
    if method not in VERTICAL_BIN_METHODS:
        return bin_by_time(
            chi_files, bin_width, aggregation, diagnostics, log_dir=log_dir, skipped=skipped
        )
    return bin_by_depth(
        chi_files,
        bin_width,
        aggregation,
        diagnostics,
        log_dir=log_dir,
        jobs=jobs,
        coordinate=coordinate_for_method(method),
    )
