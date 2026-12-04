# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Profile detection and extraction for vertical profilers.

Profile detection and smoothed fall-rate computation live in
:mod:`odas_tpw.scor160.profile` (instrument-independent).  This module
re-exports them for backward compatibility and adds RSI-specific I/O
(NetCDF extraction from PFile).
"""

import logging
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

if TYPE_CHECKING:
    from odas_tpw.rsi.p_file import PFile

from odas_tpw._version_info import provenance_attrs

# Re-export from scor160 — canonical implementations live there
from odas_tpw.scor160.profile import get_profiles, smooth_fall_rate

logger = logging.getLogger(__name__)

# Largest departure [s] of an L1 file's decimal-day time axis from the uniform
# grid n/fs it was written from that is still float64 rounding of the days:
# ~1e-10 s early in a year, ~1e-8 s at its end, against one fast sample of ~2 ms.
_GRID_SNAP_TOL_S = 1e-6

# Default longest slow-pressure gap [s] still treated as an isolated fill and
# linearly repaired. Longer non-finite spans are interpolated only so the
# fall-rate filter has a NaN-free array; profiles overlapping such a span are
# dropped rather than detected over fabricated pressure (audit / PR #79).
_MAX_REPAIR_GAP_S = 1.0

# The FAST FP07 channels are stored as float64 in a per-profile file; every
# other channel is float32 (issue #278). A float32 FP07 temperature near 25 C
# has a step of 1.9e-6 C. Differentiated, that white rounding noise rises as
# f^2 and passed the anti-aliased electronics noise above ~160 Hz in every chi
# spectrum computed from these files (55-79x the noise model at 240-250 Hz on a
# 512 Hz VMP), while chi straight from the .p, in float64, read 0.7-1.0. The
# L1 writer stores the same channels as float64 (fast "therm" as TEMP, any
# other as a supplementary variable; convert.p_to_L1), so a profile cut from an
# L1 file stays bit-identical to one cut from the .p.
# Elsewhere float32 is harmless: shear's rounding noise is <= ~1e-13 of its
# spectrum, and the piezo accelerometers are integer counts.
# "thermistor" is the alias the FP07 calibrations accept too (perturb/fp07_cal.py,
# fp07cal/series.py).
_FLOAT64_SENSOR_TYPES = frozenset({"therm", "thermistor"})


#: Attributes of the per-profile ``bottom_depth`` scalar. Despite its name it
#: is a PRESSURE: the seabed is detected on the pressure record and stored in
#: dbar. It therefore carries no CF depth ``standard_name`` (whose canonical
#: unit is m), and a consumer that wants a height must convert both terms to
#: meters first -- ``bottom_depth - depth`` mixes dbar and m and reads high by
#: ~0.7% of the water depth (issue #284 H4).
# Variable attribute of a merged (hotel) channel in a per-profile NetCDF: the
# profile-local indices (int32) of the samples that stand for a real source
# sample. Absent on an instrument's own channels, and where the profile holds
# no real sample of the channel.
HOTEL_MEASURED_ATTR = "hotel_measured_index"

BOTTOM_DEPTH_ATTRS: dict[str, str] = {
    "units": "dbar",
    "long_name": "sea pressure at the detected seabed for this profile",
    "comment": (
        "A pressure in dbar, not a depth in meters: the pressure-port reading "
        "where perturb's bottom stage detected the seabed, BEFORE the "
        "bottom.height back-off. Height above bottom = z(bottom_depth) - z(P), "
        "both converted to meters with the same latitude (gsw.z_from_p)."
    ),
}


def _storage_dtype(ch_name: str, dim: str, sensor_type: object) -> str:
    """NetCDF type of a channel in a per-profile file: "f8" or "f4" (#278).

    A fast channel is float64 when chi would read it as an FP07, by the names
    it reads them by (``T<n>_dT<n>``, else ``T<n>``; ``chi_io``, ``adapter``),
    whatever its stated ``sensor_type``, or when its type is ``therm`` (or
    ``thermistor``) whatever its name. The name has to win because chi selects
    on it, never on the type: Taiwan 2013's in-situ calibrated VMP files state
    ``poly`` for their FP07 channels, which a type-first rule left in float32.
    """
    if dim != "time_fast":
        return "f4"
    from odas_tpw.rsi.helpers import DT_PATTERN, T_PATTERN

    if T_PATTERN.match(ch_name) or DT_PATTERN.match(ch_name):
        return "f8"
    stype = "" if sensor_type is None else str(sensor_type).strip().lower()
    return "f8" if stype in _FLOAT64_SENSOR_TYPES else "f4"


# Backward-compatible alias (previously underscore-prefixed)
_smooth_fall_rate = smooth_fall_rate


# Backward-compatible alias — computed from VEHICLE_ATTRIBUTES
def _build_vehicle_tau() -> dict[str, float]:
    from odas_tpw.rsi.vehicle import VEHICLE_ATTRIBUTES

    return {k: v[1] for k, v in VEHICLE_ATTRIBUTES.items()}


_VEHICLE_TAU = _build_vehicle_tau()


@overload
def extract_profiles(
    source: "PFile | str | Path",
    output_dir: str | Path,
    profiles: list[tuple[int, int]] | None = ...,
    gps: Any = ...,
    return_scalars: Literal[False] = ...,
    output_stem: str | None = ...,
    max_repair_gap_s: float = ...,
    extra_attrs: dict[str, Any] | None = ...,
    **profile_kwargs: Any,
) -> list[Path]: ...


@overload
def extract_profiles(
    source: "PFile | str | Path",
    output_dir: str | Path,
    profiles: list[tuple[int, int]] | None = ...,
    gps: Any = ...,
    *,
    return_scalars: Literal[True],
    output_stem: str | None = ...,
    max_repair_gap_s: float = ...,
    extra_attrs: dict[str, Any] | None = ...,
    **profile_kwargs: Any,
) -> tuple[list[Path], list[dict[str, float]]]: ...


def extract_profiles(
    source: "PFile | str | Path",
    output_dir: str | Path,
    profiles: list[tuple[int, int]] | None = None,
    gps: Any = None,
    return_scalars: bool = False,
    output_stem: str | None = None,
    max_repair_gap_s: float = _MAX_REPAIR_GAP_S,
    extra_attrs: dict[str, Any] | None = None,
    bottom_depths: list[float] | None = None,
    profile_channel_attrs: list[Mapping[str, Mapping[str, str]]] | None = None,
    **profile_kwargs: Any,
) -> list[Path] | tuple[list[Path], list[dict[str, float]]]:
    """Extract profiles from a PFile or full-record NetCDF.

    Parameters
    ----------
    source : PFile, str, or Path
        A PFile object, path to .p file, or path to full-record .nc file. The
        profiles of an ATOMIX L1 file (``rsi-tpw nc``) carry the channels,
        names and attributes of profiles cut from its ``.p`` file.
    output_dir : Path
        Directory for per-profile NetCDF files.
    profiles : list of (start, end) tuples, optional
        Pre-computed profile bounds (slow-rate indices). If supplied, the
        internal call to :func:`get_profiles` is skipped — use this when
        the caller has already adjusted the bounds (e.g. via top-trim or
        bottom-crash detection).
    gps : GPSProvider, optional
        If supplied, lat/lon/stime/etime are written as scalar coordinate
        variables on each per-profile NetCDF for CF §9 profile featureType
        compliance.  ``gps`` must expose ``lat(t)`` and ``lon(t)`` taking a
        time array in *seconds since pf.start_time* (the same domain as
        ``pf.t_slow``).
    return_scalars : bool, default False
        When True, also return a list of dicts (parallel to paths) holding
        the per-profile scalar values written: ``{"lat", "lon", "stime",
        "etime"}`` (each missing if not written). The pipeline uses this
        to skip re-opening every profile NetCDF in the diss/chi steps.
    output_stem : str, optional
        Override the filename/global-title stem used for per-profile NetCDFs.
        When omitted, the source file stem is used.
    max_repair_gap_s : float, default 1.0
        Longest slow-pressure non-finite span [s] still treated as an
        isolated fill and linearly repaired. Longer gaps are interpolated
        only so the fall-rate filter has a NaN-free array; any profile
        overlapping such a fabricated span is dropped (relevant only to
        external/partial NetCDF inputs — raw ``.p`` pressure has no fills).
    extra_attrs : dict, optional
        Extra global attributes written to every per-profile NetCDF (after
        the source's own global attrs, so they win on collision). The
        perturb pipeline uses this for the speed provenance
        (``speed_method`` / ``speed_source``).
    profile_channel_attrs : list of dict, optional
        One entry per profile of *profiles*: ``{channel: {attribute: value}}``
        set on that profile's variables over the source's, "" removing one.
        perturb uses it for what a cast's own standard errors rest on
        (``se_basis`` / ``se_void``), which the file's attributes pool over all
        its casts.
    **profile_kwargs
        Detection keyword arguments (P_min, W_min, direction, vehicle,
        min_duration). ``vehicle`` (default: from the source) resolves
        ``direction="auto"`` and the fall-rate smoothing tau; a
        missing/None ``W_min`` resolves from the direction (0.3 dbar/s
        free-fall, 0.05 glide/horizontal). The remaining kwargs pass
        through to :func:`get_profiles`.

    Returns
    -------
    list of Path
        Paths to per-profile NetCDF files written.
    list of dict
        Only when ``return_scalars=True``: per-profile raw scalar values
        (lat/lon as float64, stime/etime as epoch seconds float64).
    """
    import netCDF4 as nc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = _load_source(source)
    stem = output_stem or data["stem"]
    fs_slow = data["fs_slow"]
    fs_fast = data["fs_fast"]
    # Defect (audit M2 downstream): a single NaN in slow pressure (e.g. a
    # _FillValue gap from a partial/external NetCDF) is smeared across the
    # whole fall rate by smooth_fall_rate (gradient + zero-phase filtfilt),
    # silently dropping every profile. Repair isolated NaNs before detection;
    # long_gap flags fabricated long spans whose profiles are dropped below.
    max_gap = max(1, round(max_repair_gap_s * fs_slow))
    P_slow, long_gap = _repair_nans(data["P"], "P_slow", stem, max_gap)
    ratio = round(fs_fast / fs_slow)
    start_epoch_s = data.get("start_epoch_s")

    # Resolve vehicle-dependent detection parameters BEFORE get_profiles:
    # "auto" direction and a None W_min are meaningless to get_profiles (it
    # would silently treat "auto" as "down"), and the fall-rate smoothing tau
    # is a vehicle attribute (ODAS default_vehicle_attributes.ini) — a VMP
    # keeps tau=1.5 bit-identically, a Slocum gets 3.0.
    from odas_tpw.rsi.vehicle import resolve_detection

    vehicle = profile_kwargs.pop("vehicle", None)
    if vehicle is None:
        vehicle = data.get("vehicle", "")
    direction, tau, W_min = resolve_detection(
        profile_kwargs.pop("direction", "auto"),
        vehicle,
        W_min=profile_kwargs.pop("W_min", None),
    )

    # Compute smoothed fall rate from slow pressure
    W = _smooth_fall_rate(P_slow, fs_slow, tau=tau)

    if profiles is None:
        logger.info(
            "%s: profile detection direction=%s W_min=%g dbar/s (vehicle=%r)",
            stem,
            direction,
            W_min,
            vehicle,
        )
        profiles = get_profiles(
            P_slow, W, fs_slow, W_min=W_min, direction=direction, **profile_kwargs
        )
    if profile_channel_attrs is not None and len(profile_channel_attrs) != len(profiles):
        raise ValueError(
            f"profile_channel_attrs has {len(profile_channel_attrs)} entries for "
            f"{len(profiles)} profiles"
        )
    if long_gap.any():
        # Drop profiles overlapping a fabricated long gap (their pressure /
        # boundaries are interpolated, not measured). Other casts survive, and
        # keep their own per-profile values (attributes, bottom depth).
        keep = [not long_gap[s : e + 1].any() for s, e in profiles]
        if profile_channel_attrs is not None:
            profile_channel_attrs = [
                a for a, k in zip(profile_channel_attrs, keep, strict=True) if k
            ]
        if bottom_depths is not None:
            # Not strict: a shorter list leaves the later profiles without one.
            bottom_depths = [b for b, k in zip(bottom_depths, keep, strict=False) if k]
        kept = [p for p, k in zip(profiles, keep, strict=True) if k]
        n_dropped = len(profiles) - len(kept)
        if n_dropped:
            logger.warning(
                "%s: dropped %d profile(s) overlapping a fabricated pressure gap",
                stem,
                n_dropped,
            )
        profiles = kept
    if not profiles:
        logger.warning(f"No profiles found in {stem}")
        return ([], []) if return_scalars else []

    # Lazy import: reaching perturb.atomic_io runs perturb/__init__ (config +
    # pipeline). Deferring it keeps that heavier perturb graph out of rsi at
    # module-load time (not a hard cycle — pipeline imports rsi.profile only
    # lazily — just a layering choice). Mirrors the netcdf_schema import below.
    from odas_tpw.perturb.atomic_io import tmp_sibling

    output_paths = []
    output_scalars: list[dict[str, float]] = []
    for pi, (s_slow, e_slow) in enumerate(profiles, 1):
        s_fast = s_slow * ratio
        # Clamp to the fast-axis length (matches _compute_epsilon): for a
        # full-record final profile (e_slow+1)*ratio can exceed len(t_fast) and
        # over-run the fast slices / size the time_fast dim too large.
        e_fast = min((e_slow + 1) * ratio, len(data["t_fast"]))
        s_slow_end = e_slow + 1

        prof_path = output_dir / f"{stem}_prof{pi:03d}.nc"

        # Write to a temp sibling and os.replace into place only after a clean
        # close, so a mid-write SMB/network drop on SeaChest never leaves a
        # readable partial *_profNNN.nc that the manifest then locks in on a
        # clean retry (identical source .p key -> skip). (#104 U5-2.)
        prof_tmp = tmp_sibling(prof_path)
        ds = nc.Dataset(str(prof_tmp), "w", format="NETCDF4")

        # Copy global attributes
        for attr in data["global_attrs"]:
            setattr(ds, attr, data["global_attrs"][attr])
        # Caller-supplied provenance (e.g. perturb's speed_method/speed_source)
        # wins over any same-named source attribute.
        if extra_attrs:
            for attr, value in extra_attrs.items():
                setattr(ds, attr, value)

        ds.Conventions = "CF-1.13, ACDD-1.3"
        ds.title = f"{stem} profile {pi}"
        ds.featureType = "profile"

        # Profile metadata
        ds.profile_number = pi
        ds.profile_start_index_slow = int(s_slow)
        ds.profile_end_index_slow = int(e_slow)
        ds.profile_P_start = float(P_slow[s_slow])
        ds.profile_P_end = float(P_slow[e_slow])
        ds.profile_duration_s = float((e_slow - s_slow) / fs_slow)
        ds.profile_mean_speed = float(np.mean(np.abs(W[s_slow:s_slow_end])))
        # Where this profile's first fast sample sits in its .p data record:
        # what record-locked shear removal needs, and what a profile cut out
        # of the file otherwise loses (time is no substitute: fs_fast is not
        # samples_per_record over the nominal record duration).
        framing = data.get("record_framing")
        if framing is not None:
            offset0, spr = framing
            ds.samples_per_record_fast = int(spr)
            ds.record_offset_fast = int((offset0 + s_fast) % spr)
        # Which code wrote this profile, after the source's own history.
        for key, val in provenance_attrs(
            f"profile {pi} extracted", getattr(ds, "history", None)
        ).items():
            ds.setncattr(key, val)

        # Per-profile scalar coordinate variables (CF §9 profile featureType).
        # Keep these on the slow-rate timeline; gps must be in seconds since
        # the file's start_time, matching ``data["t_slow"]`` semantics.
        t_prof_s = float(data["t_slow"][s_slow])
        t_end_s = float(data["t_slow"][e_slow])
        scalars: dict[str, float] = {}
        if start_epoch_s is not None:
            stime_epoch = start_epoch_s + t_prof_s
            etime_epoch = start_epoch_s + t_end_s
            stime_var = ds.createVariable("stime", "f8", ())
            stime_var[...] = stime_epoch
            stime_var.units = "seconds since 1970-01-01"
            stime_var.standard_name = "time"
            stime_var.long_name = "profile start time"
            stime_var.calendar = "standard"
            stime_var.units_metadata = "leap_seconds: utc"
            stime_var.axis = "T"

            etime_var = ds.createVariable("etime", "f8", ())
            etime_var[...] = etime_epoch
            etime_var.units = "seconds since 1970-01-01"
            etime_var.standard_name = "time"
            etime_var.long_name = "profile end time"
            etime_var.calendar = "standard"
            etime_var.units_metadata = "leap_seconds: utc"
            scalars["stime"] = stime_epoch
            scalars["etime"] = etime_epoch
        if gps is not None:
            # GPSProvider expects epoch seconds — t_prof_s is file-relative.
            t_query = np.array([t_prof_s + (start_epoch_s or 0.0)])
            lat_val = float(np.asarray(gps.lat(t_query))[0])
            lon_val = float(np.asarray(gps.lon(t_query))[0])
            lat_var = ds.createVariable("lat", "f8", ())
            lat_var[...] = lat_val
            lat_var.units = "degrees_north"
            lat_var.standard_name = "latitude"
            lat_var.long_name = "profile latitude"
            lat_var.axis = "Y"
            lon_var = ds.createVariable("lon", "f8", ())
            lon_var[...] = lon_val
            lon_var.units = "degrees_east"
            lon_var.standard_name = "longitude"
            lon_var.long_name = "profile longitude"
            lon_var.axis = "X"
            scalars["lat"] = lat_val
            scalars["lon"] = lon_val

        # Seabed datum for this profile, from the bottom stage. This is the
        # DETECTED seabed, NOT the trim point: the two differ by exactly
        # `bottom.height`, and `altitude` binning means height above the
        # seabed. NaN where no bottom was detected, so downstream can tell
        # "no seabed here" from "seabed at 0 m".
        if bottom_depths is not None and (pi - 1) < len(bottom_depths):
            bd_val = float(bottom_depths[pi - 1])
            bd_var = ds.createVariable("bottom_depth", "f8", ())
            bd_var[...] = bd_val
            for _k, _v in BOTTOM_DEPTH_ATTRS.items():
                bd_var.setncattr(_k, _v)
            scalars["bottom_depth"] = bd_val

        n_fast = e_fast - s_fast
        n_slow = s_slow_end - s_slow
        ds.createDimension("time_fast", n_fast)
        ds.createDimension("time_slow", n_slow)

        # Time variables
        t_fast_var = ds.createVariable("t_fast", "f8", ("time_fast",), zlib=True)
        t_fast_var[:] = data["t_fast"][s_fast:e_fast]
        t_fast_var.units = data.get("t_fast_units", "seconds")
        t_fast_var.long_name = "time (fast channels)"
        t_fast_var.standard_name = "time"
        t_fast_var.calendar = "standard"
        t_fast_var.units_metadata = "leap_seconds: utc"
        t_fast_var.axis = "T"

        t_slow_var = ds.createVariable("t_slow", "f8", ("time_slow",), zlib=True)
        t_slow_var[:] = data["t_slow"][s_slow:s_slow_end]
        t_slow_var.units = data.get("t_slow_units", "seconds")
        t_slow_var.long_name = "time (slow channels)"
        t_slow_var.standard_name = "time"
        t_slow_var.calendar = "standard"
        t_slow_var.units_metadata = "leap_seconds: utc"
        t_slow_var.axis = "T"

        # Channel data — RSI's INI emits unit strings like ``umol_L-1`` and
        # ``deg`` that UDUNITS won't parse; canonicalise via the schema.
        from odas_tpw.perturb.netcdf_schema import COMBO_SCHEMA, canonicalize_units

        own = profile_channel_attrs[pi - 1] if profile_channel_attrs is not None else {}
        for ch_name, ch_data, dim, attrs in data["channels"]:
            if own.get(ch_name):
                attrs = dict(attrs)  # shared by every profile of the file
                for k, v in own[ch_name].items():
                    if v:
                        attrs[k] = v
                    else:
                        attrs.pop(k, None)
            trimmed = ch_data[s_fast:e_fast] if dim == "time_fast" else ch_data[s_slow:s_slow_end]
            var_name = ch_name.replace(" ", "_")
            dtype = _storage_dtype(var_name, dim, attrs.get("sensor_type"))
            var = ds.createVariable(var_name, dtype, (dim,), zlib=True)
            var[:] = np.asarray(trimmed, dtype=np.float64 if dtype == "f8" else np.float32)
            schema_entry = COMBO_SCHEMA.get(var_name, {})
            for k, v in attrs.items():
                # netCDF4 forbids setting these reserved attrs after creation
                # (e.g. _FillValue must be passed to createVariable). An
                # external/CF/ATOMIX source that declares a _FillValue would
                # otherwise crash the per-profile write with AttributeError.
                # The data is already NaN-filled (see _nc_filled), so dropping
                # _FillValue here is lossless.
                if k in _UNSETTABLE_NC_ATTRS:
                    continue
                if k == "units":
                    v = canonicalize_units(str(v))
                setattr(var, k, v)
            # Layer the canonical schema attrs (long_name, standard_name,
            # units_metadata, …) on top — schema wins where it has an opinion.
            for k, v in schema_entry.items():
                if k != "nc_name":
                    setattr(var, k, v)
            # RDL bad-buffer dropouts on this channel, in PROFILE-LOCAL sample
            # indices, so the NC route masks epsilon/chi exactly as the direct
            # .p route does. Masks are already on the channel's written axis
            # (see _load_from_pfile), so they slice like the data.
            ch_mask = (data.get("bad_masks") or {}).get(ch_name)
            if ch_mask is not None:
                from odas_tpw.rsi.bad_buffer import encode_spans

                local = (
                    ch_mask[s_fast:e_fast]
                    if dim == "time_fast"
                    else ch_mask[s_slow:s_slow_end]
                )
                spans = encode_spans(local)
                if spans:
                    var.bad_buffer_spans = spans
            # Which samples of a merged (hotel) channel stand for a real source
            # sample, in PROFILE-LOCAL indices: the rest are interpolation, and
            # the window stratification's standard errors are propagated from
            # these (processing.mixing: T_measured). An attribute, like the
            # spans above, so no product averages a mask as if it were data.
            ch_meas = (data.get("hotel_measured") or {}).get(ch_name)
            if ch_meas is not None and len(ch_meas) == len(ch_data):
                local_meas = (
                    ch_meas[s_fast:e_fast]
                    if dim == "time_fast"
                    else ch_meas[s_slow:s_slow_end]
                )
                idx_meas = np.flatnonzero(local_meas)
                if idx_meas.size:
                    var.setncattr(HOTEL_MEASURED_ATTR, idx_meas.astype(np.int32))

        ds.fs_fast = float(fs_fast)
        ds.fs_slow = float(fs_slow)
        ds.close()
        # Publish atomically only after a complete close (U5-2): os.replace is
        # atomic within a filesystem, so prof_path never appears as a partial.
        # A mid-write crash leaves the hidden temp behind, but never a readable
        # partial product that the bin/combo manifest would lock in.
        os.replace(str(prof_tmp), str(prof_path))
        output_paths.append(prof_path)
        output_scalars.append(scalars)
        logger.info(
            f"Profile {pi}: P={P_slow[s_slow]:.1f}–{P_slow[e_slow]:.1f} dbar, "  # noqa: RUF001
            f"{(e_slow - s_slow) / fs_slow:.1f} s -> {prof_path.name}"
        )

    if return_scalars:
        return output_paths, output_scalars
    return output_paths


def _load_source(source: "PFile | str | Path") -> dict[str, Any]:
    """Load data from PFile, .p path, or .nc path into a common dict."""
    from odas_tpw.rsi.p_file import PFile

    if isinstance(source, PFile):
        return _load_from_pfile(source)

    source = Path(source)
    if source.suffix.lower() == ".p":
        return _load_from_pfile(PFile(source))
    elif source.suffix.lower() == ".nc":
        return _load_from_nc(source)
    else:
        raise ValueError(f"Unsupported file type: {source.suffix}")


def _channel_attrs(
    ch_name: str,
    dim: str,
    info: Mapping[str, Any],
    config: dict[str, Any] | None,
    channel_info: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """A channel's variable attributes in a per-profile NetCDF.

    *info* is its ``PFile.channel_info`` entry (or the same shape, from
    :func:`~odas_tpw.rsi.convert.l1_native_channels`), *config* the parsed
    instrument configuration, or None when the source embeds none: then no
    FP07 coefficients are written, and chi falls back to its defaults with a
    warning rather than reading defaults as coefficients. *channel_info* is
    the whole ``PFile.channel_info``, where perturb's in-situ FP07 fit records
    each fitted bead's coefficients on its base channel (#245).
    """
    # Lazy imports: chi_io pulls xarray; helpers is only needed for the
    # channel-name patterns. Keeps profile.py light at module-load time.
    from odas_tpw.rsi.chi_io import (
        _DEFAULT_DIFF_GAIN,
        BEAD_COEFFS_SOURCE_ATTR,
        _bead_coeffs_source,
        _bead_fit,
        _extract_therm_cal,
        _therm_gradient_config,
    )
    from odas_tpw.rsi.helpers import DT_PATTERN, T_PATTERN

    # Honor a richer long_name/comment when the producer supplied one
    # (e.g. injected derived channels like N2/dTdz); otherwise fall back to
    # the bare channel name. The canonical schema still wins where it has an
    # opinion for known variables.
    attrs: dict[str, Any] = {
        "units": info["units"],
        "sensor_type": info["type"],
        "long_name": info.get("long_name", ch_name),
    }
    if info.get("comment"):
        attrs["comment"] = info["comment"]
    # Provenance (e.g. the in-situ FP07 calibration tag). Not a schema key,
    # so it survives apply_schema; binning carries it to the combo.
    if info.get("calibration"):
        attrs["calibration"] = info["calibration"]
    # Background-stratification provenance (sort; dT/dz source) on N2/dTdz.
    if info.get("stratification"):
        attrs["stratification"] = info["stratification"]
    if info.get("sort_resolution"):
        attrs["sort_resolution"] = info["sort_resolution"]
    if info.get("se_void"):
        attrs["se_void"] = info["se_void"]
    if info.get("se_basis"):
        attrs["se_basis"] = info["se_basis"]
    # Hotel merge gap limit [s] (perturb hotel.max_gap), so downstream
    # interp-fills of a merged channel can honour the same gate.
    if info.get("hotel_max_gap") is not None:
        attrs["hotel_max_gap"] = float(info["hotel_max_gap"])
    if config is None:
        return attrs
    # FP07 coefficients for the chi path (#131 m8): embed diff_gain plus
    # exactly _extract_therm_cal's output for the base thermistor (including
    # 'b' — noise_thermchannel's eta consumes it) as float attrs on each
    # pre-emphasized gradient channel, so chi computed from a per-profile
    # NetCDF uses the instrument's real coefficients instead of generic
    # defaults (SN479: diff_gain=0.912, b=0.99861 vs the 0.94/1.0 fallbacks).
    # e_b, b, gain and adc_* describe the electronics and are the embedded
    # config's. T_0/beta_1/beta_2 are the bead's R(T), with which the noise
    # model converts counts to kelvin, so they must be what the channel's DATA
    # were converted with: perturb's in-situ fit where it fitted the bead
    # (recorded in channel_info, named by BEAD_COEFFS_SOURCE_ATTR, with beta_3
    # for an order-3 fit), the embedded config's otherwise (#245).
    if dim == "time_fast" and DT_PATTERN.match(ch_name):
        diff_gain, therm_cal = _therm_gradient_config(config, ch_name, channel_info)
        attrs["diff_gain"] = diff_gain
        attrs.update(therm_cal)
        source = _bead_coeffs_source(channel_info, ch_name)
        if source:
            attrs[BEAD_COEFFS_SOURCE_ATTR] = source
    elif dim == "time_fast" and T_PATTERN.match(ch_name):
        # Plain fast T channel (no pre-emphasis): mirror the chi_io .p
        # branch's first-difference fallback exactly — diff_gain fixed at
        # the generic default, calibration from the channel's OWN config
        # section — so an instrument with no T*_dT* channels round-trips
        # through the per-profile NetCDF without a spurious "predates
        # their introduction" warning (W5-ii review F1).
        ch_cfg: dict = next(
            (ch for ch in config["channels"] if ch.get("name") == ch_name),
            {},
        )
        attrs["diff_gain"] = _DEFAULT_DIFF_GAIN
        attrs.update(_extract_therm_cal(ch_cfg, _bead_fit(channel_info, ch_name)))
        source = _bead_coeffs_source(channel_info, ch_name)
        if source:
            attrs[BEAD_COEFFS_SOURCE_ATTR] = source
    return attrs


def _hotel_measured(pf: Any) -> dict[str, np.ndarray]:
    """``pf.hotel_measured`` (perturb's hotel merge), or {} for a plain PFile."""
    masks = getattr(pf, "hotel_measured", None)
    return dict(masks) if isinstance(masks, dict) else {}


def _load_from_pfile(pf: "PFile") -> dict[str, Any]:
    """Extract data dict from a PFile."""
    from odas_tpw.rsi.p_file import instrument_sn

    channels = []
    for ch_name, ch_data in pf.channels.items():
        dim = "time_fast" if pf.is_fast(ch_name) else "time_slow"
        attrs = _channel_attrs(
            ch_name, dim, pf.channel_info[ch_name], pf.config, pf.channel_info
        )
        channels.append((ch_name, ch_data, dim, attrs))

    global_attrs = {
        "Conventions": "CF-1.13, ACDD-1.3",
        "instrument_model": pf.config["instrument_info"].get("model", ""),
        "instrument_sn": instrument_sn(pf.config["instrument_info"]),
        "platform_type": pf.config["instrument_info"].get("vehicle", ""),
        "operator": pf.config["cruise_info"].get("operator", ""),
        "project": pf.config["cruise_info"].get("project", ""),
        "start_time": pf.start_time.isoformat(),
        "source_file": pf.filepath.name,
    }
    if hasattr(pf, "config_str"):
        global_attrs["configuration_string"] = pf.config_str
    # v1->v6 translation provenance (issue #141): the complete key set rides
    # on every per-profile file so the NC->epsilon/chi route publishes the
    # same audit trail (setup md5, sens source) as the direct .p route.
    for key, val in (getattr(pf, "v1_provenance", None) or {}).items():
        global_attrs[key] = str(val)

    # RDL bad-buffer dropouts, on each channel's OWN written axis, so the
    # per-profile writer can slice them exactly like the data.
    from odas_tpw.rsi.bad_buffer import channel_masks

    bad_masks = channel_masks(pf)

    spr = getattr(pf, "samples_per_record", None)
    return {
        "P": pf.channels["P"],
        "fs_fast": pf.fs_fast,
        "fs_slow": pf.fs_slow,
        "t_fast": pf.t_fast,
        "t_slow": pf.t_slow,
        "record_framing": (0, int(spr)) if isinstance(spr, (int, np.integer)) else None,
        "bad_masks": bad_masks,
        "hotel_measured": _hotel_measured(pf),
        "t_fast_units": f"seconds since {pf.start_time.isoformat()}",
        "t_slow_units": f"seconds since {pf.start_time.isoformat()}",
        "start_epoch_s": pf.start_time.timestamp(),
        "channels": channels,
        "global_attrs": global_attrs,
        "stem": pf.filepath.stem,
        "vehicle": pf.config["instrument_info"].get("vehicle", "").lower(),
    }


# netCDF4 reserved attributes that cannot be set with setattr after a variable
# is created (they must go through createVariable or are managed internally).
_UNSETTABLE_NC_ATTRS = frozenset(
    {"_FillValue", "_Netcdf4Coordinates", "_Netcdf4Dimid", "_Unsigned", "_ChunkSizes"}
)


def _nc_filled(var) -> np.ndarray:
    """Read a NetCDF variable as float64 with masked/_FillValue entries -> NaN.

    netCDF4 returns a *masked* array whenever a variable carries a ``_FillValue``
    or has unwritten elements. The previous ``var[:].data`` exposed the raw fill
    buffer (~9.97e36) instead of NaN, which silently poisoned pressure and
    fall-rate (a single fill produced a ~4.5e35 dbar/s spike that truncated the
    rest of the cast) and leaked into every channel. ``np.ma.filled`` converts
    masked entries to NaN and is a no-op on an already-unmasked ndarray, so this
    is correct for both the package's own fully-written files and external /
    partial (CF/ATOMIX) files that declare a ``_FillValue``.
    """
    return np.asarray(np.ma.filled(var[:].astype(np.float64), np.nan))


def _repair_nans(
    x: np.ndarray, name: str, stem: str, max_gap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaNs (e.g. _FillValue gaps) over the sample index.

    Defect (audit M2 downstream): ``_nc_filled`` correctly turns a masked
    ``_FillValue`` into NaN, but a single NaN in the slow pressure is then
    smeared across the *entire* fall rate by ``smooth_fall_rate`` (gradient
    poisons two neighbors, zero-phase filtfilt poisons all samples), so a
    lone mid-cast fill silently drops every profile in the file. Repairing
    isolated NaNs by linear interpolation keeps the rest of the cast usable;
    a warning makes a poisoned/partial cast visible rather than silently lost.

    Every gap is interpolated so the fall-rate filter sees a NaN-free array,
    but a contiguous non-finite run longer than ``max_gap`` samples is
    *fabricated*, not repaired: linear interpolation across many missing
    samples invents pressure that must not define a profile (PR #79 review).
    The returned boolean mask flags those long-gap samples so the caller can
    drop any profile overlapping them.

    Returns ``(repaired, long_gap_mask)``.
    """
    long_gap = np.zeros(x.size, dtype=bool)
    bad = ~np.isfinite(x)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return x, long_gap
    good = ~bad
    if good.sum() < 2:
        # Not enough finite samples to interpolate; leave as-is and warn loudly.
        logger.warning(
            "%s: %s has %d/%d non-finite samples; cannot repair", stem, name, n_bad, x.size
        )
        return x, long_gap
    # Flag contiguous non-finite runs longer than max_gap. Padding with a finite
    # sentinel at both ends turns run starts into +1 and ends into -1 in the diff.
    d = np.diff(np.concatenate(([0], bad.astype(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)  # exclusive
    n_long = 0
    for s, e in zip(starts, ends):
        if (e - s) > max_gap:
            long_gap[s:e] = True
            n_long += 1
    idx = np.arange(x.size, dtype=np.float64)
    repaired = x.copy()
    # np.interp clamps to the finite endpoints, so leading/trailing NaNs are
    # held flat rather than re-introducing NaN.
    repaired[bad] = np.interp(idx[bad], idx[good], x[good])
    if n_long:
        logger.warning(
            "%s: %s has %d non-finite span(s) longer than %d samples; interpolated for "
            "fall-rate only, profiles overlapping them will be dropped",
            stem,
            name,
            n_long,
            max_gap,
        )
    logger.warning("%s: interpolated %d/%d non-finite samples in %s", stem, n_bad, x.size, name)
    return repaired, long_gap


def _load_from_nc(nc_path: Path) -> dict[str, Any]:
    """Extract data dict from a full-record NetCDF file.

    An ATOMIX L1 file (``rsi-tpw nc``) gives the channels a ``.p`` file gives,
    by :func:`~odas_tpw.rsi.convert.l1_native_channels`, on the exact sample
    grid and with the same time anchor; any other layout gives its 1-D
    variables as they are named.
    """
    import netCDF4 as nc

    # Defect (audit io-hazard): the Dataset must be closed on every exit path,
    # not just the success path — the ValueError/AttributeError raises below
    # would otherwise leak the open file handle (and its lock).
    ds = nc.Dataset(str(nc_path), "r")
    stem = Path(nc_path).stem
    try:
        # Read global attributes
        global_attrs = {}
        for attr in ds.ncattrs():
            if attr != "configuration_string":
                global_attrs[attr] = getattr(ds, attr)
        if "configuration_string" in ds.ncattrs():
            global_attrs["configuration_string"] = ds.configuration_string

        # Attributes may be on root or in L1_converted group
        def _get_nc_attr(name: str, default=None):
            for src in [ds]:
                if name in {a for a in src.ncattrs()}:
                    return src.getncattr(name)
            if "L1_converted" in ds.groups:
                g = ds.groups["L1_converted"]
                if name in {a for a in g.ncattrs()}:
                    return g.getncattr(name)
            if default is not None:
                return default
            raise AttributeError(f"Attribute {name!r} not found in NetCDF file")

        fs_fast = float(_get_nc_attr("fs_fast"))
        fs_slow = float(_get_nc_attr("fs_slow"))

        # Time vectors may be at root or inside L1_converted group
        if "t_fast" in ds.variables:
            t_fast = _nc_filled(ds.variables["t_fast"])
            t_slow = _nc_filled(ds.variables["t_slow"])
        elif "L1_converted" in ds.groups:
            g = ds.groups["L1_converted"]
            # L1_converted uses TIME/TIME_SLOW dimension names
            t_fast = _nc_filled(g.variables["TIME"])
            t_slow = _nc_filled(g.variables["TIME_SLOW"])
        else:
            raise ValueError("No time variables found in NetCDF file")
        # Determine time units
        if "t_fast" in ds.variables:
            t_fast_units = (
                ds.variables["t_fast"].units
                if hasattr(ds.variables["t_fast"], "units")
                else "seconds"
            )
            t_slow_units = (
                ds.variables["t_slow"].units
                if hasattr(ds.variables["t_slow"], "units")
                else "seconds"
            )
        elif "L1_converted" in ds.groups:
            g = ds.groups["L1_converted"]
            t_fast_units = (
                g.variables["TIME"].units if hasattr(g.variables["TIME"], "units") else "days"
            )
            t_slow_units = (
                g.variables["TIME_SLOW"].units
                if hasattr(g.variables["TIME_SLOW"], "units")
                else "days"
            )
        else:
            t_fast_units = "seconds"
            t_slow_units = "seconds"

        # Pressure — need slow-rate pressure for profile detection
        if "P" in ds.variables:
            P = _nc_filled(ds.variables["P"])
        elif "L1_converted" in ds.groups:
            g = ds.groups["L1_converted"]
            if "PRES_SLOW" in g.variables:
                P = _nc_filled(g.variables["PRES_SLOW"])
            elif "PRES" in g.variables:
                P = _nc_filled(g.variables["PRES"])
            else:
                raise ValueError("No pressure variable found in NetCDF file")
        else:
            raise ValueError("No pressure variable found in NetCDF file")

        # If time is in days, convert to seconds for consistency
        time_origin = None
        if "day" in t_fast_units.lower():
            # nanmin reference (not [0]): a _FillValue->NaN at index 0 of the TIME
            # axis would otherwise poison the whole converted vector.
            time_origin = (t_fast_units, float(np.nanmin(t_fast)))
            t_fast = (t_fast - np.nanmin(t_fast)) * 86400.0
            t_slow = (t_slow - np.nanmin(t_slow)) * 86400.0
            t_fast_units = "seconds"
            t_slow_units = "seconds"

        channels = []
        start_epoch_s = None
        bad_masks: dict[str, np.ndarray] = {}
        if "t_fast" not in ds.variables and "L1_converted" in ds.groups:
            # An ATOMIX L1 file (rsi-tpw nc): its channels are restored under
            # their native names, so profiles cut from it carry what profiles
            # cut from the .p do (#235).
            from odas_tpw.rsi.convert import l1_native_channels
            from odas_tpw.rsi.p_file import parse_config

            config_str = global_attrs.get("configuration_string")
            config = parse_config(config_str) if isinstance(config_str, str) else None
            if config is not None:
                # The .p route's name for the model (the L1 file calls it source).
                model = config["instrument_info"].get("model", "")
                global_attrs.setdefault("instrument_model", model)
            # p_to_L1 wrote TIME as decimal days of the uniform grid n/fs; the
            # exact grid is what PFile, and the speed SHEAR was divided by, use.
            t_fast = _snap_to_grid(t_fast, fs_fast)
            t_slow = _snap_to_grid(t_slow, fs_slow)
            anchor = _l1_time_anchor(time_origin, global_attrs.get("start_time"), stem)
            if anchor is not None:
                t_fast_units = t_slow_units = f"seconds since {anchor[0]}"
                start_epoch_s = anchor[1]
            group = ds.groups["L1_converted"]
            restored = l1_native_channels(
                group,
                config,
                t_fast,
                t_slow,
                fs_fast,
                fs_slow,
                context=stem,
                software_version=global_attrs.get("software_version"),
            )
            for name, (data, fast, info) in restored.items():
                dim = "time_fast" if fast else "time_slow"
                channels.append((name, data, dim, _channel_attrs(name, dim, info, config)))
            bad_masks = _l1_bad_masks(group, restored, nc_path, global_attrs)
        else:
            # Channels — scan both root and L1_converted group
            _seen = set()

            def _scan_vars(source, time_dim_fast, time_dim_slow):
                for vname in source.variables:
                    if vname in _seen or vname in ("t_fast", "t_slow", "TIME", "TIME_SLOW"):
                        continue
                    var = source.variables[vname]
                    dims = var.dimensions
                    if len(dims) != 1:
                        continue
                    dim = dims[0]
                    if dim == time_dim_fast:
                        mapped_dim = "time_fast"
                    elif dim == time_dim_slow:
                        mapped_dim = "time_slow"
                    else:
                        continue
                    attrs = {}
                    for a in var.ncattrs():
                        attrs[a] = getattr(var, a)
                    channels.append((vname, _nc_filled(var), mapped_dim, attrs))
                    _seen.add(vname)

            # Scan root-level variables (old format)
            _scan_vars(ds, "time_fast", "time_slow")
            # Scan L1_converted group (new ATOMIX format)
            if "L1_converted" in ds.groups:
                _scan_vars(ds.groups["L1_converted"], "TIME", "TIME_SLOW")
    finally:
        ds.close()

    # Vehicle: explicit vehicle attr, then platform_type (what p_to_L1
    # writes), then a model-string heuristic — shared with the eps/chi NC
    # loader so both resolve the same vehicle for the same file.
    from odas_tpw.rsi.vehicle import vehicle_from_nc_attrs

    vehicle = vehicle_from_nc_attrs(global_attrs)

    # A source written by extract_profiles carries its record framing. Taken
    # out of the attrs copied to each profile, which gets its own offset.
    record_framing = None
    if "samples_per_record_fast" in global_attrs and "record_offset_fast" in global_attrs:
        record_framing = (
            int(global_attrs.pop("record_offset_fast")),
            int(global_attrs.pop("samples_per_record_fast")),
        )

    return {
        "P": P.astype(np.float64),
        "fs_fast": fs_fast,
        "fs_slow": fs_slow,
        "t_fast": t_fast,
        "t_slow": t_slow,
        "t_fast_units": t_fast_units,
        "t_slow_units": t_slow_units,
        "start_epoch_s": start_epoch_s,
        "record_framing": record_framing,
        "bad_masks": bad_masks,
        "channels": channels,
        "global_attrs": global_attrs,
        "stem": stem,
        "vehicle": vehicle,
    }


def _l1_bad_masks(
    group: Any,
    restored: Mapping[str, tuple[np.ndarray, bool, dict[str, Any]]],
    nc_path: Path,
    global_attrs: dict[str, Any],
) -> dict[str, np.ndarray]:
    """The RDL bad-buffer masks an L1 file records, per restored channel.

    A file written before p_to_L1 recorded them cannot say whether its source
    had any: its profiles get :data:`~odas_tpw.rsi.bad_buffer.UNKNOWN_ATTR`
    (added to *global_attrs*), which turns epsilon's and chi's bad-buffer
    fractions to NaN, never the 0 that would read as clean.
    """
    from odas_tpw.rsi.bad_buffer import (
        L1_SPANS_ATTR,
        UNKNOWN_ATTR,
        decode_channel_spans,
        decode_spans,
    )

    if L1_SPANS_ATTR not in group.ncattrs():
        note = (
            f"{nc_path.name} was written by an rsi-tpw nc that did not record RDL "
            "bad-buffer spans, so any dropouts in its source are unmasked and "
            "bad_buffer_fraction is unknown (NaN)"
        )
        logger.warning("%s; re-run rsi-tpw nc on the .p file to record them", note)
        global_attrs[UNKNOWN_ATTR] = note
        return {}
    masks: dict[str, np.ndarray] = {}
    for name, spans in decode_channel_spans(group.getncattr(L1_SPANS_ATTR)).items():
        if name in restored:
            mask = decode_spans(spans, len(restored[name][0]))
            if mask.any():
                masks[name] = mask
        else:
            logger.warning(
                "%s: bad-buffer spans of %s are recorded but the channel is not "
                "restored; its dropouts are unmasked",
                nc_path.name,
                name,
            )
    return masks


def _snap_to_grid(t: np.ndarray, fs: float) -> np.ndarray:
    """*t* [s from the first sample] as the grid ``arange(n) / fs`` it rounds.

    Returned unchanged unless every sample is within :data:`_GRID_SNAP_TOL_S`
    of the grid: a record with a gap or a different rate is not a grid.
    """
    grid = np.arange(t.size) / fs
    if t.size and np.all(np.abs(t - grid) <= _GRID_SNAP_TOL_S):
        return grid
    return t


def _l1_time_anchor(
    time_origin: tuple[str, float] | None, start_time: object, stem: str
) -> tuple[str, float] | None:
    """``(ISO time, epoch seconds)`` of an L1 file's first sample, or None.

    *time_origin* is ``(TIME units, first TIME value)``; None, or units other
    than ``days since <ISO time>``, and the file cannot say. ``start_time`` is
    taken, verbatim, when it agrees with that to 1 ms, as it does in every file
    p_to_L1 writes, so the profiles' times match the .p route's to the bit;
    otherwise the samples' own time is, with a warning.
    """
    if time_origin is None:
        return None
    units, t0_days = time_origin
    m = re.fullmatch(r"\s*days\s+since\s+(\S+)\s*", units, flags=re.IGNORECASE)
    if m is None:
        return None
    try:
        ref = datetime.fromisoformat(m.group(1))
    except ValueError:
        return None
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=UTC)
    first = ref + timedelta(days=t0_days)
    if isinstance(start_time, str):
        try:
            st = datetime.fromisoformat(start_time)
        except ValueError:
            st = None
        if st is not None:
            if st.tzinfo is None:
                st = st.replace(tzinfo=UTC)
            if abs((st - first).total_seconds()) <= 1e-3:
                return start_time, st.timestamp()
            logger.warning(
                "%s: start_time %s is %.3f s from the first sample's time %s; "
                "profile times follow the samples",
                stem,
                start_time,
                (st - first).total_seconds(),
                first.isoformat(),
            )
    return first.isoformat(), first.timestamp()


def _extract_one(args: tuple) -> tuple[str, int]:
    """Worker function for parallel profile extraction."""
    source_path, output_dir, kwargs = args
    paths = extract_profiles(source_path, output_dir, **kwargs)
    return str(source_path), len(paths)
