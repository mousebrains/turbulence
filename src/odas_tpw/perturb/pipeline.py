# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Orchestration — per-file processing and full pipeline.

Reference: Code/process_P_files.m (233 lines), Code/mat2profile.m (170 lines)
"""

import contextlib
import hashlib
import json
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import xarray as xr

from odas_tpw._version_info import provenance_attrs
from odas_tpw.perturb.config import (
    DEFAULTS,
    config_dir_of,
    expand_config_dir,
    merge_config,
    resolve_output_dir,
    resolve_window_config,
)
from odas_tpw.perturb.config import (
    upstream_for as _upstream_for,
)
from odas_tpw.perturb.logging_setup import (
    current_run_stamp,
    init_worker_logging,
    stage_log,
)

logger = logging.getLogger(__name__)

# stratification.sort when the config leaves it unset (processing.mixing.DEFAULT_SORT).
_DEFAULT_SORT: str = DEFAULTS["stratification"]["sort"]
_DEFAULT_SORT_RESOLUTION: str = DEFAULTS["stratification"]["sort_resolution"]
_DEFAULT_SIGNIFICANCE: float = DEFAULTS["stratification"]["significance"]


def _strat_resolution(strat_cfg) -> str:
    """``stratification.sort_resolution`` (null = the default)."""
    return strat_cfg.get("sort_resolution") or _DEFAULT_SORT_RESOLUTION


def _strat_significance(strat_cfg) -> float:
    """``stratification.significance`` (null = the default; 0 = no gate)."""
    v = strat_cfg.get("significance")
    return _DEFAULT_SIGNIFICANCE if v is None else float(v)


#: Variable attributes of the standard errors stored beside N2 and dTdz.
_N2_SE_ATTRS = {
    "units": "s-2",
    "long_name": "standard error of N2 (one sigma)",
    "comment": (
        "g * s_b * sqrt(1/n1 + 1/n2) / dz for the two half-means dz apart, s_b "
        "the rms residual of a line through the window's reordered buoyancy "
        "variable beta*SA - alpha*CT, not less than its per-sample sensor noise "
        "measured from second differences. No calibration or salinity bias is "
        "in it."
    ),
}
_DTDZ_SE_ATTRS = {
    "units": "K m-1",
    "long_name": "standard error of dTdz (one sigma)",
    "comment": (
        "s_T / sqrt(Sxx) of the least-squares line, s_T the rms residual of the "
        "reordered temperature, not less than its per-sample sensor noise "
        "measured from second differences. For an FP07 gradient, the mean of the "
        "per-probe errors (the probes share the water's misfit to a line, so it "
        "is not divided by sqrt(n))."
    ),
}
_RESOLUTION_NOTE = {
    "noise": (
        " The temperature sort orders a key box-car averaged to the sensor's "
        "noise-limited vertical resolution (sort_resolution = noise; the measured "
        "order is kept where fewer than two such lengths fit the window)."
    ),
    "sample": " The temperature sort orders the raw samples (sort_resolution = sample).",
}


class _StratNotices(list):
    """One file's window-stratification notice records.

    ``se_void_logged`` keeps the void-standard-error WARNING to one per file:
    the profile product and every profile's diss and chi windows would
    otherwise each repeat it. ``se_basis_logged`` does the same for the INFO
    line that says the errors come from an interpolated reference's real samples.
    """

    se_void_logged = False
    se_basis_logged = False


def _log_chi_qc_fallback(chi_ds: "xr.Dataset", label: str) -> None:
    """One WARNING for the chiQCFallback windows of a chi product, stating the
    gate ``mk_chi_mean`` applied to it (read back from the product's own
    attributes) and the count the product holds."""
    if str(chi_ds.attrs.get("chi_spectral_qc", "")) != "true" or "chiQCFallback" not in chi_ds:
        return
    import numpy as np

    from odas_tpw.chi.l4_chi import qc_limit_text

    n = int(np.count_nonzero(chi_ds["chiQCFallback"].values))
    if not n:
        return

    attrs = chi_ds.attrs
    criterion = _chi_qc_criterion(attrs)
    fom_limit = float(attrs["chi_spectral_qc_fom_limit"])
    limit = attrs.get(
        "chi_spectral_qc_var_resolved_min"
        if criterion == "var_resolved"
        else "chi_spectral_qc_K_max_ratio_min"
    )
    logger.warning(
        "%s: %d of %d chi window(s) kept by the soft-QC fallback: NO probe passed "
        "the fom band [%.3g, %.3g] with %s. They are reported and flagged in "
        "chiQCFallback, and are excluded from K_T / Gamma unless "
        "chi.mixing_use_qc_fallback is true (#180 F04)",
        label,
        n,
        int(chi_ds["chiQCFallback"].size),
        1.0 / fom_limit,
        fom_limit,
        (
            qc_limit_text(criterion, float(limit), float(limit))
            if limit is not None
            else f"the {criterion} criterion (limit not recorded)"
        ),
    )


def _se_void_text(n2_note: str, dtdz_note: str) -> str:
    """One phrase for the void standard errors of a product ("" when none)."""
    if n2_note and dtdz_note:
        return f"N2_se and dTdz_se are NaN ({n2_note})"
    if n2_note:
        return f"N2_se is NaN ({n2_note})"
    if dtdz_note:
        return f"dTdz_se is NaN ({dtdz_note})"
    return ""


def _log_se_basis(file_label: str, basis: str) -> None:
    """The one INFO line a file gets when its errors come from the real samples."""
    logger.info("%s: stratification standard errors: %s", file_label, basis)


def _measured_mask(pf, name: str | None, n: int):
    """``pf.hotel_measured[name]`` as a bool array of length *n*, or None.

    None for an instrument's own channel (no entry), a missing name, or a mask
    that is not on the slow grid the stratification reads.
    """
    import numpy as np

    masks = getattr(pf, "hotel_measured", None)
    mask = masks.get(name) if name and isinstance(masks, dict) else None
    if not isinstance(mask, np.ndarray) or mask.shape != (n,):
        return None
    return mask.astype(bool)


def _profile_measured_mask(prof, name: str | None, n: int):
    """The same from a per-profile NetCDF (the variable's ``hotel_measured_index``)."""
    import numpy as np

    from odas_tpw.rsi.profile import HOTEL_MEASURED_ATTR

    if not name or name not in prof:
        return None
    idx = prof[name].attrs.get(HOTEL_MEASURED_ATTR)
    if idx is None or prof[name].shape[0] != n:
        return None
    idx = np.atleast_1d(np.asarray(idx)).astype(np.intp)
    mask = np.zeros(n, dtype=bool)
    mask[idx[(idx >= 0) & (idx < n)]] = True
    return mask


def _salinity_measured(t_mask, c_mask, hotel_mask, used_hotel: bool, used_cond: bool):
    """Which samples of the stratification salinity are real, or None.

    A hotel salinity channel: its own mask (the caller has cleared the samples
    it refilled). A salinity derived from conductivity and temperature: the
    conductivity's real samples when that is a merged channel (ct_align may
    have moved them off the temperature's, so they are NOT intersected: the
    stratification functions propagate from each set), else the
    temperature's; None when both are the instrument's own (real sensors need
    no mask), or when the salinity is fixed.
    """
    if used_hotel:
        return hotel_mask
    if used_cond:
        return c_mask if c_mask is not None else t_mask
    return None


def _shift_mask(mask, shift: int):
    """*mask* moved by *shift* samples as ``ct_align.shift_edge_hold`` moves data.

    The samples that function holds at an edge are copies of the end value,
    not real samples: they stay unmarked.
    """
    import numpy as np

    out = np.zeros_like(mask)
    if shift == 0:
        out[:] = mask
    elif abs(shift) < mask.size:
        if shift > 0:
            out[shift:] = mask[:-shift]
        else:
            out[:shift] = mask[-shift:]
    return out


def _interp_se(P_c, target_P, val, se):
    """A window standard error on the cast's samples, riding its value's interpolation.

    The value is ``np.interp`` over the windows that have one (held beyond the
    end windows). A sample gets an error only where the windows its value is
    interpolated between BOTH have one (beyond the ends: the end window): a
    window without an error (too few real samples of an interpolated
    reference) must not borrow a neighbor's. NaN throughout with fewer than
    two windows holding a value, as the value is.
    """
    import numpy as np

    out = np.full(np.shape(P_c), np.nan)
    good = np.isfinite(val)
    if good.sum() < 2:
        return out
    has = np.isfinite(se[good])
    if not has.any():
        return out
    tp = target_P[good]
    out = np.interp(P_c, tp, np.where(has, se[good], 0.0))
    out[np.interp(P_c, tp, (~has).astype(np.float64)) > 0.0] = np.nan
    return out


def _warn_se_void(file_label: str, text: str) -> None:
    """The one WARNING a file gets for void stratification standard errors.

    Worded by what happened: a series with no measurable noise and no marks
    (the sort then ordered its raw samples), or a marked hotel series whose
    real samples were too few (the sort used them where it could).
    """
    from odas_tpw.processing.mixing import MARKED_NOTE

    if MARKED_NOTE in text:
        tail = (
            "Its real samples are too few for an error to be propagated from them, "
            "so none is reported"
        )
        sort_tail = ""
    else:
        tail = "Its samples are not independent draws, so no standard error is reported"
        sort_tail = (
            " Under sort_resolution: noise the temperature sort had no noise to "
            "resolve and ordered the raw samples."
        )
    logger.warning(
        "%s: %s. %s; with stratification.significance > 0 the coefficients that need "
        "it (K_T/Gamma for dTdz_se, Gamma/K_rho for N2_se) are NaN.%s",
        file_label,
        text,
        tail,
        sort_tail,
    )


def _mean_se(se_stack):
    """Standard error of the nanmean of the FP07 probes' slopes, per column.

    The mean of the per-probe standard errors: the value for probes whose
    errors are fully correlated, and an upper bound for any non-negative
    correlation. Each probe's error holds its own sensor noise and the misfit
    of a line to the water's structure, and the second is the SAME water for
    every probe (they sit a few centimeters apart), so it does not average
    down. The independent-estimates form, sqrt(sum se^2) / n, divided that
    shared term by sqrt(n) too and was low by up to sqrt(2) for two probes.
    Where sensor noise is all there is, this is high by up to sqrt(n) -- the
    safe side for the significance gate. Separating the two terms would need
    each probe's noise and misfit from the gradient functions, which return
    only their larger.
    """
    import numpy as np

    se_stack = np.asarray(se_stack, dtype=np.float64)
    n = np.sum(np.isfinite(se_stack), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(se_stack, axis=0) / n, np.nan)

# Config keys that must NOT reach _compute_epsilon / _compute_chi.
#
# Both calls splat their config section as keyword arguments, so a key the
# callee does not accept is a TypeError -- which the per-profile handler turns
# into "every profile errored, diss/ or chi/ empty" rather than a traceback.
# That is a silent product loss, so the lists live here and
# tests/test_kwarg_splat_guard.py asserts that what survives them is a subset
# of the callee's real signature. A key is excluded because it is consumed
# somewhere else: applied to the RESULT (fom_max, spectral_qc and its
# parameters, pair_policy), resolved to a different argument first (salinity,
# T_source), or read by a different stage entirely (mixing*, enable).
#
# The window durations (fft_sec/diss_sec/overlap_sec) are not listed: they are
# stripped upstream by resolve_window_config, which converts them to sample
# counts.
_EPSILON_KWARG_EXCLUDE = (
    "epsilon_minimum",
    "T_source",
    "fom_max",
    "diagnostics",
    "salinity",
    "spectral_qc",
    "FM_max",
    "var_resolved_min",
    "pair_policy",
    "pair_limit",
)

_CHI_KWARG_EXCLUDE = (
    "enable",
    "chi_minimum",
    "spectral_qc",
    "spectral_qc_criterion",
    "var_resolved_min",
    "k_max_ratio_min",
    "diagnostics",
    "use_epsilon",
    "fom_max",
    "mixing",
    "mixing_use_qc_fallback",
    "salinity",
)

_SUMMARY_WIDTH = 200
_SUMMARY_MAX_LINES = 10


def _one_line(text: str, width: int = _SUMMARY_WIDTH) -> str:
    """Collapse *text* to a single whitespace-normalized line, clipped to *width*.

    ASCII-only ellipsis on purpose: this string is printed to stderr on the
    failure path, and under a C/POSIX locale (cron, systemd) ``sys.stderr``
    encodes as ASCII — a "..." keeps the error reporter from raising
    UnicodeEncodeError at exactly the moment it is reporting an error.
    """
    flat = " ".join(str(text).split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _summary_lines(prefix: str, errors: list[str]) -> list[str]:
    """At most :data:`_SUMMARY_MAX_LINES` formatted lines, then a count of the rest.

    A run where every input failed would otherwise scroll the whole list past
    the operator; the full set is in the run log, which the CLI names.
    """
    lines = [f"  {prefix}: {_one_line(e)}" for e in errors[:_SUMMARY_MAX_LINES]]
    extra = len(errors) - _SUMMARY_MAX_LINES
    if extra > 0:
        lines.append(f"  ... and {extra} more (see the run log)")
    return lines


@dataclass
class PipelineResult:
    """Outcome of a :func:`run_pipeline` call — what the CLI's exit status means.

    The pipeline is deliberately fault-TOLERANT: one unreadable ``.p`` file must
    not abandon a campaign, so per-input failures are logged and the run carries
    on.  That tolerance used to extend to whole *products*: a ``combo`` stage
    that raised was caught, logged into its own ``combo.log``, and the run still
    reported "Pipeline complete." and exited 0 — so a missing ``combo.nc`` was
    indistinguishable from success until something downstream tried to read it.

    The two buckets carry that distinction:

    *stage_errors* — a product the config asked for was NOT written (a combo or
    a merge that raised, a per-profile stage that produced an EMPTY product
    directory while profiles existed, or a binning stage that had per-profile
    files and wrote no ``binned.nc``).  The run did not deliver, so the CLI
    exits non-zero.

    That second case matters because the two buckets are not as separable as
    they look: a fault that hits every profile identically arrives as N file
    errors, one per profile, and absorbing each one individually turned a
    total product loss into a clean exit (issue #184).  Past some point
    "absorbed per file" stops being true of the run as a whole, and the
    all-or-nothing point is where that is unambiguous.

    *file_errors* — a single input or profile failed and the pipeline absorbed
    it (a startup fragment with no data records, one profile whose fit blew up).
    Reported in the summary, but the run still succeeds: a campaign with one bad
    ``.p`` file among 200 is a normal, successful run, and failing on those would
    train the operator to ignore the exit status entirely.

    Both buckets survive the incremental cache: a file whose ``process_file``
    recorded errors is deliberately NOT cached (see
    ``test_failed_processing_is_not_cached``), so the next run retries it and
    re-reports; and a stage that failed left no output, so ``_output_is_current``
    can never skip it. A repeat run therefore reproduces the same status rather
    than laundering a failure into a clean exit.

    *notices* — the run delivered, but did something the operator must know
    about and would otherwise learn only from a worker log: today, FP07
    channels that kept the FACTORY coefficients because the in-situ fit could
    not run. Printed in the summary; they neither fail the run nor block the
    cache, because nothing a re-run does would change them.
    """

    file_errors: list[str] = field(default_factory=list)
    stage_errors: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every product the config asked for was written."""
        return not self.stage_errors

    def summary(self) -> str:
        """One line naming the counts, plus ONE line per failure.

        Each message is flattened and clipped: library exceptions run to several
        lines (xarray's backend error carries two doc URLs), and a summary whose
        job is to be scanned at a glance must not scroll.  The untruncated text
        is in the run log, which the CLI names alongside this.
        """
        if not self.stage_errors and not self.file_errors:
            head = "Pipeline complete: no errors."
        else:
            head = (
                f"Pipeline complete with {len(self.stage_errors)} stage failure(s) "
                f"and {len(self.file_errors)} file error(s)."
            )
        lines = [head]
        lines += _summary_lines("STAGE FAILED", self.stage_errors)
        lines += _summary_lines("file error:  ", self.file_errors)
        lines += _summary_lines("notice", self.notices)
        return "\n".join(lines)


_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_stem_part(part: str) -> str:
    """Return a filesystem-friendly stem segment."""
    safe = _SAFE_STEM_RE.sub("_", part).strip("._")
    return safe or "unnamed"


def _source_output_stem(path: Path, root: Path | str) -> str:
    """Return a unique, stable output stem for *path* relative to *root*."""
    path = Path(path)
    root = Path(root)
    try:
        rel = path.resolve().relative_to(root.resolve()).with_suffix("")
        parts = rel.parts
    except ValueError:
        # File is not under root. Use parent directory name to provide likely
        # uniqueness without relying on an absolute path that breaks cache portability.
        parts = (path.parent.name, path.stem)
    return "__".join(_safe_stem_part(str(part)) for part in parts)


# {stem}_prof{NNN}.nc — greedy stem so a stem containing "_prof" (or a current
# stem that is a prefix of an orphan's stem) still anchors on the final
# ``_prof{digits}.nc`` suffix, recovering the exact source stem.
_PROF_NC_RE = re.compile(r"^(?P<stem>.+)_prof\d+\.nc$")


def _prune_orphan_profile_ncs(stage_dir: Path, valid_stems: set[str]) -> int:
    """Delete per-profile NetCDFs whose source .p file is no longer present.

    The per-stage output dir is content-hashed on *config* and reused across
    runs, so its ``{stem}_prof{NNN}.nc`` files accumulate. The signature does
    not include the resolved input-file set, so re-running the same config with
    a changed set of .p files (one dropped, or an explicit reduced list) would
    leave orphaned NCs that the binning glob silently folds into the combos.

    Match the EXACT source stem (parse ``{stem}_prof{NNN}.nc`` and require
    ``stem in valid_stems``) rather than a name-prefix: a prefix test wrongly
    KEEPS an orphan whose stem has a current stem as a prefix (e.g. current
    ``a`` would protect a ``a_extra``-derived file). Only recognized profile
    NetCDFs are pruned, so files not matching the ``_prof{NNN}`` shape are left
    untouched and a file produced this run is never deleted. Returns the count.
    """
    if not stage_dir.exists():
        return 0
    pruned = 0
    for nc in stage_dir.glob("*_prof*.nc"):
        m = _PROF_NC_RE.match(nc.name)
        if m is None or m.group("stem") in valid_stems:
            continue  # not a recognized profile NC, or a current stem -> keep
        try:
            nc.unlink()
            pruned += 1
            logger.info("pruned orphaned %s (no source .p in current input set)", nc.name)
        except OSError as exc:
            logger.warning("could not prune %s: %s", nc.name, exc)
    return pruned


def _stack_like(ds, var: str, n_probe: int):
    """``var`` as (n_probe, n_time) from a 2-D probe variable, else ``None``."""
    import numpy as np

    if var not in ds:
        return None
    da = ds[var]
    if "probe" in da.dims and ds.sizes.get("probe", 0) == n_probe:
        return np.vstack(
            [np.asarray(da.isel(probe=i).values, dtype=np.float64) for i in range(n_probe)]
        )
    return None


def _annotate_probe_pairs(ds, *, quantity: str, floor: float, context: str) -> None:
    """Cross-probe consistency diagnostic on a perturb per-profile dataset (#167).

    The rsi path has run this since #131 (``rsi/dissipation.py``,
    ``rsi/chi_io.py``); perturb computed nothing, so a persistent probe-pair
    disagreement was invisible in the batch product that most analysis reads.

    Called AFTER the FM cut, the floor and the QC drop, so the metric describes
    the data that actually ships. That placement is the documented difference
    from the rsi call site, which runs over all finite windows at the dataset
    build -- the two can differ slightly for the same data.

    **Windows where both probes sit at the floor are excluded**, and that is not
    automatic: ``mk_epsilon_mean`` / ``mk_chi_mean`` floor on an internal copy
    and write back only the combined mean and sigma, so the per-probe ``e_i`` /
    ``chi_i`` variables still carry their sub-floor values. Left in, two probes
    resting on the noise floor contribute the ratio of two arbitrary sub-floor
    numbers -- agreement that means nothing, or disagreement that is not real.
    Re-applying the floor here drops them via ``probe_pair_stats``'s
    finite-and-positive test.
    """
    import numpy as np

    from odas_tpw.processing.probe_consistency import (
        annotate_probe_consistency,
        lueck_ln_sigma,
        window_diss_length,
    )

    is_chi = quantity == "chi"
    stem = "chi_" if is_chi else "e_"
    names = sorted(
        (
            str(k)
            for k in ds.data_vars
            if str(k).startswith(stem) and str(k)[len(stem) :].isdigit()
        ),
        key=lambda s: int(s[len(stem) :]),
    )
    if len(names) < 2:
        return
    vals = np.vstack([np.asarray(ds[n].values, dtype=np.float64) for n in names])
    with np.errstate(invalid="ignore"):
        vals[vals <= floor] = np.nan
    if not np.isfinite(vals).any():
        return

    # sigma_ln needs a dissipation rate for the Kolmogorov length: epsilon
    # itself, or the per-probe epsilon_T on the chi side (mirrors mk_chi_mean).
    eps_for_sigma = vals
    if is_chi:
        stacked = _stack_like(ds, "epsilon_T", len(names))
        if stacked is not None:
            eps_for_sigma = stacked

    n_time = vals.shape[1]
    speed = np.asarray(ds["speed"].values, dtype=np.float64) if "speed" in ds else np.ones(n_time)
    nu = np.asarray(ds["nu"].values, dtype=np.float64) if "nu" in ds else np.full(n_time, 1e-6)
    try:
        diss_length = window_diss_length(ds)  # per window where the product has it
        fs = float(ds["fs_fast"].values if "fs_fast" in ds else ds.attrs["fs_fast"])
    except (KeyError, TypeError, ValueError):
        return

    sigma_ln = lueck_ln_sigma(
        eps_for_sigma, nu, speed, diss_length, fs, _stack_like(ds, "var_resolved", len(names))
    )
    annotate_probe_consistency(
        ds,
        vals,
        sigma_ln,
        names,
        quantity=quantity,
        attr_prefix="chi_" if is_chi else "",
        context=context,
    )


def _write_binned_or_clear(ds: "xr.Dataset", out_dir: Path, manifest: str | None = None) -> None:
    """Write *ds* to ``out_dir/binned.nc``, or remove a stale one if *ds* is empty.

    An empty re-run (same config but a reduced/changed input set) must not leave
    a prior run's ``binned.nc`` in place: ``resolve_output_dir`` hashes only the
    config, not the input file set, so the same dir is reused across input sets,
    and the combo glob would otherwise republish the stale file as current data
    (#56).

    *manifest* (a hash of the contributing per-file cache keys) is stored as the
    ``_input_manifest`` attribute so a later run can skip re-binning when the
    inputs are unchanged — keyed on content identity, NOT mtime (the data volume
    may be exFAT, whose 2 s mtime granularity makes mtime ordering unsafe).
    """
    out = out_dir / "binned.nc"
    if ds.data_vars:
        if manifest is not None:
            ds = ds.assign_attrs(_input_manifest=manifest)
        # A fresh history: the first input's would misdescribe the rest.
        ds = ds.assign_attrs(provenance_attrs("binning"))
        # Atomic write: to a temp file in the same dir, then os.replace into
        # place. A direct ds.to_netcdf(out) interrupted mid-payload (ENOSPC /
        # SMB drop / Ctrl-C) leaves a truncated binned.nc whose _input_manifest
        # header already validates as cache-current, permanently publishing
        # fill data with no error (audit r1-5). os.replace is atomic within a
        # filesystem, so a partial write never becomes the live file. (Mirrors
        # _write_marker and trim.py; the temp file shares out_dir's filesystem.)
        tmp = out.with_name(f".binned.nc.{os.getpid()}.tmp")
        try:
            ds.to_netcdf(tmp)
            os.replace(tmp, out)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    elif out.exists():
        out.unlink()


def _atomic_to_netcdf(ds: "xr.Dataset", out_path: Path) -> None:
    """Write *ds* to *out_path* atomically (temp file + os.replace).

    Thin wrapper over the shared :func:`odas_tpw.perturb.atomic_io.atomic_to_netcdf`
    (one canonical implementation, also used by ctd.py; kept under this name for
    the diss/chi call sites). A direct ds.to_netcdf(out_path) interrupted
    mid-payload (ENOSPC / SMB drop / Ctrl-C) leaves a readable PARTIAL NetCDF the
    bin/combo manifest then locks in on a clean retry; os.replace never lets a
    partial write become the live file. (audit 2026-07-01; #104 U5-2.)
    """
    from odas_tpw.perturb.atomic_io import atomic_to_netcdf

    atomic_to_netcdf(ds, out_path)


_MANIFEST_ATTR = "_input_manifest"


def _inputs_manifest(
    nc_files: "list[Path]", file_cachekeys: dict[str, str], volatile_cfg: dict | None = None
) -> str:
    """A content-identity hash of a bin/combo's inputs: each input file paired
    with the per-file cache key of its source ``.p`` (or, for a binned input,
    that file's own manifest). mtime-immune, so it is safe on exFAT."""
    items: list[Any] = []
    for f in sorted(nc_files):
        m = _PROF_NC_RE.match(f.name)
        stem = m.group("stem") if m else f.stem
        items.append([f.name, file_cachekeys.get(stem, "?")])
    if volatile_cfg:
        items.append(["_volatile_cfg", volatile_cfg])
    return hashlib.sha256(
        json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _output_is_current(nc_path: Path, manifest: str | None) -> bool:
    """True iff *manifest* is set, *nc_path* exists, and its ``_input_manifest``
    matches (None manifest → never current → always rebuild)."""
    return manifest is not None and _read_manifest_attr(nc_path) == manifest


def _read_manifest_attr(nc_path: Path) -> str | None:
    """The ``_input_manifest`` global attribute of *nc_path*, or None."""
    if not nc_path.exists():
        return None
    try:
        import xarray as xr

        with xr.open_dataset(nc_path) as ds:
            val = ds.attrs.get(_MANIFEST_ATTR)
            return str(val) if val is not None else None
    except (OSError, ValueError, KeyError):
        return None


def _stamp_manifest(nc_path: Path, manifest: str) -> None:
    """Add the ``_input_manifest`` global attribute to an already-written NC
    (header-only append — no data rewrite), so a combo can be skipped next run
    when its inputs are unchanged."""
    try:
        import netCDF4

        with netCDF4.Dataset(nc_path, "a") as nc:
            nc.setncattr(_MANIFEST_ATTR, manifest)
    except OSError as exc:
        logger.warning("could not stamp manifest on %s: %s", nc_path, exc)


def _prune_orphan_named_ncs(stage_dir: Path, valid_stems: set[str]) -> int:
    """Delete ``{stem}.nc`` per-file outputs whose source .p is no longer present.

    Sibling of :func:`_prune_orphan_profile_ncs` for products named exactly
    ``{stem}.nc`` (the CTD per-file outputs, ctd.py). Those carry no ``_prof``
    suffix, so the prefix-based pruner skips them and orphaned casts from a
    dropped .p file would leak into the CTD combo. Prune any ``*.nc`` whose stem
    is not in *valid_stems* (exact membership); a file produced this run always
    matches a current stem, so live data is never dropped. Returns the count.
    """
    if not stage_dir.exists():
        return 0
    pruned = 0
    for nc in stage_dir.glob("*.nc"):
        if nc.stem not in valid_stems:
            try:
                nc.unlink()
                pruned += 1
                logger.info(
                    "pruned orphaned CTD %s (no source .p in current input set)",
                    nc.name,
                )
            except OSError as exc:
                logger.warning("could not prune %s: %s", nc.name, exc)
    return pruned


# ---------------------------------------------------------------------------
# Per-file processing cache (incremental re-runs)
# ---------------------------------------------------------------------------
# A file's outputs are skipped on re-run when nothing that could change them has
# changed. The cache key folds: the input file's identity (size + mtime_ns of
# the trimmed/merged .p), external inputs referenced by path (hotel/GPS files),
# and the SIGNATURE HASHES of the output dirs the file targets — which already
# encode config + the engine-code fingerprint (see perturb.config). Keying on
# the signature hash, not the reusable ``{stage}_NN`` basename, prevents a stale
# marker matching a *different* config that happens to reuse a sequence number.
# A skip ALSO requires the recorded outputs to still exist on disk: a marker is
# a claim, the files are the truth — so a pruned/deleted output forces recompute.
_CACHE_DIRNAME = ".cache"
_SIG_PREFIX = ".params_sha256_"


def _file_fingerprint(p: Path) -> dict:
    """Cheap content-change proxy for a file: size + mtime binned to 2 s.

    mtime is floored to a 2 s boundary so the cache survives a copy to exFAT
    (2 s mtime granularity); the trade-off is that a same-size edit landing in
    the same 2 s bin is not re-detected (accepted file-identity model). A missing
    file yields ``{"missing": True}`` (no skip will ever match it, so it is
    reprocessed — and process_file then surfaces the real error)."""
    try:
        st = p.stat()
    except OSError:
        return {"missing": True}
    return {"size": st.st_size, "mtime_2s": int(st.st_mtime) // 2 * 2}


def _external_input_fingerprints(config: dict, hotel_cfg: dict | None) -> dict:
    """Fingerprint hotel/GPS files referenced *by path* in the config.

    Their *contents* can change ε/χ/position while the config (and thus every
    stage-dir hash) stays identical, so they must enter the per-file key or an
    edited hotel/GPS file would be silently ignored on re-run.
    """
    out: dict[str, dict] = {}
    cdir = config_dir_of(config)
    gps_file = merge_config("gps", config.get("gps")).get("file")
    for name, path in (("hotel", (hotel_cfg or {}).get("file")), ("gps", gps_file)):
        if path:
            fp = Path(expand_config_dir(path, cdir))
            out[name] = _file_fingerprint(fp) if fp.exists() else {"missing": True}
    return out


def _stage_signature_hashes(output_dirs: dict[str, Path]) -> dict[str, str]:
    """Each output dir's stored ``.params_sha256_<hash>`` value — the config +
    engine identity of that stage (collision-proof, unlike its ``{stage}_NN``
    basename)."""
    out: dict[str, str] = {}
    for stage, d in output_dirs.items():
        sigs = sorted(d.glob(f"{_SIG_PREFIX}*"))
        if sigs:
            out[stage] = sigs[0].name[len(_SIG_PREFIX) :]
    return out


def _file_cachekey(
    p: Path, ext_fp: dict, stage_hashes: dict[str, str], volatile_cfg: dict | None = None
) -> str:
    payload: dict[str, Any] = {
        "input": _file_fingerprint(p),
        "external": ext_fp,
        "stages": stage_hashes,
    }
    if volatile_cfg:
        payload["volatile"] = volatile_cfg
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _marker_path(output_root: Path, output_stem: str) -> Path:
    return output_root / _CACHE_DIRNAME / f"{output_stem}.json"


def _outputs_for_stem(
    output_dirs: dict[str, Path], output_stem: str, output_root: Path
) -> list[str]:
    """Relative paths of the NetCDFs a file produced: per-profile
    ``{stem}_prof*.nc`` (profiles/diss/chi) and ``{stem}.nc`` (ctd)."""
    rels: list[str] = []
    for stage, d in output_dirs.items():
        pattern = f"{output_stem}.nc" if stage == "ctd" else f"{output_stem}_prof*.nc"
        rels.extend(nc.relative_to(output_root).as_posix() for nc in d.glob(pattern))
    return sorted(rels)


def _list_present_outputs(output_dirs: dict[str, Path], output_root: Path) -> set[str]:
    """All output-NetCDF relpaths currently on disk, gathered with ONE directory
    listing per stage. The per-file output-exists check is then set membership
    rather than a ``stat`` per NC — which on a slow/network mount (SMB) turns
    thousands of round-trips into a handful (one ``glob`` per stage dir)."""
    present: set[str] = set()
    for d in output_dirs.values():
        if d.exists():
            present.update(nc.relative_to(output_root).as_posix() for nc in d.glob("*.nc"))
    return present


def _marker_is_current(marker: Path, cachekey: str, present_outputs: set[str]) -> bool:
    """True iff the marker exists, its cachekey matches, AND every recorded
    output is present (membership in the pre-listed *present_outputs* set, so a
    pruned/deleted/foreign output still forces recompute — no per-output stat)."""
    try:
        data = json.loads(marker.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("cachekey") != cachekey:
        return False  # unreadable/malformed marker -> miss, never a crash
    outputs = data.get("outputs")
    if not isinstance(outputs, list):
        return False
    return all(rel in present_outputs for rel in outputs)


def _write_marker(
    output_root: Path, output_stem: str, cachekey: str, output_dirs: dict[str, Path]
) -> None:
    """Atomically record a file's cache marker after a successful process_file."""
    marker = _marker_path(output_root, output_stem)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cachekey": cachekey,
        "outputs": _outputs_for_stem(output_dirs, output_stem, output_root),
    }
    tmp = marker.with_name(f"{marker.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, marker)  # atomic; concurrent workers write distinct stems


_TIME_SCALAR_ATTRS: dict[str, dict[str, str]] = {
    "stime": {
        "standard_name": "time",
        "long_name": "profile start time",
        "units_metadata": "leap_seconds: utc",
        "axis": "T",
    },
    "etime": {
        "standard_name": "time",
        "long_name": "profile end time",
        "units_metadata": "leap_seconds: utc",
    },
}
_LATLON_SCALAR_ATTRS: dict[str, dict[str, str]] = {
    "lat": {
        "units": "degrees_north",
        "standard_name": "latitude",
        "long_name": "profile latitude",
        "axis": "Y",
    },
    "lon": {
        "units": "degrees_east",
        "standard_name": "longitude",
        "long_name": "profile longitude",
        "axis": "X",
    },
}


def _scalars_to_dataarrays(scalars: dict[str, float]) -> dict:
    """Build xr.DataArray scalars matching what xr.open_dataset would yield.

    Returns ``{name: xr.DataArray}`` for whichever of ``lat/lon/stime/etime``
    are present in *scalars*. Time scalars are decoded to ``datetime64[ns]``
    with the encoding hints needed for round-trip consistency, exactly
    matching the open_dataset path that previously fed _copy_profile_scalars.
    """
    import numpy as np
    import xarray as xr

    out: dict = {}
    for name in ("stime", "etime"):
        if name in scalars:
            secs = float(scalars[name])
            # np.datetime64 rejects np.int64 — must be a Python int.
            # round(float) already returns a Python int, no extra cast needed.
            ns = round(secs * 1e9)
            arr = xr.DataArray(np.datetime64(ns, "ns"), attrs=_TIME_SCALAR_ATTRS[name])
            arr.encoding = {
                "units": "seconds since 1970-01-01",
                "calendar": "standard",
                "dtype": "float64",
            }
            out[name] = arr
    for name in ("lat", "lon"):
        if name in scalars:
            arr = xr.DataArray(np.float64(scalars[name]), attrs=_LATLON_SCALAR_ATTRS[name])
            out[name] = arr
    if "bottom_depth" in scalars:
        from odas_tpw.rsi.profile import BOTTOM_DEPTH_ATTRS

        # Rides the same per-profile scalar path as lat/lon so `altitude`
        # binning can reach the seabed datum from a diss/chi file, which
        # otherwise carries no record of where the seabed was.
        out["bottom_depth"] = xr.DataArray(
            np.float64(scalars["bottom_depth"]),
            attrs=dict(BOTTOM_DEPTH_ATTRS),
        )
    return out


def _copy_profile_scalars(
    prof_path: str | Path,
    target_ds,
    scalars_cache: dict[str, dict[str, float]] | None = None,
) -> None:
    """Copy CF §9 profile scalars (lat, lon, stime, etime) onto *target_ds*.

    The diss/chi per-profile NetCDFs share the same profile bounds as the
    source profile NetCDF, so they can carry the same lat/lon/time scalars.
    Downstream :func:`bin_by_depth` picks them up to populate per-profile
    1-D variables in the binned/combo output, which in turn unlocks ACDD
    ``geospatial_lat/lon_min/max`` and ``time_coverage_start/end``.

    *scalars_cache* maps profile path → raw scalar dict (as produced by
    :func:`extract_profiles` with ``return_scalars=True``). When supplied
    and the path is present, the scalars are reconstructed in memory and
    no NetCDF re-open is needed — saves ~10 ms * 166 profiles per file.
    """
    if scalars_cache is not None:
        scalars = scalars_cache.get(str(prof_path))
        if scalars is not None:
            for name, da in _scalars_to_dataarrays(scalars).items():
                target_ds[name] = da
            return

    import xarray as xr

    try:
        with xr.open_dataset(prof_path) as src:
            for sname in ("lat", "lon", "stime", "etime"):
                if sname in src.data_vars and src[sname].ndim == 0:
                    target_ds[sname] = src[sname]
    except Exception:
        # Profile file missing scalars — older runs / external NCs, fine.
        pass


def _adjust_profile_bounds(
    profiles: list[tuple[int, int]],
    pf,
    top_trim_cfg: dict,
    bottom_cfg: dict,
    file_label: str,
    bottom_depths: list[float] | None = None,
) -> list[tuple[int, int]]:
    """Push each profile's start forward (top_trim) and/or end backward (bottom).

    Both stages are skipped when their ``enable`` flag is False, so this
    returns the input list unchanged in that case.

    Top-trim removes propeller-wash / surface-instability samples by
    measuring shear/acceleration variance binned by depth and finding the
    depth where variance settles below a quantile threshold. Bottom-crash
    detection scans accelerometer variance from the deepest bin upward
    and flags a vibration spike near the seafloor.

    Both adjustments are clipped so the returned bounds always lie inside
    the original profile (no shrinking past the original end / before the
    original start). Any per-profile failure is logged and that profile
    is left unchanged — the rest of the file still processes.
    """
    import numpy as np

    do_top = top_trim_cfg.get("enable", False)
    do_bottom = bottom_cfg.get("enable", False)
    if not (do_top or do_bottom):
        return profiles

    P_slow = pf.channels.get("P")
    if P_slow is None:
        return profiles

    ratio = round(pf.fs_fast / pf.fs_slow)
    P_fast = pf.channels.get("P_fast")
    # Many .p files only carry P on the slow channel — interpolate to fast
    # rate when needed by repeating each slow sample ``ratio`` times.
    if P_fast is None or len(P_fast) != len(pf.t_fast):
        P_fast = np.repeat(P_slow, ratio)
        if len(P_fast) > len(pf.t_fast):
            P_fast = P_fast[: len(pf.t_fast)]
        elif len(P_fast) < len(pf.t_fast):
            P_fast = np.concatenate([P_fast, np.full(len(pf.t_fast) - len(P_fast), P_fast[-1])])

    _CALLER_ONLY_TOP = {
        "enable",
        "use_fall_rate_residual",
        "residual_smooth_m",
        "use_inclinometer",
        "incl_channel",
        "incl_threshold_deg",
        "incl_relax_deg",
        "incl_hold_m",
        "incl_margin_m",
    }
    top_kwargs = {k: v for k, v in top_trim_cfg.items() if k not in _CALLER_ONLY_TOP}
    # Keys consumed here rather than by detect_bottom_crash.
    _CALLER_ONLY_BOTTOM = {"enable", "method", "height", "fallrate_fraction",
                           "fallrate_smooth_s"}
    bottom_kwargs = {k: v for k, v in bottom_cfg.items() if k not in _CALLER_ONLY_BOTTOM}
    bottom_method = str(bottom_cfg.get("method", "vibration"))
    bottom_height = float(bottom_cfg.get("height", 0.0) or 0.0)
    fallrate_kwargs = {
        "fraction": float(bottom_cfg.get("fallrate_fraction", 0.9)),
        "smooth_s": float(bottom_cfg.get("fallrate_smooth_s", 0.05)),
    }
    if bottom_method not in ("vibration", "fallrate", "both"):
        raise ValueError(
            f"bottom.method must be 'vibration', 'fallrate' or 'both', "
            f"got {bottom_method!r}"
        )

    if do_top:
        from odas_tpw.processing.top_trim import (
            attitude_trim_depth,
            compute_trim_depth,
            edge_normalized_mean,
            inclinometer_is_usable,
        )
    if do_bottom:
        from odas_tpw.processing.bottom import (
            bottom_anchor_depth,
            detect_bottom_crash,
            detect_bottom_fallrate,
        )

    use_incl = bool(top_trim_cfg.get("use_inclinometer", False))
    incl_name = str(top_trim_cfg.get("incl_channel", "Incl_Y"))
    incl_all = None
    if do_top and use_incl:
        raw = pf.channels.get(incl_name)
        if raw is None:
            logger.warning(
                "%s: top_trim.use_inclinometer is set but channel %r is absent; "
                "the attitude voter is inactive for this file.",
                file_label,
                incl_name,
            )
        else:
            incl_all = np.asarray(raw, dtype=float)
            # The voter reads attitude at the SLOW rate alongside P_slow. A
            # fast-rate inclinometer would still work, but every VMP we have
            # carries it slow, and mixing rates here would silently misalign
            # it with the profile bounds.
            if incl_all.size != P_slow.size:
                logger.warning(
                    "%s: %s has %d samples against %d for P_slow; the attitude "
                    "voter needs them on the same rate and is inactive.",
                    file_label,
                    incl_name,
                    incl_all.size,
                    P_slow.size,
                )
                incl_all = None

    adjusted: list[tuple[int, int]] = []
    # One warning per file, not per profile, when the residual window is too
    # long for these casts (see the check at its use below).
    warned_smooth_span = False
    n_never_vertical = 0
    n_incl_frozen = 0
    for pi, (s_slow, e_slow) in enumerate(profiles, 1):
        new_s = s_slow
        new_e = e_slow
        s_fast = s_slow * ratio
        e_fast = (e_slow + 1) * ratio
        depth_seg = P_fast[s_fast:e_fast]

        if do_top:
            try:
                # Ax/Ay are piezo VIBRATION sensors, not accelerometers, and
                # there is no Az. They see the body ringing, which damps out
                # within ~5 m, so they are blind to prop wash -- an advected
                # flow perturbation reaching far deeper. Measured on ASTRAL
                # 2023 (ratio to the 40-60 m background): Ax/Ay std peaks at
                # 1.44x and is flat below 5 m; the high-passed FALL-RATE
                # RESIDUAL peaks at 44x and decays over ~30 m. On Ax/Ay alone
                # the trim lands at a median 3 dbar and leaves two decades of
                # prop-wash epsilon in the product.
                #
                # So the residual votes too. It is the residual about a smooth
                # descent, NOT the raw fall rate: raw fall rate stays elevated
                # at depth through ocean turbulence, the high-passed residual
                # does not. Heterogeneous voters require combine="max" -- under
                # a median the two blind vibration channels outvote it.
                # (VMP only; MRs are trimmed by a separate operation.)
                fast_channels: dict = {}
                for name in ("Ax", "Ay"):
                    if name in pf.channels and pf.is_fast(name):
                        fast_channels[name] = pf.channels[name][s_fast:e_fast]
                if top_trim_cfg.get("use_fall_rate_residual", False):
                    # MUST be computed at the SLOW rate. P_fast is
                    # np.repeat(P_slow, ratio) -- a step function -- so
                    # differentiating it at fast rate yields a comb of spikes,
                    # not a fall rate. Compute the residual on P_slow, then
                    # repeat to fast rate the same way P_fast is built.
                    P_seg_slow = np.asarray(P_slow[s_slow : e_slow + 1], dtype=float)
                    if P_seg_slow.size > 16:
                        dt_s = 1.0 / float(pf.fs_slow)
                        w = np.gradient(P_seg_slow, dt_s)
                        # The smoothing window is specified in DEPTH, not time:
                        # prop wash is a depth structure, and fleet fall rates
                        # span 0.76-1.60 dbar/s, so a fixed-time window changes
                        # what the detector is sensitive to from one instrument
                        # to the next. (An 8 s window spans 6.3 m on ASTRAL and
                        # 12.8 m on Taiwan13, which high-passed the wash away
                        # there and produced a false "no wash" reading.)
                        smooth_m = float(top_trim_cfg.get("residual_smooth_m", 6.0))
                        # The residual is w - movmean(w, window). A window
                        # that is a large fraction of the cast was measured to
                        # lose the wash (SUNRISE: peak residual ratio 6.1x at
                        # 2 m, 2.3x at 6 m), but with a ZERO-PADDED moving
                        # mean whose edge ramp has exactly that 1/window
                        # signature (#284 M18). With the edge-normalized mean
                        # below, the peak ratio and the trim depth are nearly
                        # window-independent from 2 to 10 m on 18-230 m casts
                        # (docs/top_trim_and_validation.md section 2). So the
                        # warning states only what is known: the ratio, and
                        # that the trim's sensitivity to the window at that
                        # ratio has not been re-measured with the corrected
                        # mean. It no longer says the window "absorbs the
                        # wash" or advises shortening it: no remaining
                        # evidence supports either, and the 30% threshold
                        # itself has not been re-derived.
                        span_m = float(np.nanmax(P_seg_slow) - np.nanmin(P_seg_slow))
                        if span_m > 0 and smooth_m > 0.3 * span_m and not warned_smooth_span:
                            warned_smooth_span = True
                            logger.warning(
                                "%s: top_trim residual_smooth_m=%.1f m is %.0f%% of a "
                                "%.1f m cast (more than 30%%). How the trim depth "
                                "depends on the window length at that ratio has not "
                                "been re-measured with the edge-normalized moving "
                                "mean (#284 M18).",
                                file_label,
                                smooth_m,
                                100.0 * smooth_m / span_m,
                                span_m,
                            )
                        w_in = w[(P_seg_slow > 5.0) & (w > 0.05)]
                        fall = float(np.median(w_in)) if w_in.size else 0.75
                        k = max(3, round((smooth_m / max(fall, 0.05)) / dt_s))
                        if k < P_seg_slow.size:
                            # NOT np.convolve(mode="same"): its zero padding
                            # drags the baseline toward 0 within k/2 samples of
                            # both ends of the cast, a manufactured "wash" at
                            # the surface on a perfectly steady descent.
                            res = w - edge_normalized_mean(w, k)
                            res_fast = np.repeat(res, ratio)
                            n = len(depth_seg)
                            if len(res_fast) >= n:
                                fast_channels["W_residual"] = res_fast[:n]
                            else:
                                fast_channels["W_residual"] = np.concatenate(
                                    [res_fast, np.full(n - len(res_fast), res_fast[-1])]
                                )
                trim_depth = compute_trim_depth(depth_seg, fast_channels, **top_kwargs)

                if incl_all is not None:
                    # A tow-yo VMP is launched near-horizontal and pitches
                    # down as it falls; until it is vertical the shear probes
                    # see a mean cross-flow, so epsilon ~ shear^2/U^4 is
                    # meaningless there. This is an ATTITUDE test on the
                    # inclinometer's absolute value, not a variance test, so
                    # unlike the residual voter it needs no scaling against
                    # cast length. Combined with "max": the cast is usable
                    # only where BOTH the motion has settled and the
                    # instrument is vertical.
                    a_depth = attitude_trim_depth(
                        np.asarray(P_slow[s_slow : e_slow + 1], dtype=float),
                        incl_all[s_slow : e_slow + 1],
                        threshold_deg=float(top_trim_cfg.get("incl_threshold_deg", 85.0)),
                        relax_deg=float(top_trim_cfg.get("incl_relax_deg", 5.0)),
                        hold_m=float(top_trim_cfg.get("incl_hold_m", 1.0)),
                        margin_m=float(top_trim_cfg.get("incl_margin_m", 2.0)),
                    )
                    if a_depth is None:
                        y_seg = incl_all[s_slow : e_slow + 1]
                        y_ok = y_seg[np.isfinite(y_seg)]
                        thr = float(top_trim_cfg.get("incl_threshold_deg", 85.0))
                        # None has three meanings and they are not equivalent:
                        # "started vertical" is fine, but "frozen channel" and
                        # "never got vertical" are failures that must not pass
                        # silently. VMP SN 412 froze Incl_Y within each cast in
                        # SUNRISE 2021 and 2022 while still varying BETWEEN
                        # casts, so only a per-cast test catches it.
                        if not inclinometer_is_usable(y_seg):
                            n_incl_frozen += 1
                        elif y_ok.size and y_ok[0] < thr and not np.any(y_ok >= thr):
                            n_never_vertical += 1
                    elif trim_depth is None or a_depth > trim_depth:
                        trim_depth = a_depth

                if trim_depth is not None and len(depth_seg) > 0:
                    # Find first slow index where pressure exceeds trim_depth.
                    P_seg = P_slow[s_slow : e_slow + 1]
                    above = np.where(P_seg >= trim_depth)[0]
                    if len(above) > 0:
                        push = int(above[0])
                        candidate = s_slow + push
                        if candidate < e_slow:
                            new_s = candidate
                            logger.info(
                                "%s prof%d: top_trim pushed start %.2f -> %.2f dbar",
                                file_label,
                                pi,
                                float(P_slow[s_slow]),
                                float(P_slow[new_s]),
                            )
            except Exception as exc:
                logger.warning("%s prof%d top_trim failed: %s", file_label, pi, exc)

        detected_bottom = None
        if do_bottom:
            try:
                # Build the vibration-channels dict from whatever fast accel/gyro
                # axes this instrument has. VMP-250 has Ax+Ay; a 3-axis IMU
                # would also contribute Az; a different platform might supply a
                # pre-aggregated ``vibration_rms`` channel.
                vibration: dict = {}
                for name in ("Ax", "Ay", "Az"):
                    ch = pf.channels.get(name)
                    if ch is not None and pf.is_fast(name):
                        vibration[name] = ch[s_fast:e_fast]
                bottom_depth = None
                vib_depth = None
                if vibration and bottom_method in ("vibration", "both"):
                    vib_depth = detect_bottom_crash(
                        depth_seg,
                        vibration,
                        pf.fs_fast,
                        **bottom_kwargs,
                    )
                if bottom_method in ("fallrate", "both"):
                    # The SLOW pressure record, not an interpolation of it onto
                    # the fast grid: interpolation cannot add information and
                    # the differencing below is what sets the resolution.
                    bottom_depth = detect_bottom_fallrate(
                        P_slow[new_s : e_slow + 1],
                        pf.fs_slow,
                        **fallrate_kwargs,
                    )
                    if bottom_method == "both" and (
                        bottom_depth is not None and vib_depth is not None
                    ):
                        # Cross-check only. The vibration detector reports the
                        # MEAN depth of a depth_window-wide bin, so it sits
                        # systematically ABOVE the kinematic stop (median 1.28 m
                        # on SUNRISE 2022 Point Sur); a disagreement larger than
                        # a bin means something other than bin resolution.
                        gap = float(bottom_depth - vib_depth)
                        if abs(gap) > float(bottom_cfg.get("depth_window", 4.0)):
                            logger.warning(
                                "%s prof%d: bottom detectors disagree by %.2f m "
                                "(fall-rate %.2f, vibration %.2f); using "
                                "fall-rate",
                                file_label, pi, gap, bottom_depth, vib_depth,
                            )
                else:
                    bottom_depth = vib_depth
                # Record the DETECTED seabed, before the height back-off:
                # `altitude` means height above the seabed, not above the trim
                # point, and the two differ by exactly `bottom.height`.
                detected_bottom = bottom_depth
                if bottom_depth is not None:
                    # Back off by `height` so the deepest retained sample is
                    # above the deceleration and predates the impact.
                    bottom_depth = bottom_anchor_depth(bottom_depth, bottom_height)
                if bottom_depth is not None:
                    P_seg = P_slow[new_s : e_slow + 1]
                    below = np.where(P_seg >= bottom_depth)[0]
                    if len(below) > 0:
                        candidate = new_s + int(below[0]) - 1
                        if candidate > new_s:
                            new_e = candidate
                            logger.info(
                                "%s prof%d: bottom pushed end %.2f -> %.2f dbar",
                                file_label,
                                pi,
                                float(P_slow[e_slow]),
                                float(P_slow[new_e]),
                            )
            except Exception as exc:
                logger.warning("%s prof%d bottom failed: %s", file_label, pi, exc)
                detected_bottom = None

        if bottom_depths is not None:
            # One entry per profile, aligned with `adjusted`. NaN where the
            # bottom was not detected (or the stage is off) so downstream can
            # tell "no seabed here" from "seabed at 0 m".
            bottom_depths.append(
                float(detected_bottom) if detected_bottom is not None else float("nan")
            )

        adjusted.append((new_s, new_e))

    if n_incl_frozen:
        # Not cosmetic: a frozen channel reading above the threshold would
        # otherwise look like "already vertical" and the cast would keep its
        # meaningless first metres. VMP SN 412 did exactly this throughout
        # SUNRISE 2021 and 2022 -- frozen within each cast, varying between
        # casts, so a whole-file health test passes it.
        logger.warning(
            "%s: %s did not move within %d of %d profiles -- the channel is "
            "frozen for those casts, so the attitude voter abstained and their "
            "first metres are NOT trimmed on attitude. Check the inclinometer "
            "for this instrument before trusting near-surface epsilon.",
            file_label,
            incl_name,
            n_incl_frozen,
            len(profiles),
        )

    if n_never_vertical:
        # Not a nuisance warning: on these profiles the instrument never came
        # vertical, so the shear probes saw a mean cross-flow for the whole
        # cast and the epsilon reported from them is meaningless rather than
        # merely contaminated. The attitude voter cannot trim them -- there is
        # no clean part to keep -- so say so and let the operator drop them.
        logger.warning(
            "%s: %d of %d profiles never reached %.0f deg on %s -- the instrument "
            "did not come vertical, so their shear-derived epsilon is not usable.",
            file_label,
            n_never_vertical,
            len(profiles),
            float(top_trim_cfg.get("incl_threshold_deg", 85.0)),
            incl_name,
        )

    return adjusted


def _mask_probe_cells(ds, bad) -> int:
    """NaN the (probe, segment) cells marked in *bad*; return how many.

    Shared by every per-probe cut so they mask exactly the same variable set:
    the 2-D value arrays AND the 1-D ``e_N`` / ``chi_N`` companions that
    ``mk_epsilon_mean`` / ``mk_chi_mean`` prefer. Masking one but not the other
    would let a cut probe reappear in the combined mean.

    Per-probe METADATA (``fom``, ``FM``, ``K_max``, ``var_resolved``, ``kB``,
    ``method``) is deliberately left intact — it is what makes a dropped cell
    auditable after the fact.
    """
    import numpy as np

    if not bad.any():
        return 0
    n_probe = bad.shape[0]
    for v in ("epsilon", "chi", "epsilon_T"):
        if v in ds.data_vars and ds[v].shape == bad.shape:
            arr = ds[v].values.copy()
            arr[bad] = np.nan
            ds[v].values[...] = arr
    for i in range(n_probe):
        for prefix in ("e_", "chi_"):
            name = f"{prefix}{i + 1}"
            if name in ds.data_vars:
                arr = ds[name].values.copy()
                arr[bad[i, :]] = np.nan
                ds[name].values[...] = arr
    return int(bad.sum())


PAIR_POLICIES = ("keep_both", "drop_high", "flag_only")


def _apply_spectral_qc(
    ds,
    file_label: str,
    *,
    FM_max: float,
    var_resolved_min: float,
    pair_policy: str,
    pair_limit: float,
    epsilon_minimum: float = 0.0,
) -> dict:
    """ATOMIX-style spectral QC on a perturb per-profile diss dataset.

    Implements the two bits of ``scor160.l4._compute_flags`` that the perturb
    diss product carries the inputs for, and NOTHING ELSE -- which is why this
    is named ``spectral_qc`` (mirroring the shipped ``chi.spectral_qc``) rather
    than ``atomix_qc``:

      bit 1   ``FM > FM_max``.  FM, the MAD-based statistic, is what ATOMIX's
              1.15 was written for -- NOT the variance-ratio ``fom`` that
              ``fom_max`` thresholds. The two are different statistics and are
              only weakly related (r ~ -0.35 on ARCTERX-2022).
      bit 16  ``var_resolved < var_resolved_min`` **AND ``method == 0``**.
              The method gate is not optional: an ISR fit never integrates the
              dissipation range, so a low resolved fraction is expected rather
              than diagnostic, and ATOMIX exempts it. Ungated on ARCTERX-2022
              this rejects 3.51% instead of 0.18% -- a 19x error.

    NOT implemented, because the diss product carries no despike diagnostics:
    bit 2 (despike fraction) and bit 8 (despike passes).

    Bit 4 (inter-probe consistency) is handled separately by *pair_policy*,
    below, because perturb and ATOMIX genuinely disagree about it.

    Parameters
    ----------
    pair_policy : str
        What to do when a window with EXACTLY TWO FINITE probes disagrees by
        more than ``pair_limit * mean(sigma_ln)``.

        ``pair_limit`` is the FULL coefficient, defaulting to
        ``scor160.l4.DEFAULT_DISS_RATIO_LIMIT`` (= 1.96*sqrt(2) ~ 2.772) so a
        value can be moved between the two settings unchanged. Spelling the
        same physical threshold ``1.96`` here and ``2.772`` there would be a
        silent factor of sqrt(2) for anyone copying one into the other.

        ``mk_epsilon_mean`` declines to act on a pair (its outlier rule needs
        ``n_probes >= 3``: with two probes neither is identifiable as the
        outlier, and always dropping the maximum would systematically retain
        the lower probe and bias epsilonMean low). ATOMIX bit 4 does act, and
        keeps the minimum. Both are defensible; the choice is exposed rather
        than made here.

        ``keep_both``  -- perturb's existing behaviour, bit-identical (default)
        ``drop_high``  -- ATOMIX bit 4's action. Opt in knowing it makes a low
                          junk probe authoritative: on a 3-probe fixture that
                          costs a factor of 50.
        ``flag_only``  -- mask nothing; record the count and let the consumer
                          decide.

        Windows with three or more probes are left to ``mk_epsilon_mean``'s
        symmetric rule, so two rules never contest the same window.

    Returns
    -------
    dict
        Provenance for the product: thresholds, the counts each criterion cut,
        and the rejected fraction. Written onto ``ds.attrs`` by the caller so a
        downstream reader can see the cut and its size without re-deriving it.
    """
    import warnings

    import numpy as np

    from odas_tpw.processing.probe_consistency import lueck_ln_sigma, window_diss_length

    if pair_policy not in PAIR_POLICIES:
        raise ValueError(
            f"epsilon.pair_policy must be one of {list(PAIR_POLICIES)}, got {pair_policy!r}"
        )

    info: dict = {
        # Set to "true" only once the criteria have actually run: a dataset
        # with no epsilon/probe returns early, and a reader checking this
        # attribute must be able to tell "cut nothing" from "never ran".
        "spectral_qc_applied": "false",
        "spectral_qc_FM_max": float(FM_max),
        "spectral_qc_var_resolved_min": float(var_resolved_min),
        "spectral_qc_pair_policy": pair_policy,
        "spectral_qc_pair_limit": float(pair_limit),
        "spectral_qc_n_cut_FM": 0,
        "spectral_qc_n_cut_var_resolved": 0,
        # Windows, not (probe, segment) cells -- the other two counts are
        # cells. Under flag_only nothing is cut at all, hence "flagged".
        "spectral_qc_n_pair_windows_flagged": 0,
        "spectral_qc_rejected_fraction": 0.0,
    }
    if "epsilon" not in ds or "probe" not in ds.dims:
        return info
    info["spectral_qc_applied"] = "true"

    eps = np.asarray(ds["epsilon"].values, dtype=np.float64)
    n_probe, n_time = eps.shape
    # Apply the SAME floor the other two rules use. mk_epsilon_mean floors on
    # an internal copy and _annotate_probe_pairs re-applies it explicitly; a
    # pair rule that treated a sub-floor probe as real would compare the ratio
    # of two arbitrary noise values and could drop the one good probe.
    finite = np.isfinite(eps) & (eps > epsilon_minimum)
    n_finite = int(finite.sum())

    bad = np.zeros_like(eps, dtype=bool)

    # bit 1 -- FM. Absent on an older diss product: skip rather than guess.
    if "FM" in ds and ds["FM"].shape == eps.shape:
        FM = np.asarray(ds["FM"].values, dtype=np.float64)
        b = np.isfinite(FM) & (FM_max < FM)
        info["spectral_qc_n_cut_FM"] = int((b & finite).sum())
        bad |= b

    # bit 16 -- var_resolved, variance-method estimates only.
    if "var_resolved" in ds and ds["var_resolved"].shape == eps.shape:
        vr = np.asarray(ds["var_resolved"].values, dtype=np.float64)
        b = np.isfinite(vr) & (vr < var_resolved_min)
        if "method" in ds and ds["method"].shape == eps.shape:
            b &= np.asarray(ds["method"].values) == 0
        else:
            # No method variable: refuse to apply an ISR-inappropriate cut
            # blind. Silently ungating it is exactly the 19x error above.
            logger.warning(
                "%s: spectral_qc skipping the var_resolved criterion — no "
                "`method` variable, and applying it to ISR estimates would "
                "reject them for a property they are expected to have",
                file_label,
            )
            b = np.zeros_like(b)
        info["spectral_qc_n_cut_var_resolved"] = int((b & finite).sum())
        bad |= b

    # bit 4 -- pair policy, on windows with EXACTLY TWO FINITE probes.
    #
    # Gating on finite count rather than on n_probe is deliberate. What
    # mk_epsilon_mean actually declines is `finite_count > 2`, so a 3-probe
    # instrument with one probe NaN in a given window falls into the same gap
    # as a 2-probe instrument -- and gating on n_probe == 2 would leave that
    # window unchecked by both rules. Partitioning on the finite count makes
    # the two rules exhaustive and non-overlapping.
    if pair_policy != "keep_both":
        # Count what SURVIVES bits 1 and 16, not what arrived. The partition
        # against mk_epsilon_mean is on the surviving count (it declines
        # `finite_count > 2`), so a 3-probe window that loses one probe to the
        # FM cut becomes a pair here and must be checked -- and a 2-probe
        # window that already lost one to FM must NOT be, or the pair rule
        # would drop the only probe left.
        surviving = finite & ~bad
        both = surviving.sum(axis=0) == 2
        # Sampling rate: variable, then attribute, then REFUSE. A wrong rate
        # scales L_hat and so sigma_ln and the pair threshold, and
        # _annotate_probe_pairs already returns rather than guessing -- so do
        # not silently assume 512 Hz for a 1-2 kHz coastal unit.
        if "fs_fast" in ds:
            fs = float(np.asarray(ds["fs_fast"].values).ravel()[0])
        elif "fs_fast" in ds.attrs:
            fs = float(ds.attrs["fs_fast"])
        else:
            fs = None
            if both.any():
                logger.warning(
                    "%s: spectral_qc skipping the pair criterion - no fs_fast, "
                    "and guessing the sampling rate would mis-scale sigma_ln",
                    file_label,
                )
        if both.any() and fs is not None:
            speed = (
                np.asarray(ds["speed"].values, dtype=np.float64)
                if "speed" in ds
                else np.ones(n_time)
            )
            nu = (
                np.asarray(ds["nu"].values, dtype=np.float64)
                if "nu" in ds
                else np.full(n_time, 1e-6)
            )
            diss_length = window_diss_length(ds, default=512.0)
            sigma = lueck_ln_sigma(
                eps, nu, speed, diss_length, fs, _stack_like(ds, "var_resolved", n_probe)
            )
            # Compare only the finite probes of each window: on a 3-probe
            # instrument the NaN'd one must not drag the mean sigma or the
            # ratio.
            eps_f = np.where(surviving, eps, np.nan)
            sig_f = np.where(surviving, sigma, np.nan)
            # errstate covers FP flags, not numpy's "Mean of empty slice" /
            # "All-NaN slice encountered" RuntimeWarnings, and a window with no
            # surviving probe is routine near the surface. Same treatment as
            # chi/l3_chi.py (#57/#60).
            with (
                np.errstate(invalid="ignore", divide="ignore"),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore", RuntimeWarning)
                thr = pair_limit * np.nanmean(sig_f, axis=0)
                ln_ratio = np.log(np.nanmax(eps_f, axis=0)) - np.log(
                    np.nanmin(eps_f, axis=0)
                )
            over = both & np.isfinite(thr) & np.isfinite(ln_ratio) & (ln_ratio > thr)
            info["spectral_qc_n_pair_windows_flagged"] = int(over.sum())
            if pair_policy == "drop_high":
                # -inf on the non-finite entries so argmax always lands on a
                # real probe (nanargmax would raise on an all-NaN column).
                hi = np.argmax(np.where(surviving, eps, -np.inf), axis=0)
                pair_bad = np.zeros_like(bad)
                pair_bad[hi[over], np.where(over)[0]] = True
                bad |= pair_bad
            # flag_only: counted above, nothing masked.

    n_bad = _mask_probe_cells(ds, bad & finite)
    info["spectral_qc_rejected_fraction"] = float(n_bad / n_finite) if n_finite else 0.0
    logger.info(
        "%s: spectral_qc cut %d of %d finite (probe,segment) cells "
        "(FM %d cells, var_resolved %d cells, pair %d windows, policy=%s)",
        file_label,
        n_bad,
        n_finite,
        info["spectral_qc_n_cut_FM"],
        info["spectral_qc_n_cut_var_resolved"],
        info["spectral_qc_n_pair_windows_flagged"],
        pair_policy,
    )
    return info


def _apply_fom_cut(ds, fom_max: float, file_label: str, two_sided: bool = False) -> int:
    """NaN per-probe per-segment values where the fom fails its cut.

    With ``two_sided=False`` (epsilon): ``fom >= fom_max``.
    With ``two_sided=True`` (chi): ``fom >= fom_max`` OR ``fom <= 1/fom_max``.
    The chi fom is an obs/model VARIANCE RATIO that is bad far from 1.0 in either
    direction, so a model that overestimates observed variance (fom << 1) must be
    cut too, not only a high fom.

    Operates on the (probe, time) array set returned by the diss / chi
    stages. Mutates *ds* in place; returns the count of (probe, segment)
    pairs that were NaN'd.

    The FOM cut runs *before* ``mk_epsilon_mean`` / ``mk_chi_mean`` so
    the per-probe drops are reflected in the geometric-mean and
    log-sigma aggregates (a probe with bad FOM at one time step contributes
    nothing to the combined estimate at that step, while the other
    probe still does).

    Variables masked:
    - ``epsilon`` / ``chi`` (probe, time) — set NaN at flagged cells.
    - ``e_N`` / ``chi_N`` (time,) — set NaN at the time slots where
      probe ``N`` was flagged. ``mk_*_mean`` prefers these companions
      so they need to agree.

    Other per-probe metadata vars (``fom``, ``K_max``, ``kB`` etc.) are
    left untouched — they're useful even at flagged segments for QC
    and post-hoc diagnostics.
    """
    import numpy as np

    if "fom" not in ds or "probe" not in ds.dims:
        return 0
    fom = ds["fom"].values
    bad = np.isfinite(fom) & (fom >= fom_max)
    if two_sided and fom_max > 0:
        bad = bad | (np.isfinite(fom) & (fom <= 1.0 / fom_max))
    if not bad.any():
        return 0
    n_bad = _mask_probe_cells(ds, bad)

    logger.info(
        "%s: fom_max=%g cut %d (probe,segment) cells",
        file_label,
        fom_max,
        n_bad,
    )
    return n_bad


def _time_epoch_seconds(da) -> Any:
    """Convert a time variable to float64 epoch seconds (ndarray).

    Handles both decoded (datetime64) and undecoded (float + CF
    "seconds since ..." units) representations, so arrays from different
    open modes can be paired on one time base.
    """
    import numpy as np

    vals = np.asarray(da.values)
    if np.issubdtype(vals.dtype, np.datetime64):
        return vals.astype("datetime64[ns]").astype("int64") / 1e9
    units = str(da.attrs.get("units", ""))
    if " since " in units:
        # np.datetime64 rejects timezone-aware strings; these stamps are UTC.
        origin = units.split(" since ", 1)[1].strip()
        origin = origin.replace("Z", "").replace("+00:00", "")
        origin_s = np.datetime64(origin).astype("datetime64[ns]").astype("int64") / 1e9
        return vals.astype(np.float64) + origin_s
    return vals.astype(np.float64)


#: Plausible range for a seawater reference temperature, deg C (issue #166).
#: The seawater freezing point at 35 PSU is about -1.9 C and the warmest open
#: surface water is about 36 C, so this is wide enough that no real ocean sample
#: is rejected. It exists to catch a DEAD sensor, not to QC oceanography.
REFERENCE_T_MIN = -2.5
REFERENCE_T_MAX = 40.0


def _gate_reference_temperature(T, T_name: str, file_label: str):
    """NaN reference-temperature samples that are not physically possible (#166).

    A railed thermistor is the motivating case: across the CasperWest corpus
    ``T1`` sat at ~58.46 C for every sample, and because the reference
    temperature feeds BOTH ``gsw.SP_from_C`` and ``sorted_stratification`` it
    corrupted salinity, viscosity and N2 together -- epsilon came out ~5.3x low
    **with green QC**, because nothing downstream asks whether the temperature
    was possible. Late ARCTERX-2023 MR685 files carry the same rail.

    Bad samples are NaN'd rather than the profile rejected, so an isolated spike
    costs one sample; a fully railed channel then leaves too few finite salinity
    samples and the existing fall-through to fixed 35 PSU takes over. That is
    why this never raises.

    Warns once per profile, naming the observed range -- "fewer than two finite
    salinity samples" downstream does not tell anyone their sensor is dead.
    """
    import numpy as np

    arr = np.asarray(T, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return arr
    bad = finite & ((arr < REFERENCE_T_MIN) | (arr > REFERENCE_T_MAX))
    n_bad = int(np.count_nonzero(bad))
    if not n_bad:
        return arr
    lo, hi = float(np.min(arr[bad])), float(np.max(arr[bad]))
    out = arr.copy()
    out[bad] = np.nan
    logger.warning(
        "%s: %s has %d of %d finite sample(s) outside the plausible seawater "
        "range [%.1f, %.1f] C (offending values span %.4g to %.4g); those "
        "samples are discarded. The reference temperature feeds salinity, "
        "viscosity and N2, so a railed sensor biases epsilon and the mixing "
        "products without tripping any other QC (issue #166).",
        file_label,
        T_name,
        n_bad,
        int(np.count_nonzero(finite)),
        REFERENCE_T_MIN,
        REFERENCE_T_MAX,
        lo,
        hi,
    )
    return out


def _compute_slow_stratification(
    pf, profiles, T_name, C_name, window, sal_source=None, sort=_DEFAULT_SORT, diag=None,
    resolution=_DEFAULT_SORT_RESOLUTION,
):
    """Per-cast sorted N2/dT/dz on the full slow grid (NaN outside casts).

    Computes background stratification once per detected cast with
    :func:`profile_stratification` on a *window*-dbar scale, then interpolates
    each cast's coarse result onto the slow pressure grid. Returns
    ``(N2_full, dTdz_full, sal_note)`` aligned with the slow channels —
    *sal_note* records the salinity source actually used, for the N2 channel
    comment — or ``(None, None, None)`` when pressure/temperature are
    unavailable.

    *sal_source* selects the salinity: ``None`` (or ``"measured"``) derives it
    from conductivity via TEOS-10 when present *and* the derived salinity has
    at least two finite samples (else 35 PSU); a number applies that fixed
    PSU; ``"hotel"``/``"hotel:<var>"`` uses a hotel-injected slow salinity
    channel. Non-finite samples in a hotel channel are interp-filled **per
    cast** (with the in-cast counts noted in *sal_note*); a channel — or a
    cast slice — with fewer than two finite samples falls back to
    conductivity/35 PSU with the reason noted. Position defaults to 0/0 (a
    <0.3% gravity and negligible salinity-anomaly effect on N2).

    *sort* is ``stratification.sort`` (see ``processing.mixing.SORT_MODES``).
    *diag*, when a dict, receives ``"kappas"`` (a ``KappaSummary`` per cast with
    a per-sample salinity, under any sort) and
    ``"S_full"`` (the practical salinity used on the slow grid, NaN outside
    casts), which the FP07 dT/dz path reuses.
    """
    import gsw
    import numpy as np

    from odas_tpw.processing.mixing import (
        SALINITY_BASIS,
        kappa_summary,
        pool_se_basis,
        profile_stratification_full,
    )

    P = pf.channels.get("P")
    T = pf.channels.get(T_name)
    if P is None or T is None:
        return None, None, None
    P = np.asarray(P, dtype=np.float64)
    T = _gate_reference_temperature(T, T_name, Path(str(getattr(pf, "filepath", "?"))).name)
    C = pf.channels.get(C_name)
    # Only usable if conductivity is a slow channel aligned with P/T; a fast C
    # would be silently misaligned by the slow-index slice below.
    if C is not None and getattr(pf, "is_fast", lambda _n: False)(C_name):
        C = None
    C = np.asarray(C, dtype=np.float64) if C is not None else None

    n = len(P)
    # Optional whole-cast salinity override (per-slow-sample); None -> derive
    # from C per cast in the loop below. sal_note records the source actually
    # used, for the N2 channel comment (never claim hotel salinity when no
    # finite hotel sample contributed).
    sal_arr = None
    hotel_raw = None
    hotel_t = None
    hotel_max_gap = None
    hv = None
    sal_note = None
    hotel_reason = None  # why a requested hotel channel was not used
    if isinstance(sal_source, (int, float)) and not isinstance(sal_source, bool):
        sal_arr = np.full(n, float(sal_source))
        sal_note = f"fixed {float(sal_source):g} PSU"
    elif (hv := _hotel_salinity_var(sal_source)) is not None:
        cand = pf.channels.get(hv)
        if cand is None or len(cand) != n:
            logger.warning(
                "stratification salinity=%r but no matching %r slow channel; "
                "using conductivity/35 PSU",
                sal_source,
                hv,
            )
            hotel_reason = (
                f"hotel channel {hv!r} missing"
                if cand is None
                else f"hotel channel {hv!r} length mismatch"
            )
        else:
            raw = np.asarray(cand, dtype=np.float64)
            n_finite = int(np.isfinite(raw).sum())
            if n_finite < 2:
                logger.warning(
                    "stratification salinity from hotel channel %r has %d finite "
                    "sample(s) (fewer than two); falling back to conductivity/35 PSU",
                    hv,
                    n_finite,
                )
                hotel_reason = (
                    f"hotel channel {hv!r} entirely non-finite"
                    if n_finite == 0
                    else f"hotel channel {hv!r} has a single finite sample"
                )
            else:
                hotel_raw = raw  # scrubbed per cast in the loop below
                # Honour the merge's gap gate when refilling (see
                # _fill_nonfinite_by_interp); None = unlimited.
                hotel_max_gap = pf.channel_info.get(hv, {}).get("hotel_max_gap")
                t_cand = getattr(pf, "t_slow", None)
                if t_cand is not None and len(t_cand) == n:
                    hotel_t = np.asarray(t_cand, dtype=np.float64)

    # Conductivity fallback — gate the DERIVED salinity, not the channel's
    # mere presence: SP_from_C returns NaN samplewise on bad conductivity, so
    # an all-NaN (or single-finite) result would silently NaN out N2 for
    # every cast while sal_note claimed C-derived salinity. Same <2-finite
    # convention as the hotel channel. SP_from_C is a pointwise conversion,
    # so converting once on the full slow grid is identical to the per-cast
    # conversion it replaces. Non-finite samples within a >=2-finite SP keep
    # the existing per-window masking inside profile_stratification
    # (interp-filling the derived SP is a W5 candidate).
    SP = None
    cond_reason = None  # why a present conductivity channel was not used
    if sal_arr is None and C is not None:
        SP_cand = gsw.SP_from_C(C, T, P)
        n_finite_sp = int(np.isfinite(SP_cand).sum())
        if n_finite_sp >= 2:
            SP = SP_cand
        else:
            logger.warning(
                "stratification %s yielded %d finite salinity sample(s) (fewer "
                "than two) via SP_from_C; using fixed 35 PSU",
                C_name,
                n_finite_sp,
            )
            cond_reason = (
                f"{C_name} present but yielded no finite salinity"
                if n_finite_sp == 0
                else f"{C_name} present but yielded a single finite salinity sample"
            )
    if sal_note is None and hotel_raw is None:
        if SP is not None:
            sal_note = f"practical salinity from {C_name}/{T_name}/P (TEOS-10)"
            if hotel_reason is not None:
                sal_note += f" ({hotel_reason})"
        else:
            cond_part = (
                cond_reason
                if cond_reason is not None
                else (f"no {C_name}" if hotel_reason is not None else "no conductivity channel")
            )
            missing = f"{hotel_reason}; {cond_part}" if hotel_reason is not None else cond_part
            sal_note = (
                f"salinity assumed 35 PSU ({missing}); N2 reflects temperature "
                "stratification only"
            )

    N2_full = np.full(n, np.nan)
    dTdz_full = np.full(n, np.nan)
    N2_se_full = np.full(n, np.nan)
    dTdz_se_full = np.full(n, np.nan)
    S_full = np.full(n, np.nan)
    kappas: list[Any] = []
    # Per cast: its void notes and its basis (pooled below; a file is void
    # only when every cast is).
    cast_void: dict[str, list[str]] = {"N2": [], "dTdz": []}
    cast_basis: dict[str, list[str]] = {"N2": [], "dTdz": []}
    # The same for EVERY cast, aligned with *profiles*: its own (basis, void),
    # ("", "") where it has no window. Its profile file says what it rests on.
    per_cast: list[dict[str, tuple[str, str]]] = []
    short_n = short_of = 0  # windows without an error, of those with a value
    # Which samples of a merged (hotel) temperature / conductivity / salinity
    # stand for a real source sample; None for the instrument's own channels.
    t_mask = _measured_mask(pf, T_name, n)
    c_mask = _measured_mask(pf, C_name, n) if C is not None else None
    hotel_mask = None
    if hotel_raw is not None and (hotel_mask := _measured_mask(pf, hv, n)) is not None:
        hotel_mask = hotel_mask & np.isfinite(hotel_raw)  # a refilled sample is not real
    n_interp = n_held = n_in_cast = n_fallback_casts = 0
    for s, e in profiles:
        sl = slice(s, e + 1)
        P_c, T_c = P[sl], T[sl]
        S_c: Any = None  # None -> profile_stratification assumes 35 PSU
        used_hotel = used_cond = False
        if sal_arr is not None:
            S_c = sal_arr[sl]
        elif hotel_raw is not None:
            # Scrub each cast slice INDEPENDENTLY — never across cast
            # boundaries: index-space interpolation through the inter-cast
            # span would blend cast-1's deep salinity toward cast-2's shallow
            # salinity, fabricating a wrong-sign within-cast dS/dz (and a
            # collapsed N2) in the samples adjacent to the boundary. A cast
            # slice with <2 finite samples falls back to conductivity/35.
            n_in_cast += e + 1 - s
            filled = _fill_nonfinite_by_interp(
                hotel_raw[sl],
                t=None if hotel_t is None else hotel_t[sl],
                max_gap=hotel_max_gap,
            )
            if filled is None:
                n_fallback_casts += 1
                if SP is not None:
                    S_c = SP[sl]
                    used_cond = True
            else:
                S_c, n_i, n_h = filled
                n_interp += n_i
                n_held += n_h
                used_hotel = True
        elif SP is not None:
            S_c = SP[sl]
            used_cond = True
        s_mask = _salinity_measured(t_mask, c_mask, hotel_mask, used_hotel, used_cond)
        res = profile_stratification_full(
            P_c, T_c, S=S_c, window=window, sort=sort, resolution=resolution,
            T_measured=None if t_mask is None else t_mask[sl],
            S_measured=None if s_mask is None else s_mask[sl],
        )
        target_P, N2, dTdz = res.target_P, res.N2, res.dTdz
        if len(target_P):
            cast_void["N2"].append(res.N2_se_note)
            cast_void["dTdz"].append(res.dTdz_se_note)
            cast_basis["N2"].append("" if res.N2_se_note else res.se_basis)
            cast_basis["dTdz"].append(
                ""
                if res.dTdz_se_note or res.se_basis.startswith(SALINITY_BASIS)
                else res.se_basis
            )
            per_cast.append({k: (cast_basis[k][-1], cast_void[k][-1]) for k in cast_basis})
        else:
            per_cast.append({k: ("", "") for k in cast_basis})
        short_n += res.se_short[0]
        short_of += res.se_short[1]
        # kappa needs a salinity that varies sample to sample; a fixed one
        # makes the density and temperature orders coincide.
        if S_c is not None and sal_arr is None:
            kappas.append(kappa_summary(res.dTdz_rho, res.dTdz_T, res.target_P))
        S_full[sl] = 35.0 if S_c is None else S_c
        good = np.isfinite(N2)
        if good.sum() >= 2:
            N2_full[sl] = np.interp(P_c, target_P[good], N2[good])
        good_d = np.isfinite(dTdz)
        if good_d.sum() >= 2:
            dTdz_full[sl] = np.interp(P_c, target_P[good_d], dTdz[good_d])
        # The standard errors ride the same interpolation as their values.
        N2_se_full[sl] = _interp_se(P_c, target_P, N2, res.N2_se)
        dTdz_se_full[sl] = _interp_se(P_c, target_P, dTdz, res.dTdz_se)

    if hotel_raw is not None:
        sal_note = f"salinity from hotel channel {hv!r}" + _fill_note_annotation(
            n_interp, n_held, n_in_cast, per_cast=True
        )
        if n_fallback_casts:
            sal_note += (
                f"; {n_fallback_casts} cast(s) with <2 finite hotel samples "
                "fell back to conductivity/35 PSU"
            )
        if n_interp or n_held or n_fallback_casts:
            logger.warning(
                "stratification salinity from hotel channel %r: %d/%d in-cast "
                "sample(s) interpolated, %d/%d edge-held%s",
                hv,
                n_interp,
                n_in_cast,
                n_held,
                n_in_cast,
                f"; {n_fallback_casts} cast(s) fell back to conductivity/35 PSU"
                if n_fallback_casts
                else "",
            )
    if diag is not None:
        diag["kappas"] = kappas
        diag["S_full"] = S_full
        diag["N2_se_full"] = N2_se_full
        diag["dTdz_se_full"] = dTdz_se_full
        for key in ("N2", "dTdz"):
            basis, void = pool_se_basis(cast_basis[key], cast_void[key])
            diag[f"{key}_se_basis"] = basis
            diag[f"{key}_se_void"] = void
        diag["cast_se"] = per_cast
        diag["se_short"] = (short_n, short_of)
    return N2_full, dTdz_full, sal_note


#: Wording for each ``stratification.sort`` in the N2 comments.
_SORT_PHRASE = {
    "density": "Thorpe-sorted to a stable profile (overturns removed)",
    "temperature": (
        "sorted by conservative temperature along the trend of a fit over five "
        "windows, in measured order where that trend is unresolved; each parcel "
        "keeps its own salinity, so N2 is not forced positive (salinity noise "
        "makes some windows negative)"
    ),
    "none": "in measured order (unsorted; N2 can be negative)",
}
_TSORT_PHRASE = (
    "temperature-sorted (along the trend of a fit over five windows; as measured "
    "where that trend is unresolved)"
)


def _fp07_sort(sort: str) -> str:
    """The order an FP07 gradient uses: a density order needs a co-registered S."""
    return "none" if sort == "none" else "temperature"


def _boxcar_nan(x, n: int):
    """Centered running mean over *n* samples that skips NaN (NaN where none finite)."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    n = min(int(n), len(x))
    n -= 1 - n % 2  # odd, so the mean is centered on its sample
    if n <= 1:
        return x
    finite = np.isfinite(x)
    kernel = np.ones(n)
    num = np.convolve(np.where(finite, x, 0.0), kernel, mode="same")
    den = np.convolve(finite.astype(np.float64), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def _fp07_to_slow(values, t_src, t_slow, fs_ratio: float):
    """An FP07 series on the slow grid.

    A fast channel is box-car averaged over one slow interval and interpolated
    onto *t_slow*: sorting a noisy 512 Hz series would bias a weak gradient
    steep, and both stratification products then use the same slow grid as P. A
    series already on *t_slow* (same length) is returned as is.
    """
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    t_slow = np.asarray(t_slow, dtype=np.float64)
    if len(v) == len(t_slow):
        return v
    t_src = np.asarray(t_src, dtype=np.float64)
    sm = _boxcar_nan(v, max(1, round(fs_ratio)))
    ok = np.isfinite(sm) & np.isfinite(t_src)
    if ok.sum() < 2:
        return np.full(len(t_slow), np.nan)
    out = np.interp(t_slow, t_src[ok], sm[ok], left=np.nan, right=np.nan)
    return out


def _fp07_note(probes: list[tuple[str, str]], sort: str, scale: str) -> str:
    """dTdz comment for an FP07-sourced gradient."""
    which = ", ".join(f"{name} ({cal})" for name, cal in probes)
    order = "unsorted" if sort == "none" else _TSORT_PHRASE
    return (
        f"Least-squares slope of {order} conservative temperature vs depth over "
        f"each {scale}, from the FP07 thermistor(s) {which}: slow-rate (box-car "
        "averaged where the channel is fast), one median salinity per window for "
        "the conservative-temperature conversion, mean of the per-probe slopes. "
        "N2 is from the CT pair."
    )


def _ct_dtdz_note(T_name: str, sort: str, scale: str) -> str:
    """dTdz comment for a CT-sourced gradient."""
    order = {
        "density": "density-sorted (Thorpe)",
        "temperature": _TSORT_PHRASE,
        "none": "unsorted",
    }[sort]
    return (
        f"Least-squares slope of the {order} conservative temperature ({T_name}) vs "
        f"depth over each {scale}."
    )


def _fp07_dead(x, ref, mask) -> str | None:
    """Why an FP07 series cannot give a background gradient, or None if it can.

    *mask* selects the in-cast samples. A bead can be dead and still in range: a
    Rockland test plug reads a constant (the config's T_0), whose slope of zero
    would halve a two-probe mean and put K_T 4x high. So, over the casts:

    - at least half the samples finite;
    - against the reference temperature *ref* (``ct.T_name``), when it has 100
      finite overlapping samples spanning at least 0.05 K: a regression slope
      within [0.5, 2] and a correlation of at least 0.9 -- loose enough for an
      uncalibrated bead and a lagged reference;
    - without one: a range of at least 0.01 K.
    """
    import numpy as np

    xs = x[mask]
    if xs.size == 0 or np.isfinite(xs).mean() < 0.5:
        return "mostly non-finite in the casts"
    if ref is not None:
        rs = ref[mask]
        ok = np.isfinite(xs) & np.isfinite(rs)
        if ok.sum() >= 100 and np.ptp(rs[ok]) >= 0.05:
            slope = float(np.polyfit(rs[ok], xs[ok], 1)[0])
            corr = float(np.corrcoef(rs[ok], xs[ok])[0, 1])
            if not (0.5 <= slope <= 2.0 and corr >= 0.9):
                return f"does not track the reference (slope {slope:.2f}, r {corr:.2f})"
            return None
    if np.ptp(xs[np.isfinite(xs)]) < 0.01:
        return "flat (range under 0.01 K)"
    return None


def _slow_fp07_gradient(
    pf, profiles, window: float, sort: str, S_full, file_label: str, ref,
    resolution: str = _DEFAULT_SORT_RESOLUTION,
):
    """Per-cast FP07 dT/dz on the full slow grid.

    The FP07 analog of the dTdz half of :func:`_compute_slow_stratification`,
    on the same casts, after the FP07 calibration. Returns ``(dTdz_full, info)``
    with *info* ``{"probes": [(name, calibration tag)], "dropped": {name:
    reason}, "se": standard error of dTdz_full, "cast_se_void": per cast of
    *profiles*, why its standard error is NaN ("" where it has one, or no
    gradient), "se_basis" / "se_void": those pooled over the casts with a
    gradient (``pool_se_basis``)}``, or ``(None, reason)`` when no FP07 channel
    yields a gradient. A cast's error is void where no probe gives it one; the
    reason is each used probe's in that cast.
    *ref* is the reference temperature on the slow grid for :func:`_fp07_dead`.
    """
    import numpy as np

    from odas_tpw.perturb.fp07_cal import _find_fp07_channels
    from odas_tpw.processing.mixing import (
        pool_se_basis,
        profile_temperature_gradient,
        sample_independence,
    )

    P = pf.channels.get("P")
    if P is None:
        return None, "no P channel"
    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    names = _find_fp07_channels(pf)
    if not names:
        return None, "no FP07 channel"
    t_slow = getattr(pf, "t_slow", None)
    t_fast = getattr(pf, "t_fast", None)
    ratio = float(pf.fs_fast) / float(pf.fs_slow)
    in_cast = np.zeros(n, dtype=bool)
    for s, e in profiles:
        in_cast[s : e + 1] = True
    dropped: dict[str, str] = {}
    series = []
    for name in names:
        # Gate rails BEFORE any box-car: averaging smears a 58 C rail sample into
        # an in-range spike the gate would pass.
        x = _gate_reference_temperature(
            np.asarray(pf.channels[name], dtype=np.float64), name, file_label
        )
        if len(x) != n:
            if t_slow is None or t_fast is None or len(x) != len(t_fast):
                dropped[name] = "on neither the slow nor the fast grid"
                continue
            x = _fp07_to_slow(x, t_fast, t_slow, ratio)
        why = _fp07_dead(x, ref, in_cast)
        if why:
            dropped[name] = why
            continue
        series.append((name, x))
    if not series:
        detail = "; ".join(f"{k} {v}" for k, v in dropped.items())
        return None, f"no usable FP07 channel ({detail or 'none found'})"

    fsort = _fp07_sort(sort)
    per_probe = {name: np.full(n, np.nan) for name, _ in series}
    per_probe_se = {name: np.full(n, np.nan) for name, _ in series}
    cast_notes: list[dict[str, str]] = []  # per cast: why a probe's error is NaN
    for s, e in profiles:
        notes: dict[str, str] = {}
        cast_notes.append(notes)
        sl = slice(s, e + 1)
        P_c = P[sl]
        S_c = None if S_full is None else S_full[sl]
        for name, x in series:
            tp, d, d_se = profile_temperature_gradient(
                P_c, x[sl], S=S_c, window=window, sort=fsort, resolution=resolution,
                return_se=True,
            )
            good = np.isfinite(d)
            if good.sum() >= 2:
                per_probe[name][sl] = np.interp(P_c, tp[good], d[good])
                good_se = good & np.isfinite(d_se)
                if good_se.sum() >= 2:
                    per_probe_se[name][sl] = np.interp(P_c, tp[good_se], d_se[good_se])
                else:
                    ok_c = np.isfinite(P_c) & np.isfinite(x[sl])
                    why = sample_independence(x[sl][ok_c])
                    if why:
                        notes[name] = why
    used = [name for name, arr in per_probe.items() if np.isfinite(arr).any()]
    for name in per_probe:
        if name not in used:
            dropped[name] = "yielded no gradient"
    if not used:
        return None, "no FP07 channel yielded a gradient"
    stack = np.vstack([per_probe[name] for name in used])
    with np.errstate(invalid="ignore"), _suppress_mean_of_empty():
        dTdz_full = np.nanmean(stack, axis=0)
    probes = [
        (name, pf.channel_info.get(name, {}).get("calibration") or "embedded coefficients")
        for name in used
    ]
    se_full = _mean_se(
        [np.where(np.isfinite(per_probe[name]), per_probe_se[name], np.nan) for name in used]
    )
    # Per cast, as the reference's casts are (_compute_slow_stratification): a
    # note for the whole file put every cast's error in the void when any one
    # cast's was (and said "dTdz_se is NaN" of a file whose other casts had one).
    cast_void: list[str] = []
    pooled_void: list[str] = []
    for (s, e), notes in zip(profiles, cast_notes, strict=True):
        sl = slice(s, e + 1)
        has_gradient = bool(np.isfinite(dTdz_full[sl]).any())
        void = (
            "; ".join(f"{k}: {v}" for k, v in notes.items() if k in used)
            if has_gradient and not np.isfinite(se_full[sl]).any()
            else ""
        )
        cast_void.append(void)
        if has_gradient:
            pooled_void.append(void)
    se_basis, se_void = pool_se_basis([""] * len(pooled_void), pooled_void)
    return dTdz_full, {
        "probes": probes,
        "dropped": dropped,
        "se": se_full,
        "cast_se_void": cast_void,
        "se_basis": se_basis,
        "se_void": se_void,
    }


def _kappa_report(summaries, label: str, sort: str) -> tuple[str, dict | None]:
    """Comment fragment and run-notice record from per-cast KappaSummary values."""
    import numpy as np

    from odas_tpw.processing.mixing import kappa_is_low, kappa_warning

    rows = [k for k in summaries if np.isfinite(k.overall) or np.isfinite(k.worst)]
    if not rows:
        return "", None
    lows = [k for k in rows if kappa_is_low(k)]
    med = float(np.nanmedian([k.overall for k in rows]))
    worst = min(lows or rows, key=lambda k: np.nanmin([k.worst, k.overall]))
    note = (
        f" sort_kappa (density- over temperature-sorted dT/dz; 1 = salinity leaves "
        f"the temperature order alone): median {med:.2f} over {len(rows)} cast(s), "
        f"{len(lows)} flagged (below 0.8 over the cast or 0.6 in a 50-dbar band)."
    )
    record = None
    if lows:
        msg = kappa_warning(worst, f"{label} ({len(lows)} of {len(rows)} casts below)", sort)
        if msg:
            logger.warning(msg)
        record = {
            "n_low": len(lows),
            "n": len(rows),
            "worst": float(np.nanmin([worst.worst, worst.overall])),
            "worst_P": float(worst.worst_P),
        }
    return note, record


def _inject_slow_stratification(
    pf, profiles, strat_cfg, ct_cfg, file_label: str, cast_attrs: list | None = None
) -> dict:
    """Compute the profile product's N2/dTdz and inject them as slow channels.

    Returns the run-notice record for this file (``kappa``, ``fp07_fallback``,
    ``se_void`` and/or ``se_basis`` keys; empty when there is nothing to say).
    Never raises:
    a failure logs a warning and leaves the channels out, as before.

    ``pf.channel_info`` describes the FILE: its ``se_basis`` / ``se_void`` pool
    every cast. *cast_attrs*, when a list, is filled with one entry per cast of
    *profiles*: ``{channel: {attribute: text}}``, the cast's own ``se_basis`` /
    ``se_void`` ("" for none), which ``extract_profiles`` writes in place of the
    file's into that cast's profile file. A profile file holding the file's text
    counted each cast as all of them when the profiles were binned.
    """
    out: dict[str, Any] = {}
    sort = strat_cfg.get("sort") or _DEFAULT_SORT
    resolution = _strat_resolution(strat_cfg)
    src = strat_cfg.get("dTdz_source") or "ct"
    T_name = ct_cfg.get("T_name", "JAC_T")
    C_name = ct_cfg.get("C_name", "JAC_C")
    diag: dict[str, Any] = {}
    try:
        win = float(strat_cfg.get("window", 2.0))
        N2_full, dTdz_full, sal_note = _compute_slow_stratification(
            pf, profiles, T_name, C_name, win, strat_cfg.get("salinity"), sort=sort, diag=diag,
            resolution=resolution,
        )
    except Exception as exc:
        logger.warning("stratification failed for %s: %s", file_label, exc)
        return out
    if N2_full is None:
        return out
    scale = f"{win:g}-dbar pressure window"
    dtdz_comment = _ct_dtdz_note(T_name, sort, scale)
    dTdz_se_full = diag.get("dTdz_se_full")
    dtdz_se_void = diag.get("dTdz_se_void", "")
    # Set when the reference is an interpolated (hotel) series whose errors
    # were propagated from its real samples; an FP07 dT/dz has its own errors.
    n2_se_basis = diag.get("N2_se_basis", "")
    dtdz_se_basis = diag.get("dTdz_se_basis", "")
    source = f"ct ({T_name})"
    dtdz_order = sort  # the order the written dT/dz actually used (kappa wording)
    fp07_cast_void: list[str] | None = None  # set where the FP07 gives dT/dz
    if src == "fp07":
        ref = pf.channels.get(T_name)
        if ref is not None:
            ref = _gate_reference_temperature(ref, T_name, file_label)
            if len(ref) != len(N2_full):
                ref = None
        try:
            fp, info = _slow_fp07_gradient(
                pf, profiles, win, sort, diag.get("S_full"), file_label, ref,
                resolution=resolution,
            )
        except Exception as exc:
            fp, info = None, f"the FP07 gradient raised {exc!r}"
        if fp is None:
            logger.warning(
                "%s: stratification.dTdz_source is fp07, but %s; the profile-product "
                "dT/dz falls back to %s",
                file_label,
                info,
                T_name,
            )
            dtdz_comment += f" FP07 source requested, but {info}: fell back to {T_name}."
            source = f"ct ({T_name}; fp07 fallback)"
            out["fp07_fallback"] = str(info)
        else:
            dTdz_full = fp
            dTdz_se_full = info.get("se")
            dtdz_se_void = info.get("se_void", "")
            dtdz_se_basis = info.get("se_basis", "")
            fp07_cast_void = info.get("cast_se_void")
            dtdz_order = _fp07_sort(sort)
            dtdz_comment = _fp07_note(info["probes"], sort, scale)
            source = "fp07 (" + ", ".join(name for name, _ in info["probes"]) + ")"
            if info["dropped"]:
                dropped = "; ".join(f"{k} {v}" for k, v in info["dropped"].items())
                logger.warning("%s: FP07 dT/dz dropped %s", file_label, dropped)
                dtdz_comment += f" Dropped: {dropped}."
                out["fp07_dropped"] = dict(info["dropped"])
    kappa_note, kappa_rec = _kappa_report(
        diag.get("kappas", []), f"{file_label} profile-product stratification", dtdz_order
    )
    if kappa_rec:
        out["kappa"] = kappa_rec
    prov = f"sort={sort}; dTdz_source={source}"
    res_note = _RESOLUTION_NOTE[resolution] if sort == "temperature" else ""
    dtdz_res_note = _RESOLUTION_NOTE[resolution] if dtdz_order == "temperature" else ""
    # sort_resolution is recorded only where a temperature sort ran: it has no
    # effect under sort: density or none.
    n2_extra: dict[str, Any] = {"sort_resolution": resolution} if sort == "temperature" else {}
    dtdz_extra: dict[str, Any] = (
        {"sort_resolution": resolution} if dtdz_order == "temperature" else {}
    )
    n2_se_void = diag.get("N2_se_void", "")
    if n2_se_void:
        n2_extra["se_void"] = n2_se_void
    if dtdz_se_void:
        dtdz_extra["se_void"] = dtdz_se_void
    void_text = _se_void_text(n2_se_void, dtdz_se_void)
    if void_text:
        _warn_se_void(file_label, void_text)
        out["se_void"] = void_text
    # A partial void is stated, with its counts, on the basis line (the run
    # summary's too), not as a void: the file's other casts have errors. An
    # FP07 dT/dz's says whose it is; the reference's is N2's or the same.
    bases = [n2_se_basis or ("" if fp07_cast_void is not None else dtdz_se_basis)]
    if fp07_cast_void is not None and dtdz_se_basis:
        bases.append(f"FP07 dTdz_se: {dtdz_se_basis}")
    if any(bases):
        out["se_basis"] = ". ".join(b for b in bases if b)
        _log_se_basis(file_label, out["se_basis"])
    for se_name, se_full, se_attrs, extra, basis in (
        ("N2_se", diag.get("N2_se_full"), _N2_SE_ATTRS, n2_extra, n2_se_basis),
        ("dTdz_se", dTdz_se_full, _DTDZ_SE_ATTRS, dtdz_extra, dtdz_se_basis),
    ):
        if se_full is not None:
            pf.channels[se_name] = se_full
            pf.channel_info[se_name] = {
                **se_attrs,
                "type": "derived",
                "name": se_name,
                "stratification": prov,
                **extra,
                # Not beside se_void: a void error rests on nothing.
                **({"se_basis": basis} if basis and "se_void" not in extra else {}),
            }
    pf.channels["N2"] = N2_full
    pf.channel_info["N2"] = {
        "units": "s-2",
        "type": "derived",
        "name": "N2",
        "long_name": f"buoyancy frequency squared (background, {win:g}-dbar window)",
        "comment": (
            f"TEOS-10 N2 over a {scale}, {_SORT_PHRASE[sort]}; {sal_note}. "
            "Background (profile) scale -- distinct from the dissipation/chi-window "
            f"N2 in the diss/chi products.{kappa_note}{res_note}"
        ),
        "stratification": prov,
        **n2_extra,
    }
    pf.channels["dTdz"] = dTdz_full
    pf.channel_info["dTdz"] = {
        "units": "K m-1",
        "type": "derived",
        "name": "dTdz",
        "long_name": f"background temperature gradient (positive down, {win:g}-dbar window)",
        "comment": dtdz_comment + dtdz_res_note,
        "stratification": prov,
        **dtdz_extra,
    }
    per_cast = diag.get("cast_se")
    if cast_attrs is not None and per_cast is not None:
        if fp07_cast_void is not None:  # an FP07 dT/dz: its own casts' texts
            per_cast = [
                {**cast, "dTdz": ("", void)}
                for cast, void in zip(per_cast, fp07_cast_void, strict=True)
            ]
        cast_attrs[:] = [_cast_se_attrs(cast, ("N2", "dTdz")) for cast in per_cast]
    return out


def _profile_cast_attrs(
    profiles: list[tuple[int, int]],
    casts: list[tuple[int, int]],
    cast_attrs: list[dict[str, dict[str, str]]],
) -> list[dict[str, dict[str, str]]] | None:
    """Each profile's entry of *cast_attrs*: that of the detected cast it lies in.

    The top-trim and bottom adjustment only shorten a cast, so every profile
    lies in exactly one of *casts*. None when there are no per-cast attributes
    (stratification off or failed: the file's own, if any, stand). A profile in
    no cast or in several is an internal error, raised rather than given
    another cast's text, or the file's, which counts each cast as all of them.
    """
    if not cast_attrs:
        return None
    if len(cast_attrs) != len(casts):
        raise RuntimeError(
            f"{len(cast_attrs)} per-cast standard-error records for {len(casts)} casts"
        )
    out = []
    for s, e in profiles:
        owners = [i for i, (cs, ce) in enumerate(casts) if cs <= s and e <= ce]
        if len(owners) != 1:
            raise RuntimeError(
                f"profile at slow samples {s}-{e} lies in {len(owners)} detected casts, "
                "not one: its standard-error text cannot be told"
            )
        out.append(cast_attrs[owners[0]])
    return out


def _cast_se_attrs(cast: dict, keys: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """One cast's ``se_basis`` / ``se_void`` for its profile file ("" removes one).

    As the file's are set: a void error on the error and its value, a basis on
    the error only and never beside a void.
    """
    attrs: dict[str, dict[str, str]] = {}
    for key in keys:
        basis, void = cast[key]
        attrs[f"{key}_se"] = {"se_void": void, "se_basis": "" if void else basis}
        attrs[key] = {"se_void": void}
    return attrs


@contextlib.contextmanager
def _suppress_mean_of_empty():
    """Silence numpy's 'Mean of empty slice' for all-NaN columns (they stay NaN)."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        yield


def _window_stratification_for_profile(
    prof_path,
    win_t,
    half_w,
    T_name: str,
    C_name: str,
    file_label: str,
    sal_source=None,
    sort: str = _DEFAULT_SORT,
    dTdz_source: str = "ct",
    diag: dict | None = None,
    scale_name: str = "dissipation",
    resolution: str = _DEFAULT_SORT_RESOLUTION,
):
    """Sorted N2/dTdz at window times *win_t* from a profile's CTD channels.

    *resolution* is ``stratification.sort_resolution``. *diag*, when a dict,
    also receives ``"N2_se"`` and ``"dTdz_se"``, the standard errors of the two
    returned arrays, ``"N2_se_void"`` / ``"dTdz_se_void"`` (why one is NaN
    throughout, "" when it stands), ``"N2_se_basis"`` / ``"dTdz_se_basis"``
    (what an error rests on when the reference is an interpolated hotel series
    whose real samples the profile file marks, else ""), and
    ``"sort_resolution"``.

    Returns ``(N2, dTdz, sal_note)`` evaluated on the *win_t* grid, or ``None``
    when the profile cannot be read or lacks t_slow/P/T. *sal_source* selects the
    salinity: ``None`` (or ``"measured"``) uses the profile's own conductivity
    via TEOS-10 when present and the derived salinity has at least two finite
    samples, else 35 PSU; a number applies that fixed PSU;
    ``"hotel"``/``"hotel:<var>"`` uses a hotel-injected salinity channel. The
    choice is recorded in *sal_note*, truthfully: non-finite samples in a
    hotel-sourced salinity are interp-filled (with the count noted), and an
    entirely non-finite channel falls back to conductivity/35 PSU with the
    reason noted. Shared by the diss and chi products, each
    evaluating stratification at its own window scale (the diss path passes
    diss_length_seconds/2, the chi path 0.5*chi diss_length/fs), so the two
    coincide only when their diss_length/fft_length settings match.

    *sort* and *dTdz_source* are ``stratification.sort`` / ``.dTdz_source``.
    With ``dTdz_source="fp07"`` dTdz comes from the profile's FP07 channels
    (:func:`_window_fp07_gradient`); if none is usable, or that path raises, it
    falls back to *T_name* with the reason recorded -- a stratification problem
    must never cost the caller its epsilon or chi product. *diag*, when a dict,
    receives ``"dTdz_comment"``, ``"stratification"`` (a short provenance
    string), ``"kappa"`` (a ``KappaSummary`` or None) and, on a fallback,
    ``"fp07_fallback"`` / ``"fp07_dropped"``.
    """
    import gsw
    import numpy as np
    import xarray as xr

    from odas_tpw.processing.mixing import SALINITY_BASIS, kappa_summary, sorted_stratification

    try:
        prof = xr.open_dataset(prof_path, decode_times=False)
    except Exception as exc:
        logger.info(
            "stratification skipped for %s: cannot read profile (%s)",
            file_label,
            exc,
        )
        return None
    with prof:
        if any(v not in prof for v in ("t_slow", "P", T_name)):
            logger.info(
                "stratification skipped for %s: profile lacks t_slow/P/%s",
                file_label,
                T_name,
            )
            return None
        t_slow = _time_epoch_seconds(prof["t_slow"])
        P = prof["P"].values.astype(np.float64)
        T = _gate_reference_temperature(
            prof[T_name].values.astype(np.float64), T_name, file_label
        )
        lat = float(prof["lat"].values) if "lat" in prof else np.nan
        lon = float(prof["lon"].values) if "lon" in prof else np.nan
        lat = 0.0 if not np.isfinite(lat) else lat
        lon = 0.0 if not np.isfinite(lon) else lon
        # Real samples of a merged (hotel) temperature / conductivity, from the
        # per-profile file (None for the instrument's own channels).
        t_mask = _profile_measured_mask(prof, T_name, len(P))
        s_mask = None
        hv = _hotel_salinity_var(sal_source)
        # Resolve a requested hotel channel up front. It must be on the
        # profile's slow grid (same length as P/t_slow) or
        # sorted_stratification's boolean-mask slice raises, and it must hold
        # at least two finite samples — an all-NaN merged channel (or a fully
        # bad "hotel:<var>" derived variable) would otherwise mask every
        # window and NaN out all mixing products, and a single finite sample
        # would constant-fill the whole profile. Non-finite samples are
        # interp-filled (see _fill_nonfinite_by_interp for why never a
        # constant fill). On any failure, record why and fall through to
        # conductivity/35 rather than dropping the whole product (matches the
        # slow-path guard).
        S_hotel = None
        hotel_note = ""
        hotel_reason = None  # why a requested hotel channel was not used
        if hv is not None:
            if hv not in prof:
                hotel_reason = f"hotel channel {hv!r} missing"
            elif prof[hv].shape[0] != len(P):
                logger.warning(
                    "stratification salinity=%r but %s channel %r length %d != t_slow %d; "
                    "using conductivity/35 PSU",
                    sal_source,
                    file_label,
                    hv,
                    prof[hv].shape[0],
                    len(P),
                )
                hotel_reason = f"hotel channel {hv!r} length mismatch"
            else:
                raw = prof[hv].values.astype(np.float64)
                # Honour the merge's gap gate when refilling (hotel_max_gap
                # attr written by extract_profiles; absent = unlimited).
                _mg = prof[hv].attrs.get("hotel_max_gap")
                filled = _fill_nonfinite_by_interp(
                    raw, t=t_slow, max_gap=float(_mg) if _mg is not None else None
                )
                if filled is None:
                    n_finite = int(np.isfinite(raw).sum())
                    hotel_reason = (
                        f"hotel channel {hv!r} entirely non-finite"
                        if n_finite == 0
                        else f"hotel channel {hv!r} has a single finite sample"
                    )
                    logger.warning(
                        "stratification salinity from hotel channel %r in %s has "
                        "%d finite sample(s) (fewer than two); falling back to "
                        "conductivity/35 PSU",
                        hv,
                        file_label,
                        n_finite,
                    )
                else:
                    S_hotel, n_interp, n_held = filled
                    if n_interp or n_held:
                        logger.warning(
                            "stratification salinity from hotel channel %r in %s has "
                            "%d/%d non-finite sample(s); filled by interpolation over "
                            "the finite samples (%d interpolated, %d edge-held)",
                            hv,
                            file_label,
                            n_interp + n_held,
                            raw.size,
                            n_interp,
                            n_held,
                        )
                    hotel_note = f"salinity from hotel channel {hv!r}" + _fill_note_annotation(
                        n_interp, n_held, raw.size
                    )
        if isinstance(sal_source, (int, float)) and not isinstance(sal_source, bool):
            S = np.full(len(P), float(sal_source))
            sal_note = f"fixed {float(sal_source):g} PSU"
        elif S_hotel is not None:
            S = S_hotel
            sal_note = hotel_note
            s_mask = _profile_measured_mask(prof, hv, len(P))
            if s_mask is not None:
                s_mask &= np.isfinite(raw)  # a refilled sample is not real
        else:
            # Conductivity fallback — gate the DERIVED salinity, not the
            # channel's mere presence: SP_from_C returns NaN samplewise on
            # bad conductivity, so an all-NaN (or single-finite) result would
            # silently NaN out N2 for every window while sal_note claimed
            # C-derived salinity. Same <2-finite convention as the hotel
            # channel. Non-finite samples within a >=2-finite SP keep the
            # existing per-window masking inside sorted_stratification
            # (interp-filling the derived SP is a W5 candidate).
            S = None
            cond_reason = None  # why a present conductivity channel was not used
            if C_name in prof:
                C = prof[C_name].values.astype(np.float64)
                SP = gsw.SP_from_C(C, T, P)
                n_finite_sp = int(np.isfinite(SP).sum())
                if n_finite_sp >= 2:
                    S = SP
                    s_mask = _salinity_measured(
                        t_mask, _profile_measured_mask(prof, C_name, len(P)), None, False, True
                    )
                    sal_note = f"practical salinity from {C_name}/{T_name}/P (TEOS-10)"
                    if hotel_reason is not None:
                        sal_note += f" ({hotel_reason})"
                else:
                    logger.warning(
                        "stratification %s in %s yielded %d finite salinity "
                        "sample(s) (fewer than two) via SP_from_C; using fixed "
                        "35 PSU",
                        C_name,
                        file_label,
                        n_finite_sp,
                    )
                    cond_reason = (
                        f"{C_name} present but yielded no finite salinity"
                        if n_finite_sp == 0
                        else f"{C_name} present but yielded a single finite salinity sample"
                    )
            if S is None:
                cond_part = (
                    cond_reason
                    if cond_reason is not None
                    else (
                        f"no {C_name}" if hotel_reason is not None else "no conductivity channel"
                    )
                )
                missing = f"{hotel_reason}; {cond_part}" if hotel_reason is not None else cond_part
                sal_note = (
                    f"salinity assumed 35 PSU ({missing}); N2 reflects temperature "
                    "stratification only"
                )
        fp07_series: Any = None
        if dTdz_source == "fp07":
            try:
                fp07_series = _profile_fp07_series(prof, t_slow, file_label)
            except Exception as exc:
                fp07_series = f"reading the FP07 channels raised {exc!r}"
    strat = sorted_stratification(
        win_t, half_w, t_slow, P, T, S=S, lat=lat, lon=lon, sort=sort, resolution=resolution,
        T_measured=t_mask, S_measured=s_mask,
    )
    dTdz = strat.dTdz
    scale = f"{scale_name} window"
    if diag is not None:
        diag["N2_se"] = strat.N2_se
        diag["dTdz_se"] = strat.dTdz_se
        diag["N2_se_void"] = strat.N2_se_note
        diag["dTdz_se_void"] = strat.dTdz_se_note
        diag["N2_se_basis"] = "" if strat.N2_se_note else strat.se_basis
        diag["dTdz_se_basis"] = (
            ""
            if strat.dTdz_se_note or strat.se_basis.startswith(SALINITY_BASIS)
            else strat.se_basis
        )
        diag["se_short"] = strat.se_short
        diag["sort_resolution"] = resolution
        diag["dTdz_comment"] = _ct_dtdz_note(T_name, sort, scale)
        diag["stratification"] = f"sort={sort}; dTdz_source=ct ({T_name})"
        diag["kappa"] = None
        # kappa needs a per-sample salinity: a fixed one makes the orders coincide.
        if S is not None and np.ndim(S) > 0 and not (
            isinstance(sal_source, (int, float)) and not isinstance(sal_source, bool)
        ):
            P_win = np.interp(win_t, t_slow, P, left=np.nan, right=np.nan)
            diag["kappa"] = kappa_summary(strat.dTdz_rho, strat.dTdz_T, P_win)
    if dTdz_source == "fp07":
        try:
            fp, info = _window_fp07_gradient(
                fp07_series, win_t, half_w, t_slow, P, T, S, lat, lon, sort, resolution
            )
        except Exception as exc:
            fp, info = None, f"the FP07 gradient raised {exc!r}"
        if fp is None:
            logger.warning(
                "%s: stratification.dTdz_source is fp07, but %s; dT/dz falls back to %s",
                file_label,
                info,
                T_name,
            )
            if diag is not None:
                diag["dTdz_comment"] += (
                    f" FP07 source requested, but {info}: fell back to {T_name}."
                )
                diag["stratification"] = f"sort={sort}; dTdz_source=ct ({T_name}; fp07 fallback)"
                diag["fp07_fallback"] = str(info)
        else:
            dTdz = fp
            if diag is not None:
                diag["dTdz_se"] = info.get("se")
                diag["dTdz_se_void"] = info.get("se_void", "")
                diag["dTdz_se_basis"] = ""  # the FP07's own errors
                diag["dTdz_order"] = _fp07_sort(sort)
                diag["dTdz_comment"] = _fp07_note(info["probes"], sort, scale)
                diag["stratification"] = (
                    f"sort={sort}; dTdz_source=fp07 ("
                    + ", ".join(name for name, _ in info["probes"])
                    + ")"
                )
                if info["dropped"]:
                    dropped = "; ".join(f"{k} {v}" for k, v in info["dropped"].items())
                    logger.warning("%s: FP07 dT/dz dropped %s", file_label, dropped)
                    diag["dTdz_comment"] += f" Dropped: {dropped}."
                    diag["fp07_dropped"] = dict(info["dropped"])
    return strat.N2, dTdz, sal_note


def _profile_fp07_series(prof, t_slow, file_label: str):
    """The FP07 channels of a profile NetCDF on its slow grid.

    Returns a list of ``(name, values, calibration tag)``, or a reason string
    when there are none. A channel is an FP07 when its name is ``T<n>`` and its
    ``sensor_type`` is a thermistor -- the test ``fp07_cal`` uses -- and it may
    sit on ``time_slow`` (SN479, ARCTERX) or ``time_fast``.
    """
    import numpy as np

    out = []
    t_fast = _time_epoch_seconds(prof["t_fast"]) if "t_fast" in prof else None
    fs_ratio = float(prof.attrs.get("fs_fast", 512.0)) / float(prof.attrs.get("fs_slow", 64.0))
    for name in sorted(prof.data_vars):
        if not re.fullmatch(r"T\d+", str(name)):
            continue
        var = prof[name]
        if var.attrs.get("sensor_type") not in ("therm", "thermistor") or var.ndim != 1:
            continue
        # Gate rails before the box-car (see _slow_fp07_gradient).
        x = _gate_reference_temperature(var.values.astype(np.float64), str(name), file_label)
        if var.dims[0] == "time_fast" and t_fast is not None and len(x) == len(t_fast):
            x = _fp07_to_slow(x, t_fast, t_slow, fs_ratio)
        elif len(x) != len(t_slow):
            continue
        out.append((str(name), x, var.attrs.get("calibration") or "embedded coefficients"))
    return out if out else "no FP07 channel in the profile"


def _window_fp07_gradient(
    series, win_t, half_w, t_slow, P, T_ref, S, lat, lon, sort,
    resolution: str = _DEFAULT_SORT_RESOLUTION,
):
    """FP07 dT/dz at window times, or ``(None, reason)``.

    *series* is :func:`_profile_fp07_series`'s result. Each probe passes
    :func:`_fp07_dead` against *T_ref* over the profile, gives
    ``window_temperature_gradient`` with the profile's salinity *S*, and the
    surviving probes' slopes are averaged per window.
    """
    import numpy as np

    from odas_tpw.processing.mixing import sample_independence, window_temperature_gradient

    if isinstance(series, str) or not series:
        return None, series or "no FP07 channel in the profile"
    T_ref = np.asarray(T_ref, dtype=np.float64)
    mask = np.ones(len(t_slow), dtype=bool)
    dropped: dict[str, str] = {}
    se_void: dict[str, str] = {}
    slopes, slope_ses, probes = [], [], []
    for name, x, cal in series:
        why = _fp07_dead(x, T_ref if len(T_ref) == len(x) else None, mask)
        if why:
            dropped[name] = why
            continue
        d, d_se = window_temperature_gradient(
            win_t, half_w, t_slow, P, x, S=S, lat=lat, lon=lon, sort=_fp07_sort(sort),
            resolution=resolution, return_se=True,
        )
        if not np.isfinite(d).any():
            dropped[name] = "yielded no gradient"
            continue
        slopes.append(d)
        slope_ses.append(np.where(np.isfinite(d), d_se, np.nan))
        probes.append((name, cal))
        if not np.isfinite(d_se).any():
            why = sample_independence(x)
            if why:
                se_void[name] = why
    if not slopes:
        detail = "; ".join(f"{k} {v}" for k, v in dropped.items())
        return None, f"no usable FP07 channel ({detail})"
    with np.errstate(invalid="ignore"), _suppress_mean_of_empty():
        dTdz = np.nanmean(np.vstack(slopes), axis=0)
    return dTdz, {
        "probes": probes,
        "dropped": dropped,
        "se": _mean_se(slope_ses),
        "se_void": "; ".join(f"{k}: {v}" for k, v in se_void.items()),
    }


def _attach_window_stratification(
    ds,
    prof_path,
    half_w,
    T_name,
    C_name,
    file_label,
    scale_name,
    sal_source=None,
    sort: str = _DEFAULT_SORT,
    dTdz_source: str = "ct",
    notices: list | None = None,
    resolution: str = _DEFAULT_SORT_RESOLUTION,
):
    """Attach sorted N2/dTdz and their standard errors to a window-grid dataset.

    (E.g. diss.) No-op on failure. *resolution* is
    ``stratification.sort_resolution``.

    *half_w* is the window half-width [s]; *scale_name* names the window in the
    variable comments (e.g. "dissipation"). *sal_source*, *sort* and
    *dTdz_source* are forwarded to :func:`_window_stratification_for_profile`.
    *notices*, when a list, receives this profile's run-notice record (see
    :func:`_window_strat_notice`).
    """
    import xarray as xr

    if "t" not in ds:
        return
    diag: dict[str, Any] = {}
    out = _window_stratification_for_profile(
        prof_path,
        _time_epoch_seconds(ds["t"]),
        half_w,
        T_name,
        C_name,
        file_label,
        sal_source,
        sort=sort,
        dTdz_source=dTdz_source,
        diag=diag,
        scale_name=scale_name,
        resolution=resolution,
    )
    if out is None:
        return
    N2, dTdz, sal_note = out
    n2_attrs, dtdz_attrs = _window_strat_attrs(diag, sort, scale_name, sal_note)
    ds["N2"] = xr.DataArray(N2, dims=["time"], attrs=n2_attrs)
    ds["dTdz"] = xr.DataArray(dTdz, dims=["time"], attrs=dtdz_attrs)
    for se_name, (se, se_attrs) in _window_se_specs(diag, sort).items():
        ds[se_name] = xr.DataArray(se, dims=["time"], attrs=se_attrs)
    rec = _window_strat_notice(diag, f"{file_label} {scale_name}", sort, notices)
    if rec and notices is not None:
        notices.append(rec)


def _window_strat_extra(diag: dict, sort: str) -> tuple[dict, dict]:
    """``(N2 extras, dTdz extras)``: the attributes N2/dTdz share with their errors.

    ``sort_resolution`` only where a temperature sort ran (N2 under ``sort:
    temperature``; dTdz when its own order is, which an FP07 gradient's is even
    under ``sort: density``), and ``se_void`` where the standard error is NaN
    throughout.
    """
    n2: dict[str, Any] = {}
    dtdz: dict[str, Any] = {}
    resolution = diag.get("sort_resolution")
    if resolution and sort == "temperature":
        n2["sort_resolution"] = resolution
    if resolution and diag.get("dTdz_order", sort) == "temperature":
        dtdz["sort_resolution"] = resolution
    if diag.get("N2_se_void"):
        n2["se_void"] = diag["N2_se_void"]
    if diag.get("dTdz_se_void"):
        dtdz["se_void"] = diag["dTdz_se_void"]
    return n2, dtdz


def _window_se_specs(diag: dict, sort: str) -> dict:
    """``{name: (values, attrs)}`` for the N2/dTdz standard errors in *diag*."""
    prov = {"stratification": diag["stratification"]} if diag.get("stratification") else {}
    n2_extra, dtdz_extra = _window_strat_extra(diag, sort)
    out = {}
    for name, attrs, extra in (
        ("N2_se", _N2_SE_ATTRS, n2_extra),
        ("dTdz_se", _DTDZ_SE_ATTRS, dtdz_extra),
    ):
        if diag.get(name) is not None:
            basis = diag.get(f"{name}_basis", "")
            # Not beside se_void: a void error rests on nothing.
            if basis and "se_void" not in extra:
                extra = {**extra, "se_basis": basis}
            out[name] = (diag[name], {**attrs, **prov, **extra})
    return out


def _window_strat_attrs(diag: dict, sort: str, scale_name: str, sal_note: str):
    """``(N2 attrs, dTdz attrs)`` for a window product from the diag record."""
    import numpy as np

    n2_attrs: dict[str, Any] = {
        "units": "s-2",
        "long_name": "buoyancy frequency squared (window scale)",
        "comment": (
            "TEOS-10 (gsw.Nsquared) between the shallow- and deep-half means "
            f"of each {scale_name} window, {_SORT_PHRASE[sort]}; {sal_note}."
        ),
    }
    dtdz_attrs: dict[str, Any] = {
        "units": "K m-1",
        "long_name": "background temperature gradient (positive down)",
        "comment": diag.get("dTdz_comment", ""),
    }
    if diag.get("stratification"):
        n2_attrs["stratification"] = diag["stratification"]
        dtdz_attrs["stratification"] = diag["stratification"]
    n2_extra, dtdz_extra = _window_strat_extra(diag, sort)
    n2_attrs.update(n2_extra)
    dtdz_attrs.update(dtdz_extra)
    if "sort_resolution" in n2_extra:
        n2_attrs["comment"] += _RESOLUTION_NOTE[n2_extra["sort_resolution"]]
    if "sort_resolution" in dtdz_extra:
        dtdz_attrs["comment"] += _RESOLUTION_NOTE[dtdz_extra["sort_resolution"]]
    kappa = diag.get("kappa")
    if kappa is not None and np.isfinite(kappa.overall):
        n2_attrs["sort_kappa"] = float(kappa.overall)
        if np.isfinite(kappa.worst_P):
            n2_attrs["sort_kappa_worst_band"] = float(kappa.worst)
            n2_attrs["sort_kappa_worst_band_P"] = float(kappa.worst_P)
        n2_attrs["comment"] += (
            " sort_kappa: median density- over temperature-sorted dT/dz (1 = salinity "
            "leaves the temperature order alone; below 0.8 salinity scrambles the "
            "density order, by noise or compensated structure)."
        )
    return n2_attrs, dtdz_attrs


def _window_strat_notice(
    diag: dict, label: str, sort: str, notices: list | None = None
) -> dict | None:
    """Log the kappa warning and return a run-notice record, or None.

    The warning is worded for the order the written dT/dz used: an FP07
    gradient is temperature-sorted even under ``sort: density``. Void standard
    errors (``se_void``) are logged once per file, which *notices* (a
    :class:`_StratNotices`) remembers.
    """
    from odas_tpw.processing.mixing import kappa_warning

    rec: dict[str, Any] = {}
    void_text = _se_void_text(diag.get("N2_se_void", ""), diag.get("dTdz_se_void", ""))
    if void_text:
        rec["se_void"] = void_text
        if not getattr(notices, "se_void_logged", False):
            _warn_se_void(label, void_text)
            if isinstance(notices, _StratNotices):
                notices.se_void_logged = True
    basis = diag.get("N2_se_basis") or diag.get("dTdz_se_basis") or ""
    if basis:
        rec["se_basis"] = basis
    if diag.get("se_short", (0, 0))[1]:
        rec["se_short"] = tuple(diag["se_short"])
    if basis and not getattr(notices, "se_basis_logged", False):
        _log_se_basis(label, basis)
        if isinstance(notices, _StratNotices):
            notices.se_basis_logged = True
    kappa = diag.get("kappa")
    if kappa is not None:
        msg = kappa_warning(kappa, label, diag.get("dTdz_order", sort))
        if msg:
            logger.warning(msg)
            rec["kappa"] = float(min(kappa.worst, kappa.overall))
    if diag.get("fp07_fallback"):
        rec["fp07_fallback"] = diag["fp07_fallback"]
    if diag.get("fp07_dropped"):
        rec["fp07_dropped"] = diag["fp07_dropped"]
    if not rec:
        return None
    rec["where"] = label
    return rec


def _add_mixing_quantities(
    chi_ds,
    diss_ds,
    prof_path,
    T_name: str = "JAC_T",
    C_name: str = "JAC_C",
    file_label: str = "",
    epsilon_provenance: str = "",
    sal_source=None,
    use_chi_qc_fallback: bool = False,
    sort: str = _DEFAULT_SORT,
    dTdz_source: str = "ct",
    notices: list | None = None,
    resolution: str = _DEFAULT_SORT_RESOLUTION,
    significance: float = _DEFAULT_SIGNIFICANCE,
):
    """Append stratification and (when available) mixing quantities to chi.

    Always computes window-scale N2 and dT/dz from the profile's slow P/T,
    reordered per *sort* (``stratification.sort``), with the salinity chosen
    by *sal_source* — a fixed value, a hotel-injected channel, or (the default)
    practical salinity from the profile's own C/T/P via TEOS-10 when the
    conductivity channel exists and yields finite salinity, else 35 PSU; see
    :func:`_window_stratification_for_profile`. N2 and dT/dz depend only on
    those profile channels, so they are written regardless of epsilon/chi.

    When epsilonMean (from the matching diss dataset) and chiMean are both
    present, additionally computes K_T (Osborn-Cox), Gamma (Oakey 1982), and
    K_rho (Osborn 1980, Gamma_0 = 0.2), pairing epsilonMean onto the chi grid.
    *resolution* and *significance* are ``stratification.sort_resolution`` and
    ``stratification.significance``: K_T and Gamma need ``|dTdz| >=
    significance * dTdz_se``, Gamma and K_rho ``N2 >= significance * N2_se``
    (0 = no such gate), with the standard errors stored beside N2 and dTdz.

    Mutates and returns *chi_ds*.  Returns it unchanged (with a log line) only
    when the profile lacks the t_slow/P/T channels or chi window attributes
    needed to compute stratification at all.
    """
    import numpy as np
    import xarray as xr

    from odas_tpw.processing.mixing import mixing_coefficients, pair_nearest

    # N2/dTdz are stratification quantities — they need only the CTD profile,
    # not epsilon or chi — so they are always computed and attached. Only the
    # derived coefficients (K_T, Gamma, K_rho) require epsilon and/or chi.
    have_mix = diss_ds is not None and "epsilonMean" in diss_ds and "chiMean" in chi_ds

    try:
        chi_t = _time_epoch_seconds(chi_ds["t"])
        half_w = 0.5 * float(chi_ds.attrs["diss_length"]) / float(chi_ds.attrs["fs_fast"])
    except (KeyError, TypeError, ValueError):
        logger.info("mixing quantities skipped for %s: no chi time/window attrs", file_label)
        return chi_ds

    diag: dict[str, Any] = {}
    strat_out = _window_stratification_for_profile(
        prof_path,
        chi_t,
        half_w,
        T_name,
        C_name,
        file_label,
        sal_source,
        sort=sort,
        dTdz_source=dTdz_source,
        diag=diag,
        scale_name="chi",
        resolution=resolution,
    )
    if strat_out is None:
        return chi_ds
    N2, dTdz, sal_note = strat_out
    n2_attrs, dtdz_attrs = _window_strat_attrs(diag, sort, "chi", sal_note)
    rec = _window_strat_notice(diag, f"{file_label} chi", sort, notices)
    if rec and notices is not None:
        notices.append(rec)

    var_specs = {"N2": (N2, n2_attrs), "dTdz": (dTdz, dtdz_attrs), **_window_se_specs(diag, sort)}
    if significance > 0:
        sig_T = f" or |dT/dz| < {significance:g} x dTdz_se (not distinguishable from zero)"
        sig_N = f" or N2 < {significance:g} x N2_se (not distinguishable from zero)"
    else:
        sig_T = sig_N = ""
    sig_attr = {"significance": float(significance)}

    # K_T / Gamma / K_rho need epsilon and/or chi; only add them when available.
    if have_mix:
        eps_on_chi = pair_nearest(
            _time_epoch_seconds(diss_ds["t"]), diss_ds["epsilonMean"].values, chi_t
        )
        # Windows kept only by chi's soft-QC fallback (NO probe inside the fom
        # band that also met the resolution criterion: var_resolved or
        # K_max_ratio, attribute chi_spectral_qc_criterion) are reported in
        # chiMean but do NOT
        # feed the mixing coefficients: K_T = chi/(2 dT/dz^2) from a chi that
        # failed every spectral test is a finite number with no evidence behind
        # it, and before issue #180 F04 nothing downstream could tell.
        # `chi.mixing_use_qc_fallback: true` restores the old behavior.
        chi_for_mix = np.asarray(chi_ds["chiMean"].values, dtype=np.float64).copy()
        chi_reported = chi_for_mix.copy()
        fb_excluded = np.zeros(chi_for_mix.shape, dtype=bool)
        if "chiQCFallback" in chi_ds and not use_chi_qc_fallback:
            fb = np.asarray(chi_ds["chiQCFallback"].values).astype(bool)
            fb_excluded = fb
            n_fb = int(fb.sum())
            if n_fb:
                chi_for_mix[fb] = np.nan
                logger.info(
                    "mixing: %d chi window(s) excluded (chiQCFallback=1, no probe "
                    "passed spectral QC); chiMean itself is unchanged",
                    n_fb,
                )
        mix = mixing_coefficients(
            eps_on_chi,
            chi_for_mix,
            N2,
            dTdz,
            N2_se=diag.get("N2_se"),
            dTdz_se=diag.get("dTdz_se"),
            significance=significance,
        )
        gate_note = _chi_gate_note(
            chi_ds.attrs, use_chi_qc_fallback, has_fallback="chiQCFallback" in chi_ds
        )
        chi_ds.attrs["chi_mixing_use_qc_fallback"] = "true" if use_chi_qc_fallback else "false"
        var_specs.update(
            {
                "mixing_flag": _mixing_flag(
                    chi_ds,
                    chi_reported,
                    fb_excluded,
                    eps_on_chi,
                    N2,
                    dTdz,
                    mix,
                    N2_se=diag.get("N2_se"),
                    dTdz_se=diag.get("dTdz_se"),
                    significance=significance,
                ),
                # epsilon over K_T's own sample. Binned next to epsilon_paired it
                # shows how far the chi QC conditions K_T on epsilon (#284 H2).
                "epsilon_paired_K_T": (
                    np.where(np.isfinite(mix.K_T), eps_on_chi, np.nan),
                    {
                        "units": "W/kg",
                        "long_name": "epsilon_paired in the windows that carry a K_T",
                        "comment": (
                            "epsilon_paired where K_T is finite, NaN elsewhere. "
                            "Compare its bin average with epsilon_paired's: the "
                            "difference is the epsilon of the windows K_T leaves "
                            "out." + gate_note
                        ),
                    },
                ),
                # K_rho over K_T's own sample, so the two diffusivities (and a
                # Gamma implied by their ratio) can be compared on the SAME
                # windows. K_rho itself is not gated by chi's QC.
                "K_rho_K_T": (
                    np.where(np.isfinite(mix.K_T), mix.K_rho, np.nan),
                    {
                        "units": "m2 s-1",
                        "long_name": "K_rho in the windows that carry a K_T",
                        "comment": (
                            "K_rho where K_T is finite, NaN elsewhere: the Osborn "
                            "diffusivity over the sample of windows K_T is built "
                            "from. Compare a bin's K_T with THIS, not with K_rho, "
                            "which also averages the windows chi's spectral QC "
                            "withheld from K_T." + gate_note
                        ),
                        **sig_attr,
                    },
                ),
                # The exact epsilon that entered Gamma/K_rho, stored for
                # traceability: consumers (e.g. perturb-plot gamma-scaling)
                # can recompute ratio quantities from the same pairing the
                # pipeline used instead of re-pairing against the diss
                # product (and possibly choosing different windows).
                "epsilon_paired": (
                    eps_on_chi,
                    {
                        "units": "W/kg",
                        "long_name": "epsilonMean paired onto the chi window grid",
                        "comment": (
                            "Nearest-window epsilonMean from the matching diss "
                            "dataset (processing.mixing.pair_nearest); the "
                            "epsilon used in this dataset's Gamma and K_rho. "
                            "NaN where no diss window paired." + epsilon_provenance
                        ),
                    },
                ),
                "K_T": (
                    mix.K_T,
                    {
                        "units": "m2 s-1",
                        "long_name": "Osborn-Cox eddy diffusivity of heat",
                        "comment": (
                            "K_T = chi / (2*(dT/dz)^2), Osborn & Cox (1972), "
                            "doi:10.1080/03091927208236085. NaN where "
                            f"|dT/dz| < 1e-4 K/m{sig_T} (well-mixed)." + gate_note
                        ),
                        **sig_attr,
                    },
                ),
                "Gamma": (
                    mix.Gamma,
                    {
                        "units": "1",
                        "long_name": "mixing coefficient (measured)",
                        "comment": (
                            "Gamma = N2*chi / (2*epsilon*(dT/dz)^2), Oakey (1982), "
                            "doi:10.1175/1520-0485(1982)012<0256:DOTROD>2.0.CO;2. "
                            "epsilonMean paired from the nearest dissipation window. "
                            f"NaN where N2 < 1e-9 s-2{sig_N} or |dT/dz| < 1e-4 K/m"
                            f"{sig_T}. Canonical value ~0.2." + gate_note + epsilon_provenance
                        ),
                        **sig_attr,
                    },
                ),
                "K_rho": (
                    mix.K_rho,
                    {
                        "units": "m2 s-1",
                        "long_name": "Osborn diapycnal diffusivity (Gamma_0 = 0.2)",
                        "comment": (
                            "K_rho = 0.2*epsilon/N2, Osborn (1980), "
                            "doi:10.1175/1520-0485(1980)010<0083:EOTLRO>2.0.CO;2. "
                            "Compare with K_T: agreement implies the measured Gamma "
                            f"is near the canonical 0.2. NaN where N2 < 1e-9 s-2{sig_N} or "
                            "K_rho > 10 m2 s-1 (physically implausible diffusivity: "
                            "the unbounded near-floor-N2 artifact, or contaminated "
                            "near-surface windows where epsilon is itself spurious). "
                            "NOT gated by chi's spectral QC, so it is not the same "
                            "sample of windows as K_T and Gamma: see mixing_flag."
                            + epsilon_provenance
                        ),
                        **sig_attr,
                    },
                ),
            }
        )

    for name, (arr, attrs) in var_specs.items():
        chi_ds[name] = xr.DataArray(arr, dims=["time"], attrs=attrs)
    if have_mix:
        n_gamma = int(np.sum(np.isfinite(var_specs["Gamma"][0])))
        logger.info("mixing quantities for %s: %d valid Gamma estimates", file_label, n_gamma)
    else:
        n_n2 = int(np.sum(np.isfinite(N2)))
        logger.info(
            "stratification for %s: %d valid N2 windows (no epsilon/chi coefficients)",
            file_label,
            n_n2,
        )
    return chi_ds


# mixing_flag bits (issue #284 H2): why a chi window lacks K_T, Gamma or K_rho.
# The first three are chiQCFallbackReason's. uint8, so the binners OR-pool it.
_MIX_CHI_QC_BITS = 1 | 2 | 4  # chiQCFallbackReason's
_MIX_CHI_QC_UNSPECIFIED = 4  # withheld by the gate, failing limit not recorded
_MIX_CHI_MISSING = 8
_MIX_DTDZ_FLOOR = 16
_MIX_N2_FLOOR = 32
_MIX_NO_EPSILON = 64
_MIX_CEILING = 128
_MIX_FLAG_MEANINGS = (
    "chi_qc_no_probe_in_fom_band chi_qc_no_probe_with_K_max_ratio "
    "chi_qc_no_single_probe_passed_both chiMean_missing dTdz_below_floor "
    "N2_below_floor no_epsilon above_ceiling"
)
# Bit 2 is chi's RESOLUTION criterion, whichever was applied. The bit value is
# the same; the meaning names the statistic. No recorded criterion (a chi
# dataset from before 2026-12) is K_max_ratio.
_MIX_FLAG_MEANINGS_VAR_RESOLVED = _MIX_FLAG_MEANINGS.replace(
    "chi_qc_no_probe_with_K_max_ratio", "chi_qc_no_probe_with_var_resolved"
)


def _chi_qc_criterion(attrs: dict) -> str:
    """The resolution criterion a chi dataset's soft QC applied.

    ``chi_spectral_qc_criterion`` (``"var_resolved"`` or ``"k_max_ratio"``;
    ``"mixed"`` on an aggregate). A dataset without the attribute was written
    before 2026-12, when the only criterion was K_max_ratio.
    """
    return str(attrs.get("chi_spectral_qc_criterion", "k_max_ratio"))


def _chi_gate_note(attrs: dict, use_chi_qc_fallback: bool, has_fallback: bool = False) -> str:
    """Sentence for K_T / Gamma comments naming the chi QC gate applied to them.

    The gate acts wherever ``chiQCFallback`` is set, so a dataset that carries
    the variable but not the ``chi_spectral_qc`` attribute (*has_fallback*; one
    written before the attribute existed) gets the note too, without the limits
    it does not record. ``chi_spectral_qc = "false"`` means no gate, no note.
    """
    recorded = attrs.get("chi_spectral_qc")
    if str(recorded) != "true" and not (recorded is None and has_fallback):
        return ""
    if use_chi_qc_fallback:
        return (
            " Windows in which no probe passed chi's spectral QC (chiQCFallback=1) "
            "are INCLUDED (chi.mixing_use_qc_fallback: true)."
        )
    criterion = _chi_qc_criterion(attrs)
    limit_attr = {
        "var_resolved": "chi_spectral_qc_var_resolved_min",
        "k_max_ratio": "chi_spectral_qc_K_max_ratio_min",
    }.get(criterion)
    name = {"var_resolved": "var_resolved", "k_max_ratio": "K_max_ratio"}.get(criterion)
    if "chi_spectral_qc_fom_limit" in attrs and limit_attr in attrs:
        limits = (
            f": fom within a factor {float(attrs['chi_spectral_qc_fom_limit']):.4g} of 1 "
            f"and {name} >= {float(attrs[limit_attr]):.4g} (the {criterion} criterion). "
        )
    else:
        limits = "; the chi dataset does not record the limits it applied. "
    head = " NaN also where no probe passed chi's spectral QC (chiQCFallback=1)" + limits
    if criterion == "var_resolved":
        return head + (
            "var_resolved is the fraction of the model gradient variance inside "
            "the band chi integrated. Under Method 1 kB comes from the shear "
            "epsilon, so the limit is still an upper limit on EPSILON, higher "
            "than the K_max_ratio criterion's: statistics of this variable are "
            "conditioned on epsilon below it. See mixing_flag and "
            "docs/mixing_efficiency.md."
        )
    return head + (
        "Under Method 1 the K_max_ratio limit is an upper limit on EPSILON, so "
        "statistics of this variable are conditioned on low epsilon: see "
        "mixing_flag and docs/mixing_efficiency.md."
    )


def _mixing_flag(
    chi_ds,
    chi_reported,
    fb_excluded,
    eps_on_chi,
    N2,
    dTdz,
    mix,
    N2_se=None,
    dTdz_se=None,
    significance: float = 0.0,
):
    """``(values, attrs)`` of the per-window ``mixing_flag`` bitfield.

    *chi_reported* is chiMean as stored; *fb_excluded* marks the windows whose
    chi was withheld from the coefficients (soft-QC fallback windows, unless
    ``chi.mixing_use_qc_fallback``). The floors are read back from
    :func:`mixing_coefficients`' own defaults, the ones *mix* was built with.
    *N2_se*, *dTdz_se* and *significance* are the ones passed to it too: a
    gradient that fails its significance test is "below its floor" here, as it
    is there (#284 H3), not a coefficient over its ceiling.
    """
    import numpy as np

    from odas_tpw.processing.mixing import DEFAULT_DTDZ_MIN, DEFAULT_N2_MIN

    n = chi_reported.shape[0]
    flag = np.zeros(n, dtype=np.uint8)
    fb_excluded = np.asarray(fb_excluded, dtype=bool)
    if "chiQCFallbackReason" in chi_ds:
        reason = np.asarray(chi_ds["chiQCFallbackReason"].values).astype(np.uint8)
        flag[fb_excluded] |= reason[fb_excluded] & np.uint8(_MIX_CHI_QC_BITS)
    # 0 must mean "all three present" whatever the input: a window withheld by
    # the gate with no recorded reason (a chi dataset from before
    # chiQCFallbackReason) gets bit 4. "No single probe passed both limits" is
    # what chiQCFallback = 1 means, so the bit is true of it; which limit failed
    # is then unknown, and the comment below says so.
    unexplained = fb_excluded & ((flag & np.uint8(_MIX_CHI_QC_BITS)) == 0)
    flag[unexplained] |= np.uint8(_MIX_CHI_QC_UNSPECIFIED)
    with np.errstate(invalid="ignore"):
        chi_ok = np.isfinite(chi_reported) & (chi_reported > 0)
        grad_ok = np.isfinite(dTdz) & (np.abs(dTdz) >= DEFAULT_DTDZ_MIN)
        strat_ok = np.isfinite(N2) & (DEFAULT_N2_MIN <= N2)
        eps_ok = np.isfinite(eps_on_chi) & (eps_on_chi > 0)
        if significance > 0 and dTdz_se is not None:
            grad_ok &= np.abs(dTdz) >= significance * np.asarray(dTdz_se, dtype=float)
        if significance > 0 and N2_se is not None:
            strat_ok &= significance * np.asarray(N2_se, dtype=float) <= N2
    flag[~chi_ok] |= _MIX_CHI_MISSING
    flag[~grad_ok] |= _MIX_DTDZ_FLOOR
    flag[~strat_ok] |= _MIX_N2_FLOOR
    flag[~eps_ok] |= _MIX_NO_EPSILON
    # A coefficient whose every input was usable and that is still NaN was
    # masked by its sanity ceiling.
    chi_used = chi_ok & ~fb_excluded
    ceiling = (
        (chi_used & grad_ok & ~np.isfinite(mix.K_T))
        | (chi_used & grad_ok & strat_ok & eps_ok & ~np.isfinite(mix.Gamma))
        | (strat_ok & eps_ok & ~np.isfinite(mix.K_rho))
    )
    flag[ceiling] |= _MIX_CEILING
    from odas_tpw.processing.chi_combine import neutral_flag_meanings

    criterion = _chi_qc_criterion(chi_ds.attrs)
    if str(chi_ds.attrs.get("chi_spectral_qc", "")) == "false":
        # mk_chi_mean ran without the soft QC: no criterion to name.
        meanings = neutral_flag_meanings(_MIX_FLAG_MEANINGS)
        resolution = (
            "none: chi's soft spectral QC was off (chi_spectral_qc = 'false'), so "
            "bits 1, 2, 4 are never set and there is no"
        )
    elif criterion == "var_resolved":
        meanings, resolution = _MIX_FLAG_MEANINGS_VAR_RESOLVED, "var_resolved,"
    elif criterion == "k_max_ratio":
        meanings, resolution = _MIX_FLAG_MEANINGS, "K_max_ratio,"
    else:  # "mixed", on an aggregate
        meanings = neutral_flag_meanings(_MIX_FLAG_MEANINGS)
        resolution = f"{criterion},"
    attrs = {
        "units": "1",
        "long_name": "why K_T, Gamma or K_rho is absent from this window",
        "flag_masks": np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint8),
        "flag_meanings": meanings,
        "comment": (
            "0: K_T, Gamma and K_rho are all present. Bits 1, 2, 4 (no K_T, no "
            "Gamma): no probe passed chi's soft spectral QC, with "
            "chiQCFallbackReason's meanings (1: fom band; 2: the resolution "
            f"criterion applied, here {resolution} global attribute "
            "chi_spectral_qc_criterion); set only where that withheld chiMean "
            "from the coefficients. 4 without 1 or 2 says only that no single "
            "probe passed both limits: each was met by a different probe, or, in "
            "a file with no chiQCFallbackReason, the failing limit was not "
            "recorded. 8 (no K_T, no Gamma): chiMean is not a "
            "positive number. 16 (no K_T, no Gamma): |dT/dz| below its floor. 32 "
            "(no Gamma, no K_rho): N2 below its floor. 64 (no Gamma, no K_rho): "
            "no epsilon paired. 128: a coefficient exceeded its sanity ceiling. "
            "K_rho ignores bits 1-16, so K_T and K_rho are different samples of "
            "windows wherever those are set. In a binned product the bits are "
            "OR-pooled: set if ANY window in the bin has them."
        ),
    }
    return flag, attrs


def _nan_excluded_probes(ds, excluded_probes: list[str], file_label: str) -> None:
    """Set per-probe epsilon to NaN for shear probes named in *excluded_probes*.

    Mutates *ds* in place, so the subsequent mk_epsilon_mean call sees NaN for
    those probes and excludes them from the geometric mean (and, via the
    fallback path in chi, from chi Method 1). Both the 2-D ``epsilon``
    (probe x time) and any pre-existing 1-D ``e_N`` companion variables are
    masked. Unknown probe names are warned and ignored — typos in the
    config should be visible but not fatal.
    """
    import numpy as np

    if "epsilon" not in ds or "probe" not in ds.dims:
        return
    probe_names = [str(p) for p in ds["probe"].values]
    for probe in excluded_probes:
        if probe not in probe_names:
            logger.warning(
                "instruments override for %s: probe %r not present (have %s)",
                file_label,
                probe,
                probe_names,
            )
            continue
        idx = probe_names.index(probe)
        ds["epsilon"].values[idx, :] = np.nan
        # mk_epsilon_mean prefers e_N variables when present; mask them too
        # so any caller that round-trips through e_N sees the same result.
        e_name = f"e_{idx + 1}"
        if e_name in ds.data_vars:
            ds[e_name].values[:] = np.nan


def _tally_exclusions(totals: dict[str, dict], counts: dict[str, dict]) -> None:
    """Add one profile's :func:`_apply_probe_exclusions` counts into *totals*."""
    for label, c in counts.items():
        tot = totals.setdefault(label, {**c, "n_windows": 0, "n_total": 0})
        tot["n_windows"] += c["n_windows"]
        tot["n_total"] += c["n_total"]


def _window_epoch_seconds(ds) -> Any:
    """Per-window time of a diss/chi dataset in epoch seconds, or None.

    ``None`` when ``t`` is absent or carries no absolute reference (plain
    "seconds", written for a file with no start time): a time bound cannot be
    tested against it, and guessing an origin would move the window.
    """
    import numpy as np

    if "t" not in ds.variables:
        return None
    da = ds["t"]
    if not np.issubdtype(da.dtype, np.datetime64) and " since " not in str(
        da.attrs.get("units", "")
    ):
        return None
    return _time_epoch_seconds(da)


def _apply_probe_exclusions(ds, exclusions: list, product: str, file_label: str) -> dict:
    """Mask the windows of each ``instruments.<key>.exclude`` entry (issue #190).

    The masking is the one ``exclude_shear_probes`` applies to its probe,
    restricted to the windows inside the entry's bounds: the probe's own
    estimates are set NaN there by :func:`_mask_probe_cells` (``epsilon`` and
    ``e_N`` in the diss product; ``chi``, ``chi_N`` and ``epsilon_T`` in chi),
    BEFORE ``mk_epsilon_mean`` / ``mk_chi_mean``, so the probe leaves
    ``epsilonMean`` / ``chiMean`` there and chi Method 1 inherits a shear
    exclusion through ``epsilonMean``. Per-probe metadata (``fom``, ``FM``,
    ``K_max``, the spectra) is kept, as by every per-probe cut: it is what
    showed the fault, and what confirms the exclusion was right.

    Bounds are tested against the window's own ``P_mean`` (mean pressure over
    the window) and ``t`` (its center time). *product* is ``"diss"`` or
    ``"chi"``; entries naming the other product's probes are skipped. Every
    entry for this product is recorded in ``ds.attrs`` as
    ``probe_exclusion_<entry>_*`` with the windows it masked, zero included.

    The probe is looked up only where the entry's window selects at least one
    of this product's windows. Probes are removable: an entry for a probe that
    was taken off the instrument later in the deployment must not fail every
    profile after it, while a typo still fails each profile the entry reaches.

    Raises ``ValueError`` -- before masking anything -- when an entry selects
    windows of a product that lacks its probe, or bounds pressure or time the
    product lacks. Returns ``{entry label: {"instrument", "entry", "product",
    "n_windows", "n_total"}}`` for the run summary.
    """
    import numpy as np

    mine = [e for e in exclusions if e.product == product]
    if not mine:
        return {}
    probe_names = [str(p) for p in ds["probe"].values] if "probe" in ds.coords else []
    n_time = int(ds.sizes.get("time", 0))
    P = ds["P_mean"].values if "P_mean" in ds else None
    bounds_time = any(e.start is not None or e.stop is not None for e in mine)
    t = _window_epoch_seconds(ds) if bounds_time else None
    planned = []
    for e in mine:
        inside = e.window_mask(n_time, P=P, t=t, product=product)
        idx = e.probe_index(probe_names, product) if inside.any() else None
        planned.append((e, idx, inside))
    counts: dict[str, dict] = {}
    for e, idx, inside in planned:
        n = 0
        if idx is not None:
            bad = np.zeros((len(probe_names), n_time), dtype=bool)
            bad[idx] = inside
            n = _mask_probe_cells(ds, bad)
        ds.attrs.update(e.provenance_attrs(n))
        counts[e.label] = {
            "instrument": e.instrument,
            "entry": e.entry,
            "product": product,
            "n_windows": n,
            "n_total": n_time,
        }
        if n:
            logger.info(
                "%s: %s masked %d of %d windows (%s)", file_label, e.label, n, n_time, e.reason
            )
    return counts


def _record_inherited_exclusions(chi_ds, exclusions: list, diss_counts: dict[str, dict]) -> None:
    """Record on a chi file the shear entries masked in its profile's diss product.

    A shear entry never touches the chi product's own probes, but it changes
    the file through ``epsilonMean``: chi Method 1's kB, ``epsilon_paired``,
    ``K_rho`` and ``Gamma``. So every chi file also carries those entries,
    under their own numbers, marked as masked in diss and counting that
    profile's masked diss windows (*diss_counts*, the profile's
    :func:`_apply_probe_exclusions` return), so no product a mask changed is
    silent about it.
    """
    for e in exclusions:
        if e.product == "diss":
            n = diss_counts.get(e.label, {}).get("n_windows", 0)
            chi_ds.attrs.update(e.provenance_attrs(n, inherited=True))


def _profile_practical_salinity(prof_path, T_name: str, C_name: str):
    """Slow-time practical salinity for a profile NetCDF, or None.

    Derives per-slow-sample practical salinity [PSU] from the profile's own
    conductivity, in-situ temperature, and pressure via TEOS-10
    (``gsw.SP_from_C`` — the same conversion used for the derived mixing
    quantities), returning ``None`` when any of the C/T/P channels are
    absent. Used to resolve ``chi.salinity: measured`` to an array the chi
    viscosity path consumes instead of the fixed 35-PSU default.
    """
    import gsw
    import numpy as np
    import xarray as xr

    with xr.open_dataset(prof_path, decode_times=False) as ds:
        if any(v not in ds for v in ("P", T_name, C_name)):
            return None
        P = ds["P"].values.astype(np.float64)
        T = ds[T_name].values.astype(np.float64)
        C = ds[C_name].values.astype(np.float64)
    return gsw.SP_from_C(C, T, P)


def _hotel_salinity_var(value) -> str | None:
    """Variable name if *value* is a ``"hotel"`` / ``"hotel:<var>"`` selector.

    ``"hotel"`` -> the default channel name ``"salinity"``; ``"hotel:SP"`` ->
    ``"SP"``. Returns ``None`` for any other value (number, ``None``,
    ``"measured"``), so callers can distinguish the hotel-channel form.
    """
    if not isinstance(value, str):
        return None
    v = value.strip()
    if v.lower() == "hotel":
        return "salinity"
    if v.lower().startswith("hotel:"):
        return v.split(":", 1)[1].strip() or "salinity"
    return None


def _profile_channel_salinity(prof_path, var_name: str):
    """Per-slow-sample salinity read from a named profile variable, or None.

    Reads a practical-salinity channel already present in the profile NetCDF —
    typically a hotel-injected ``salinity`` slow channel merged from an external
    CTD feed — returning ``None`` (so the caller falls back to 35 PSU) when the
    variable is absent. Unlike :func:`_profile_practical_salinity` this needs no
    onboard conductivity, which is the point for gliders / MicroRiders.

    Returns ``None`` (with a warning) when the variable is present but sits on
    neither the slow nor the fast grid: the viscosity regrid in
    ``prepare_profiles`` would otherwise raise on a length matching neither, and
    silently accept a same-length-but-wrong-time-base array.
    """
    import numpy as np
    import xarray as xr

    with xr.open_dataset(prof_path, decode_times=False) as ds:
        if var_name not in ds:
            return None
        arr = ds[var_name].values.astype(np.float64)
        grid_lengths = {ds[t].size for t in ("t_slow", "t_fast") if t in ds}
        if grid_lengths and arr.shape[0] not in grid_lengths:
            logger.warning(
                "hotel salinity channel %r in %s has length %d, matching neither "
                "t_slow nor t_fast %s; ignoring and using fixed 35 PSU",
                var_name,
                Path(prof_path).name,
                arr.shape[0],
                sorted(grid_lengths),
            )
            return None
        return arr


def _fill_nonfinite_by_interp(arr, t=None, max_gap=None):
    """Interp-fill non-finite samples over the finite ones; hold at the edges.

    Interior gaps are bridged by linear interpolation over the finite samples;
    leading/trailing non-finite samples are held at the nearest finite value
    (same treatment as the slow->fast speed regrid). Never a constant (e.g.
    median) fill: N2 is first-order in dS/dz, so a constant fill would insert
    a spurious salinity step at every fill boundary.

    ``t`` (sample times, same length as *arr*) and ``max_gap`` [s] make the
    fill honour the hotel merge's gate: a non-finite sample whose bracketing
    finite neighbors are farther apart in time than *max_gap* --- or an edge
    sample farther than *max_gap* from the nearest finite one --- stays NaN
    instead of being ruled across. Without this, the refill would fabricate in
    index space exactly the ramp ``hotel.max_gap`` just refused to fabricate
    in time. Both default to ``None`` (ungated) for callers with no gate.

    Returns ``(filled, n_interp, n_held)`` --- the filled array (the *same*
    object when nothing needed filling) and the interior-interpolated /
    edge-held sample counts (samples kept NaN by the gate are in neither) ---
    or ``None`` when fewer than two finite samples exist: there is nothing to
    interpolate between, and a single sample would constant-fill the whole
    array (the hotel merge's ``_interp_one`` uses the same <2-finite
    convention).
    """
    import numpy as np

    arr = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(arr)
    if int(finite.sum()) < 2:
        return None
    if finite.all():
        return arr, 0, 0
    bad = ~finite
    first = int(np.argmax(finite))
    last = int(arr.size - 1 - np.argmax(finite[::-1]))
    idx = np.arange(arr.size, dtype=np.float64)
    out = arr.copy()
    out[bad] = np.interp(idx[bad], idx[finite], arr[finite])

    gated = (
        t is not None
        and max_gap is not None
        and np.isfinite(max_gap)
        and max_gap > 0
    )
    if gated:
        t = np.asarray(t, dtype=np.float64)
        if t.shape != arr.shape:
            raise ValueError(
                f"_fill_nonfinite_by_interp: t has shape {t.shape}, arr {arr.shape}"
            )
        fin_idx = np.flatnonzero(finite)
        t_fin = t[fin_idx]
        # For each bad sample: the finite neighbors on either side in index
        # order (edge samples have only one), and the time span between them.
        pos = np.searchsorted(fin_idx, np.flatnonzero(bad))  # insertion point
        lo = np.clip(pos - 1, 0, fin_idx.size - 1)
        hi = np.clip(pos, 0, fin_idx.size - 1)
        t_bad = t[bad]
        interior = (pos > 0) & (pos < fin_idx.size)
        span = np.where(
            interior,
            t_fin[hi] - t_fin[lo],
            np.minimum(np.abs(t_bad - t_fin[lo]), np.abs(t_bad - t_fin[hi])),
        )
        keep_nan = np.abs(span) > max_gap
        if np.any(keep_nan):
            bad_idx = np.flatnonzero(bad)[keep_nan]
            out[bad_idx] = np.nan
            bad = bad.copy()
            bad[bad_idx] = False
    n_held = int(bad[:first].sum() + bad[last + 1 :].sum())
    n_interp = int(bad.sum()) - n_held
    return out, n_interp, n_held


def _profile_hotel_gap(prof_path, var_name: str):
    """``(t, max_gap)`` for gap-aware refilling of a merged hotel channel.

    *t* is the profile's time vector on the channel's grid (epoch seconds) and
    *max_gap* the ``hotel_max_gap`` attr the per-profile writer copied from
    ``hotel.max_gap`` --- ``None`` when the channel is absent, on neither grid,
    or was merged with ``max_gap: "unlimited"``.
    """
    import xarray as xr

    with xr.open_dataset(prof_path, decode_times=False) as ds:
        if var_name not in ds:
            return None, None
        n = ds[var_name].shape[0] if ds[var_name].ndim else 0
        max_gap = ds[var_name].attrs.get("hotel_max_gap")
        max_gap = float(max_gap) if max_gap is not None else None
        for tname in ("t_slow", "t_fast"):
            if tname in ds and ds[tname].size == n:
                return _time_epoch_seconds(ds[tname]), max_gap
        return None, max_gap


def _fill_note_annotation(n_interp: int, n_held: int, n_total: int, per_cast: bool = False) -> str:
    """Parenthetical sal_note annotation for interp-filled salinity, or ``""``.

    *n_total* is the number of samples the fill saw (the in-cast samples on
    the per-cast slow path, flagged by *per_cast*). Edge-held samples carry no
    salinity gradient, so the note flags that N2 approaches temperature-only
    there (same convention as the 35-PSU note's "N2 reflects temperature
    stratification only").
    """
    if not (n_interp or n_held):
        return ""
    bits = []
    if n_interp:
        bits.append(f"{n_interp}/{n_total} non-finite salinity samples interpolated")
    if n_held:
        bits.append(f"{n_held}/{n_total} edge samples held at the nearest finite value")
    prefix = "per-cast scrub: " if per_cast else ""
    tail = "; N2 approaches temperature-only where held" if n_held else ""
    return " (" + prefix + ", ".join(bits) + tail + ")"


def _scrub_salinity(sal, label: str, src: str, t=None, max_gap=None):
    """Fill non-finite viscosity salinity so epsilon/chi don't silently NaN out.

    Serves :func:`_resolve_salinity_cfg` — the epsilon/chi **viscosity** path.
    Non-finite samples are reachable three ways. A hotel variable with fewer
    than two finite source samples merges as an *all-NaN* channel. The hotel
    merge NaNs samples inside a source gap wider than ``hotel.max_gap`` and,
    unless ``hotel.extrapolate`` is set, outside the source's time coverage.
    And a *partially* NaN array comes from ``"hotel:<var>"`` pointing at a
    derived profile variable (e.g. an SP computed from bad conductivity
    samples), or from ``SP_from_C`` on bad conductivity under
    ``salinity="measured"``. Feeding those to ``visc`` yields NaN viscosity
    and discards the whole (otherwise valid) epsilon/chi estimate for that
    window.

    Gaps are filled by :func:`_fill_nonfinite_by_interp` (interpolation over
    the finite samples, nearest-finite hold at the edges — see there for why
    never a constant fill) and warned about. With *t* and *max_gap* (the
    merged channel's ``hotel_max_gap``) the fill will not rule across a gap
    the merge gated; the samples it leaves NaN are set to fixed 35 PSU
    instead — for viscosity a documented fallback constant is a few-percent
    error, whereas a fabricated ramp is an unmarked one — and the count is
    warned about. With fewer than two finite samples there is nothing to
    interpolate between, so return ``None`` and the caller falls back to fixed
    35 PSU — a single finite sample must not constant-fill the whole profile
    (and thereby beat a fully valid conductivity channel). Mirrors the
    temperature path, which substitutes 10 degC and warns for windows with no
    finite sample.

    The stratification paths (:func:`_window_stratification_for_profile`,
    :func:`_compute_slow_stratification`) do NOT route through this scrub:
    they call :func:`_fill_nonfinite_by_interp` themselves (per cast on the
    slow path) and build their own provenance notes. In particular their
    measured (``SP_from_C``) salinity is not scrubbed — non-finite samples
    there are masked per window inside the stratification code.
    """
    import numpy as np

    if sal is None or np.ndim(sal) == 0:
        return sal
    sal = np.asarray(sal, dtype=np.float64)
    finite = np.isfinite(sal)
    if finite.all():
        return sal
    if not finite.any():
        logger.warning(
            "%s salinity from %s is entirely non-finite; using fixed 35 PSU", label, src
        )
        return None
    filled = _fill_nonfinite_by_interp(sal, t=t, max_gap=max_gap)
    if filled is None:
        logger.warning(
            "%s salinity from %s has a single finite sample (non-finite otherwise; "
            "nothing to interpolate between); using fixed 35 PSU",
            label,
            src,
        )
        return None
    out, n_interp, n_held = filled
    residual = ~np.isfinite(out)
    n_residual = int(residual.sum())
    if n_residual:
        out = out.copy()
        out[residual] = 35.0
        logger.warning(
            "%s salinity from %s: %d/%d sample(s) lie in a hotel gap wider than "
            "max_gap=%g s (or outside coverage) and were not interpolated; using "
            "fixed 35 PSU for those",
            label,
            src,
            n_residual,
            sal.size,
            max_gap,
        )
    logger.warning(
        "%s salinity from %s has %d/%d non-finite sample(s); filled by "
        "interpolation over the finite samples (%d interpolated, %d edge-held)",
        label,
        src,
        n_interp + n_held,
        sal.size,
        n_interp,
        n_held,
    )
    return out


def _normalize_salinity_setting(value, section: str):
    """Validate and normalize a ``salinity`` config value, once, up front.

    Accepts ``None``, a number, a numeric string (e.g. ``"34.5"`` -> ``34.5``),
    ``"measured"``, or ``"hotel"``/``"hotel:<var>"`` (returned verbatim). Raises
    ``ValueError`` on anything else — a YAML bool (``bool`` is an ``int``
    subclass and would otherwise be read as 1 PSU) or an unrecognised string
    (e.g. a typo like ``"measued"``). Doing this once per section before any
    profile loop turns a silent-wrong-physics or per-profile-repeated failure
    into a single clear error, and keeps the three sections consistent.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f"{section}.salinity={value!r} is not valid; expected null, a number, "
            "'measured', or 'hotel[:<var>]'"
        )
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        v = value.strip()
        if v.lower() == "measured" or _hotel_salinity_var(v) is not None:
            return v
        try:
            return float(v)
        except ValueError:
            pass
    raise ValueError(
        f"{section}.salinity={value!r} is not recognised; expected null, a number, "
        "'measured', or 'hotel[:<var>]'"
    )


def _normalize_config_salinity(config: dict) -> None:
    """Validate/normalize the three ``salinity`` settings in *config*, in place.

    Runs once per file before any profile loop, so a bad value (YAML bool,
    typo, unrecognised string) fails fast and loudly instead of silently using
    the wrong physics or raising once per profile mid-run. Also warns when the
    viscosity salinity (``epsilon``/``chi``) draws from a hotel channel but the
    N2 salinity (``stratification``) is left unset — for a conductivity-less
    glider/MR that leaves N2/Gamma/K_rho on the 35-PSU fallback, inconsistent
    with the viscosity, which is exactly this feature's target case.
    """
    norm: dict[str, Any] = {}
    for section in ("epsilon", "chi", "stratification"):
        merged = merge_config(section, config.get(section))
        val = _normalize_salinity_setting(merged.get("salinity"), section)
        norm[section] = val
        sec_cfg = config.get(section)
        if not isinstance(sec_cfg, dict):
            sec_cfg = {}
            config[section] = sec_cfg
        sec_cfg["salinity"] = val

    if norm["stratification"] is None:
        hotel_visc = [s for s in ("epsilon", "chi") if _hotel_salinity_var(norm[s]) is not None]
        if hotel_visc:
            logger.warning(
                "%s.salinity uses a hotel channel but stratification.salinity is unset; "
                "N2/Gamma/K_rho will fall back to conductivity or 35 PSU, inconsistent "
                "with the viscosity salinity. Set stratification.salinity to match.",
                "/".join(hotel_visc),
            )


def _validate_stratification_options(config: dict) -> None:
    """Reject an unknown ``stratification.sort`` / ``dTdz_source`` etc., per file.

    ``load_config`` validates these at load; a config built in code skips it,
    and an unknown value would otherwise fail inside the diss stage (costing
    epsilon) or be swallowed by the profile path's warning.
    """
    from odas_tpw.perturb.config import DTDZ_SOURCES
    from odas_tpw.processing.mixing import SORT_MODES

    strat = merge_config("stratification", config.get("stratification"))
    sort = strat.get("sort") or _DEFAULT_SORT
    if sort not in SORT_MODES:
        raise ValueError(f"stratification.sort: expected one of {list(SORT_MODES)}, got {sort!r}")
    src = strat.get("dTdz_source") or "ct"
    if src not in DTDZ_SOURCES:
        raise ValueError(
            f"stratification.dTdz_source: expected one of {list(DTDZ_SOURCES)}, got {src!r}"
        )
    from odas_tpw.perturb.config import validate_stratification_noise_keys

    validate_stratification_noise_keys(strat)


def _resolve_salinity_cfg(value, prof_path, T_name: str, C_name: str, label: str):
    """Resolve a ``salinity`` config value to a scalar / per-slow-sample array / None.

    Shared by the epsilon and chi stages. Expects an already-normalized value
    (see :func:`_normalize_salinity_setting`):

    * ``None`` or a number -> passed through unchanged (``None`` -> fixed 35 PSU
      downstream).
    * ``"measured"`` -> per-profile practical salinity from C/T/P (TEOS-10).
    * ``"hotel"`` / ``"hotel:<var>"`` -> a hotel-injected salinity channel read
      from the profile NetCDF.

    A ``"measured"``/``"hotel"`` request that cannot be satisfied (missing C/T/P
    or missing/odd-length channel) logs a warning and returns ``None`` so
    processing continues at 35 PSU rather than failing the file; non-finite
    samples are interp-filled by :func:`_scrub_salinity`. Any other string
    raises (a defensive backstop — normalization should have caught it up
    front).
    """
    if not isinstance(value, str):
        return value  # None or a number
    src = Path(prof_path).name
    v = value.strip().lower()
    if v == "measured":
        sal = _profile_practical_salinity(prof_path, T_name, C_name)
        if sal is None:
            logger.warning(
                "%s salinity='measured' but %s lacks C/T/P; using fixed 35 PSU",
                label,
                src,
            )
            return None
        # The conductivity may itself be a merged hotel channel; SP_from_C is
        # pointwise, so its NaNs align with C's and inherit C's gap gate.
        t, max_gap = _profile_hotel_gap(prof_path, C_name)
        return _scrub_salinity(sal, label, src, t=t, max_gap=max_gap)
    hotel_var = _hotel_salinity_var(value)
    if hotel_var is not None:
        sal = _profile_channel_salinity(prof_path, hotel_var)
        if sal is None:
            logger.warning(
                "%s salinity=%r but %s has no usable %r channel; using fixed 35 PSU",
                label,
                value,
                src,
                hotel_var,
            )
            return None
        t, max_gap = _profile_hotel_gap(prof_path, hotel_var)
        return _scrub_salinity(sal, label, src, t=t, max_gap=max_gap)
    raise ValueError(
        f"{label} salinity={value!r} is not recognised; expected null, a number, "
        "'measured', or 'hotel[:<var>]'"
    )


_SEAWATER_UNITS = {
    "SP": "1",
    "SA": "g/kg",
    "CT": "degree_Celsius",
    "sigma0": "kg m-3",
    "rho": "kg m-3",
}


def _inject_seawater_properties(pf, gps, T_name: str, C_name: str) -> tuple[str, ...]:
    """Compute SP/SA/CT/sigma0/rho on the slow grid and inject as pf channels.

    For the profile product: the full-rate slow ``T_name``/``C_name``/``P`` feed
    TEOS-10 (:func:`add_seawater_properties`) *before* depth-binning, so the
    nonlinear conversions see unaveraged inputs; binning then averages the
    derived properties like any other channel. ``T_name`` is the in-situ CTD
    reference (e.g. JAC_T), untouched by FP07 recalibration. Per-slow-sample
    lat/lon come from *gps* (SA's small position dependence). Long names /
    canonical units are layered from ``COMBO_SCHEMA`` at write time, so only the
    minimal ``units``/``type`` channel_info is set here.

    Returns the names injected, or ``()`` when the C/T/P slow channels are
    missing or length-mismatched (e.g. a fast conductivity).
    """
    import numpy as np

    if not all(n in pf.channels for n in (T_name, C_name, "P")):
        return ()
    T = np.asarray(pf.channels[T_name], dtype=np.float64)
    C = np.asarray(pf.channels[C_name], dtype=np.float64)
    P = np.asarray(pf.channels["P"], dtype=np.float64)
    n_slow = len(pf.t_slow)
    if not (len(T) == len(C) == len(P) == n_slow):
        return ()

    from odas_tpw.perturb.seawater import add_seawater_properties

    epoch = pf.start_time.timestamp() + np.asarray(pf.t_slow, dtype=np.float64)
    sw = add_seawater_properties(T, C, P, gps.lat(epoch), gps.lon(epoch))
    for name in ("SP", "SA", "CT", "sigma0", "rho"):
        pf.channels[name] = sw[name]
        pf.channel_info[name] = {
            "units": _SEAWATER_UNITS[name],
            "type": "derived",
            "name": name,
        }
    return ("SP", "SA", "CT", "sigma0", "rho")


def process_file(
    p_path: Path,
    config: dict,
    gps,
    output_dirs: dict,
    hotel_data=None,
    hotel_cfg=None,
    instrument_key: str | None = None,
    output_stem: str | None = None,
) -> dict:
    """Process a single .p file through the full enhancement chain.

    Parameters
    ----------
    p_path : Path
        Path to the .p file.
    config : dict
        Full merged config (all sections).
    gps : GPSProvider
        GPS provider.
    output_dirs : dict
        Maps stage names to output directory Paths.
    instrument_key : str, optional
        Key into ``config["instruments"]`` for per-instrument overrides
        (e.g. ``"SN465"``). Falls back to ``p_path.parent.name`` if not
        supplied — but the caller normally passes this explicitly because
        the trim stage flattens the original ``<root>/<SN>/<file>.p``
        layout into a single ``trimmed/`` directory.
    output_stem : str, optional
        Unique stem for per-file outputs. Defaults to ``p_path.stem``.

    Returns
    -------
    dict with output paths per stage.
    """
    from odas_tpw.fp07cal.logr import coeffs_to_config
    from odas_tpw.perturb.fp07_cal import MIN_LAG_CORR, fp07_calibrate
    from odas_tpw.perturb.qc_gate import apply_qc_to_dataset
    from odas_tpw.processing.chi_combine import mk_chi_mean
    from odas_tpw.processing.ct_align import ct_align
    from odas_tpw.processing.epsilon_combine import mk_epsilon_mean
    from odas_tpw.rsi.chi_io import IN_SITU_COEFFS_KEY
    from odas_tpw.rsi.dissipation import _compute_epsilon
    from odas_tpw.rsi.p_file import PFile
    from odas_tpw.rsi.profile import _smooth_fall_rate, get_profiles

    result: dict[str, Any] = {
        "source": str(p_path),
        "profiles": [],
        "diss": [],
        "chi": [],
    }

    # Validate/normalize salinity settings once, up front, so a bad value fails
    # loudly here rather than silently (bool -> 1 PSU) or once per profile.
    _normalize_config_salinity(config)
    _validate_stratification_options(config)
    # speed.em_scale: an invalid value, or a factor the chosen method would
    # ignore, is refused HERE, outside the speed stage's try below. There a
    # failure under the default method "pressure" only warns and falls back to
    # |dP/dt|, which is the silent no-op this guard exists to prevent.
    # load_config checks it too, but process_file can be handed a config that
    # never went through load_config.
    from odas_tpw.rsi.speed import em_scale_from_cfg

    em_scale_from_cfg(merge_config("speed", config.get("speed")))

    try:
        pf = PFile(p_path)
    except Exception as exc:
        logger.error("loading %s: %s", p_path.name, exc)
        result.setdefault("errors", []).append(f"load: {exc}")
        return result

    # ---- Hotel data injection ----
    if hotel_data is not None:
        from odas_tpw.perturb.hotel import merge_hotel_into_pfile

        merge_hotel_into_pfile(hotel_data, pf, hotel_cfg or {})

    # ---- Speed channel (downstream of .p load + hotel merge) ----
    # Inject ``speed_fast`` and ``W_slow`` so extract_profiles writes them
    # to every per-profile NetCDF, and downstream prepare_profiles uses
    # them instead of recomputing from P. Default method is "pressure",
    # which reproduces the historical VMP behavior exactly.
    speed_cfg = merge_config("speed", config.get("speed"))
    # Speed provenance for the per-profile NetCDFs (extract_profiles
    # extra_attrs): the diss/chi stages read it back and stamp
    # "precomputed speed_fast (perturb speed.method=...)" on their products.
    speed_attrs: dict[str, str] = {}
    if "P" in pf.channels:
        try:
            from odas_tpw.perturb.speed import compute_speed_for_pfile

            vehicle = pf.config.get("instrument_info", {}).get("vehicle", "").lower()
            # profiles.direction marks a glider whose instrument_info is empty
            # (rsi.speed.glider_basis); only the pressure refusal reads it.
            profiles_direction = str((config.get("profiles") or {}).get("direction") or "")
            speed_fast, W_slow, speed_source = compute_speed_for_pfile(
                pf, speed_cfg, vehicle, direction=profiles_direction
            )
            speed_method = str(speed_cfg.get("method", "pressure"))
            speed_attrs = {
                "speed_method": speed_method,
                "speed_source": speed_source,
            }

            # No silent overwrite (#131 M10): a hotel merge may have injected
            # channels literally named "speed_fast"/"W_slow"; the assignments
            # below recompute them, discarding the hotel values. Warn with
            # the applicable remedy. W_slow is ALWAYS recomputed (smoothed
            # |dP/dt|, method-independent), so a hotel W_slow always warns.
            if pf.channel_info.get("W_slow", {}).get("type") == "hotel":
                logger.warning(
                    "hotel merge injected channel 'W_slow' but the speed "
                    "stage always recomputes it as smoothed |dP/dt| for %s — "
                    "the hotel-provided values are discarded; give the hotel "
                    "channel a different output name "
                    "(hotel.channels.<src>.name) to keep it",
                    p_path.name,
                )
            # A hotel speed_fast is discarded unless method 'hotel' actually
            # consumes it (hotel_var == 'speed_fast'); consuming a DIFFERENT
            # hotel channel still clobbers an injected literal speed_fast.
            hotel_var = str(speed_cfg.get("hotel_var") or "speed")
            if pf.channel_info.get("speed_fast", {}).get("type") == "hotel" and not (
                speed_method == "hotel" and hotel_var == "speed_fast"
            ):
                if speed_method == "hotel":
                    logger.warning(
                        "hotel merge injected channel 'speed_fast' but "
                        "speed.method='hotel' consumes %r (speed.hotel_var) "
                        "and overwrites it for %s — the injected "
                        "'speed_fast' values are discarded; set "
                        "speed.hotel_var: 'speed_fast' to consume them, or "
                        "give the hotel channel a different output name",
                        hotel_var,
                        p_path.name,
                    )
                else:
                    logger.warning(
                        "hotel merge injected channel 'speed_fast' but "
                        "speed.method=%r recomputes it for %s — the "
                        "hotel-provided values are discarded; set "
                        "speed.method: 'hotel' (with speed.hotel_var naming "
                        "the merged channel, default 'speed') to use hotel "
                        "telemetry as the through-water speed",
                        speed_method,
                        p_path.name,
                    )

            pf.channels["speed_fast"] = speed_fast
            pf._fast_channels.add("speed_fast")
            pf.channel_info["speed_fast"] = {
                "units": "m s-1",
                "type": "computed",
                "name": "speed_fast",
            }
            pf.channels["W_slow"] = W_slow
            pf.channel_info["W_slow"] = {
                "units": "dbar s-1",
                "type": "computed",
                "name": "W_slow",
                "long_name": "profiling rate (smoothed |dP/dt|)",
            }
        except Exception as exc:
            from odas_tpw.rsi.speed import PressureSpeedOnGliderError

            method_cfg = str(speed_cfg.get("method", "pressure"))
            # A glider under the pressure method is refused, not degraded: the
            # fallback below would publish the very |dP/dt| it refuses.
            if method_cfg != "pressure" or isinstance(exc, PressureSpeedOnGliderError):
                # An explicitly selected non-pressure speed source (em /
                # flight / constant / hotel — "pressure" is the DEFAULT, so a
                # non-pressure method here is always user-configured) failed:
                # do NOT fall through. Downstream diss/chi would silently
                # recompute |dP/dt| (pressure) — with ~U^4 leverage on
                # epsilon, that is the exact silent substitution M10 exists
                # to prevent. Record and abort this file, mirroring the
                # PFile-load failure path; the run's per-file jobs loop
                # contains the failure so other files in the batch proceed.
                logger.error(
                    "speed channel computation failed for %s (method=%s): %s",
                    p_path.name,
                    method_cfg,
                    exc,
                )
                result.setdefault("errors", []).append(f"speed: {exc}")
                if isinstance(exc, PressureSpeedOnGliderError):
                    # A configuration error: the run turns it into a stage
                    # error (exit 1), see _speed_refusal_stage_errors.
                    result["speed_refused"] = True
                return result
            # Default pressure method: the downstream fallback recomputes the
            # same |dP/dt|, so continuing is honest — warn and carry on.
            logger.warning(
                "speed channel computation failed for %s (method=%s): %s",
                p_path.name,
                method_cfg,
                exc,
            )

    # ---- Internal QC rules (after hotel + speed so all channels exist) ----
    qc_rules_cfg = (config.get("qc") or {}).get("rules") or {}
    if qc_rules_cfg:
        try:
            from odas_tpw.perturb.qc_rules import (
                evaluate_rules,
                register_rule_channels,
            )

            evaluated = evaluate_rules(pf, qc_rules_cfg)
            register_rule_channels(pf, evaluated, qc_rules_cfg)
        except Exception as exc:
            logger.warning(
                "qc.rules evaluation failed for %s: %s",
                p_path.name,
                exc,
            )

    # Per-stage log files: each ``with stage_log(...)`` adds a FileHandler
    # for that stage's output dir so e.g. all CTD-binning records for ``a.p``
    # land in ``ctd_NN/a.log`` *and* the worker/run logs.  basename = stem so
    # ``a.p`` produces ``a.log``.
    output_stem = output_stem or p_path.stem
    log_basename = output_stem

    # merge_config (not raw config.get): the detection below must see the same
    # effective defaults as the cache signature (upstream_for hashes the merged
    # section) — e.g. direction "auto" and the vehicle-resolved W_min. An
    # explicit `W_min: null` in the YAML is dropped by merge_config, so a
    # missing key below means "resolve from the vehicle direction".
    profiles_cfg = merge_config("profiles", config.get("profiles"))
    fp07_cfg = config.get("fp07", {})
    ct_cfg = config.get("ct", {})

    # ---- Profile detection + CT alignment ----
    # Runs BEFORE the CTD fork so the CTD product's salinity/density are
    # computed from time-aligned conductivity whenever profiles can be
    # detected (alignment needs the per-profile lag estimates).  Files
    # with no pressure or no detectable profiles still get a CTD product
    # from the unaligned conductivity.
    profiles: list[tuple[int, int]] = []
    direction = "down"  # resolved below when a pressure channel is present
    P_slow = pf.channels.get("P")
    with stage_log(output_dirs.get("profiles"), log_basename):
        if P_slow is None:
            logger.warning("No pressure channel in %s", p_path.name)
        elif len(P_slow) != len(pf.t_slow):
            # Defense-in-depth for U5-1: profile detection drives P on the SLOW
            # grid (fs_slow), so a P whose length != the slow-grid length — e.g.
            # a hotel-injected fast-rate P — would make dP/dt (hence W) wrong and
            # silently drop the file. Skip loudly instead. (merge_hotel_into_pfile
            # normally prevents this upstream by refusing to clobber native P.)
            logger.warning(
                "Pressure channel length %d != slow-grid length %d in %s; "
                "skipping profile detection (a fast-rate P cannot drive it)",
                len(P_slow),
                len(pf.t_slow),
                p_path.name,
            )
        else:
            # Resolve "auto" → vehicle default (e.g. slocum_glider → "glide").
            # ``scor160.profile.get_profiles`` doesn't know "auto" itself, so
            # without this it silently falls through to the "down" branch and
            # we lose every up-profile -- on a glider with MR-on-during-climb
            # only, that drops *all* the real flight data.
            from odas_tpw.rsi.vehicle import resolve_detection

            vehicle = pf.config.get("instrument_info", {}).get("vehicle", "").lower()
            # Resolve direction ("auto" = vehicle default), the detection
            # fall-rate floor (W_min null/absent = 0.3 free-fall, 0.05
            # glide/horizontal — the VMP-tuned 0.3 rejects every glider
            # cast), and the smoothing tau. Tau matches ODAS (odas_p2mat.m):
            # the 1.5 s default is correct for a VMP but 2-40x too fast for
            # gliders/floats (slocum 3.0 s, argo 60.0 s), which made W noisy
            # at the W_min threshold and fragmented profile boundaries.
            direction, tau, w_min = resolve_detection(
                profiles_cfg.get("direction", "auto"),
                vehicle,
                W_min=profiles_cfg.get("W_min"),
            )
            W = _smooth_fall_rate(P_slow, pf.fs_slow, tau=tau)
            logger.info(
                "%s: profile detection direction=%s W_min=%g dbar/s (vehicle=%r)",
                p_path.name,
                direction,
                w_min,
                vehicle,
            )
            profiles = get_profiles(
                P_slow,
                W,
                pf.fs_slow,
                P_min=profiles_cfg.get("P_min", 0.5),
                W_min=w_min,
                direction=direction,
                min_duration=profiles_cfg.get("min_duration", 7.0),
            )
            if not profiles:
                logger.warning("No profiles in %s", p_path.name)

        # CT alignment (before the CTD fork; needs detected profiles)
        if profiles and ct_cfg.get("align", True):
            T_name = ct_cfg.get("T_name", "JAC_T")
            C_name = ct_cfg.get("C_name", "JAC_C")
            if T_name in pf.channels and C_name in pf.channels:
                try:
                    C_aligned, _lag = ct_align(
                        pf.channels[T_name],
                        pf.channels[C_name],
                        pf.fs_slow,
                        profiles,
                    )
                    pf.channels[C_name] = C_aligned
                    # A merged conductivity's real samples moved with it:
                    # ct_align shifts by whole samples.
                    marks = getattr(pf, "hotel_measured", None)
                    if isinstance(marks, dict) and marks.get(C_name) is not None:
                        marks[C_name] = _shift_mask(
                            marks[C_name], round(_lag * pf.fs_slow)
                        )
                except Exception as exc:
                    logger.warning("CT align failed for %s: %s", p_path.name, exc)

    # ---- CTD fork (full file, both up and down) ----
    ctd_cfg = config.get("ctd", {})
    if ctd_cfg.get("enable", True) and "ctd" in output_dirs:
        with stage_log(output_dirs.get("ctd"), log_basename):
            try:
                from odas_tpw.perturb.ctd import ctd_bin_file

                ctd_bin_file(
                    pf,
                    gps,
                    output_dirs["ctd"],
                    bin_width=ctd_cfg.get("bin_width", 0.5),
                    T_name=ctd_cfg.get("T_name", "JAC_T"),
                    C_name=ctd_cfg.get("C_name", "JAC_C"),
                    variables=ctd_cfg.get("variables"),
                    method=ctd_cfg.get("method", "mean"),
                    diagnostics=ctd_cfg.get("diagnostics", False),
                    output_stem=output_stem,
                    profiles=profiles,
                    direction=direction,
                )
            except Exception as exc:
                logger.error("CTD binning %s: %s", p_path.name, exc)
                result.setdefault("errors", []).append(f"ctd: {exc}")

    if P_slow is None or not profiles:
        return result

    # ---- Seawater properties (SP/SA/CT/sigma0/rho) for the profile product ----
    # Injected AFTER the CTD fork, which derives its own from post-bin T/C/P;
    # here they are computed on the full slow-rate T/C/P and depth-binned with
    # the profile, so both products stay self-consistent without conflicting.
    try:
        _inject_seawater_properties(
            pf, gps, ct_cfg.get("T_name", "JAC_T"), ct_cfg.get("C_name", "JAC_C")
        )
    except Exception as exc:
        logger.warning("seawater properties failed for %s: %s", p_path.name, exc)

    # ---- Profile fork ----
    # Wraps profile-bound adjustment, FP07 calibration, and the
    # extract_profiles write.  These all conceptually feed profiles_NN/.
    with stage_log(output_dirs.get("profiles"), log_basename):
        # Adjust profile bounds (top-trim removes prop-wash, bottom detects seafloor crash)
        profile_bottom_depths: list[float] = []
        detected_profiles = list(profiles)  # background stratification uses these
        profiles = _adjust_profile_bounds(
            profiles,
            pf,
            config.get("top_trim", {}),
            config.get("bottom", {}),
            p_path.name,
            bottom_depths=profile_bottom_depths,
        )

        # FP07 calibration
        if fp07_cfg.get("calibrate", True):
            try:
                cal_result = fp07_calibrate(
                    pf,
                    profiles,
                    reference=fp07_cfg.get("reference", "JAC_T"),
                    order=fp07_cfg.get("order", 2),
                    max_lag_seconds=fp07_cfg.get("max_lag_seconds", 10.0),
                    must_be_negative=fp07_cfg.get("must_be_negative", True),
                    min_corr=fp07_cfg.get("min_corr", MIN_LAG_CORR),
                    reference_interval=(
                        fp07_cfg.get("reference_interval")
                        or getattr(pf, "hotel_native_dt", {}).get(
                            fp07_cfg.get("reference", "JAC_T")
                        )
                    ),
                    # The plausibility check covers what the calibrated channel
                    # is used over: the detected casts, which stratification
                    # reads before the top/bottom adjustment shortens them (#257).
                    range_profiles=detected_profiles,
                )
                # Apply calibrated temperatures back to pf.channels —
                # both the base channels (T1, T2) and the recalibrated
                # deconvolved fast channels (T1_dT1, T2_dT2) that the
                # chi pipeline consumes.  Without the latter, chi keeps
                # the factory calibration and scales with the square of
                # the calibration slope error.
                # Record the in-situ calibration as per-channel provenance so
                # the products are self-describing (and plots can label it).
                # Only channels actually recalibrated are tagged — if the
                # reference was missing, cal_result is empty and the channels
                # keep the factory calibration with no tag.
                # The order each channel was actually fitted at: an order-2 fit
                # that is not an FP07 curve falls back to order 1 (#257).
                def cal_tag(ch: str) -> str:
                    order = cal_result.get("info", {}).get(ch, {}).get(
                        "order", fp07_cfg.get("order", 2)
                    )
                    return (
                        f"in-situ (Steinhart-Hart order {order} "
                        f"vs {fp07_cfg.get('reference', 'JAC_T')})"
                    )

                # The fitted coefficients, in the configuration's form, go to
                # the chi noise model with the data they converted (#245): its
                # T_0/beta_* are the bead's R(T), and the embedded ones can be
                # far off (SUNRISE 2021 Pelican T2: ~4.5x in the noise). They
                # ride on the base channel's channel_info, which
                # extract_profiles turns into the T*_dT* attrs; pf.config is
                # left as read, so it still says what the .p file holds.
                # Converted before anything is applied: a coefficient with no
                # representation raises here and leaves every channel on the
                # embedded calibration, data and noise model alike.
                fitted = {
                    ch: coeffs_to_config(c)
                    for ch, c in cal_result.get("coefficients", {}).items()
                }
                for ch_name, cal_data in cal_result.get("channels", {}).items():
                    pf.channels[ch_name] = cal_data
                    pf.channel_info.setdefault(ch_name, {})["calibration"] = cal_tag(ch_name)
                for ch_name, cal_data in cal_result.get("fast_channels", {}).items():
                    pf.channels[ch_name] = cal_data
                    base = re.sub(r"_d\w+$", "", ch_name)  # T1_dT1 -> T1
                    pf.channel_info.setdefault(ch_name, {})["calibration"] = cal_tag(base)
                for ch_name, coeffs in fitted.items():
                    pf.channel_info.setdefault(ch_name, {})[IN_SITU_COEFFS_KEY] = {
                        k: float(v) for k, v in coeffs.items()
                    }
                # Hand the outcome to the parent: from a spawned worker, the
                # returned dict is the only channel that reaches the run summary.
                result["fp07"] = {
                    "fitted": sorted(cal_result.get("coefficients", {})),
                    "factory": dict(cal_result.get("factory", {})),
                    "order_fallback": dict(cal_result.get("order_fallback", {})),
                }
            except Exception as exc:
                logger.warning("FP07 cal failed for %s: %s", p_path.name, exc)
                result["fp07"] = {"fitted": [], "factory": {"all": f"calibration raised: {exc}"}}

        # ---- Background stratification (N2, dT/dz) on the slow grid ----
        # Injected as slow pf channels so extract_profiles writes them into every
        # per-profile NetCDF, independent of eps/chi. Not on the CTD product
        # (profile-only; ctd.py drops them). Computed AFTER the FP07 calibration,
        # so an FP07 source (dTdz_source: fp07, or ct.T_name naming an FP07
        # channel) reads calibrated temperatures, and on the DETECTED casts
        # (before the top-trim/bottom adjustment), as it always has.
        strat_cfg = merge_config("stratification", config.get("stratification"))
        # Each cast's own standard-error texts, for its profile file
        # (_profile_cast_attrs: each profile lies in its detected cast).
        cast_se_attrs: list[dict[str, dict[str, str]]] = []
        if bool(strat_cfg.get("enable", True)):
            strat_out = _inject_slow_stratification(
                pf, detected_profiles, strat_cfg, ct_cfg, p_path.name, cast_attrs=cast_se_attrs
            )
            if strat_out:
                result.setdefault("stratification", {})["profile"] = strat_out

        # Write per-profile NetCDFs
        from odas_tpw.rsi.profile import extract_profiles

        prof_scalars_cache: dict[str, dict[str, float]] = {}
        if "profiles" in output_dirs:
            try:
                prof_paths, prof_scalars = extract_profiles(
                    pf,
                    output_dirs["profiles"],
                    profiles=profiles,
                    gps=gps,
                    return_scalars=True,
                    output_stem=output_stem,
                    extra_attrs=speed_attrs,
                    bottom_depths=profile_bottom_depths,
                    profile_channel_attrs=_profile_cast_attrs(
                        profiles, detected_profiles, cast_se_attrs
                    ),
                )
                result["profiles"] = [str(p) for p in prof_paths]
                prof_scalars_cache = {str(p): s for p, s in zip(prof_paths, prof_scalars)}
            except Exception as exc:
                logger.error("extracting profiles %s: %s", p_path.name, exc)
                result.setdefault("errors", []).append(f"profiles: {exc}")
                return result

    # Per-profile dissipation. Resolve via merge_config so the DEFAULTS (e.g.
    # epsilon.fft_length=256) — and any None values, which merge_config drops —
    # are the values actually handed to _compute_epsilon/_compute_chi and the
    # diss_length_seconds below. config.get() raw would let an omitted/null
    # fft_length fall to _compute_epsilon's own 1024 default (mis-sizing windows
    # and making the diss-dir provenance hash, which IS merge_config-based, lie).
    eps_cfg = merge_config("epsilon", config.get("epsilon"))
    # Durations -> integer sample counts at THIS file's sampling rate, so one
    # duration-based config serves instruments at 512 Hz and 1-2 kHz alike.
    eps_cfg = resolve_window_config(eps_cfg, float(pf.fs_fast), section="epsilon")
    # Reference temperature for seawater properties (epsilon viscosity; chi
    # viscosity/kappa_T). One knob serves both stages — the pre_loaded channels
    # dict is shared by design. None (merge_config drops nulls) = "auto" QC
    # chain; a channel name or a number (constant reference) pass through.
    # NOTE: `or "auto"` would swallow a legitimate T_source of 0.0 degC.
    t_src = eps_cfg.get("T_source")
    if t_src is None:
        t_src = "auto"
    inst_lookup = instrument_key if instrument_key is not None else p_path.parent.name
    instrument_cfg = config.get("instruments", {}).get(inst_lookup, {})
    excluded_probes = list(instrument_cfg.get("exclude_shear_probes", []))
    # Windowed exclusions (issue #190), validated again here because process_file
    # can be handed a config that never went through load_config.
    from odas_tpw.perturb.probe_exclusion import parse_exclusions

    exclusions = parse_exclusions(inst_lookup, instrument_cfg.get("exclude"))
    # Windows each entry masked, summed over this file's profiles, for the run
    # summary. In the result only when exclusions are configured.
    exclusion_counts: dict[str, dict] = {}
    if exclusions:
        result["probe_exclusions"] = exclusion_counts
    # Per profile: the shear entries' diss counts, recorded again on its chi file.
    diss_exclusions: dict[str, dict[str, dict]] = {}
    chi_cfg = merge_config("chi", config.get("chi"))
    chi_enabled = bool(chi_cfg.get("enable", False)) and "chi" in output_dirs
    if chi_enabled:
        # Only resolve windows for a stage that will run: a mis-set chi
        # window in a chi-disabled config must not abort epsilon processing.
        chi_cfg = resolve_window_config(chi_cfg, float(pf.fs_fast), section="chi")

    # Per-profile channels cache: filled here, consumed by the chi loop
    # below.  Holds ~1 MB / profile of fast-time numpy arrays — bounded by
    # the per-file profile count (~80 for SN465), so worker-RSS impact is
    # well under 100 MB.  Skipped entirely when chi is disabled.
    prof_data_cache: dict[str, dict[str, Any]] = {}
    diss_by_profile: dict[str, str] = {}

    # QC gate config — resolved once for both diss and chi loops below.
    qc_cfg = merge_config("qc", config.get("qc"))
    qc_enabled = bool(qc_cfg.get("enable", True))
    qc_drop_action = qc_cfg.get("drop_action", "nan")
    qc_eps_drop_from = list(qc_cfg.get("epsilon_drop_from") or [])
    qc_chi_drop_from = list(qc_cfg.get("chi_drop_from") or [])
    strat_cfg = merge_config("stratification", config.get("stratification"))
    strat_enabled = bool(strat_cfg.get("enable", True))
    # Per-profile stratification notices (kappa, FP07 fallbacks) for the run
    # summary; attached to the result below whether or not any stage fails.
    strat_notices = _StratNotices()
    strat_notices.se_void_logged = bool(
        (result.get("stratification", {}).get("profile") or {}).get("se_void")
    )
    strat_notices.se_basis_logged = bool(
        (result.get("stratification", {}).get("profile") or {}).get("se_basis")
    )
    result.setdefault("stratification", {})["windows"] = strat_notices
    ct_T_name = ct_cfg.get("T_name", "JAC_T")
    ct_C_name = ct_cfg.get("C_name", "JAC_C")
    # resolve_window_config guarantees concrete integer diss_length values.
    diss_length_seconds = float(eps_cfg["diss_length"]) / float(pf.fs_fast)
    chi_diss_length_seconds = (
        float(chi_cfg["diss_length"]) / float(pf.fs_fast) if chi_enabled else None
    )

    if "diss" in output_dirs and result["profiles"]:
        with stage_log(output_dirs.get("diss"), log_basename):
            for prof_path in result["profiles"]:
                try:
                    pre_loaded: dict[str, Any] | None
                    if chi_enabled:
                        # Single NC pass that produces both channels and
                        # therm-gradient channels; reused below for chi.
                        from odas_tpw.rsi.chi_io import _load_therm_channels

                        pre_loaded = _load_therm_channels(prof_path, temperature_name=t_src)
                        prof_data_cache[prof_path] = pre_loaded
                    else:
                        pre_loaded = None
                    # Resolve epsilon.salinity (null/number/"measured"/"hotel")
                    # to a scalar or per-slow-sample array the viscosity path
                    # consumes; "salinity" is excluded from the kwargs splat
                    # below so the raw config string never reaches _compute_epsilon.
                    eps_sal = _resolve_salinity_cfg(
                        eps_cfg.get("salinity"), prof_path, ct_T_name, ct_C_name, "epsilon"
                    )
                    # T_source stays in the strip list: the resolved t_src is
                    # passed explicitly as `temperature` (used only when
                    # pre_loaded is None; the pre_loaded dict already carries
                    # the resolved reference temperature).
                    diss_results = _compute_epsilon(
                        prof_path,
                        **{
                            k: v
                            for k, v in eps_cfg.items()
                            if k not in _EPSILON_KWARG_EXCLUDE
                        },
                        salinity=eps_sal,
                        temperature=t_src,
                        _pre_loaded=pre_loaded,
                    )
                    eps_fom_max = eps_cfg.get("fom_max")
                    eps_spectral_qc = bool(eps_cfg.get("spectral_qc", False))
                    for ds in diss_results:
                        if excluded_probes:
                            _nan_excluded_probes(ds, excluded_probes, p_path.name)
                        if exclusions:
                            prof_counts = _apply_probe_exclusions(
                                ds, exclusions, "diss", Path(prof_path).name
                            )
                            _tally_exclusions(exclusion_counts, prof_counts)
                            _tally_exclusions(
                                diss_exclusions.setdefault(prof_path, {}), prof_counts
                            )
                        if eps_fom_max is not None:
                            _apply_fom_cut(ds, float(eps_fom_max), p_path.name)
                        if eps_spectral_qc:
                            # Before mk_epsilon_mean, like the fom cut, so a
                            # failing probe drops out of the geometric mean
                            # individually instead of spoiling the window. When
                            # NO probe survives, mk_epsilon_mean's nanmean of an
                            # all-NaN row yields NaN -- the window is dropped,
                            # matching rsi's _compute_epsi_final rather than
                            # chi.spectral_qc's never-drop fallback. Deliberate:
                            # a finite-but-wrong epsilon rescales Method-1 chi
                            # ~linearly while the chi fom stays ~1, so the chi
                            # cut cannot reject it, whereas NaN self-excludes.
                            from odas_tpw.scor160.l4 import (
                                DEFAULT_DISS_RATIO_LIMIT,
                            )

                            ds.attrs.update(
                                _apply_spectral_qc(
                                    ds,
                                    p_path.name,
                                    FM_max=float(eps_cfg.get("FM_max", 1.15)),
                                    var_resolved_min=float(
                                        eps_cfg.get("var_resolved_min", 0.5)
                                    ),
                                    pair_policy=str(eps_cfg.get("pair_policy", "keep_both")),
                                    pair_limit=float(
                                        eps_cfg.get("pair_limit", DEFAULT_DISS_RATIO_LIMIT)
                                    ),
                                    epsilon_minimum=float(
                                        eps_cfg.get("epsilon_minimum", 1e-13)
                                    ),
                                )
                            )
                        ds = mk_epsilon_mean(ds, eps_cfg.get("epsilon_minimum", 1e-13))
                        if qc_enabled:
                            n_probe = int(ds["probe"].size) if "probe" in ds.dims else 2
                            apply_qc_to_dataset(
                                ds,
                                pf,
                                qc_eps_drop_from,
                                diss_length_seconds,
                                flag_var_name="qc_drop_epsilon",
                                value_vars=[
                                    "epsilonMean",
                                    "epsilonLnSigma",
                                    *[f"e_{i + 1}" for i in range(n_probe)],
                                    "epsilon",
                                ],
                                drop_action=qc_drop_action,
                            )
                        _annotate_probe_pairs(
                            ds,
                            quantity="epsilon",
                            floor=float(eps_cfg.get("epsilon_minimum", 1e-13)),
                            context=f"{p_path.name} {Path(prof_path).name}",
                        )
                        _copy_profile_scalars(prof_path, ds, prof_scalars_cache)
                        if strat_enabled:
                            _attach_window_stratification(
                                ds,
                                prof_path,
                                diss_length_seconds / 2,
                                ct_T_name,
                                ct_C_name,
                                p_path.name,
                                "dissipation",
                                strat_cfg.get("salinity"),
                                sort=strat_cfg.get("sort") or _DEFAULT_SORT,
                                dTdz_source=strat_cfg.get("dTdz_source") or "ct",
                                notices=strat_notices,
                                resolution=_strat_resolution(strat_cfg),
                            )
                        out_name = Path(prof_path).name
                        out_path = output_dirs["diss"] / out_name
                        _atomic_to_netcdf(ds, out_path)
                        out_path_str = str(out_path)
                        result["diss"].append(out_path_str)
                        diss_by_profile[prof_path] = out_path_str
                except Exception as exc:
                    logger.error("diss for %s: %s", Path(prof_path).name, exc)
                    result.setdefault("errors", []).append(f"diss {Path(prof_path).name}: {exc}")

    # Per-profile chi (if enabled)
    if chi_enabled and result["diss"]:
        # chi_enabled guarantees the chi windows were resolved above.
        assert chi_diss_length_seconds is not None
        try:
            from odas_tpw.rsi.chi_io import _compute_chi
        except ImportError:
            pass
        else:
            chi_use_epsilon = bool(chi_cfg.get("use_epsilon", True))
            chi_fom_max = chi_cfg.get("fom_max")
            chi_spectral_qc = bool(chi_cfg.get("spectral_qc", True))
            chi_kwargs = {
                k: v for k, v in chi_cfg.items() if k not in _CHI_KWARG_EXCLUDE
            }
            # Per-instrument FP07 time-constant multipliers. Lives under
            # `instruments:` rather than `chi:` because it is a property of the
            # BEADS on one physical unit, not of the processing: a config
            # covering a mixed fleet must be able to give each serial its own.
            tau_scale_cfg = instrument_cfg.get("fp07_tau_scale") or {}
            if tau_scale_cfg:
                chi_kwargs["fp07_tau_scale"] = dict(tau_scale_cfg)
            # Measured per-bead response corrections (fp07-pair). Paths were made
            # absolute and checked at config load; chi refuses a file that no
            # correction matches rather than mixing in an uncorrected product.
            response_cfg = instrument_cfg.get("fp07_response")
            if response_cfg:
                is_one = isinstance(response_cfg, (str, os.PathLike))
                items = [response_cfg] if is_one else response_cfg
                chi_kwargs["fp07_response"] = [str(x) for x in items]
            # A bead's slow response path (issue #252), keyed by bead serial:
            # chi matches it against each profile's configuration and start
            # time. Validated again here (process_file can be handed a config
            # that never went through load_config) and handed over in plain
            # form, so no YAML type reaches the workers.
            slow_cfg = instrument_cfg.get("fp07_slow_response")
            slow_outcome: dict[str, Any] | None = None
            if slow_cfg:
                from odas_tpw.chi.fp07_slow import config_form

                plain = config_form(slow_cfg, where=f"instruments.{inst_lookup}.fp07_slow_response")
                if plain:
                    chi_kwargs["fp07_slow_response"] = plain
                    slow_outcome = {"instrument": inst_lookup, "configured": sorted(plain),
                                    "profiles": 0, "seen": [], "outside": [], "pool": {},
                                    "file_guard": [], "guard": []}
                    result["fp07_slow_response"] = slow_outcome
            # Soft spectral-QC thresholds for mk_chi_mean — the SAME limits the rsi
            # pipeline's chi_final uses, so both pipelines filter chiMean/K_T/Gamma
            # identically (issue #104 U3-C2).
            # The resolution criterion and its limits are configuration
            # (chi.spectral_qc_criterion / var_resolved_min / k_max_ratio_min);
            # "auto" is resolved per product from its own chi_method attribute.
            chi_qc_kwargs: dict[str, Any]
            if chi_spectral_qc:
                from odas_tpw.chi.l4_chi import (
                    _CHI_FOM_LIMIT,
                    _CHI_K_MAX_RATIO_MIN,
                    _CHI_VAR_RESOLVED_MIN,
                    CHI_QC_CRITERION,
                    validate_qc_criterion,
                    validate_qc_minimum,
                )

                # Validated again here: process_file can be handed a config
                # that never went through load_config.
                chi_qc_kwargs = {
                    "fom_limit": _CHI_FOM_LIMIT,
                    "k_max_ratio_min": validate_qc_minimum(
                        chi_cfg.get("k_max_ratio_min", _CHI_K_MAX_RATIO_MIN),
                        "chi.k_max_ratio_min",
                    ),
                    "var_resolved_min": validate_qc_minimum(
                        chi_cfg.get("var_resolved_min", _CHI_VAR_RESOLVED_MIN),
                        "chi.var_resolved_min",
                    ),
                    "criterion": validate_qc_criterion(
                        chi_cfg.get("spectral_qc_criterion", CHI_QC_CRITERION),
                        "chi.spectral_qc_criterion",
                    ),
                }
            else:
                chi_qc_kwargs = {}
            # chi.salinity forms: null/number pass through (null -> 35 PSU in
            # process_l3_chi); "measured" -> C/T/P (TEOS-10); "hotel[:<var>]" ->
            # a hotel-injected salinity channel. Resolved per profile below.
            chi_sal_cfg = chi_cfg.get("salinity")
            with stage_log(output_dirs.get("chi"), log_basename):
                for prof_path in result["profiles"]:
                    diss_path = diss_by_profile.get(prof_path)
                    if diss_path is None:
                        logger.warning(
                            "chi skipped for %s: no matching diss output",
                            Path(prof_path).name,
                        )
                        prof_data_cache.pop(prof_path, None)
                        continue
                    diss_ds = None
                    try:
                        import xarray as xr

                        # Method 1 uses shear-probe epsilon to seed kB.
                        # Method 2 (use_epsilon=False) does a pure spectral
                        # fit and is appropriate when shear epsilon is
                        # contaminated (e.g. MR on a vibrating glider).
                        diss_ds = xr.open_dataset(diss_path) if chi_use_epsilon else None
                        # Pop so the cache is released as we consume it.
                        pre_loaded = prof_data_cache.pop(prof_path, None)
                        chi_sal = _resolve_salinity_cfg(
                            chi_sal_cfg, prof_path, ct_T_name, ct_C_name, "chi"
                        )
                        chi_results = _compute_chi(
                            prof_path,
                            epsilon_ds=diss_ds,
                            salinity=chi_sal,
                            # Same reference temperature as the diss stage
                            # (epsilon.T_source); only used when pre_loaded
                            # is None (e.g. a diss-stage load failure).
                            temperature=t_src,
                            **chi_kwargs,
                            _pre_loaded=pre_loaded,
                        )
                        for chi_ds in chi_results:
                            if slow_outcome is not None:
                                _tally_slow_response(
                                    slow_outcome, chi_ds.attrs, Path(prof_path).name
                                )
                            # Thermistor entries, at the same point as the diss
                            # side: before the fom cut and mk_chi_mean. Shear
                            # entries are recorded too: they reach this file
                            # through epsilonMean.
                            if exclusions:
                                _tally_exclusions(
                                    exclusion_counts,
                                    _apply_probe_exclusions(
                                        chi_ds, exclusions, "chi", Path(prof_path).name
                                    ),
                                )
                                _record_inherited_exclusions(
                                    chi_ds, exclusions, diss_exclusions.get(prof_path, {})
                                )
                            if chi_fom_max is not None:
                                _apply_fom_cut(
                                    chi_ds,
                                    float(chi_fom_max),
                                    p_path.name,
                                    two_sided=True,
                                )
                            chi_ds = mk_chi_mean(
                                chi_ds,
                                chi_cfg.get("chi_minimum", 1e-13),
                                **chi_qc_kwargs,
                            )
                            _log_chi_qc_fallback(chi_ds, Path(prof_path).name)
                            # Apply chi QC BEFORE deriving mixing quantities so a
                            # QC-dropped chi does not leak into K_T/Gamma (audit
                            # r1-4). Mixing then consumes the NaN'd chiMean, so
                            # K_T and Gamma (chi-derived) are NaN wherever chi was
                            # dropped. K_rho is epsilon-derived (0.2*eps/N2) and is
                            # correctly gated instead by the epsilon-side QC, via
                            # the NaN epsilonMean paired in by _add_mixing_quantities.
                            if qc_enabled:
                                n_cprobe = (
                                    int(chi_ds["probe"].size) if "probe" in chi_ds.dims else 2
                                )
                                apply_qc_to_dataset(
                                    chi_ds,
                                    pf,
                                    qc_chi_drop_from,
                                    chi_diss_length_seconds,
                                    flag_var_name="qc_drop_chi",
                                    value_vars=[
                                        "chiMean",
                                        "chiLnSigma",
                                        *[f"chi_{i + 1}" for i in range(n_cprobe)],
                                        "chi",
                                        "epsilon_T",
                                    ],
                                    drop_action=qc_drop_action,
                                )
                            _annotate_probe_pairs(
                                chi_ds,
                                quantity="chi",
                                floor=float(chi_cfg.get("chi_minimum", 1e-13)),
                                context=f"{p_path.name} {Path(prof_path).name}",
                            )
                            # Derived mixing quantities (Gamma, K_T, K_rho);
                            # N2 salinity per stratification.salinity (own
                            # C/T/P by default, or fixed/hotel-injected)
                            if chi_cfg.get("mixing", True):
                                mix_eps = (
                                    diss_ds if diss_ds is not None else xr.open_dataset(diss_path)
                                )
                                # Gamma and K_rho are built from the shear-probe
                                # epsilonMean even under Method 2 (use_epsilon=False),
                                # the setting chosen precisely when shear epsilon is
                                # distrusted. Record that provenance in the attrs and
                                # warn so a downstream user is not misled.
                                if not chi_use_epsilon:
                                    eps_prov = (
                                        " PROVENANCE: chi.use_epsilon=false (Method 2), "
                                        "so chi is a pure spectral fit, but this epsilon "
                                        "is still the shear-probe epsilonMean (the source "
                                        "Method 2 is chosen to distrust); treat Gamma/K_rho "
                                        "accordingly."
                                    )
                                    logger.warning(
                                        "%s: chi.use_epsilon=false but mixing Gamma/K_rho "
                                        "still use shear epsilonMean; see variable attrs",
                                        Path(prof_path).name,
                                    )
                                else:
                                    eps_prov = ""
                                try:
                                    chi_ds = _add_mixing_quantities(
                                        chi_ds,
                                        mix_eps,
                                        prof_path,
                                        T_name=ct_cfg.get("T_name", "JAC_T"),
                                        C_name=ct_cfg.get("C_name", "JAC_C"),
                                        file_label=Path(prof_path).name,
                                        epsilon_provenance=eps_prov,
                                        sal_source=strat_cfg.get("salinity"),
                                        use_chi_qc_fallback=bool(
                                            chi_cfg.get("mixing_use_qc_fallback", False)
                                        ),
                                        sort=strat_cfg.get("sort") or _DEFAULT_SORT,
                                        dTdz_source=strat_cfg.get("dTdz_source") or "ct",
                                        notices=strat_notices,
                                        resolution=_strat_resolution(strat_cfg),
                                        significance=_strat_significance(strat_cfg),
                                    )
                                finally:
                                    if mix_eps is not diss_ds:
                                        mix_eps.close()
                            _copy_profile_scalars(prof_path, chi_ds, prof_scalars_cache)
                            out_name = Path(prof_path).name
                            out_path = output_dirs["chi"] / out_name
                            _atomic_to_netcdf(chi_ds, out_path)
                            result["chi"].append(str(out_path))
                            _tally_noise_defaults(result, chi_ds.attrs)
                            _tally_mixing_gate(result, chi_ds)
                    except Exception as exc:
                        logger.error("chi for %s: %s", Path(prof_path).name, exc)
                        result.setdefault("errors", []).append(f"chi {Path(prof_path).name}: {exc}")
                    finally:
                        if diss_ds is not None:
                            diss_ds.close()
                if slow_outcome is not None:
                    _slow_guard_file_verdicts(slow_outcome, p_path.name)
                    try:
                        _write_slow_sidecar(
                            output_dirs["chi"], output_stem, slow_outcome, p_path.name
                        )
                    except OSError as exc:
                        logger.warning("%s: could not write the fp07_slow_response record: %s",
                                       p_path.name, exc)

    return result


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------


def _configured_input_root(config: dict) -> Path:
    """Return the configured input root for preserving relative paths."""
    files_cfg = config.get("files", {})
    root = expand_config_dir(files_cfg.get("p_file_root", "VMP/"), config_dir_of(config))
    return Path(root)


def _configured_output_root(config: dict) -> Path:
    """The configured output root, with any ``<CONFIG_DIR>`` token resolved."""
    files_cfg = config.get("files", {})
    root = expand_config_dir(files_cfg.get("output_root", "results/"), config_dir_of(config))
    return Path(root)


def _check_unique_outputs(destinations: list[Path]) -> None:
    """Raise if multiple inputs would write the same output path."""
    seen: dict[Path, int] = {}
    for dest in destinations:
        key = dest.resolve()
        seen[key] = seen.get(key, 0) + 1
    duplicates = [str(path) for path, count in seen.items() if count > 1]
    if duplicates:
        raise ValueError(
            "multiple input files map to the same output path: " + ", ".join(sorted(duplicates))
        )


def _check_unique_output_stems(stems: list[str]) -> None:
    """Raise if multiple processed inputs would share one output stem."""
    seen: dict[str, int] = {}
    for stem in stems:
        seen[stem] = seen.get(stem, 0) + 1
    duplicates = [stem for stem, count in seen.items() if count > 1]
    if duplicates:
        raise ValueError(
            "multiple input files map to the same output stem: " + ", ".join(sorted(duplicates))
        )


def _trim_one(args: tuple):
    """Worker: trim one .p file and return (trim_result, source_path, error).

    Designed to be pickled and dispatched to a ProcessPoolExecutor — must
    take a single argument and import its dependencies inside the call.
    The first element is a :class:`~odas_tpw.perturb.trim.TrimResult` on
    success (or ``None`` with an error string on failure).
    """
    p, trim_dir, root, force, cache_dir = args
    try:
        from odas_tpw.perturb.trim import trim_p_file

        return (
            trim_p_file(p, trim_dir, root=root, force=force, cache_dir=cache_dir),
            p,
            None,
        )
    except Exception as exc:
        return None, p, str(exc)


def _trim_log_message(result) -> str:
    """Render the per-file trim log line, reporting what happened to the file.

    Distinguishes the three outcomes so a re-run is legible: a real trim
    reports the bytes dropped, a complete file reports that it was referenced
    in place (not copied), and an up-to-date trimmed output reports skipped.
    """
    name = result.dest.name
    if result.action == "trimmed":
        return (
            f"Trimmed: {name} (removed {result.bytes_removed} B — "
            f"incomplete final record of {result.record_size} B)"
        )
    if result.action == "skipped":
        return f"Trim: {name} (skipped — trimmed output already up to date)"
    return f"Trim: {name} (complete — referenced original in place, not copied)"


def _log_trim_summary(results: list, n_failed: int) -> None:
    """Emit one roll-up line with the per-action counts."""
    counts = {"trimmed": 0, "referenced": 0, "skipped": 0}
    for r in results:
        counts[r.action] = counts.get(r.action, 0) + 1
    logger.info(
        "Trim summary: %d trimmed, %d referenced in place, %d skipped (up to date), %d failed",
        counts["trimmed"],
        counts["referenced"],
        counts["skipped"],
        n_failed,
    )


def run_trim(
    config: dict,
    p_files: list[Path] | None = None,
    *,
    jobs: int = 1,
    errors: list[str] | None = None,
) -> list[Path]:
    """Trim corrupt final records from .p files; reference complete ones in place.

    *jobs* > 1 dispatches :func:`trim_p_file` calls onto a process pool
    so the per-file work overlaps. Each call is independent (different
    output path, no shared state), so process-level parallelism gives
    near-linear speedup until disk I/O saturates.

    Complete files are not copied — their original path is returned so
    downstream stages read them in place. Only genuinely-truncated files
    are written under ``<output_root>/trimmed/``. A trimmed file is skipped
    when an up-to-date output already exists (``files.force_trim: true``
    re-trims unconditionally). The returned list is the per-file path to
    use downstream (original for referenced files, trimmed path otherwise).

    *errors*, when given, collects one string per file that failed to trim — a
    dropped input, so :func:`run_pipeline` counts these as file-level. An
    out-parameter for the same reason as :func:`run_merge`'s: the ``trim``
    subcommand consumes the ``list[Path]`` return directly.
    """
    from odas_tpw.perturb.discover import find_p_files
    from odas_tpw.perturb.trim import trim_destination

    files_cfg = config.get("files", {})
    output_root = _configured_output_root(config)
    trim_dir = output_root / "trimmed"
    cache_dir = output_root / _CACHE_DIRNAME
    root = _configured_input_root(config)
    force = bool(files_cfg.get("force_trim", False))

    if p_files is None:
        root = _configured_input_root(config)
        pattern = files_cfg.get("p_file_pattern", "**/*.p")
        p_files = find_p_files(root, pattern)
    if not p_files:
        return []

    destinations = [trim_destination(p, trim_dir, root=root) for p in p_files]
    _check_unique_outputs(destinations)

    trim_results: list = []
    n_failed = 0
    if jobs <= 1 or len(p_files) <= 1:
        from odas_tpw.perturb.trim import trim_p_file

        for p in p_files:
            try:
                result = trim_p_file(p, trim_dir, root=root, force=force, cache_dir=cache_dir)
                trim_results.append(result)
                logger.info("%s", _trim_log_message(result))
            except Exception as exc:
                n_failed += 1
                logger.error("trimming %s: %s", p.name, exc)
                if errors is not None:
                    errors.append(f"trim {p.name}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            futures = {
                executor.submit(_trim_one, (p, trim_dir, root, force, cache_dir)): p
                for p in p_files
            }
            for future in as_completed(futures):
                result, src, err = future.result()
                if err is not None:
                    n_failed += 1
                    logger.error("trimming %s: %s", src.name, err)
                    if errors is not None:
                        errors.append(f"trim {src.name}: {err}")
                    continue
                assert result is not None  # narrow for the type checker
                trim_results.append(result)
                logger.info("%s", _trim_log_message(result))

    _log_trim_summary(trim_results, n_failed)
    return [r.dest for r in trim_results]


def run_merge(
    config: dict,
    p_files: list[Path] | None = None,
    *,
    include_singletons: bool = False,
    input_root: Path | str | None = None,
    merge_plan: list[tuple[Path, list[Path]]] | None = None,
    errors: list[str] | None = None,
) -> list[Path]:
    """Merge split .p files.

    By default, returns only newly merged outputs for CLI compatibility.
    When *include_singletons* is true, returns the complete post-merge file
    list: merged outputs plus untouched non-mergeable inputs.

    *errors*, when given, collects one string per merge chain that raised.  An
    out-parameter rather than a changed return type because the ``merge``
    subcommand consumes the ``list[Path]`` directly; a failed merge means a
    whole product is missing, so :func:`run_pipeline` counts it as a stage
    failure.
    """
    from odas_tpw.perturb.discover import find_p_files
    from odas_tpw.perturb.merge import merge_p_files, plan_merge_outputs

    files_cfg = config.get("files", {})
    root = Path(input_root) if input_root is not None else _configured_input_root(config)
    output_root = _configured_output_root(config)
    merge_dir = output_root / "merged"

    if p_files is None:
        pattern = files_cfg.get("p_file_pattern", "**/*.p")
        p_files = find_p_files(root, pattern)
    if not p_files:
        return []

    plan = (
        merge_plan if merge_plan is not None else plan_merge_outputs(p_files, merge_dir, root=root)
    )
    planned_outputs = [
        output_path for output_path, chain in plan if include_singletons or len(chain) > 1
    ]
    _check_unique_outputs(planned_outputs)

    results: list[Path] = []
    for output_path, chain in plan:
        if len(chain) == 1:
            if include_singletons:
                results.append(chain[0])
            continue
        try:
            merged = merge_p_files(chain, merge_dir, root=root)
            results.append(merged)
            logger.info("Merged %d files -> %s", len(chain), merged.name)
        except Exception as exc:
            logger.error("merging: %s", exc)
            if errors is not None:
                errors.append(f"merge {output_path.name}: {exc}")
            if include_singletons:
                results.extend(chain)
    return results


def _setup_output_dirs(config: dict) -> dict[str, Path]:
    """Set up versioned output directories based on config."""
    output_root = _configured_output_root(config)

    dirs = {}

    # Profiles directory — hash includes profiles + fp07 + ct + gps + bottom + top_trim
    profiles_params = merge_config("profiles", config.get("profiles"))
    dirs["profiles"] = resolve_output_dir(
        output_root,
        "profiles",
        "profiles",
        profiles_params,
        upstream=_upstream_for("profiles", config),
    )

    # Diss directory — hash includes epsilon params + profiles upstream
    eps_params = merge_config("epsilon", config.get("epsilon"))
    dirs["diss"] = resolve_output_dir(
        output_root,
        "diss",
        "epsilon",
        eps_params,
        upstream=_upstream_for("diss", config),
    )

    # Chi directory (if enabled). merge_config so the enable decision matches
    # process_file's (which now resolves chi via merge_config).
    chi_cfg = merge_config("chi", config.get("chi"))
    if chi_cfg.get("enable", False):
        chi_params = merge_config("chi", chi_cfg)
        dirs["chi"] = resolve_output_dir(
            output_root,
            "chi",
            "chi",
            chi_params,
            upstream=_upstream_for("chi", config),
        )

    # CTD directory
    ctd_cfg = config.get("ctd", {})
    if ctd_cfg.get("enable", True):
        ctd_params = merge_config("ctd", ctd_cfg)
        dirs["ctd"] = resolve_output_dir(
            output_root,
            "ctd",
            "ctd",
            ctd_params,
            upstream=_upstream_for("ctd", config),
        )

    return dirs


def _format_elapsed(seconds: float) -> str:
    """Human-readable elapsed time: ``12.3s`` under a minute, else ``1m 23s``."""
    if seconds >= 60:
        return f"{int(seconds // 60)}m {seconds % 60:02.0f}s"
    return f"{seconds:.1f}s"


def _empty_product_stage_errors(
    output_dirs: dict[str, Path],
    prof_ncs: list[Path],
    stage_ncs: dict[str, list[Path]],
    *,
    n_file_errors: int,
) -> list[str]:
    """Stage errors for per-profile products that came out completely empty.

    `stage_errors` already means "a product the config asked for was NOT
    written" -- but only a stage that raised as a whole ever recorded one.  A
    fault that hits every profile identically is absorbed one profile at a
    time, so the run wrote an empty ``chi_NN/``, reported "N file error(s)",
    and exited 0.  That is how a ``_compute_chi()`` TypeError silently cost
    1330 profiles of chi on ARCTERX-2022 (issue #184): the exit status said the
    run had succeeded.

    Gated on *prof_ncs*: zero profiles is a legitimate outcome -- a corpus of
    nothing but deck files -- and a downstream stage having nothing to do is
    then correct rather than a failure.

    Counted from the product DIRECTORIES, never from the per-file result
    lists: on an incremental re-run every file is served from cache and returns
    no paths while the products sit complete on disk.  What was written to the
    directory is what "the product exists" means.

    ``ctd`` is deliberately not covered -- it derives from the ``.p`` file
    rather than from profiles, so *prof_ncs* is not its precondition and it
    would need a gate of its own.
    """
    if not prof_ncs:
        return []
    errors = []
    for stage, ncs in stage_ncs.items():
        if stage not in output_dirs or ncs:
            continue
        hint = (
            f"{n_file_errors} file error(s) were reported"
            if n_file_errors
            else "no file errors were reported, so the stage produced nothing "
            "without failing"
        )
        errors.append(
            f"{stage}: {len(prof_ncs)} profile(s) exist but "
            f"{output_dirs[stage].name}/ holds no .nc files; {hint}. "
            f"See the run log."
        )
    return errors


def _speed_refusal_stage_errors(names: list[str]) -> list[str]:
    """One stage error when any file was refused for ``speed.method: pressure``
    on a glider (:class:`~odas_tpw.rsi.speed.PressureSpeedOnGliderError`).

    The refusal is a configuration error and hits every glider file of a run
    alike. As file errors alone, a run that refused every file wrote no
    profiles, so :func:`_empty_product_stage_errors` had nothing to gate on,
    and it exited 0. The remedy is in each file error.
    """
    if not names:
        return []
    names = sorted(names)
    return [
        f"speed: {len(names)} file(s) refused, speed.method 'pressure' on a glider "
        f"(first {names[0]}): set speed.method; each file error names the remedy"
    ]


def _file_errors(name: str, result: Any) -> list[str]:
    """Per-file failures recorded by :func:`process_file`, prefixed with *name*.

    ``process_file`` already appends to ``result["errors"]`` at every point it
    absorbs an exception (load, speed, ctd, profiles, diss, chi) — and runs in a
    spawned worker whose log handlers are its own, so this return value is the
    only channel by which the parent can learn what went wrong in it.
    """
    if not isinstance(result, dict):
        return []
    return [f"{name}: {e}" for e in result.get("errors", [])]


def _done_message(name: str, result: Any) -> str:
    """Per-file completion line reporting products written and elapsed time.

    *result* is the dict returned by :func:`process_file` (``profiles`` /
    ``diss`` / ``chi`` lists, plus ``elapsed_s`` when run through
    :func:`_process_file_timed`). Reports the profile count headline plus the
    dissipation and chi counts (``0`` chi usually means chi was disabled, but
    also when no chi outputs were produced — e.g. every profile errored or had
    no matching diss output) and the per-file wall-clock when available.
    """
    if isinstance(result, dict):
        n_prof = len(result.get("profiles", []))
        n_diss = len(result.get("diss", []))
        n_chi = len(result.get("chi", []))
        elapsed = result.get("elapsed_s")
    else:
        n_prof = n_diss = n_chi = 0
        elapsed = None
    elapsed_str = f" in {_format_elapsed(elapsed)}" if elapsed is not None else ""
    return (
        f"Done processing {name}: {n_prof} profiles "
        f"({n_diss} dissipation, {n_chi} chi){elapsed_str}"
    )


def _process_file_timed(*args, cachekey: str | None = None, **kwargs) -> dict:
    """Run :func:`process_file`, recording its wall-clock as ``elapsed_s``.

    Wrapping rather than instrumenting process_file's several return points
    keeps the timing in one place. The elapsed seconds are measured inside the
    worker process, so they reflect true per-file processing time, not the
    time a file spent queued waiting for a free worker.

    On success, writes the per-file cache marker (in the worker, so the real
    outputs are on disk) when *cachekey* is supplied — keeping marker-writing
    out of ``process_file`` itself so the mocked-``process_file`` tests are
    unaffected.
    """
    import time

    if cachekey is not None:
        output_dirs = args[3] if len(args) > 3 else kwargs.get("output_dirs")
        output_stem = kwargs.get("output_stem")
        if output_dirs and output_stem:
            output_root = Path(next(iter(output_dirs.values()))).parent
            # Invalidate the old marker immediately. If processing is interrupted mid-write,
            # we don't want a corrupted NetCDF to falsely validate against the old marker
            # on a subsequent run.
            with suppress(OSError):
                _marker_path(output_root, output_stem).unlink(missing_ok=True)

            # Unlink previous outputs for this stem so a failure doesn't leave
            # stale NetCDFs that get silently swept up by the combo binning glob.
            for stage, d in output_dirs.items():
                pattern = f"{output_stem}.nc" if stage == "ctd" else f"{output_stem}_prof*.nc"
                for nc_file in Path(d).glob(pattern):
                    with suppress(OSError):
                        nc_file.unlink()

    t0 = time.monotonic()
    result = process_file(*args, **kwargs)
    if isinstance(result, dict):
        result["elapsed_s"] = time.monotonic() - t0
    # Only cache a CLEAN run. process_file catches and swallows real failures
    # (PFile load, profile extraction, per-profile diss/chi, CTD binning),
    # returning an empty/partial result with ``errors`` set. Writing a marker
    # then would lock that incomplete output in as cache-valid until --force /
    # an input or config change. A legitimately-empty file (no profiles found)
    # has no ``errors`` and IS cached. The marker stays invalidated (unlinked
    # above) so the next run retries.
    if cachekey is not None and isinstance(result, dict) and not result.get("errors"):
        output_dirs = args[3] if len(args) > 3 else kwargs.get("output_dirs")
        output_stem = kwargs.get("output_stem")
        if output_dirs and output_stem:
            output_root = Path(next(iter(output_dirs.values()))).parent
            try:
                _write_marker(output_root, output_stem, cachekey, output_dirs)
            except OSError as exc:
                logger.warning("could not write cache marker for %s: %s", output_stem, exc)
    return result


def _hotel_reference_refusal(config: dict, hotel_cfg: dict, hotel_data: Any) -> str | None:
    """Why an in-pipeline FP07 fit against a HOTEL channel must not start, or None.

    The in-pipeline fit (:mod:`odas_tpw.perturb.fp07_cal`) is per ``.p`` file.
    Against a reference inside the file -- a VMP's JAC -- every file has one.
    Against a hotel channel, typically a glider CTD, a file the CTD did not
    cover (CT off on some yos, a long gap) keeps the FACTORY coefficients while
    its neighbors are fitted, and the deployment ends up on two calibrations.

    A sparse reference is not itself the problem. On Tanaka 2015-11-13 (CTD
    every 4.5 s) the per-file fit calibrated 3 of 12 files until a gap stopped
    silencing whole profiles and the low-pass stopped starting from zero; it
    now calibrates all 12, within 0.6% in gradient gain (3 mK median) of the
    deployment-pooled ``fp07-cal`` fit. Coverage can still be, though no
    product of ours shows it yet: Taiwan17 doug now fits both beads in all 72
    files (70 before the gap fix), and every file where Taiwan13 husker keeps
    factory coefficients (T1 in 39 of 58) is a correct refusal -- 38 are a dead
    bead, constant from FSB_020 on, and FSA_010 is 5-25 dbar casts with under
    10 mK of temperature variation.

    Hence a refusal by default, not a ban: ``fp07.allow_hotel_reference:
    true`` keeps the per-file fit, and the run summary then reports every file
    that kept factory coefficients (:func:`_fp07_notices`). ``fp07-cal`` puts a
    deployment on one calibration whatever the coverage.

    The channel names are the hotel merge's own (``hotel.channels.<src>.name``,
    else the source name), so the answer is the same whether or not the config
    lists the channels.
    """
    # The raw section, as process_file reads it: merge_config drops an explicit
    # null, so `calibrate: null` would be refused here yet skipped there.
    fp07_cfg = config.get("fp07") or {}
    if not fp07_cfg.get("calibrate", True) or hotel_data is None:
        return None
    if fp07_cfg.get("allow_hotel_reference", False):
        return None
    from odas_tpw.perturb.hotel import _normalize_channels_cfg

    _, opts = _normalize_channels_cfg(hotel_cfg.get("channels"))
    names = {opts.get(src, {}).get("name", src) for src in hotel_data.channels}
    reference = fp07_cfg.get("reference", "JAC_T")
    if reference not in names:
        return None
    return (
        f"fp07.reference {reference!r} comes from the hotel file, and fp07.calibrate "
        "is true. That fit runs per .p FILE, so a file the hotel reference does "
        "not cover keeps the FACTORY coefficients while its neighbors are "
        "fitted. Either calibrate the whole deployment with `fp07-cal` first and "
        "set fp07.calibrate: false (docs/fp07cal/runbook.md), or set "
        "fp07.allow_hotel_reference: true to fit per file and read the run "
        "summary's FP07 notice."
    )


# A number standing alone, not one inside a word: "FP07" and "T_K" stay.
_REASON_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def _reason_kind(why: str) -> str:
    """A factory-coefficient reason with its per-file numbers taken out.

    The numbers are what differs between files with the same cause: "(3
    rejected, 1 unscored)", but also "37.5% of fit samples on the bridge rail"
    and "40 usable samples for an order-2 fit", which lead with theirs.
    Grouping on the raw text split one cause into a reason per file, and the
    notice then named a minority cause as the most common one.
    """
    return _REASON_NUMBER_RE.sub("N", str(why).split(" (")[0])


def _fp07_notices(outcomes: dict[str, dict]) -> list[str]:
    """Run-summary lines for FP07 channels that kept the factory coefficients.

    *outcomes* maps a processed file to its ``{"fitted": [...], "factory":
    {channel: reason}, "order_fallback": {channel: reason}}``. Nothing is said
    when every channel of every file was fitted at the configured order.
    Otherwise each channel gets two lines: how many files kept factory
    coefficients against how many were fitted, with the most common kind of
    reason, and then the files. A channel whose fit fell back to order 1
    because the configured order's curve was not an FP07's (#257) gets two
    lines of its own. A deployment on two calibrations is worth
    knowing about even when no file failed. The summary clips each line; the
    run log carries them whole (:func:`run_pipeline`). Covers the files
    processed in THIS run; cached files were reported by the run that made
    them.

    The key ``"all"`` is ``process_file``'s: the calibration raised before any
    channel was tried.
    """
    from collections import Counter

    fitted: Counter[str] = Counter()
    factory: dict[str, list[str]] = {}
    reasons: dict[str, Counter[str]] = {}
    lowered: dict[str, list[str]] = {}
    lowered_why: dict[str, Counter[str]] = {}
    for name, out in sorted(outcomes.items()):
        for ch in out.get("fitted", []):
            fitted[ch] += 1
        for ch, why in out.get("factory", {}).items():
            factory.setdefault(ch, []).append(name)
            reasons.setdefault(ch, Counter())[_reason_kind(why)] += 1
        for ch, why in (out.get("order_fallback") or {}).items():
            lowered.setdefault(ch, []).append(name)
            lowered_why.setdefault(ch, Counter())[_reason_kind(why)] += 1
    lines = []
    for ch in sorted(lowered):
        files = lowered[ch]
        why, n_why = lowered_why[ch].most_common(1)[0]
        lines += [
            f"FP07 {ch}: fitted at ORDER 1 in {len(files)} file(s) of {fitted[ch]} "
            f"fitted (this run), because the configured order's curve was not an "
            f"FP07's. Most common reason ({n_why} of {len(files)}): {why}.",
            f"FP07 {ch} order-1 files: {', '.join(files)}",
        ]
    for ch in sorted(factory):
        files = factory[ch]
        why, n_why = reasons[ch].most_common(1)[0]
        if ch == "all":
            head = (
                f"FP07: in-situ calibration RAISED in {len(files)} file(s), which "
                f"kept FACTORY coefficients on every thermistor. Most common "
                f"error ({n_why} of {len(files)}): {why}."
            )
        else:
            head = (
                f"FP07 {ch}: FACTORY coefficients kept in {len(files)} file(s), "
                f"in-situ fit in {fitted[ch]} (this run). Most common reason "
                f"({n_why} of {len(files)}): {why}."
            )
        lines += [head, f"FP07 {'' if ch == 'all' else ch + ' '}files: {', '.join(files)}"]
    return lines


def _instrument_key_notices(instruments: dict | None, instrument_keys: set[str]) -> list[str]:
    """Run-summary lines for ``instruments`` keys that match no input file.

    process_file looks a file's settings up by its raw directory name, so a key
    naming anything else -- a serial when the files sit in ``VMP/``, a
    lower-case spelling -- is ignored without a word, whichever settings it
    holds (``exclude_shear_probes``, ``fp07_tau_scale``, ``fp07_response``,
    ``fp07_slow_response``, ``exclude``). Reported, not refused: a shared
    config legitimately carries keys for instruments a run does not include.
    *instrument_keys* are the keys of every input file of the run, processed or
    skipped.
    """
    lines = []
    for sn, settings in sorted((instruments or {}).items(), key=lambda kv: str(kv[0])):
        if sn in instrument_keys:
            continue
        has = isinstance(settings, dict) and settings
        what = ", ".join(sorted(settings)) if has else "no settings"
        # Unreachable through load_config, which refuses a non-string key, but
        # a config built in code goes straight to run_pipeline.
        hint = (
            f" It is not a string ({type(sn).__name__}); quote it ('{sn}')."
            if not isinstance(sn, str) and str(sn) in instrument_keys
            else ""
        )
        lines.append(
            f"Instrument key: instruments.{sn} ({what}) matches no input file of this run "
            f"(instrument keys: {', '.join(sorted(instrument_keys)) or 'none'}), so its "
            f"settings were NOT applied. The key is the raw directory name of each .p "
            f"file.{hint}"
        )
    return lines


def _probe_exclusion_notices(
    instruments: dict | None,
    instrument_keys: set[str],
    outcomes: dict[str, dict],
    *,
    chi_ran: bool = True,
) -> list[str]:
    """Run-summary lines for ``instruments.<key>.exclude`` (issue #190).

    An entry declares data bad, so the summary says what each one removed: the
    windows it masked in the files processed in THIS run (cached files were
    reported by the run that made them). Two ways an entry silently does
    nothing get their own wording: it masked no window at all (a wrong year, a
    depth in meters where dbar was meant), or it names a thermistor and chi did
    not run (*chi_ran* false), so it was never even checked. A key that matches
    no input file at all is reported for every setting by
    :func:`_instrument_key_notices`, so it is skipped here. *outcomes* maps a
    processed file to its ``result["probe_exclusions"]``; *instrument_keys* are
    the keys of every input file, processed or skipped.
    """
    lines = []
    for sn, settings in sorted((instruments or {}).items(), key=lambda kv: str(kv[0])):
        if not isinstance(settings, dict) or not settings.get("exclude"):
            continue
        if sn not in instrument_keys:
            continue  # reported by _instrument_key_notices
        if not chi_ran:
            # Never evaluated, so not even its probe name was checked.
            from odas_tpw.perturb.probe_exclusion import parse_exclusions

            for e in parse_exclusions(sn, settings["exclude"]):
                if e.product == "chi":
                    lines.append(
                        f"Probe exclusion: {e.label} was NOT applied: chi did not run, "
                        "so there was no chi product to mask (and its probe was not checked)."
                    )
    totals: dict[str, dict] = {}
    n_files: dict[str, int] = {}
    for _name, counts in sorted(outcomes.items()):
        _tally_exclusions(totals, counts)
        for label in counts:
            n_files[label] = n_files.get(label, 0) + 1
    for label in sorted(totals, key=lambda k: (totals[k]["instrument"], totals[k]["entry"])):
        c = totals[label]
        where = f"{c['product']} windows in {n_files[label]} file(s) this run"
        if c["n_windows"]:
            lines.append(
                f"Probe exclusion: {label} masked {c['n_windows']} of {c['n_total']} {where}."
            )
        else:
            lines.append(
                f"Probe exclusion: {label} masked NO windows ({c['n_total']} {where}). "
                "If that is unexpected, check its bounds: P_min/P_max are dbar, "
                "start/stop are UTC."
            )
    return lines


def _tally_noise_defaults(result: dict, attrs: dict[str, Any]) -> None:
    """Record in *result* the thermistors whose chi noise model ran on defaults (#282).

    From a chi product's ``fp07_noise_defaults_<channel>`` attrs: ``result[
    "fp07_noise_defaults"]`` maps each such channel to its space-separated keys.
    Nothing is recorded for a product without them.
    """
    from odas_tpw.rsi.chi_io import NOISE_DEFAULTS_ATTR

    prefix = f"{NOISE_DEFAULTS_ATTR}_"
    for key, value in attrs.items():
        if str(key).startswith(prefix):
            result.setdefault("fp07_noise_defaults", {})[str(key)[len(prefix):]] = str(value)


# Fraction of a run's chi windows (finite chiMean and epsilon) left without a
# K_T by chi's resolution limit (var_resolved or K_max_ratio, whichever
# criterion applied) above which the run summary says so (#284 H2).
# Those windows are the top of the epsilon distribution, and epsilon is close
# to lognormal: with sigma_ln = 1.5 (2.0) the top 10% of windows carries
# Phi(sigma_ln - 1.28) = 59% (76%) of the arithmetic mean, so at 10% excluded
# an average over K_T's sample has lost most of the dissipation.
_MIXING_GATE_NOTICE_FRACTION = 0.10
# The chi products' ``chi_method`` attribute (rsi/chi_io.py).
_CHI_METHOD_EPSILON = "epsilon"
_CHI_METHOD_FIT = "fit"


def _tally_mixing_gate(result: dict, chi_ds) -> None:
    """Add one chi product's resolution-gate counts to ``result["chi_mixing_gate"]``.

    Counted over the windows with a finite chiMean and epsilon_paired: ``n``,
    ``n_kmr`` (no K_T because no probe reached the minimum of the resolution
    criterion applied: mixing_flag bit 2, whichever statistic it tested) and
    ``eps_max_gamma`` (the largest epsilon that carries a Gamma, 0 if none),
    ``methods``, the products' ``chi_method`` values ("epsilon" = Method 1,
    "fit" = Method 2; "unknown" when a product does not say), and
    ``criteria``, their ``chi_spectral_qc_criterion`` values
    (:func:`_chi_qc_criterion`).
    Nothing is recorded for a product without the mixing quantities.
    """
    import numpy as np

    if not all(v in chi_ds for v in ("mixing_flag", "chiMean", "epsilon_paired", "Gamma")):
        return
    eps = np.asarray(chi_ds["epsilon_paired"].values, dtype=np.float64)
    base = np.isfinite(np.asarray(chi_ds["chiMean"].values, dtype=np.float64)) & np.isfinite(eps)
    kmr = (np.asarray(chi_ds["mixing_flag"].values).astype(np.uint8) & 2) != 0
    with_gamma = base & np.isfinite(np.asarray(chi_ds["Gamma"].values, dtype=np.float64))
    rec = result.setdefault(
        "chi_mixing_gate", {"n": 0, "n_kmr": 0, "eps_max_gamma": 0.0, "methods": []}
    )
    method = str(chi_ds.attrs.get("chi_method", "unknown"))
    if method not in rec.setdefault("methods", []):
        rec["methods"].append(method)
    criterion = _chi_qc_criterion(chi_ds.attrs)
    if criterion not in rec.setdefault("criteria", []):
        rec["criteria"].append(criterion)
    rec["n"] += int(base.sum())
    rec["n_kmr"] += int((base & kmr).sum())
    if with_gamma.any():
        rec["eps_max_gamma"] = max(rec["eps_max_gamma"], float(eps[with_gamma].max()))


def _mixing_gate_notices(outcomes: dict[str, dict]) -> list[str]:
    """Run-summary line when chi's resolution limit conditions K_T on epsilon (#284 H2).

    *outcomes* maps a file's output stem to its ``result["chi_mixing_gate"]``.
    One line for the run, when more than ``_MIXING_GATE_NOTICE_FRACTION`` of the
    windows lost their K_T to the limit. Only files processed this run count.

    What the limit selects on depends on the chi method. Under Method 1
    (``chi_method = "epsilon"``) kB comes from the shear epsilon, so the limit
    is an epsilon ceiling and the line gives the largest epsilon carrying a
    Gamma. Under Method 2 (``"fit"``) kB is fitted to the temperature spectrum:
    the limit excludes by the fitted kB, there is no epsilon ceiling, and the
    line does not claim one.

    The line names the criterion the products applied (``criteria``;
    ``K_max_ratio`` for an outcome recorded before the key existed).
    """
    n = sum(int(r.get("n", 0)) for r in outcomes.values())
    n_kmr = sum(int(r.get("n_kmr", 0)) for r in outcomes.values())
    if n == 0 or n_kmr <= _MIXING_GATE_NOTICE_FRACTION * n:
        return []
    criteria = {str(c) for r in outcomes.values() for c in r.get("criteria", ["k_max_ratio"])}
    if criteria == {"var_resolved"}:
        stat = "var_resolved"
    elif criteria == {"k_max_ratio"}:
        stat = "K_max_ratio"
    else:
        stat = "var_resolved or K_max_ratio (criteria differ between files)"
    head = (
        f"chi spectral QC: {n_kmr} of {n} chi windows ({100.0 * n_kmr / n:.0f}%) have no "
        f"K_T or Gamma because no probe reached the {stat} minimum"
    )
    tail = "K_rho is not gated (see mixing_flag, docs/mixing_efficiency.md) (#284)"
    methods = {str(m) for r in outcomes.values() for m in r.get("methods", [])}
    if methods == {_CHI_METHOD_FIT}:
        return [
            f"{head}. Method 2 (kB fitted to the temperature spectrum): K_T and Gamma are "
            f"conditioned on a low fitted kB, not on the shear epsilon, and {tail}"
        ]
    eps_max = max(float(r.get("eps_max_gamma", 0.0)) for r in outcomes.values())
    top = f"{eps_max:.1e} W/kg" if eps_max > 0 else "none (no window carries a Gamma)"
    if methods == {_CHI_METHOD_EPSILON}:
        why = "Method 1 (kB from the shear epsilon): K_T and Gamma are conditioned on low epsilon"
    else:
        why = (
            "Where chi is Method 1 (kB from the shear epsilon) K_T and Gamma are "
            "conditioned on low epsilon; where it is Method 2, on a low fitted kB (chi "
            f"methods in this run: {', '.join(sorted(methods)) or 'not recorded'})"
        )
    return [f"{head}; largest epsilon still carrying a Gamma: {top}. {why} and {tail}"]


def _noise_default_notices(outcomes: dict[str, dict[str, str]]) -> list[str]:
    """Run-summary lines for chi noise models on generic defaults (issue #282).

    *outcomes* maps a file's output stem to its ``result["fp07_noise_defaults"]``. One line
    per distinct set of channels and keys, naming its files. Like
    :func:`_fp07_notices`, only files processed this run are named: a file the
    cache skipped keeps the mark in its chi products.
    """
    groups: dict[tuple[tuple[str, str], ...], list[str]] = {}
    for name, rec in sorted(outcomes.items()):
        if rec:
            groups.setdefault(tuple(sorted(rec.items())), []).append(name)
    from odas_tpw.rsi.chi_io import describe_noise_defaults

    lines = []
    for sig, names in groups.items():
        what = describe_noise_defaults({ch: keys.split() for ch, keys in sig})
        lines.append(
            f"FP07 noise model: {len(names)} file(s) gave chi's noise model no {what} "
            "(a thermistor section typed other than 'therm' carries none), so it used "
            "the generic defaults and the noise level is not the instrument's; chi "
            f"near the noise floor is affected (#282). Files: {', '.join(names)}"
        )
    return lines


def _tally_slow_response(rec: dict, attrs: dict[str, Any], label: str) -> None:
    """Fold one chi product's ``fp07_slow_response_*`` attributes into *rec*.

    *rec* is ``result["fp07_slow_response"]`` of :func:`process_file`. The bead
    serials are known only here, from what chi found on each profile (every
    thermistor's, matched or not), so this is what lets the run summary say
    that a configured bead matched nothing, and what it was compared against.
    """
    from odas_tpw.chi.fp07_slow import product_summary

    rec["profiles"] += 1
    summary = product_summary(attrs)
    if summary is None:
        return
    for bead in summary["serials"]:
        if bead not in rec["seen"]:
            rec["seen"].append(bead)
    for bead in summary["outside"]:
        rec["outside"].append([label, bead])
    for a in summary["applied"]:
        # One profile is a few windows at most, too few for the guard: pool
        # the file's profiles (_slow_guard_file_verdicts).
        pool = rec["pool"].setdefault(f"{a['bead']} {a['channel']}", {
            "bead": a["bead"], "channel": a["channel"], "lo": [], "hi": [],
            "predicted": a["predicted"],
        })
        pool["lo"].extend(a["lo"])
        pool["hi"].extend(a["hi"])


def _slow_guard_file_verdicts(rec: dict, file_label: str) -> None:
    """The slow-path guard for a whole .p file, from its profiles' pooled windows.

    ``fp07_slow.SLOW_GUARD_MAX`` was set from per-FILE statistics; a profile is
    one to a few 32-s windows, whose ln ratio scatters by ~0.2 at 2 Hz. Each
    bead's verdict lands in ``rec["file_guard"]`` and, when it fails, in
    ``rec["guard"]`` with a WARNING; the raw window pool is dropped.
    """
    import numpy as np

    from odas_tpw.chi.fp07_slow import guard_delta, guard_verdict

    for pool in rec.pop("pool", {}).values():
        lo, hi = np.asarray(pool["lo"]), np.asarray(pool["hi"])
        measured = guard_delta(lo, hi)
        verdict = guard_verdict(measured, pool["predicted"], int(lo.size))
        row = [pool["bead"], pool["channel"], measured, pool["predicted"], int(lo.size)]
        rec["file_guard"].append([*row, verdict])
        if verdict.startswith("WARNING"):
            rec["guard"].append(row)
            logger.warning("%s: fp07_slow_response %s on %s (file, %d windows): %s",
                           file_label, pool["bead"], pool["channel"], lo.size, verdict)


# The file-level slow-path record, one per .p file, beside its chi profiles.
_SLOW_SIDECAR_SUFFIX = ".fp07_slow_response.json"


def _slow_sidecar_path(chi_dir: Path, output_stem: str) -> Path:
    return Path(chi_dir) / f"{output_stem}{_SLOW_SIDECAR_SUFFIX}"


def _write_slow_sidecar(chi_dir: Path, output_stem: str, rec: dict, file_name: str) -> None:
    """Persist a file's slow-path outcome, its pooled guard verdict included.

    The verdict is a property of the whole .p file (its profiles pooled), so no
    per-profile product can carry it, and rewriting those products after the
    fact would race the skip-cache. A JSON sidecar in the chi directory is
    outside both: the cache marker lists ``{stem}_prof*.nc`` only and the
    present-output scan and binning read ``*.nc`` only, so it neither validates
    nor invalidates a cached file. A rerun that skips the file reads it back
    (:func:`_read_slow_sidecar`), so a detected swap stays in every run's
    summary, not just the one that computed it.
    """
    from odas_tpw._version_info import software_version
    from odas_tpw.chi.fp07_slow import SLOW_GUARD_MAX, SLOW_GUARD_MIN_WINDOWS

    def clean(v: Any) -> Any:  # strict JSON: NaN -> null
        if isinstance(v, float):
            return v if v == v and abs(v) != float("inf") else None
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        return v

    payload = clean({k: v for k, v in rec.items() if k != "pool"})
    payload.update({"file": file_name, "software_version": software_version(),
                    "guard_limit": SLOW_GUARD_MAX, "guard_min_windows": SLOW_GUARD_MIN_WINDOWS})
    path = _slow_sidecar_path(chi_dir, output_stem)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_slow_sidecar(chi_dir: Path | None, output_stem: str) -> dict | None:
    """A cached file's slow-path record, or None when absent or unreadable."""
    if chi_dir is None:
        return None
    try:
        rec = json.loads(_slow_sidecar_path(chi_dir, output_stem).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    rec["cached"] = True
    return rec


def _slow_response_notices(
    instruments: dict | None, instrument_keys: set[str], outcomes: dict[str, dict]
) -> list[str]:
    """Run-summary lines for ``instruments.<key>.fp07_slow_response`` (issue #252).

    Four ways the correction does less than the config says: a bead key that
    matched no thermistor in any profile (a typo, or the wrong instrument key),
    files where the bead was present but outside every span (left uncorrected),
    files whose own 0.25 -> 2 Hz ratio contradicts the configured path (a
    swapped probe, a faded path; corrected anyway), and files with too few
    windows for that check. *outcomes* maps a file's output stem to its
    ``result["fp07_slow_response"]``, or, for a file the cache skipped, to the
    record its run left beside the chi products (:func:`_read_slow_sidecar`),
    so these lines recur on every run. A key that matches no input file at all
    is :func:`_instrument_key_notices`'.
    """
    from odas_tpw.chi.fp07_slow import SLOW_GUARD_MAX, SLOW_GUARD_MIN_WINDOWS

    lines = []
    for sn, settings in sorted((instruments or {}).items(), key=lambda kv: str(kv[0])):
        if not isinstance(settings, dict) or not settings.get("fp07_slow_response"):
            continue
        if sn not in instrument_keys:
            continue  # reported by _instrument_key_notices
        recs = {name: r for name, r in sorted(outcomes.items()) if r.get("instrument") == sn}
        n_prof = sum(int(r.get("profiles", 0)) for r in recs.values())
        if not n_prof:
            continue  # no chi product this run: nothing was checked
        seen = {b for r in recs.values() for b in r.get("seen", [])}
        configured = sorted({b for r in recs.values() for b in r.get("configured", [])})
        for bead in configured:
            if bead not in seen:
                lines.append(
                    f"FP07 slow response: instruments.{sn}.fp07_slow_response.{bead} matched no "
                    f"thermistor in the {n_prof} chi profile(s) of {len(recs)} file(s) "
                    f"(beads seen: {', '.join(sorted(seen)) or 'none'}), so it was NOT applied. "
                    "The key is the bead serial from the .p configuration."
                )
        outside: dict[str, list[str]] = {}
        for name, r in recs.items():
            for _label, bead in r.get("outside", []):
                if name not in outside.setdefault(bead, []):
                    outside[bead].append(name)
        for bead, names in sorted(outside.items()):
            lines.append(
                f"FP07 slow response: bead {bead} (instruments.{sn}) was on {len(names)} file(s) "
                f"outside every configured span, which were NOT corrected: {', '.join(names)}"
            )
        # Per FILE, from its profiles' pooled windows (_slow_guard_file_verdicts).
        guard = [(name, *g) for name, r in recs.items() for g in r.get("guard", [])]
        if guard:
            worst = max(guard, key=lambda g: abs(g[3] - g[4]))
            names = sorted({g[0] for g in guard})
            lines.append(
                f"FP07 slow response: in {len(names)} file(s) (instruments.{sn}) the bead's own "
                f"0.25->2 Hz ratio change disagrees with the configured path by more than "
                f"{SLOW_GUARD_MAX:g} (worst {worst[0]} {worst[1]}: {worst[3]:+.3f} measured over "
                f"{worst[5]} windows, {worst[4]:+.3f} predicted); corrected anyway. A swapped "
                f"probe, a faded or changed path? Files: {', '.join(names)}"
            )
        thin = sorted(
            name for name, r in recs.items()
            if any(str(g[5]).startswith("no verdict") for g in r.get("file_guard", []))
        )
        if thin:
            lines.append(
                f"FP07 slow response: {len(thin)} file(s) (instruments.{sn}) had too few "
                f"windows for a guard verdict (fewer than {SLOW_GUARD_MIN_WINDOWS}, or not "
                "exactly two thermistors), so a swapped probe or a faded path there would go "
                f"unnoticed: {', '.join(thin)}"
            )
    return lines


def _time_bin_skipped_notices(skipped: dict[str, list[str]]) -> list[str]:
    """Run-summary lines for per-profile files time binning left out (#284 M17).

    *skipped* maps a stage (``profiles``/``diss``/``chi``) to the files
    :func:`odas_tpw.perturb.binning.bin_by_time` could not place: no time
    coordinate, no finite time, or no variable on the time axis. Before this
    notice such a file vanished from the binned product and the combo with no
    message at all.
    """
    lines = []
    for stage, names in skipped.items():
        if not names:
            continue
        shown = ", ".join(names[:5]) + (f", ... ({len(names)} in all)" if len(names) > 5 else "")
        lines.append(
            f"binning: {len(names)} {stage} file(s) could not be placed on a time axis "
            f"(no time coordinate, no finite time, or no variable on it) and "
            f"are NOT in the time-binned {stage} product: {shown}"
        )
    return lines


def _recorded_time_bin_skipped(nc_path: Path) -> list[str]:
    """The inputs a time-binned product says it left out (empty when none).

    :func:`odas_tpw.perturb.binning.bin_by_time` stores them in the product's
    ``time_bin_skipped_inputs`` attribute. A run that finds the product up to
    date bins nothing, so this is how its notice recurs: the product was
    written with the manifest of ALL its inputs, the dropped ones included,
    and without the record the first run would be the only one to say so.
    """
    from odas_tpw.perturb.binning import TIME_BIN_SKIPPED_ATTR

    try:
        import xarray as xr

        with xr.open_dataset(nc_path) as ds:
            raw = ds.attrs.get(TIME_BIN_SKIPPED_ATTR)
        names = json.loads(str(raw)) if raw is not None else []
    except (OSError, ValueError, KeyError):
        return []
    return [str(n) for n in names] if isinstance(names, list) else []


def _missing_binned_stage_errors(
    binned: dict[str, tuple[Path | None, int]], skipped: dict[str, list[str]]
) -> list[str]:
    """Stage errors for a binned product that was asked for and NOT written.

    *binned* maps a stage (``profiles``/``diss``/``chi``) to its binned
    directory and the number of per-profile files it was given. Per-profile
    files existed, the binning stage ran, and ``binned.nc`` is not there: the
    run did not deliver that product, which is what ``PipelineResult.ok``
    reports. Time binning that could place none of its inputs was the case
    found (#284 M17): every file was logged and noticed, and the run still
    returned ok with no binned diss or chi product. *skipped* (stage -> the
    files time binning dropped) names the cause when that is it.
    """
    errors = []
    for stage, (out_dir, n_inputs) in binned.items():
        if out_dir is None or not n_inputs or (out_dir / "binned.nc").exists():
            continue
        n_skipped = len(skipped.get(stage, []))
        cause = (
            f"{n_skipped} could not be placed on a time axis (see the notices)"
            if n_skipped
            else "the binning produced no data; see the logs in that directory"
        )
        errors.append(
            f"{out_dir.name}: {n_inputs} per-profile {stage} file(s) exist but "
            f"binned.nc was not written; {cause}"
        )
    return errors


def _stratification_notices(outcomes: dict[str, dict], sort: str = _DEFAULT_SORT) -> list[str]:
    """Run-summary lines for the background stratification.

    *outcomes* maps a processed file to its ``result["stratification"]``:
    ``{"profile": {...}, "windows": [{...}, ...]}`` from
    :func:`_inject_slow_stratification` and :func:`_window_strat_notice`; *sort*
    is the order the run's dT/dz uses (``stratification.sort``, or the FP07's
    under ``dTdz_source: fp07``). One
    line for low sort_kappa (salinity scrambling the density order), one for FP07
    dT/dz fallbacks to the CT, one for void standard errors (``se_void``), one
    for dropped FP07 probes; nothing when all is
    quiet. Per-profile warnings are in the worker logs, which a clean run
    summary would otherwise hide.
    """
    kappa_files: dict[str, float] = {}
    fallback_files: dict[str, str] = {}
    void_files: dict[str, str] = {}
    basis_files: dict[str, str] = {}
    short_n = short_of = 0  # diss/chi windows of a hotel reference without an error, of
    dropped: dict[str, set[str]] = {}
    for name, out in sorted(outcomes.items()):
        prof = out.get("profile") or {}
        recs = [prof, *(out.get("windows") or [])]
        voids = [r["se_void"] for r in recs if r.get("se_void")]
        bases = [r["se_basis"] for r in recs if r.get("se_basis")]
        # Void as a file only when nothing in it has an error from the real
        # samples; a file with both says so on its basis line.
        if voids and not bases:
            void_files[name] = voids[0]
        if bases:
            n_void = sum(1 for r in recs if r.get("se_void") and not r.get("se_basis"))
            basis_files[name] = bases[0] + (
                f"; {n_void} of its {len(recs)} product(s) have none ({voids[0]})"
                if n_void
                else ""
            )
        for r in out.get("windows") or []:
            short_n += r.get("se_short", (0, 0))[0]
            short_of += r.get("se_short", (0, 0))[1]
        lows = [r["kappa"]["worst"] if isinstance(r.get("kappa"), dict) else r["kappa"]
                for r in recs if r.get("kappa") is not None]
        if lows:
            kappa_files[name] = min(lows)
        fb = [r["fp07_fallback"] for r in recs if r.get("fp07_fallback")]
        if fb:
            fallback_files[name] = fb[0]
        for r in recs:
            for ch in (r.get("fp07_dropped") or {}):
                dropped.setdefault(ch, set()).add(name)
    lines = []
    if kappa_files:
        worst = min(kappa_files.values())
        head = (
            f"Stratification: salinity scrambles the density order in "
            f"{len(kappa_files)} file(s) (sort_kappa below 0.8 over a cast or 0.6 in a "
            f"50-dbar band; lowest {worst:.2f}): "
        )
        if sort == "density":
            body = (
                "dT/dz is biased low and N2 high there, so K_T and Gamma high, unless "
                "the water is density-compensated. stratification.sort: temperature or "
                "dTdz_source: fp07 fixes dT/dz; N2 needs a better salinity. Files: "
            )
        else:
            order = "temperature-sorted" if sort == "temperature" else "in measured order"
            body = (
                f"dT/dz ({order}) is spared, but N2 carries the salinity, and "
                "Gamma and K_rho with it; if it is noise rather than "
                "density-compensated water, N2 needs a better salinity. Files: "
            )
        lines.append(head + body + ", ".join(sorted(kappa_files)))
    if fallback_files:
        why = next(iter(fallback_files.values()))
        lines.append(
            f"Stratification: dTdz_source fp07 fell back to the CT temperature in "
            f"{len(fallback_files)} file(s) (e.g. {why}). Files: "
            + ", ".join(sorted(fallback_files))
        )
    if void_files:
        why = next(iter(void_files.values()))
        lines.append(
            f"Stratification: no standard errors in {len(void_files)} file(s), whose "
            "stratification input has no measurable sample-to-sample noise (an "
            "interpolated channel whose real samples are not marked, a low-passed or "
            "a coarsely quantized one) or is a hotel channel with too few real samples "
            f"to propagate one from (e.g. {why}). With stratification.significance > 0 "
            "the coefficients that need them are NaN there. Files: "
            + ", ".join(sorted(void_files))
        )
    if basis_files:
        why = next(iter(basis_files.values()))
        lines.append(
            f"Stratification: in {len(basis_files)} file(s) the reference is a hotel "
            "channel interpolated onto the instrument's grid, and N2_se/dTdz_se are "
            "propagated from its real samples (se_basis): errors of the real samples' "
            "own line, too small where they do not resolve the structure (staircases) "
            f"and not errors against a larger-scale background (e.g. {why})."
        )
    if short_n:
        from odas_tpw.processing.mixing import SE_MIN_REAL_SAMPLES

        lines.append(
            f"Stratification: {short_n} of {short_of} diss/chi windows of a hotel "
            f"reference hold fewer than {SE_MIN_REAL_SAMPLES} of its real samples and "
            "have no standard error, so no K_T, Gamma or K_rho with "
            "stratification.significance > 0 (a 4-s window needs a reference at 0.5 Hz "
            "or faster)."
        )
    for ch in sorted(dropped):
        lines.append(
            f"Stratification: FP07 {ch} dropped from dT/dz in {len(dropped[ch])} file(s): "
            + ", ".join(sorted(dropped[ch]))
        )
    return lines


def run_pipeline(config: dict, p_files: list[Path] | None = None) -> PipelineResult:
    """Run the full pipeline: discover -> trim -> merge -> process -> bin -> combo.

    Parameters
    ----------
    config : dict
        Full merged config (all sections).
    p_files : list of Path, optional
        Override file discovery with explicit file list.

    Returns
    -------
    PipelineResult
        Stage-level (product missing) and file-level (input absorbed) failures.
        Callers that care about success should check ``.ok``; the CLI turns it
        into the process exit status.
    """
    from odas_tpw.perturb.discover import find_p_files
    from odas_tpw.perturb.gps import create_gps

    files_cfg = config.get("files", {})
    outcome = PipelineResult()

    # Discover files
    if p_files is None:
        root = _configured_input_root(config)
        pattern = files_cfg.get("p_file_pattern", "**/*.p")
        p_files = find_p_files(root, pattern)

    if not p_files:
        logger.warning("No .p files found")
        return outcome

    logger.info("Found %d .p files", len(p_files))

    input_root = _configured_input_root(config)
    current_root = input_root
    instrument_key_by_path = {p.resolve(): p.parent.name for p in p_files}
    output_stem_by_path = {p.resolve(): _source_output_stem(p, current_root) for p in p_files}

    # Parallel processing
    parallel_cfg = config.get("parallel", {})
    jobs = parallel_cfg.get("jobs", 1)
    if jobs == 0:
        jobs = os.cpu_count() or 1

    # Hotel data -- loaded before any stage runs, so a configuration it makes
    # invalid is refused before trimming starts rather than after.
    cdir = config_dir_of(config)
    hotel_cfg = merge_config("hotel", config.get("hotel"))
    hotel_data = None
    if hotel_cfg.get("enable", False) and hotel_cfg.get("file"):
        from odas_tpw.perturb.hotel import load_hotel, resolve_gap_settings

        hotel_data = load_hotel(
            expand_config_dir(hotel_cfg["file"], cdir),
            hotel_cfg.get("time_column", "time"),
            hotel_cfg.get("time_format", "auto"),
            hotel_cfg.get("channels", {}),
        )
        # Validate max_gap / extrapolate once here: a missing max_gap would
        # otherwise raise inside every worker, once per file.
        resolve_gap_settings(hotel_cfg)
        logger.info("Loaded hotel file: %d channels", len(hotel_data.channels))
    refusal = _hotel_reference_refusal(config, hotel_cfg, hotel_data)
    if refusal:
        raise ValueError(refusal)

    # Trim
    if files_cfg.get("trim", True):
        logger.info("Trimming...")
        trimmed = run_trim(config, p_files, jobs=jobs, errors=outcome.file_errors)
        if trimmed:
            from odas_tpw.perturb.trim import trim_destination

            trim_dir = _configured_output_root(config) / "trimmed"
            # run_trim returns the trim-dir path for trimmed/skipped files and
            # the *original* path for complete (referenced) files. Recover the
            # per-file physical path and keep stems/instrument keys canonical
            # (derived from the original source under the input root) so a
            # referenced file and a trimmed file share one stable identity.
            trimmed_keys = {p.resolve() for p in trimmed}
            next_p_files: list[Path] = []
            next_instruments: dict[Path, str] = {}
            next_stems: dict[Path, str] = {}
            for source in p_files:
                src_key = source.resolve()
                dest = trim_destination(source, trim_dir, root=current_root)
                if dest.resolve() in trimmed_keys:
                    physical = dest  # rewritten (trimmed) or reused (skipped)
                elif src_key in trimmed_keys:
                    physical = source  # complete — referenced in place
                else:
                    continue  # trim failed for this file; drop it
                key = physical.resolve()
                next_p_files.append(physical)
                next_instruments[key] = instrument_key_by_path.get(src_key, source.parent.name)
                next_stems[key] = _source_output_stem(source, current_root)
            p_files = next_p_files
            instrument_key_by_path = next_instruments
            output_stem_by_path = next_stems
            # current_root stays the input root: referenced files (the common
            # case) live there, and trimmed files resolve via the stem map
            # above rather than a relative-path computation.

    # Merge
    if files_cfg.get("merge", False):
        logger.info("Merging...")
        from odas_tpw.perturb.merge import plan_merge_outputs

        merge_dir = _configured_output_root(config) / "merged"
        merge_plan = plan_merge_outputs(p_files, merge_dir, root=current_root)
        merged_files = run_merge(
            config,
            p_files,
            include_singletons=True,
            input_root=current_root,
            merge_plan=merge_plan,
            errors=outcome.stage_errors,
        )
        if merged_files:
            merged_keys = {p.resolve() for p in merged_files}
            next_instruments = {}
            next_output_stems = {}
            for output_path, chain in merge_plan:
                output_key = output_path.resolve()
                if output_key in merged_keys:
                    source = chain[0]
                    next_instruments[output_key] = instrument_key_by_path.get(
                        source.resolve(), source.parent.name
                    )
                    if len(chain) > 1:
                        # Genuinely merged → new file under merge_dir.
                        next_output_stems[output_key] = _source_output_stem(output_path, merge_dir)
                    else:
                        # Passthrough singleton — keep the canonical stem the
                        # trim stage assigned (the physical file may sit under
                        # the input root or the trim dir).
                        next_output_stems[output_key] = output_stem_by_path.get(
                            output_key, _source_output_stem(output_path, current_root)
                        )
                    continue
                for source in chain:
                    source_key = source.resolve()
                    if source_key in merged_keys:
                        next_instruments[source_key] = instrument_key_by_path.get(
                            source_key, source.parent.name
                        )
                        next_output_stems[source_key] = output_stem_by_path.get(
                            source_key, _source_output_stem(source, current_root)
                        )
            p_files = merged_files
            instrument_key_by_path = next_instruments
            output_stem_by_path = next_output_stems
            current_root = merge_dir

    _check_unique_output_stems(
        [
            output_stem_by_path.get(p.resolve(), _source_output_stem(p, current_root))
            for p in p_files
        ]
    )

    # Setup output directories
    output_dirs = _setup_output_dirs(config)
    output_root = _configured_output_root(config)

    # GPS provider (resolve any <CONFIG_DIR> in gps.file before it hits disk)
    gps_cfg = merge_config("gps", config.get("gps"))
    if gps_cfg.get("file"):
        gps_cfg = {**gps_cfg, "file": expand_config_dir(gps_cfg["file"], cdir)}
    gps = create_gps(gps_cfg)

    def _instrument_key(p):
        return instrument_key_by_path.get(p.resolve(), p.parent.name)

    # Before any work, so a long run does not finish before the operator learns
    # that a key's settings were never applied. Joins the summary at the end.
    key_notices = _instrument_key_notices(
        config.get("instruments"), {_instrument_key(p) for p in p_files}
    )
    for line in key_notices:
        logger.warning("%s", line)

    def _output_stem(p):
        return output_stem_by_path.get(p.resolve(), _source_output_stem(p, current_root))

    # Per-file incremental cache: compute each file's cache key (input identity +
    # external inputs + the config/engine-hashed output dirs it targets) and skip
    # files whose marker still matches AND whose outputs still exist on disk.
    # ``--force`` (files.force) reprocesses everything. Every file's key — skipped
    # or not — also seeds the bin/combo manifest (``file_cachekeys``).
    force = bool(files_cfg.get("force", False))
    ext_fp = _external_input_fingerprints(config, hotel_cfg)
    stage_hashes = _stage_signature_hashes(output_dirs)

    # Fold in config keys that affect per-file output but are excluded from
    # directory signature hashes (so they cause an in-place rebuild).
    per_file_volatile: dict[str, Any] = {}
    if "hotel" in config:
        per_file_volatile["hotel"] = config["hotel"]
    if config.get("ctd", {}).get("diagnostics"):
        per_file_volatile["ctd_diagnostics"] = True

    # One directory listing per stage up front, so each file's output-exists
    # check is set membership instead of a stat per NetCDF (SMB-friendly).
    present_outputs = _list_present_outputs(output_dirs, output_root)
    file_cachekeys: dict[str, str] = {}
    to_process: list[tuple[Path, str]] = []
    n_skipped = 0
    skipped: list[Path] = []
    for p in p_files:
        stem = _output_stem(p)
        cachekey = _file_cachekey(p, ext_fp, stage_hashes, volatile_cfg=per_file_volatile)
        file_cachekeys[stem] = cachekey
        if not force and _marker_is_current(
            _marker_path(output_root, stem), cachekey, present_outputs
        ):
            n_skipped += 1
            skipped.append(p)
        else:
            to_process.append((p, cachekey))

    if n_skipped:
        logger.info(
            "Processing %d file(s) (jobs=%d); %d up to date (skipped)",
            len(to_process),
            jobs,
            n_skipped,
        )
    else:
        logger.info("Processing %d files (jobs=%d)...", len(to_process), jobs)

    fp07_outcomes: dict[str, dict] = {}
    speed_refused: list[str] = []
    strat_outcomes: dict[str, dict] = {}
    exclusion_outcomes: dict[str, dict] = {}
    # Keyed by output stem, not file name: same-named .p files in different
    # directories are different files (_source_output_stem).
    slow_outcomes: dict[str, dict] = {}
    noise_default_outcomes: dict[str, dict[str, str]] = {}
    mixing_gate_outcomes: dict[str, dict] = {}
    # A file the cache skipped keeps its recorded slow-path outcome, so its
    # notices (a guard that flagged a swap) recur in every run's summary.
    slow_cfg_keys = {
        str(k) for k, v in (config.get("instruments") or {}).items()
        if isinstance(v, dict) and v.get("fp07_slow_response")
    }
    for p in skipped:
        if _instrument_key(p) in slow_cfg_keys:
            rec = _read_slow_sidecar(output_dirs.get("chi"), _output_stem(p))
            if rec is not None:
                slow_outcomes[_output_stem(p)] = rec
    if jobs == 1:
        for p_path, cachekey in to_process:
            logger.info("Processing %s...", p_path.name)
            result = _process_file_timed(
                p_path,
                config,
                gps,
                output_dirs,
                hotel_data=hotel_data,
                hotel_cfg=hotel_cfg,
                instrument_key=_instrument_key(p_path),
                output_stem=_output_stem(p_path),
                cachekey=cachekey,
            )
            logger.info("%s", _done_message(p_path.name, result))
            outcome.file_errors += _file_errors(p_path.name, result)
            if isinstance(result, dict) and result.get("speed_refused"):
                speed_refused.append(p_path.name)
            if isinstance(result, dict) and "fp07" in result:
                fp07_outcomes[p_path.name] = result["fp07"]
            if isinstance(result, dict) and result.get("stratification"):
                strat_outcomes[p_path.name] = result["stratification"]
            if isinstance(result, dict) and "probe_exclusions" in result:
                exclusion_outcomes[p_path.name] = result["probe_exclusions"]
            if isinstance(result, dict) and "fp07_slow_response" in result:
                slow_outcomes[_output_stem(p_path)] = result["fp07_slow_response"]
            if isinstance(result, dict) and result.get("fp07_noise_defaults"):
                noise_default_outcomes[_output_stem(p_path)] = result["fp07_noise_defaults"]
            if isinstance(result, dict) and result.get("chi_mixing_gate"):
                mixing_gate_outcomes[_output_stem(p_path)] = result["chi_mixing_gate"]
    else:
        # Spawn workers each get a per-pid log file inside <output_root>/logs/
        # so multi-process runs are diagnosable.  ``run_stamp`` is the parent
        # CLI's invocation timestamp so all workers share a prefix.
        worker_log_dir = output_root / "logs"
        run_stamp = current_run_stamp()
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=init_worker_logging,
            initargs=(worker_log_dir, run_stamp),
        ) as executor:
            futures = {
                executor.submit(
                    _process_file_timed,
                    p,
                    config,
                    gps,
                    output_dirs,
                    hotel_data=hotel_data,
                    hotel_cfg=hotel_cfg,
                    instrument_key=_instrument_key(p),
                    output_stem=_output_stem(p),
                    cachekey=cachekey,
                ): p
                for p, cachekey in to_process
            }
            for future in as_completed(futures):
                p = futures[future]
                try:
                    result = future.result()
                    logger.info("%s", _done_message(p.name, result))
                    outcome.file_errors += _file_errors(p.name, result)
                    if isinstance(result, dict) and result.get("speed_refused"):
                        speed_refused.append(p.name)
                    if isinstance(result, dict) and "fp07" in result:
                        fp07_outcomes[p.name] = result["fp07"]
                    if isinstance(result, dict) and result.get("stratification"):
                        strat_outcomes[p.name] = result["stratification"]
                    if isinstance(result, dict) and "probe_exclusions" in result:
                        exclusion_outcomes[p.name] = result["probe_exclusions"]
                    if isinstance(result, dict) and "fp07_slow_response" in result:
                        slow_outcomes[_output_stem(p)] = result["fp07_slow_response"]
                    if isinstance(result, dict) and result.get("fp07_noise_defaults"):
                        noise_default_outcomes[_output_stem(p)] = result[
                            "fp07_noise_defaults"
                        ]
                    if isinstance(result, dict) and result.get("chi_mixing_gate"):
                        mixing_gate_outcomes[_output_stem(p)] = result["chi_mixing_gate"]
                except Exception as exc:
                    # The worker died rather than returning a result, so its own
                    # `errors` list never made it back; record the future's
                    # exception in its place.
                    logger.error("processing %s: %s", p.name, exc)
                    outcome.file_errors.append(f"{p.name}: {exc}")

    outcome.stage_errors += _speed_refusal_stage_errors(speed_refused)
    outcome.notices += _fp07_notices(fp07_outcomes)
    run_strat = merge_config("stratification", config.get("stratification"))
    run_sort = run_strat.get("sort") or _DEFAULT_SORT
    if (run_strat.get("dTdz_source") or "ct") == "fp07":
        run_sort = _fp07_sort(run_sort)
    outcome.notices += _stratification_notices(strat_outcomes, run_sort)
    outcome.notices += _probe_exclusion_notices(
        config.get("instruments"),
        {_instrument_key(p) for p in p_files},
        exclusion_outcomes,
        # The condition process_file runs chi on.
        chi_ran=bool(merge_config("chi", config.get("chi")).get("enable", False))
        and "chi" in output_dirs,
    )
    outcome.notices += _slow_response_notices(
        config.get("instruments"), {_instrument_key(p) for p in p_files}, slow_outcomes
    )
    outcome.notices += _noise_default_notices(noise_default_outcomes)
    outcome.notices += _mixing_gate_notices(mixing_gate_outcomes)
    # Whole and at WARNING: the summary clips each line (a file list is longer
    # than that) and is logged at INFO on a run with no errors, which
    # `--log-level warning` would hide.
    for line in outcome.notices:
        logger.warning("%s", line)
    outcome.notices[:0] = key_notices  # already logged at run start

    # Binning — three independent stages (profiles / diss / chi) that
    # share no data, so we run them concurrently on a thread pool.  Each
    # stage's heavy lifting is numpy + bincount + xarray-IO, which release
    # the GIL, so threads give us most of the wall-clock win without
    # nesting process pools or paying the ProcessPoolExecutor IPC cost on
    # whole xarray Datasets.
    binning_cfg = config.get("binning", {})
    bin_method = binning_cfg.get("method", "depth")
    bin_width = binning_cfg.get("width", 1.0)
    aggregation = binning_cfg.get("aggregation", "mean")
    diagnostics = binning_cfg.get("diagnostics", False)

    from odas_tpw.perturb.binning import (
        VERTICAL_BIN_METHODS,
        bin_by_depth,
        bin_by_time,
        bin_chi,
        bin_diss,
        coordinate_for_method,
    )

    prof_binned_dir: Path | None = None
    diss_binned_dir: Path | None = None
    chi_binned_dir: Path | None = None

    # Drop per-profile NCs orphaned by a prior run on a different input set
    # before globbing, so the combos reflect exactly the current .p files
    # (new files are still picked up incrementally; only files no longer
    # present are removed). See _prune_orphan_profile_ncs.
    valid_stems = {_output_stem(p) for p in p_files}
    for _stage in ("profiles", "diss", "chi"):
        if _stage in output_dirs:
            _prune_orphan_profile_ncs(output_dirs[_stage], valid_stems)
    # CTD per-file outputs are named {stem}.nc (no _prof suffix), so prune them
    # with exact-stem matching before the CTD combo globs the dir.
    if "ctd" in output_dirs:
        _prune_orphan_named_ncs(output_dirs["ctd"], valid_stems)

    # Resolve binned-output dirs *before* the bin call so we can pass them
    # as ``log_dir`` and each input .p file's records land in
    # ``<binned_dir>/<stem>.log``.  This also means the binned dir is
    # created (with its signature) even if the bin call ends up emitting
    # no data — a small price for symmetric per-file logs.
    prof_ncs = sorted(output_dirs["profiles"].glob("*.nc")) if "profiles" in output_dirs else []
    if prof_ncs:
        binning_params = merge_config("binning", binning_cfg)
        prof_binned_dir = resolve_output_dir(
            output_root,
            "profiles_binned",
            "binning",
            binning_params,
            upstream=_upstream_for("profiles_binned", config),
        )

    diss_ncs = sorted(output_dirs["diss"].glob("*.nc")) if "diss" in output_dirs else []
    diss_width = binning_cfg.get("diss_width") or bin_width
    diss_agg = binning_cfg.get("diss_aggregation") or aggregation
    if diss_ncs:
        diss_binned_dir = resolve_output_dir(
            output_root,
            "diss_binned",
            "binning",
            merge_config("binning", binning_cfg),
            upstream=_upstream_for("diss_binned", config),
        )

    chi_ncs: list[Path] = []
    chi_width = binning_cfg.get("chi_width") or binning_cfg.get("diss_width") or bin_width
    chi_agg = (
        binning_cfg.get("chi_aggregation") or binning_cfg.get("diss_aggregation") or aggregation
    )
    if "chi" in output_dirs:
        chi_ncs = sorted(output_dirs["chi"].glob("*.nc"))
        if chi_ncs:
            chi_binned_dir = resolve_output_dir(
                output_root,
                "chi_binned",
                "binning",
                merge_config("binning", binning_cfg),
                upstream=_upstream_for("chi_binned", config),
            )

    outcome.stage_errors += _empty_product_stage_errors(
        output_dirs,
        prof_ncs,
        {"diss": diss_ncs, "chi": chi_ncs},
        n_file_errors=len(outcome.file_errors),
    )

    # Stages run sequentially because each one now drives a per-profile
    # ``ProcessPoolExecutor`` of size *jobs*.  Running the 3 stages
    # concurrently on a thread pool would over-commit (3 * jobs workers
    # competing for the same cores) and cost more than it saves.

    binning_volatile = {"diagnostics": diagnostics} if diagnostics else None
    # stage -> per-profile files bin_by_time dropped for want of a time axis
    time_bin_skipped: dict[str, list[str]] = {}

    if prof_ncs and prof_binned_dir is not None:
        manifest = _inputs_manifest(prof_ncs, file_cachekeys, volatile_cfg=binning_volatile)
        if not force and _output_is_current(prof_binned_dir / "binned.nc", manifest):
            logger.info("Binning profiles... up to date (skipped)")
            time_bin_skipped["profiles"] = _recorded_time_bin_skipped(prof_binned_dir / "binned.nc")
        else:
            logger.info("Binning profiles...")
            if bin_method in VERTICAL_BIN_METHODS:
                ds = bin_by_depth(
                    prof_ncs,
                    bin_width,
                    aggregation,
                    diagnostics,
                    log_dir=prof_binned_dir,
                    jobs=jobs,
                    coordinate=coordinate_for_method(bin_method),
                )
            else:
                ds = bin_by_time(
                    prof_ncs,
                    bin_width,
                    aggregation,
                    diagnostics,
                    log_dir=prof_binned_dir,
                    skipped=time_bin_skipped.setdefault("profiles", []),
                )
            _write_binned_or_clear(ds, prof_binned_dir, manifest)

    if diss_ncs and diss_binned_dir is not None:
        manifest = _inputs_manifest(diss_ncs, file_cachekeys, volatile_cfg=binning_volatile)
        if not force and _output_is_current(diss_binned_dir / "binned.nc", manifest):
            logger.info("Binning dissipation... up to date (skipped)")
            time_bin_skipped["diss"] = _recorded_time_bin_skipped(diss_binned_dir / "binned.nc")
        else:
            logger.info("Binning dissipation...")
            ds = bin_diss(
                diss_ncs,
                diss_width,
                diss_agg,
                bin_method,
                diagnostics,
                log_dir=diss_binned_dir,
                jobs=jobs,
                skipped=time_bin_skipped.setdefault("diss", []),
            )
            _write_binned_or_clear(ds, diss_binned_dir, manifest)

    if chi_ncs and chi_binned_dir is not None:
        manifest = _inputs_manifest(chi_ncs, file_cachekeys, volatile_cfg=binning_volatile)
        if not force and _output_is_current(chi_binned_dir / "binned.nc", manifest):
            logger.info("Binning chi... up to date (skipped)")
            time_bin_skipped["chi"] = _recorded_time_bin_skipped(chi_binned_dir / "binned.nc")
        else:
            logger.info("Binning chi...")
            ds = bin_chi(
                chi_ncs,
                chi_width,
                chi_agg,
                bin_method,
                diagnostics,
                log_dir=chi_binned_dir,
                jobs=jobs,
                skipped=time_bin_skipped.setdefault("chi", []),
            )
            _write_binned_or_clear(ds, chi_binned_dir, manifest)

    # A per-profile file that time binning could not place (#284 M17). On a
    # run that found the product up to date the names come from the product.
    for line in _time_bin_skipped_notices(time_bin_skipped):
        logger.error("%s", line)
        outcome.notices.append(line)
    # ... and a binned product that was not written at all is a failed stage.
    outcome.stage_errors += _missing_binned_stage_errors(
        {
            "profiles": (prof_binned_dir, len(prof_ncs)),
            "diss": (diss_binned_dir, len(diss_ncs)),
            "chi": (chi_binned_dir, len(chi_ncs)),
        },
        time_bin_skipped,
    )

    # Combo assembly
    outcome.stage_errors += _run_combo(
        output_root,
        prof_binned_dir,
        diss_binned_dir,
        chi_binned_dir,
        output_dirs.get("ctd"),
        config.get("netcdf", {}),
        config=config,
        bin_method=bin_method,
        force=force,
        file_cachekeys=file_cachekeys,
    )

    # Log at a level that matches the outcome: an unqualified "Pipeline
    # complete." on a run that failed to write a product is precisely the
    # mis-report this summary exists to end.
    level = logging.ERROR if outcome.stage_errors else (
        logging.WARNING if outcome.file_errors else logging.INFO
    )
    logger.log(level, "%s", outcome.summary())
    return outcome


def _run_combo(
    output_root: Path,
    prof_binned_dir: Path | None,
    diss_binned_dir: Path | None,
    chi_binned_dir: Path | None,
    ctd_dir: Path | None,
    netcdf_attrs: dict,
    config: dict | None = None,
    bin_method: str = "depth",
    force: bool = False,
    file_cachekeys: dict[str, str] | None = None,
) -> list[str]:
    """Assemble combo NetCDFs from each populated binned directory.

    Returns a list of ``"<dir>: <error>"`` strings, one per combo that failed to
    write.  Failures are still caught (one bad combo must not cost the others,
    which are independent products), but the caller now learns about them —
    before, a raised combo was logged into its own ``combo.log`` and nothing
    else ever saw it.

    Each combo writes ``output_root/<name>_combo/combo.nc`` with CF/ACDD
    metadata applied via :mod:`odas_tpw.perturb.netcdf_schema`. Missing
    or empty input dirs are silently skipped — this is a best-effort
    publish step run after binning completes.

    *bin_method* selects the gluing strategy for profiles/diss/chi combos:

    * ``"depth"`` — vertical profilers (cast VMP, glider-mounted MR).
      Each per-file binned NetCDF has dims ``(bin, profile)``; the combo
      stacks them widthwise so the result is a profile-set indexed by
      time.  Produces CF ``featureType=profile``.
    * ``"time"`` — non-profiling instruments (mooring-mounted MR, AUV).
      Each per-file binned NetCDF has a ``time`` dimension; the combo
      concatenates them lengthwise and sorts by time, like the CTD/scalar
      combo.  Produces CF ``featureType=trajectory``.

    The ctd_combo path always uses ``time`` regardless — scalar sensor
    streams are inherently per-time, never per-depth.

    When *config* is provided, each combo dir also receives a
    ``.params_sha256_<hash>`` signature capturing the full upstream chain
    so the hash matches the corresponding binned/source dir.
    """
    from odas_tpw.perturb.combo import make_combo, make_ctd_combo
    from odas_tpw.perturb.netcdf_schema import CHI_SCHEMA, COMBO_SCHEMA, CTD_SCHEMA

    logger.info("Assembling combo files (method=%s)...", bin_method)
    stage_errors: list[str] = []

    binning_p = (
        merge_config("binning", config.get("binning") if config else None)
        if config is not None
        else None
    )

    def _resolve_dst(stage: str, section: str, params: dict | None) -> Path:
        """Versioned ``stage_NN/`` when config available; legacy fixed path otherwise."""
        if config is None or params is None:
            d = output_root / stage
            d.mkdir(parents=True, exist_ok=True)
            return d
        return resolve_output_dir(
            output_root,
            stage,
            section,
            params,
            upstream=_upstream_for(stage, config),
        )

    targets = [
        (prof_binned_dir, "combo", COMBO_SCHEMA, bin_method, make_combo),
        (diss_binned_dir, "diss_combo", COMBO_SCHEMA, bin_method, make_combo),
        (chi_binned_dir, "chi_combo", CHI_SCHEMA, bin_method, make_combo),
    ]
    for src, stage, schema, method, func in targets:
        if src is None or not src.exists():
            continue
        dst = _resolve_dst(stage, "binning", binning_p)
        # Propagate the source binned.nc's input manifest: skip re-assembling
        # the combo when its (unchanged) inputs already produced it. None when
        # the binned dir carries no manifest (e.g. the standalone `perturb bin`
        # path) → always rebuild, safely.
        manifest = _read_manifest_attr(src / "binned.nc")
        if not force and _output_is_current(dst / "combo.nc", manifest):
            logger.info("%s up to date (skipped)", dst.name)
            continue
        with stage_log(dst, "combo"):
            try:
                out = func(src, dst, schema, netcdf_attrs=netcdf_attrs, method=method)
                if out is not None:
                    if manifest is not None:
                        _stamp_manifest(Path(out), manifest)
                    logger.info("Wrote %s", out)
                else:
                    # Empty binned source -> no combo produced. Remove any stale
                    # combo.nc so a shrunk/zeroed input set does not leave the
                    # previous run's combo as the apparently-current product
                    # (mirrors _write_binned_or_clear on the binning side).
                    stale = dst / "combo.nc"
                    if stale.exists():
                        stale.unlink()
                        logger.info("Removed stale %s (no binned input)", stale)
            except Exception as exc:
                logger.error("combo %s: %s", dst.name, exc)
                stage_errors.append(f"{dst.name}: {exc}")

    if ctd_dir is not None and ctd_dir.exists():
        ctd_p = merge_config("ctd", config.get("ctd")) if config is not None else None
        ctd_combo_dir = _resolve_dst("ctd_combo", "ctd", ctd_p)
        ctd_manifest = (
            _inputs_manifest(sorted(ctd_dir.glob("*.nc")), file_cachekeys)
            if file_cachekeys is not None
            else None
        )
        if not force and _output_is_current(ctd_combo_dir / "combo.nc", ctd_manifest):
            logger.info("%s up to date (skipped)", ctd_combo_dir.name)
        else:
            with stage_log(ctd_combo_dir, "combo"):
                try:
                    out = make_ctd_combo(
                        ctd_dir, ctd_combo_dir, CTD_SCHEMA, netcdf_attrs=netcdf_attrs
                    )
                    if out is not None:
                        if ctd_manifest is not None:
                            _stamp_manifest(Path(out), ctd_manifest)
                        logger.info("Wrote %s", out)
                except Exception as exc:
                    logger.error("ctd combo: %s", exc)
                    stage_errors.append(f"{ctd_combo_dir.name}: {exc}")

    return stage_errors
