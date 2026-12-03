# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""CLI for perturb.

Main command:
    perturb <subcommand> [options]

Subcommands:
    init     — Generate a template configuration file
    run      — Run full pipeline (discover → trim → merge → process → bin → combo)
    trim     — Trim corrupt final records from .p files
    merge    — Merge split .p files
    profiles — Extract per-profile NetCDFs
    diss     — Compute epsilon (TKE dissipation) per profile
    chi      — Compute chi (thermal variance dissipation) per profile
    ctd      — Time-bin CTD channels per file
    bin      — Depth/time bin profiles, diss, and chi
    combo    — Assemble combo NetCDFs from binned data
    sections — Auto-generate a plotting sections.yaml by splitting casts on time gaps
"""

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from odas_tpw._version_info import add_version_argument, software_version, stamp_provenance

if TYPE_CHECKING:  # heavy module — imported lazily inside the handlers
    from odas_tpw.perturb.pipeline import PipelineResult


def _load_and_merge(config_path: str | None) -> dict[str, Any]:
    """Load config file or return empty dict."""
    if config_path is not None:
        from odas_tpw.perturb.config import load_config

        return load_config(config_path)
    return {}


def _resolve_output_root(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    """Determine the output_root used for ``logs/`` placement.

    Precedence matches every subcommand's later override logic: ``args.output``
    > config ``files.output_root`` > the default ``"results/"``. A ``<CONFIG_DIR>``
    token (from either source) is resolved against the loaded config's directory.
    """
    from odas_tpw.perturb.config import config_dir_of, expand_config_dir

    value = getattr(args, "output", None) or config.get("files", {}).get(
        "output_root", "results/"
    )
    return Path(expand_config_dir(value, config_dir_of(config)))


def _install_logging(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    """Install root logging for this CLI invocation.

    Always writes to ``<output_root>/logs/run_<timestamp>.log``.  ``--stdout``
    additionally streams INFO records to stderr so the user can watch
    progress.  Returns the run log path so callers can mention it.
    """
    from odas_tpw.perturb.logging_setup import current_run_stamp, setup_root_logging

    output_root = _resolve_output_root(args, config)
    log_dir = output_root / "logs"
    log_path = log_dir / f"run_{current_run_stamp()}.log"
    level = getattr(logging, args.log_level.upper(), logging.INFO)
    setup_root_logging(log_path, level=level, stdout=args.stdout)
    # First line of every run log, at any --log-level: the code this run is,
    # in the words its products' software_version uses. emit(), not log():
    # the run log's handler would drop an INFO record under WARNING.
    record = logging.LogRecord(
        "odas_tpw.perturb", logging.INFO, __file__, 0, "%s", (software_version(),), None
    )
    for handler in logging.getLogger().handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == os.path.abspath(log_path)
        ):
            handler.emit(record)
    return log_path


def _finish_pipeline(
    args: argparse.Namespace, outcome: "PipelineResult", log_path: Path
) -> None:
    """Report a pipeline outcome to the console and set the exit status.

    Two failures used to combine to hide a broken run: nothing at all reaches
    the terminal without ``--stdout``, and a stage that raised was caught and
    logged, so ``perturb run`` printed nothing and exited 0 even when a
    ``combo.nc`` was never written.  So the summary goes to **stderr
    unconditionally** — an exit status the operator cannot see is barely better
    than none — and a stage failure exits 1.

    Skipped when ``--stdout`` already installed a console handler, which has
    printed the same summary via the root logger.
    """
    if not args.stdout:
        print(outcome.summary(), file=sys.stderr)
        if not outcome.ok or outcome.file_errors:
            print(f"See {log_path} for detail.", file=sys.stderr)
    if not outcome.ok:
        sys.exit(1)


def _glob_p_files(patterns: list[str] | None) -> list[Path] | None:
    """Expand glob patterns to a list of .p file paths."""
    if not patterns:
        return None
    import glob as globmod

    p_files: list[Path] = []
    for pattern in patterns:
        for f in sorted(globmod.glob(pattern)):
            p = Path(f)
            if p.is_file() and p.suffix.lower() == ".p":
                p_files.append(p)
    return p_files or None


def _apply_run_overrides(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Apply the `perturb run` options that rewrite HASHED configuration.

    ``--p-file-root``, ``-o/--output`` and ``--hotel-file`` all land in
    sections every stage signature includes. `perturb bin` and `perturb combo`
    find their upstream directories by that signature, so they take the same
    options and apply them here, with the code `perturb run` uses: a copy
    would be free to drift, and then the directories of a run made with one of
    these options could never be found again.
    """
    if getattr(args, "p_file_root", None):
        config.setdefault("files", {})["p_file_root"] = args.p_file_root
    if getattr(args, "output", None):
        config.setdefault("files", {})["output_root"] = args.output
    if getattr(args, "hotel_file", None):
        config.setdefault("hotel", {})["enable"] = True
        config.setdefault("hotel", {})["file"] = args.hotel_file


# What `perturb chi` / `perturb ctd` force on top of the configuration. One
# table for the subcommands and for `perturb bin|combo`, which look for the
# directories those subcommands wrote.
_FORCED_BY_SUBCOMMAND: dict[str, dict[str, dict[str, Any]]] = {
    "chi": {"chi": {"enable": True}},
    "ctd": {"ctd": {"enable": True}},
}


def _force_standalone(config: dict[str, Any]) -> None:
    """`perturb profiles|diss|chi|ctd` never trim or merge (both keys are hashed)."""
    config.setdefault("files", {})["trim"] = False
    config.setdefault("files", {})["merge"] = False


def _force_sections(config: dict[str, Any], extra: dict[str, dict[str, Any]]) -> None:
    """Overlay *extra* (``{section: {key: value}}``) on *config*, in place."""
    for section, values in extra.items():
        config.setdefault(section, {}).update(values)


def _run_analysis(
    args: argparse.Namespace,
    extra_config: dict[str, Any] | None = None,
) -> None:
    """Shared handler for profiles/diss/chi/ctd subcommands."""
    config = _load_and_merge(args.config)

    if args.output:
        config.setdefault("files", {})["output_root"] = args.output
    if args.jobs is not None:
        config.setdefault("parallel", {})["jobs"] = args.jobs

    _force_standalone(config)

    if extra_config:
        _force_sections(config, extra_config)

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI %s, log: %s", args.command, log_path)

    from odas_tpw.perturb.pipeline import run_pipeline

    outcome = run_pipeline(config, p_files=_glob_p_files(args.files))
    _finish_pipeline(args, outcome, log_path)


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------


def _cmd_init(args: argparse.Namespace) -> None:
    """Generate a template configuration file.

    No logging setup — ``init`` doesn't run the pipeline and doesn't have
    an ``output_root`` to host a ``logs/`` dir.
    """
    from odas_tpw.perturb.config import generate_template

    path = Path(args.path)
    if path.exists() and not args.force:
        print(f"Error: {path} already exists (use --force to overwrite)", file=sys.stderr)
        sys.exit(1)
    generate_template(path)
    print(f"Wrote template config to {path}")


def _cmd_run(args: argparse.Namespace) -> None:
    """Run the full pipeline."""
    config = _load_and_merge(args.config)

    _apply_run_overrides(args, config)
    if args.jobs is not None:
        config.setdefault("parallel", {})["jobs"] = args.jobs

    p_files = _glob_p_files(args.files)
    if args.files and not p_files:
        print("Error: no .p files found", file=sys.stderr)
        sys.exit(1)

    if getattr(args, "force", False):
        # Redo everything: bypass the per-file processing/bin/combo cache AND
        # re-trim (force_trim), so --force means a clean rebuild.
        files = config.setdefault("files", {})
        files["force"] = True
        files["force_trim"] = True

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI run, log: %s", log_path)

    from odas_tpw.perturb.pipeline import run_pipeline

    outcome = run_pipeline(config, p_files=p_files)
    _finish_pipeline(args, outcome, log_path)


def _cmd_trim(args: argparse.Namespace) -> None:
    """Trim corrupt final records from .p files."""
    config = _load_and_merge(args.config)
    if args.p_file_root:
        config.setdefault("files", {})["p_file_root"] = args.p_file_root
    if args.output:
        config.setdefault("files", {})["output_root"] = args.output
    if args.jobs is not None:
        config.setdefault("parallel", {})["jobs"] = args.jobs

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI trim, log: %s", log_path)

    from odas_tpw.perturb.pipeline import run_trim

    # Resolve worker count the same way run_pipeline does: 0 = all cores.
    jobs = config.get("parallel", {}).get("jobs", 1)
    if jobs == 0:
        jobs = os.cpu_count() or 1

    # Pass the positional FILE arguments through: the parser advertises them
    # for `trim` exactly as for `run`, and dropping them here made
    # `perturb trim -c cfg some/file.p` silently operate on the whole
    # configured root instead of the file asked for.
    results = run_trim(config, _glob_p_files(args.files), jobs=jobs)
    print(f"Trim complete: {len(results)} files ready (see log for breakdown)")


def _cmd_merge(args: argparse.Namespace) -> None:
    """Merge split .p files."""
    config = _load_and_merge(args.config)
    if args.p_file_root:
        config.setdefault("files", {})["p_file_root"] = args.p_file_root
    if args.output:
        config.setdefault("files", {})["output_root"] = args.output

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI merge, log: %s", log_path)

    from odas_tpw.perturb.pipeline import run_merge

    results = run_merge(config)
    print(f"Merged {len(results)} file groups")


def _cmd_profiles(args: argparse.Namespace) -> None:
    _run_analysis(args)


def _cmd_diss(args: argparse.Namespace) -> None:
    _run_analysis(args)


def _cmd_chi(args: argparse.Namespace) -> None:
    _run_analysis(args, extra_config=_FORCED_BY_SUBCOMMAND["chi"])


def _cmd_ctd(args: argparse.Namespace) -> None:
    _run_analysis(args, extra_config=_FORCED_BY_SUBCOMMAND["ctd"])


@dataclass(frozen=True)
class _StageMatch:
    """How the lookup of one ``{stage}_NN`` directory came out.

    ``kind`` is ``exact`` (the configuration's own signature, current code),
    ``root`` (same configuration and code, another ``files.output_root``
    text), ``engine`` (same configuration, another code version),
    ``ambiguous`` (several directories carry the configuration and none is
    exact) or ``absent``. ``directory`` is set for the first three only.
    """

    stage: str
    directory: Path | None
    kind: str
    present: tuple[str, ...]
    same_config: tuple[str, ...] = ()

    def describe(self) -> str:
        """One line for the refusal message."""
        if self.directory is not None:
            note = {
                "exact": "",
                "root": " (same configuration and code, another output root path)",
                "engine": " (same configuration, written by another code version)",
            }[self.kind]
            return f"{self.stage}: {self.directory.name}{note}"
        if self.kind == "ambiguous":
            return (
                f"{self.stage}: {', '.join(self.same_config)} all carry this "
                "configuration (other code versions or output root paths); "
                "which one to use is ambiguous"
            )
        if self.present:
            return (
                f"{self.stage}: holds {', '.join(self.present)}, none with this "
                "configuration's signature"
            )
        return f"{self.stage}: no {self.stage}_NN directory at all"


# Preference among the usable kinds: lower is better.
_MATCH_RANK = {"exact": 0, "root": 1, "engine": 2}


def _stored_engine(directory: Path) -> str | None:
    """The code fingerprint in *directory*'s stored signature, or None."""
    import json

    sigs = sorted(directory.glob(".params_sha256_*"))
    if not sigs:
        return None
    try:
        engine = json.loads(sigs[0].read_text(encoding="utf-8")).get("_engine")
    except (OSError, ValueError, AttributeError):
        return None
    return engine.get("fingerprint") if isinstance(engine, dict) else None


def _match_stage_dir(output_root: Path, stage: str, config: dict) -> _StageMatch:
    """Look up the ``{stage}_NN`` directory `perturb run` made for *config*.

    The same signature the pipeline passes to ``resolve_output_dir``
    (``stage_signature``), looked up WITHOUT creating anything.

    The signature includes the code version (``_engine``) and the text of
    ``files.output_root``, neither of which changes what the configuration
    asks for. When no directory matches exactly, a directory whose signature
    differs only in those is still this configuration's data, which the
    directory of a different configuration never is:

    - one written by the CURRENT code under another output root text
      (``-o root/`` against ``root``, or a tree that was moved) is ``root``;
    - failing that, the only one written by another code version is
      ``engine``;
    - anything else with two or more candidates is ``ambiguous``.

    The root text cannot be normalized away instead: it is hashed verbatim
    (the default is ``results/``), so stripping a trailing slash would change
    the signature of every directory already on disk.
    """
    from odas_tpw.config_base import iter_stage_dirs
    from odas_tpw.perturb import resolve
    from odas_tpw.perturb.config import compute_hash, engine_fingerprint, stage_signature

    section, params, upstream = stage_signature(stage, config)
    target = compute_hash(section, params, upstream=upstream)
    candidates = [d for _, d in iter_stage_dirs(output_root, stage)]
    present = tuple(d.name for d in candidates)
    for directory in candidates:
        if (directory / f".params_sha256_{target}").exists():
            return _StageMatch(stage, directory, "exact", present)
    want = resolve._want_signature(config, stage)
    same_config = [d for d in candidates if resolve._read_signature(d) == want]
    current = [d for d in same_config if _stored_engine(d) == engine_fingerprint()]
    if len(current) == 1:
        return _StageMatch(stage, current[0], "root", present)
    if not current and len(same_config) == 1:
        return _StageMatch(stage, same_config[0], "engine", present)
    return _StageMatch(
        stage,
        None,
        "ambiguous" if same_config else "absent",
        present,
        tuple(d.name for d in same_config),
    )


def _stage_enabled(stage: str, config: dict) -> bool:
    """Whether *config* runs the per-file stage, as ``_setup_output_dirs`` decides."""
    from odas_tpw.perturb.config import merge_config

    if stage == "chi":
        return bool(merge_config("chi", config.get("chi")).get("enable", False))
    if stage == "ctd":
        return bool(config.get("ctd", {}).get("enable", True))
    return True


def _resolve_upstream_dirs(
    command: str,
    config: dict,
    output_root: Path,
    stages: tuple[str, ...],
    hint: str,
    optional_when_empty: dict[str, str] | None = None,
    if_present: dict[str, str] | None = None,
) -> tuple[dict, dict[str, Path], list[tuple[int, str]]]:
    """Find the upstream directory of each of *stages* for THIS config.

    `perturb bin` and `perturb combo` used to glob every ``{stage}_NN``
    directory under the output root and process them all into the one
    directory the current config resolves to, the highest NN winning: after
    "try a setting, go back" the products filed under config A held config B's
    numbers (issue #284 H7). They now take only the directory whose signature
    is the config's own, exactly as `perturb run` resolves it, and refuse when
    there is none.

    Two readings of the config are tried: as given (what `perturb run`
    writes), and with ``files.trim``/``files.merge`` forced false (what
    `perturb profiles|diss|chi|ctd` write; both keys are hashed). A reading is
    usable only when EVERY one of *stages* resolves under it, and one reading
    serves all the stages and the destination: the two are never mixed. Among
    usable readings the one whose worst match is best wins (exact, then
    another output root text, then another code version; see
    `_match_stage_dir`), the reading as given winning a tie. So a partial set
    under one reading never shadows a complete set under the other, and
    another code version's directories never outrank the current code's.

    *optional_when_empty* maps a stage to the per-file stage that feeds it: a
    missing directory is then not an error when that per-file directory exists
    and holds no ``.nc`` (there was nothing to bin, so nothing to combine).

    *if_present* maps a stage the configuration has DISABLED to the subcommand
    (`chi`, `ctd`) that forces it on. `perturb chi -c cfg` writes a chi
    directory whatever ``chi.enable`` says, so the stage is looked up under
    the chosen reading with the same forcing: an exact match is included (and
    the returned config carries the forcing, so the destination has the
    signature a run with the stage enabled gives it); no match is not an
    error.

    Nothing is written and nothing is logged here, so a refusal leaves the
    output root untouched: the caller installs logging afterwards and emits
    the returned notes. Each directory is looked up once per reading.

    Returns ``(config_used, {stage: directory}, [(level, message)])``; exits
    with status 1, listing what each reading found, when none is complete.
    """
    import copy

    from odas_tpw.perturb.config import merge_config

    feeders = optional_when_empty or {}
    readings: list[tuple[str, dict]] = [("as given (what `perturb run` writes)", config)]
    files = merge_config("files", config.get("files"))
    if files.get("trim") or files.get("merge"):
        standalone = copy.deepcopy(config)
        _force_standalone(standalone)
        readings.append(
            (
                "with files.trim/merge false (what `perturb profiles|diss|chi|ctd` write)",
                standalone,
            )
        )

    cache: dict[tuple[int, str], _StageMatch] = {}

    def match(index: int, stage: str) -> _StageMatch:
        key = (index, stage)
        if key not in cache:
            cache[key] = _match_stage_dir(output_root, stage, readings[index][1])
        return cache[key]

    def evaluate(index: int) -> tuple[bool, int, list[str]]:
        complete, worst, lines = True, 0, []
        for stage in stages:
            hit = match(index, stage)
            if hit.directory is not None:
                worst = max(worst, _MATCH_RANK[hit.kind])
                lines.append(hit.describe())
                continue
            fed_by = match(index, feeders[stage]) if stage in feeders else None
            if (
                fed_by is not None
                and fed_by.directory is not None
                and not any(fed_by.directory.glob("*.nc"))
            ):
                worst = max(worst, _MATCH_RANK[fed_by.kind])
                lines.append(
                    f"{stage}: none, and none needed ({fed_by.directory.name} holds no .nc)"
                )
                continue
            complete = False
            lines.append(hit.describe())
        return complete, worst, lines

    evaluated = [evaluate(index) for index in range(len(readings))]
    usable = [index for index, (complete, _, _) in enumerate(evaluated) if complete]
    if not usable:
        lines = [
            f"Error: perturb {command}: no reading of this configuration has all "
            f"of its upstream directories under {output_root}:"
        ]
        for (label, _), (_, _, found_lines) in zip(readings, evaluated, strict=True):
            lines.append(f"  configuration {label}:")
            lines.extend(f"    {line}" for line in found_lines)
        lines.append(
            f"{hint} with the same configuration and options. Directories of "
            "other configurations are not used, and the readings are never mixed."
        )
        print("\n".join(lines), file=sys.stderr)
        sys.exit(1)

    # min() keeps the first of equals: the reading as given wins a tie.
    chosen = min(usable, key=lambda index: evaluated[index][1])
    label, used = readings[chosen]
    found: dict[str, Path] = {}
    notes: list[tuple[int, str]] = []
    if chosen:
        notes.append(
            (logging.INFO, f"perturb {command}: upstream directories resolved {label}")
        )
    for stage in stages:
        hit = match(chosen, stage)
        if hit.directory is None:
            continue
        found[stage] = hit.directory
        if hit.kind == "engine":
            notes.append(
                (
                    logging.WARNING,
                    f"{hit.directory} was written by another code version; it "
                    "carries this configuration, so it is used. `perturb run` "
                    "recomputes it with the current code.",
                )
            )
        elif hit.kind == "root":
            notes.append(
                (
                    logging.INFO,
                    f"{hit.directory} was written by the current code for this "
                    "configuration under another output root path "
                    "(files.output_root or -o: spelled differently, or the tree "
                    "was moved); it is used.",
                )
            )

    for stage, subcommand in (if_present or {}).items():
        forcing = _FORCED_BY_SUBCOMMAND[subcommand]
        forced = copy.deepcopy(used)
        _force_sections(forced, forcing)
        hit = _match_stage_dir(output_root, stage, forced)
        if hit.kind != "exact" or hit.directory is None:
            continue
        used = forced
        found[stage] = hit.directory
        notes.append(
            (
                logging.INFO,
                f"perturb {command}: {hit.directory} is included although the "
                f"configuration has {subcommand}.enable false, because a "
                f"directory with the signature `perturb {subcommand}` (or a run "
                f"with {subcommand}.enable true) gives it exists.",
            )
        )
    return used, found, notes


def _emit_notes(notes: list[tuple[int, str]]) -> None:
    """Log what `_resolve_upstream_dirs` found, once logging is installed."""
    log = logging.getLogger(__name__)
    for level, message in notes:
        log.log(level, "%s", message)


def _cmd_bin(args: argparse.Namespace) -> None:
    """Depth/time bin profiles, diss, and chi."""
    config = _load_and_merge(args.config)
    _apply_run_overrides(args, config)
    output_root = _resolve_output_root(args, config)

    # The per-profile directories of THIS config only (see
    # _resolve_upstream_dirs); never every {stage}_NN under the root. Resolved
    # BEFORE logging is installed: a refusal then writes nothing at all, not
    # even <output_root>/logs/.
    required = tuple(s for s in ("profiles", "diss", "chi") if _stage_enabled(s, config))
    config, src_dirs, notes = _resolve_upstream_dirs(
        "bin",
        config,
        output_root,
        required,
        "Run `perturb run` (or the stage's own subcommand)",
        if_present={} if "chi" in required else {"chi": "chi"},
    )

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI bin, log: %s", log_path)
    _emit_notes(notes)

    from odas_tpw.perturb.binning import (
        VERTICAL_BIN_METHODS,
        bin_by_depth,
        bin_by_time,
        bin_chi,
        bin_diss,
        coordinate_for_method,
    )
    from odas_tpw.perturb.config import DEFAULTS, resolve_output_dir, stage_signature

    binning_cfg = config.get("binning", {})
    bin_method = binning_cfg.get("method", DEFAULTS["binning"]["method"])
    bin_width = binning_cfg.get("width", DEFAULTS["binning"]["width"])
    aggregation = binning_cfg.get("aggregation", DEFAULTS["binning"]["aggregation"])
    diagnostics = binning_cfg.get("diagnostics", False)

    def _binned_dst(stage: str) -> Path:
        section, params, upstream = stage_signature(stage, config)
        return resolve_output_dir(output_root, stage, section, params, upstream=upstream)

    # Bin profiles — binned dir resolved up front so per-input-file logs
    # (a.log, b.log, …) can be written into it via stage_log.
    prof_dir = src_dirs["profiles"]
    prof_ncs = sorted(prof_dir.glob("*.nc"))
    if prof_ncs:
        print(f"Binning profiles from {prof_dir}...")
        prof_binned_dir = _binned_dst("profiles_binned")
        if bin_method in VERTICAL_BIN_METHODS:
            ds = bin_by_depth(
                prof_ncs,
                bin_width,
                aggregation,
                diagnostics,
                log_dir=prof_binned_dir,
                coordinate=coordinate_for_method(bin_method),
            )
        else:
            ds = bin_by_time(
                prof_ncs, bin_width, aggregation, diagnostics, log_dir=prof_binned_dir
            )
        if ds.data_vars:
            stamp_provenance(ds.attrs, "binning", inherit=False)
            ds.to_netcdf(prof_binned_dir / "binned.nc")

    # Bin diss
    diss_dir = src_dirs["diss"]
    diss_ncs = sorted(diss_dir.glob("*.nc"))
    if diss_ncs:
        print(f"Binning diss from {diss_dir}...")
        diss_width = binning_cfg.get("diss_width") or bin_width
        diss_agg = binning_cfg.get("diss_aggregation") or aggregation
        diss_binned_dir = _binned_dst("diss_binned")
        ds = bin_diss(
            diss_ncs, diss_width, diss_agg, bin_method, diagnostics, log_dir=diss_binned_dir
        )
        if ds.data_vars:
            stamp_provenance(ds.attrs, "binning", inherit=False)
            ds.to_netcdf(diss_binned_dir / "binned.nc")

    # Bin chi
    chi_dir = src_dirs.get("chi")
    chi_ncs = sorted(chi_dir.glob("*.nc")) if chi_dir is not None else []
    if chi_ncs:
        print(f"Binning chi from {chi_dir}...")
        chi_width = binning_cfg.get("chi_width") or binning_cfg.get("diss_width") or bin_width
        chi_agg = (
            binning_cfg.get("chi_aggregation")
            or binning_cfg.get("diss_aggregation")
            or aggregation
        )
        chi_binned_dir = _binned_dst("chi_binned")
        ds = bin_chi(
            chi_ncs, chi_width, chi_agg, bin_method, diagnostics, log_dir=chi_binned_dir
        )
        if ds.data_vars:
            stamp_provenance(ds.attrs, "binning", inherit=False)
            ds.to_netcdf(chi_binned_dir / "binned.nc")

    print("Binning complete.")


def _cmd_combo(args: argparse.Namespace) -> None:
    """Assemble combo NetCDFs from binned data."""
    config = _load_and_merge(args.config)
    _apply_run_overrides(args, config)
    output_root = _resolve_output_root(args, config)

    # The binned (and CTD) directories of THIS config only (see
    # _resolve_upstream_dirs); never every {stage}_NN under the root. Resolved
    # before logging is installed, so a refusal writes nothing at all.
    feeders = {"profiles_binned": "profiles", "diss_binned": "diss"}
    if_present = {}
    if _stage_enabled("chi", config):
        feeders["chi_binned"] = "chi"
    else:
        if_present["chi_binned"] = "chi"
    required = tuple(feeders)
    if _stage_enabled("ctd", config):
        required += ("ctd",)
    else:
        if_present["ctd"] = "ctd"
    config, src_dirs, notes = _resolve_upstream_dirs(
        "combo",
        config,
        output_root,
        required,
        "Run `perturb bin` (binned stages) or `perturb run`",
        optional_when_empty=feeders,
        if_present=if_present,
    )

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI combo, log: %s", log_path)
    _emit_notes(notes)

    from odas_tpw.perturb.combo import make_combo, make_ctd_combo
    from odas_tpw.perturb.config import DEFAULTS, resolve_output_dir, stage_signature
    from odas_tpw.perturb.logging_setup import stage_log
    from odas_tpw.perturb.netcdf_schema import CHI_SCHEMA, COMBO_SCHEMA, CTD_SCHEMA

    netcdf_attrs = config.get("netcdf", {})

    # Combo glue method follows the binning method: ``depth`` for vertical
    # profilers (widthwise stack of profiles), ``time`` for moored / AUV
    # deployments (lengthwise concat sorted by time).  ctd_combo always
    # uses time regardless — see _run_combo docstring.
    bin_method = config.get("binning", {}).get("method", DEFAULTS["binning"]["method"])

    def _combo_dst(stage: str) -> Path:
        section, params, upstream = stage_signature(stage, config)
        return resolve_output_dir(output_root, stage, section, params, upstream=upstream)

    targets = [
        ("profiles_binned", "combo", COMBO_SCHEMA, make_combo),
        ("diss_binned", "diss_combo", COMBO_SCHEMA, make_combo),
        ("chi_binned", "chi_combo", CHI_SCHEMA, make_combo),
    ]
    for src_stage, dst_stage, schema, func in targets:
        d = src_dirs.get(src_stage)
        if d is None:
            continue
        out_dir = _combo_dst(dst_stage)
        with stage_log(out_dir, "combo"):
            out = func(d, out_dir, schema, netcdf_attrs=netcdf_attrs, method=bin_method)
            if out:
                print(f"  Wrote {out}")

    ctd_dir = src_dirs.get("ctd")
    if ctd_dir is not None:
        out_dir = _combo_dst("ctd_combo")
        with stage_log(out_dir, "combo"):
            out = make_ctd_combo(ctd_dir, out_dir, CTD_SCHEMA, netcdf_attrs=netcdf_attrs)
            if out:
                print(f"  Wrote {out}")

    print("Combo assembly complete.")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _cmd_sections(args: argparse.Namespace) -> None:
    """Auto-generate a plotting sections.yaml from a run's profile times."""
    from odas_tpw.perturb.mk_sections import run

    run(args)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add common arguments shared by most subcommands."""
    parser.add_argument(
        "-c",
        "--config",
        metavar="YAML",
        help="configuration file (default: none)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="DIR",
        help="output root directory",
    )
    _add_logging_args(parser)


def _add_logging_args(parser: argparse.ArgumentParser) -> None:
    """Add logging-control flags shared by every pipeline-running subcommand."""
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="also stream log records to stderr (default: log to file only)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        metavar="LEVEL",
        help="log level: DEBUG, INFO, WARNING, ERROR (default: INFO)",
    )


def _add_parallel_args(parser: argparse.ArgumentParser) -> None:
    """Add --jobs flag."""
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        metavar="N",
        help="parallel workers (0=auto, 1=serial, default=config or 1)",
    )


def _add_file_args(parser: argparse.ArgumentParser) -> None:
    """Add positional file patterns and --p-file-root."""
    parser.add_argument(
        "files",
        nargs="*",
        metavar="FILE",
        help=".p file paths or glob patterns",
    )
    _add_p_file_root_arg(parser)


def _add_p_file_root_arg(parser: argparse.ArgumentParser, purpose: str = "") -> None:
    """Add --p-file-root (rewrites the hashed ``files.p_file_root``)."""
    parser.add_argument(
        "--p-file-root",
        metavar="DIR",
        default=None,
        help="root directory for .p file discovery" + purpose,
    )


def _add_hotel_file_arg(parser: argparse.ArgumentParser, purpose: str = "") -> None:
    """Add --hotel-file (rewrites the hashed ``hotel.enable`` / ``hotel.file``)."""
    parser.add_argument(
        "--hotel-file",
        metavar="FILE",
        help="hotel file (CSV, NetCDF, or .mat) with external telemetry" + purpose,
    )


# `perturb bin|combo` read no .p or hotel file; the options only reproduce the
# run's configuration, whose signature names the directories to read.
_AS_THE_RUN = " (give it exactly as the run that wrote the directories was given it)"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="perturb",
        description="Batch processing pipeline for Rockland VMP/MicroRider data.",
    )
    add_version_argument(parser)
    sub = parser.add_subparsers(dest="command", help="subcommand")

    # init
    p_init = sub.add_parser("init", help="generate a template config file")
    p_init.add_argument("path", nargs="?", default="config.yaml", help="output path")
    p_init.add_argument("-f", "--force", action="store_true", help="overwrite existing")

    # run
    p_run = sub.add_parser("run", help="run full pipeline")
    _add_common_args(p_run)
    _add_parallel_args(p_run)
    _add_file_args(p_run)
    _add_hotel_file_arg(p_run)
    p_run.add_argument(
        "--force",
        action="store_true",
        help="ignore all caches: re-trim and reprocess every file, and "
             "re-bin/re-combine, even when outputs are up to date.",
    )

    # trim
    p_trim = sub.add_parser("trim", help="trim corrupt records from .p files")
    _add_common_args(p_trim)
    _add_parallel_args(p_trim)
    _add_file_args(p_trim)

    # merge
    p_merge = sub.add_parser("merge", help="merge split .p files")
    _add_common_args(p_merge)
    _add_file_args(p_merge)

    # profiles
    p_prof = sub.add_parser("profiles", help="extract per-profile NetCDFs")
    _add_common_args(p_prof)
    _add_parallel_args(p_prof)
    _add_file_args(p_prof)

    # diss
    p_diss = sub.add_parser("diss", help="compute epsilon per profile")
    _add_common_args(p_diss)
    _add_parallel_args(p_diss)
    _add_file_args(p_diss)

    # chi
    p_chi = sub.add_parser("chi", help="compute chi per profile")
    _add_common_args(p_chi)
    _add_parallel_args(p_chi)
    _add_file_args(p_chi)

    # ctd
    p_ctd = sub.add_parser("ctd", help="time-bin CTD channels per file")
    _add_common_args(p_ctd)
    _add_parallel_args(p_ctd)
    _add_file_args(p_ctd)

    # bin
    p_bin = sub.add_parser("bin", help="depth/time bin profiles, diss, chi")
    _add_common_args(p_bin)
    _add_p_file_root_arg(p_bin, _AS_THE_RUN)
    _add_hotel_file_arg(p_bin, _AS_THE_RUN)

    # combo
    p_combo = sub.add_parser("combo", help="assemble combo NetCDFs")
    _add_common_args(p_combo)
    _add_p_file_root_arg(p_combo, _AS_THE_RUN)
    _add_hotel_file_arg(p_combo, _AS_THE_RUN)

    # sections
    from odas_tpw.perturb import mk_sections
    p_sec = sub.add_parser(
        "sections",
        help="auto-generate a plotting sections.yaml by splitting casts on time gaps",
    )
    mk_sections.add_arguments(p_sec)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the perturb CLI.

    Logging is configured per-subcommand inside each handler, after the
    config is merged enough to know ``output_root`` (where the
    ``logs/run_<timestamp>.log`` file lives).
    """
    from odas_tpw._completion import enable_argcomplete

    parser = build_parser()
    enable_argcomplete(parser)
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "init": _cmd_init,
        "run": _cmd_run,
        "trim": _cmd_trim,
        "merge": _cmd_merge,
        "profiles": _cmd_profiles,
        "diss": _cmd_diss,
        "chi": _cmd_chi,
        "ctd": _cmd_ctd,
        "bin": _cmd_bin,
        "combo": _cmd_combo,
        "sections": _cmd_sections,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    handler(args)


if __name__ == "__main__":  # pragma: no cover
    main()
