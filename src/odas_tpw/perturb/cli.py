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

    config.setdefault("files", {})["trim"] = False
    config.setdefault("files", {})["merge"] = False

    if extra_config:
        for section, values in extra_config.items():
            config.setdefault(section, {}).update(values)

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

    if args.p_file_root:
        config.setdefault("files", {})["p_file_root"] = args.p_file_root
    if args.output:
        config.setdefault("files", {})["output_root"] = args.output
    if args.jobs is not None:
        config.setdefault("parallel", {})["jobs"] = args.jobs

    p_files = _glob_p_files(args.files)
    if args.files and not p_files:
        print("Error: no .p files found", file=sys.stderr)
        sys.exit(1)

    if hasattr(args, "hotel_file") and args.hotel_file:
        config.setdefault("hotel", {})["enable"] = True
        config.setdefault("hotel", {})["file"] = args.hotel_file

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
    _run_analysis(args, extra_config={"chi": {"enable": True}})


def _cmd_ctd(args: argparse.Namespace) -> None:
    _run_analysis(args, extra_config={"ctd": {"enable": True}})


def _existing_stage_dir(output_root: Path, stage: str, config: dict) -> Path | None:
    """The ``{stage}_NN`` directory `perturb run` made for *config*, or None.

    The same signature the pipeline passes to ``resolve_output_dir``
    (``stage_signature``), looked up WITHOUT creating anything.

    The signature includes the code version (``_engine``), so after any code
    update no directory matches exactly. The directory of the same
    configuration written by another code version is then used, with a
    warning, provided there is exactly one: that is still this configuration's
    data, which the directory of a different configuration never is. Two or
    more such directories are ambiguous and give None.
    """
    from odas_tpw.config_base import iter_stage_dirs
    from odas_tpw.perturb import resolve
    from odas_tpw.perturb.config import compute_hash, stage_signature

    section, params, upstream = stage_signature(stage, config)
    target = compute_hash(section, params, upstream=upstream)
    candidates = [d for _, d in iter_stage_dirs(output_root, stage)]
    for directory in candidates:
        if (directory / f".params_sha256_{target}").exists():
            return directory
    want = resolve._want_signature(config, stage)
    same_config = [d for d in candidates if resolve._read_signature(d) == want]
    if len(same_config) == 1:
        logging.getLogger(__name__).warning(
            "%s was written by another code version (or under another spelling "
            "of the output root); it carries this configuration, so it is used. "
            "`perturb run` recomputes it with the current code.",
            same_config[0],
        )
        return same_config[0]
    return None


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
) -> tuple[dict, dict[str, Path]]:
    """Find the upstream directory of each of *stages* for THIS config.

    `perturb bin` and `perturb combo` used to glob every ``{stage}_NN``
    directory under the output root and process them all into the one
    directory the current config resolves to, the highest NN winning: after
    "try a setting, go back" the products filed under config A held config B's
    numbers (issue #284 H7). They now take only the directory whose signature
    is the config's own, exactly as `perturb run` resolves it, and refuse when
    there is none.

    Two readings of the config are tried, in order: as given (what
    `perturb run` writes), then with ``files.trim``/``files.merge`` forced
    false (what `perturb profiles|diss|chi|ctd` write; both keys are hashed).
    The first reading under which any of *stages* (or of the per-file stages
    feeding them) exists is used for ALL of them and for the destination, so
    one command never mixes the two.

    *optional_when_empty* maps a stage to the per-file stage that feeds it: a
    missing directory is then not an error when that per-file directory exists
    and holds no ``.nc`` (there was nothing to bin, so nothing to combine).

    Returns ``(config_used, {stage: directory})``; exits with status 1, naming
    every missing stage, otherwise.
    """
    import copy

    from odas_tpw.config_base import iter_stage_dirs

    no_trim = copy.deepcopy(config)
    no_trim.setdefault("files", {}).update({"trim": False, "merge": False})
    readings = [("as given", config), ("with files.trim/merge false", no_trim)]

    used_label, used = readings[0]
    found: dict[str, Path] = {}
    for label, cfg in readings:
        found = {}
        for stage in stages:
            directory = _existing_stage_dir(output_root, stage, cfg)
            if directory is not None:
                found[stage] = directory
        if found or any(
            _existing_stage_dir(output_root, feeder, cfg) is not None
            for feeder in (optional_when_empty or {}).values()
        ):
            used_label, used = label, cfg
            break

    missing = []
    for stage in stages:
        if stage in found:
            continue
        feeder = (optional_when_empty or {}).get(stage)
        if feeder is not None:
            feeder_dir = _existing_stage_dir(output_root, feeder, used)
            if feeder_dir is not None and not any(feeder_dir.glob("*.nc")):
                continue
        missing.append(stage)
    if missing:
        lines = [
            f"Error: perturb {command}: no upstream directory for this "
            f"configuration under {output_root}:"
        ]
        for stage in missing:
            present = [d.name for _, d in iter_stage_dirs(output_root, stage)]
            lines.append(
                f"  {stage}: "
                + (
                    "holds "
                    + ", ".join(present)
                    + ", none with this configuration's signature (or several, "
                    "from different code versions)"
                    if present
                    else f"no {stage}_NN directory at all"
                )
            )
        lines.append(
            f"{hint} with the same configuration and options. Directories of "
            "other configurations are not used."
        )
        print("\n".join(lines), file=sys.stderr)
        logging.getLogger(__name__).error("%s", " ".join(lines))
        sys.exit(1)
    if used is not config:
        logging.getLogger(__name__).info(
            "perturb %s: upstream directories resolved %s", command, used_label
        )
    return used, found


def _cmd_bin(args: argparse.Namespace) -> None:
    """Depth/time bin profiles, diss, and chi."""
    config = _load_and_merge(args.config)

    if args.output:
        config.setdefault("files", {})["output_root"] = args.output

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI bin, log: %s", log_path)

    from odas_tpw.perturb.binning import (
        VERTICAL_BIN_METHODS,
        bin_by_depth,
        bin_by_time,
        bin_chi,
        bin_diss,
        coordinate_for_method,
    )
    from odas_tpw.perturb.config import (
        DEFAULTS,
        config_dir_of,
        expand_config_dir,
        resolve_output_dir,
        stage_signature,
    )

    files_cfg = config.get("files", {})
    output_root = Path(
        expand_config_dir(files_cfg.get("output_root", "results/"), config_dir_of(config))
    )

    # The per-profile directories of THIS config only (see
    # _resolve_upstream_dirs); never every {stage}_NN under the root.
    stages = tuple(s for s in ("profiles", "diss", "chi") if _stage_enabled(s, config))
    config, src_dirs = _resolve_upstream_dirs(
        "bin", config, output_root, stages, "Run `perturb run` (or the stage's own subcommand)"
    )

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

    if args.output:
        config.setdefault("files", {})["output_root"] = args.output

    log_path = _install_logging(args, config)
    logging.getLogger(__name__).info("CLI combo, log: %s", log_path)

    from odas_tpw.perturb.combo import make_combo, make_ctd_combo
    from odas_tpw.perturb.config import (
        DEFAULTS,
        config_dir_of,
        expand_config_dir,
        resolve_output_dir,
        stage_signature,
    )
    from odas_tpw.perturb.logging_setup import stage_log
    from odas_tpw.perturb.netcdf_schema import CHI_SCHEMA, COMBO_SCHEMA, CTD_SCHEMA

    files_cfg = config.get("files", {})
    output_root = Path(
        expand_config_dir(files_cfg.get("output_root", "results/"), config_dir_of(config))
    )

    # The binned (and CTD) directories of THIS config only (see
    # _resolve_upstream_dirs); never every {stage}_NN under the root.
    feeders = {"profiles_binned": "profiles", "diss_binned": "diss"}
    if _stage_enabled("chi", config):
        feeders["chi_binned"] = "chi"
    stages = tuple(feeders) + (("ctd",) if _stage_enabled("ctd", config) else ())
    config, src_dirs = _resolve_upstream_dirs(
        "combo",
        config,
        output_root,
        stages,
        "Run `perturb bin` (binned stages) or `perturb run`",
        optional_when_empty=feeders,
    )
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
    parser.add_argument(
        "--p-file-root",
        metavar="DIR",
        default=None,
        help="root directory for .p file discovery",
    )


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
    p_run.add_argument(
        "--hotel-file",
        metavar="FILE",
        help="hotel file (CSV, NetCDF, or .mat) with external telemetry",
    )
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

    # combo
    p_combo = sub.add_parser("combo", help="assemble combo NetCDFs")
    _add_common_args(p_combo)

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
