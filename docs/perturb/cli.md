# Perturb CLI Reference

All commands are available through the `perturb` command:

```
perturb <subcommand> [options]
```

## Subcommands

| Subcommand | Description |
|------------|-------------|
| `perturb init`     | Generate a template YAML configuration file |
| `perturb run`      | Run the full pipeline (trim -> merge -> process -> bin -> combo) |
| `perturb trim`     | Trim corrupt final records from .p files |
| `perturb merge`    | Merge split .p files |
| `perturb profiles` | Extract per-profile NetCDFs |
| `perturb diss`     | Compute epsilon (TKE dissipation) per profile |
| `perturb chi`      | Compute chi (thermal variance dissipation) per profile |
| `perturb ctd`      | Time-bin CTD channels per file |
| `perturb bin`      | Depth/time bin profiles, diss, and chi |
| `perturb combo`    | Assemble combo NetCDFs from binned data |
| `perturb sections` | Auto-generate a plotting `sections.yaml` by splitting casts on time gaps |

## Common Options

Most subcommands share these flags:

| Flag | Description |
|------|-------------|
| `-c`, `--config YAML` | Configuration file (default: none) |
| `-o`, `--output DIR` | Output root directory |
| `-j`, `--jobs N` | Parallel workers (0=auto, 1=serial, default=config or 1) |
| `--stdout` | Also stream log records to stderr (default: log to file only) |
| `--log-level LEVEL` | DEBUG, INFO, WARNING, ERROR (default: INFO) |

> **Note** Every pipeline-running subcommand writes a log file to
> `<output_root>/logs/run_<timestamp>.log`. Console output is silent by
> default — pass `--stdout` to also see records on stderr while the run
> progresses. See [logging.md](logging.md) for the full layout
> (worker, per-stage, per-combo logs).

File-accepting subcommands also take:

| Flag | Description |
|------|-------------|
| `FILE ...` | Positional .p file paths or glob patterns |
| `--p-file-root DIR` | Root directory for .p file discovery |

## `perturb init`

Generate a template YAML configuration file with all defaults and comments.

```bash
perturb init                    # writes config.yaml
perturb init my_config.yaml     # custom filename
perturb init --force config.yaml  # overwrite existing
```

| Flag | Description |
|------|-------------|
| `--force` | Overwrite existing file |

## `perturb run`

Run the full pipeline from raw `.p` files through binning and combo assembly.

```bash
perturb run -o results/ VMP/*.p
perturb run -c config.yaml -o results/ -j 4 VMP/*002*.p
perturb run -o results/ --p-file-root /data/VMP/
```

| Flag | Description |
|------|-------------|
| `-c`, `--config YAML` | Configuration file |
| `-o`, `--output DIR` | Output root directory |
| `-j`, `--jobs N` | Parallel workers (0=auto, 1=serial) |
| `--p-file-root DIR` | Root directory for .p file discovery |
| `--hotel-file FILE` | Hotel data file (external telemetry: speed, pitch, roll, heading, CTD) |
| `--force` | Ignore all caches: re-trim and reprocess every file, and re-bin/re-combine, even when outputs are up to date |
| `FILE ...` | Explicit .p file paths or globs |

## `perturb trim`

Trim corrupt final records from `.p` files. Writes trimmed copies to `{output}/trimmed/`.

```bash
perturb trim -o results/
perturb trim -o results/ --p-file-root /data/VMP/
```

| Flag | Description |
|------|-------------|
| `--p-file-root DIR` | Root directory for .p file discovery |

## `perturb merge`

Merge split `.p` files into single files. Detects mergeable sequences automatically by matching config strings and record sizes.

```bash
perturb merge -o results/
perturb merge -o results/ --p-file-root /data/VMP/
```

| Flag | Description |
|------|-------------|
| `--p-file-root DIR` | Root directory for .p file discovery |

## `perturb profiles`

Extract per-profile NetCDFs. Runs the process stage without trim or merge.

```bash
perturb profiles -o results/ -j 4 VMP/*.p
```

## `perturb diss`

Compute epsilon (TKE dissipation) per profile. Runs the process stage without trim or merge.

```bash
perturb diss -o results/ -j 4 VMP/*.p
```

## `perturb chi`

Compute chi (thermal variance dissipation) per profile. Enables chi processing and runs the process stage.

```bash
perturb chi -o results/ -j 4 VMP/*.p
```

## `perturb ctd`

Time-bin CTD channels per file. Enables CTD processing and runs the process stage.

```bash
perturb ctd -o results/ -j 4 VMP/*.p
```

## `perturb bin`

Depth/time bin profiles, diss, and chi from previously computed output directories.

```bash
perturb bin -c config.yaml -o results/
```

Only the `profiles_NN` / `diss_NN` / `chi_NN` directories whose signature is the
given configuration's own are read, exactly as `perturb run` resolves them.
Directories of other configurations under the same output root are never used.

Give the command what the run that made the directories was given: the same
`-c` and `-o`, and the same `--p-file-root` and `--hotel-file` if the run had
them. Those two rewrite configuration every signature includes
(`files.p_file_root`, `hotel.enable`/`hotel.file`); nothing is read from either
path here.

| Flag | Description |
|------|-------------|
| `--p-file-root DIR` | As given to the `perturb run` that wrote the directories |
| `--hotel-file FILE` | As given to the `perturb run` that wrote the directories |

**Which directories.** The configuration is read two ways:

1. as given, which is what `perturb run` writes;
2. with `files.trim` and `files.merge` forced to false, which is what
   `perturb profiles|diss|chi|ctd` write (both keys are in the signature). If
   the configuration already has both false there is only the first reading.

A reading is usable only if every stage the configuration runs (`profiles`,
`diss`, and `chi` when `chi.enable` is true) has a directory under it. One
reading then serves every stage and names the output directories: the two are
never mixed. If both are usable, the one whose worst match is best is taken,
in this order, and the reading as given wins a tie:

1. the exact signature (this configuration, the current code, this output root
   text);
2. the one directory of this configuration written by the current code under
   another output root text (`-o results/` against `-o results`, or a tree that
   was moved), used with an INFO log line;
3. the one directory of this configuration written by another code version,
   used with a warning. After a code update no directory carries the current
   code's signature, so this is what lets the older directories be binned; the
   output goes to a new `*_binned_NN` for the current code.

Two or more directories of the same configuration with no exact match among
them are ambiguous and count as missing.

If no reading is usable the command prints, once, what each reading found for
each stage and exits with status 1 without writing anything: the lookup comes
before the log file is opened, so not even `logs/` or a missing output root is
created.

**A stage the configuration has disabled.** `perturb chi` forces `chi.enable`
to true whatever the YAML says, so a `chi_NN` directory can exist for a
configuration whose `chi.enable` is false (the default). For such a stage the
directory is looked up with the stage forced on exactly as its own subcommand
forces it, under the reading chosen above. If a directory with exactly that
signature exists it is binned, into the `chi_binned_NN` a configuration with
`chi.enable: true` resolves to, and an INFO log line says it was included
because a matching directory exists. If none exists the stage is skipped
silently. A match by another code version or another output root text does
not count here.

Does not accept `-j` (binning runs serially).

## `perturb combo`

Assemble combo NetCDFs from binned data directories.

```bash
perturb combo -c config.yaml -o results/
```

Reads only the `*_binned_NN` and `ctd_NN` directories of the given
configuration, with the same options, the same two readings, the same
preference and the same refusal as `perturb bin`. A `*_binned_NN` directory
may be missing when the per-profile directory that feeds it exists and holds
no `.nc` (nothing was binned, so there is nothing to combine).

The disabled-stage rule applies to `chi_binned_NN` (when `chi.enable` is
false) and to `ctd_NN` (when `ctd.enable` is false; `perturb ctd` forces it to
true): a directory with exactly the forced signature is combined, with the
INFO log line, and none is skipped silently.

| Flag | Description |
|------|-------------|
| `--p-file-root DIR` | As given to the `perturb run` that wrote the directories |
| `--hotel-file FILE` | As given to the `perturb run` that wrote the directories |

Does not accept `-j` (combo assembly runs serially).

## `perturb sections`

Auto-generate a plotting `sections.yaml` from a completed run's profiles. Casts
usually arrive in station batches separated by transits; this reads the run's
per-profile start times from the `combo` product and starts a new section
wherever the gap between consecutive casts exceeds `--gap`. The emitted file is
the same schema `perturb-plot`/`perturb-diag` consume via `--sections` (see
[plotting.md](plotting.md) for the x-axis methods) and is validated against that
loader before it is written.

```bash
perturb sections -c perturb.yaml                       # preview on stdout (1h gap)
perturb sections -c perturb.yaml -o sections.yaml       # write the file
perturb sections -c perturb.yaml --gap 2h -o sections.yaml   # coarser batching
perturb sections -c perturb.yaml --xaxis signed_distance --units km -o sections.yaml
```

It prints the profile count, resulting section count, and the largest
inter-cast gaps to stderr so `--gap` is easy to tune. The output is a starting
point — edit the windows, rename sections, or change any section's `xaxis`
by hand afterward. Unlike the pipeline subcommands, `-o`/`--output` names a
**file** (not a directory) and there is no `-j`.

| Flag | Description |
|------|-------------|
| `-c`, `--config YAML` | Perturb config; locates the run's combo output (required) |
| `-o`, `--output FILE` | Write the sections YAML here (default: stdout) |
| `--gap DUR` | New section when the inter-cast gap exceeds this (`90m`, `1.5h`, `3600s`, `2d`; default `1h`) |
| `--xaxis METHOD` | x-axis for every section: `time` (default), `latitude`, `longitude`, `signed_distance` |
| `--units U` | Distance units for a spatial `--xaxis` (`m`/`km`/`nm`; default `km`) |
| `--pad SEC` | Pad each section's time window by this many seconds (default 30) |
| `--product P` | Combo product to read per-profile times from (default `combo`) |
| `-f`, `--force` | Overwrite `--output` if it already exists |
