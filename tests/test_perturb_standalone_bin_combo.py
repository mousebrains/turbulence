"""Standalone `perturb bin` / `perturb combo` use the CONFIG's directories.

Issue #284 H7: both subcommands globbed every ``{stage}_NN`` directory under
the output root and processed them all into the one directory the current
config resolves to, the highest NN winning. After "try a setting, go back"
(run A, run B, then `perturb bin -c A`) the products filed under config A held
config B's numbers.
"""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from odas_tpw.perturb import cli
from odas_tpw.perturb import pipeline as pl

# Config B differs from A in one knob that every stage hashes (profiles.P_min),
# so each of B's directories is a new `_NN` beside A's.
_BASE = {
    "chi": {"enable": True},
    "ctd": {"enable": True},
    "binning": {"method": "depth", "width": 1.0, "aggregation": "mean"},
}
_VARIANT = {"A": {}, "B": {"profiles": {"P_min": 2.0}}}
# What each config's per-file stages "computed": different values AND a
# different sample grid.
_VALUE = {"A": 1.0, "B": 7.0}
_N = {"A": 12, "B": 23}


def _dump(cfg: dict) -> str:
    """Two-level mapping -> YAML text (CI carries ruamel.yaml, not PyYAML)."""
    lines = []
    for section, values in cfg.items():
        lines.append(f"{section}:")
        for key, val in values.items():
            text = str(val).lower() if isinstance(val, bool) else str(val)
            lines.append(f"  {key}: {text}")
    return "\n".join(lines) + "\n"


def _config(name: str, root: Path) -> dict:
    cfg = {k: dict(v) for k, v in _BASE.items()}
    for section, values in _VARIANT[name].items():
        cfg.setdefault(section, {}).update(values)
    cfg["files"] = {"output_root": f"'{root.as_posix()}'"}
    return cfg


def _write_yaml(name: str, root: Path, where: Path) -> Path:
    path = where / f"{name}_{root.name}.yaml"
    path.write_text(_dump(_config(name, root)), encoding="utf-8")
    return path


def _loaded(yaml_path: Path) -> dict:
    """The config exactly as the CLI sees it (file + CLI merge)."""
    return cli._load_and_merge(str(yaml_path))


def _fake_per_file_stages(name: str, yaml_path: Path) -> dict[str, Path]:
    """Stand in for the per-file half of `perturb run`: the pipeline's own
    resolver makes the stage directories; synthetic products fill them."""
    dirs = pl._setup_output_dirs(_loaded(yaml_path))
    n, value = _N[name], _VALUE[name]
    t0 = np.datetime64("2025-01-15T00:00:00", "ns")
    for stage in ("profiles", "diss", "chi"):
        for cast in range(2):
            scale = value * (cast + 1)
            xr.Dataset(
                {
                    "depth": (("time",), np.linspace(0.5, 10.5, n)),
                    "epsilonMean": (("time",), np.full(n, scale * 1e-9)),
                    "chiMean": (("time",), np.full(n, scale * 1e-8)),
                    "lat": ((), 15.0),
                    "lon": ((), 145.0),
                    "stime": ((), t0 + np.timedelta64(cast, "h")),
                    "etime": ((), t0 + np.timedelta64(cast * 60 + 5, "m")),
                },
                coords={"time": np.arange(n, dtype=float)},
            ).to_netcdf(dirs[stage] / f"cast_{cast:04d}_prof001.nc")
    xr.Dataset(
        {"T": (("time",), np.full(6, value))},
        coords={"time": t0 + np.arange(6) * np.timedelta64(1, "s")},
    ).to_netcdf(dirs["ctd"] / "cast_0000.nc")
    return dirs


def _dir_for(root: Path, stage: str, cfg: dict) -> Path | None:
    """The stage directory carrying *cfg*'s own signature (independent of the
    CLI's lookup, so the test does not lean on the code under test)."""
    from odas_tpw.perturb import config as C

    section, params, upstream = C.stage_signature(stage, cfg)
    digest = C.compute_hash(section, params, upstream=upstream)
    hits = [p.parent for p in root.glob(f"{stage}_[0-9]*/.params_sha256_{digest}")]
    return hits[0] if hits else None


def _args(yaml_path: Path) -> Namespace:
    return Namespace(config=str(yaml_path), output=None, stdout=False, log_level="WARNING")


def _products(root: Path, yaml_path: Path) -> dict[str, xr.Dataset]:
    """Every binned/combo product filed under the config of *yaml_path*."""
    cfg = _loaded(yaml_path)
    out = {}
    for stage in (
        "profiles_binned", "diss_binned", "chi_binned",
        "combo", "diss_combo", "chi_combo", "ctd_combo",
    ):
        directory = _dir_for(root, stage, cfg)
        assert directory is not None, f"no {stage} directory for this config"
        name = "binned.nc" if stage.endswith("binned") else "combo.nc"
        with xr.open_dataset(directory / name) as ds:
            out[stage] = ds.load()
    return out


def test_bin_and_combo_under_A_ignore_config_B_directories(tmp_path):
    # From-scratch truth: a root that only ever saw config A.
    clean = tmp_path / "clean"
    clean.mkdir()
    a_clean = _write_yaml("A", clean, tmp_path)
    _fake_per_file_stages("A", a_clean)
    cli._cmd_bin(_args(a_clean))
    cli._cmd_combo(_args(a_clean))
    truth = _products(clean, a_clean)

    # A root that saw A, then B (B owns the higher NN), then bin/combo of A.
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    a_mixed = _write_yaml("A", mixed, tmp_path)
    b_mixed = _write_yaml("B", mixed, tmp_path)
    dirs_a = _fake_per_file_stages("A", a_mixed)
    dirs_b = _fake_per_file_stages("B", b_mixed)
    for stage in ("profiles", "diss", "chi", "ctd"):
        assert dirs_a[stage].name == f"{stage}_00" and dirs_b[stage].name == f"{stage}_01"
    cli._cmd_bin(_args(b_mixed))
    cli._cmd_combo(_args(b_mixed))
    cli._cmd_bin(_args(a_mixed))
    cli._cmd_combo(_args(a_mixed))

    got = _products(mixed, a_mixed)
    for stage, want in truth.items():
        have = got[stage]
        assert set(have.data_vars) == set(want.data_vars), stage
        for var in want.data_vars:
            np.testing.assert_array_equal(
                have[var].values, want[var].values, err_msg=f"{stage}:{var}"
            )
    # ... and B's products are B's, in their own directories.
    b = _products(mixed, b_mixed)
    assert float(np.nanmax(b["diss_combo"]["epsilonMean"])) == pytest.approx(14e-9)
    assert float(np.nanmax(got["diss_combo"]["epsilonMean"])) == pytest.approx(2e-9)


@pytest.mark.parametrize("command", ["bin", "combo"])
def test_refuses_when_the_config_has_no_upstream_directory(tmp_path, capsys, command):
    """Only config B has run; `perturb bin|combo -c A` must name the missing
    stage and write nothing, never fall back to B's directories."""
    root = tmp_path / "out"
    root.mkdir()
    a = _write_yaml("A", root, tmp_path)
    b = _write_yaml("B", root, tmp_path)
    _fake_per_file_stages("B", b)
    cli._cmd_bin(_args(b))
    before = sorted(p.name for p in root.iterdir())

    func = cli._cmd_bin if command == "bin" else cli._cmd_combo
    with pytest.raises(SystemExit) as exc:
        func(_args(a))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    missing = "diss" if command == "bin" else "diss_binned"
    assert f"  {missing}: holds {missing}_00" in err
    assert "none with this configuration's signature" in err
    assert sorted(p.name for p in root.iterdir() if p.name != "logs") == [
        n for n in before if n != "logs"
    ]


def test_directories_of_a_per_stage_subcommand_are_found(tmp_path):
    """`perturb profiles|diss|chi|ctd` force files.trim/merge false, which is
    hashed; `perturb bin -c config.yaml` (the documented sequence) must still
    find what they wrote."""
    root = tmp_path / "out"
    root.mkdir()
    path = _write_yaml("A", root, tmp_path)
    cfg = _loaded(path)
    cfg.setdefault("files", {}).update({"trim": False, "merge": False})
    dirs = pl._setup_output_dirs(cfg)
    xr.Dataset(
        {"depth": (("time",), np.arange(1.0, 6.0)), "T": (("time",), np.ones(5))},
        coords={"time": np.arange(5.0)},
    ).to_netcdf(dirs["profiles"] / "cast_0000_prof001.nc")

    cli._cmd_bin(_args(path))
    binned = _dir_for(root, "profiles_binned", cfg)
    assert binned is not None and (binned / "binned.nc").exists()


def test_standalone_bin_routes_altitude_to_height_above_seabed(tmp_path):
    """`binning.method: altitude` took the TIME branch for profiles here."""
    import gsw

    root = tmp_path / "out"
    root.mkdir()
    cfg = _config("A", root)
    cfg["binning"] = {"method": "altitude", "width": 0.5}
    cfg["chi"] = {"enable": False}
    path = tmp_path / "alt.yaml"
    path.write_text(_dump(cfg), encoding="utf-8")
    dirs = pl._setup_output_dirs(_loaded(path))
    heights = np.array([0.25, 0.75, 1.25, 2.25])
    ds = xr.Dataset(
        {
            "P": (("time",), gsw.p_from_z(-(50.0 - heights), 15.0)),
            "T": (("time",), heights),
            "lat": ((), 15.0),
            "bottom_depth": ((), float(gsw.p_from_z(-50.0, 15.0)), {"units": "dbar"}),
        },
        coords={"time": np.arange(4.0)},
    )
    ds.to_netcdf(dirs["profiles"] / "cast_0000_prof001.nc")

    cli._cmd_bin(_args(path))
    binned = _dir_for(root, "profiles_binned", _loaded(path))
    with xr.open_dataset(binned / "binned.nc") as out:
        assert out["bin"].attrs["coordinate_kind"] == "altitude"
        t = out["T"].values[:, 0]
        ok = np.isfinite(t)
        np.testing.assert_allclose(out["bin"].values[ok], t[ok], atol=1e-6)
        assert ok.sum() == 4


def test_directory_of_the_same_config_from_another_code_version_is_used(
    tmp_path, monkeypatch, caplog
):
    """Every code update changes the signature's `_engine`. The one directory
    carrying this configuration under an older engine is still this
    configuration's data: use it, say so, and file the result under the
    current engine. Two such directories are ambiguous: refuse."""
    import logging

    from odas_tpw.perturb import config as C

    root = tmp_path / "out"
    root.mkdir()
    path = _write_yaml("A", root, tmp_path)
    other = _write_yaml("B", root, tmp_path)

    def per_file(engine: str, value: float, yaml_path: Path = path) -> dict[str, Path]:
        monkeypatch.setenv(C._ENGINE_OVERRIDE_ENV, engine)
        C.engine_fingerprint.cache_clear()
        dirs = pl._setup_output_dirs(_loaded(yaml_path))
        for stage in ("profiles", "diss", "chi"):
            xr.Dataset(
                {"depth": (("time",), np.arange(1.0, 6.0)), "T": (("time",), np.full(5, value))},
                coords={"time": np.arange(5.0)},
            ).to_netcdf(dirs[stage] / "cast_0000_prof001.nc")
        return dirs

    try:
        old = per_file("engine-old", 1.0)
        per_file("engine-old", 9.0, other)  # another config, higher NN
        monkeypatch.setenv(C._ENGINE_OVERRIDE_ENV, "engine-new")
        C.engine_fingerprint.cache_clear()
        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.cli"):
            cli._cmd_bin(_args(path))
        assert f"{old['diss']} was written by another code version" in caplog.text
        binned = _dir_for(root, "diss_binned", _loaded(path))
        with xr.open_dataset(binned / "binned.nc") as ds:
            assert float(np.nanmax(ds["T"])) == 1.0

        per_file("engine-older", 5.0)  # a second directory of the same config
        monkeypatch.setenv(C._ENGINE_OVERRIDE_ENV, "engine-new")
        C.engine_fingerprint.cache_clear()
        with pytest.raises(SystemExit):
            cli._cmd_bin(_args(path))
    finally:
        monkeypatch.delenv(C._ENGINE_OVERRIDE_ENV, raising=False)
        C.engine_fingerprint.cache_clear()


# ---------------------------------------------------------------------------
# Review of #284 H7: which reading, which options, which optional stages
# ---------------------------------------------------------------------------


def _yaml(root: Path, where: Path, name: str, **sections: dict) -> Path:
    """Config A with whole sections replaced, written as *name*.yaml."""
    cfg = _config("A", root)
    cfg.update(sections)
    path = where / f"{name}_{root.name}.yaml"
    path.write_text(_dump(cfg), encoding="utf-8")
    return path


def _standalone(cfg: dict, **forced: dict) -> dict:
    """*cfg* as `perturb profiles|diss|chi|ctd` see it (written out here, not
    taken from the CLI, so the tests do not lean on the code under test)."""
    cfg.setdefault("files", {}).update({"trim": False, "merge": False})
    for section, values in forced.items():
        cfg.setdefault(section, {}).update(values)
    return cfg


def _fill(dirs: dict[str, Path], value: float) -> None:
    """One synthetic product in every per-file directory of *dirs*."""
    t0 = np.datetime64("2025-01-15T00:00:00", "ns")
    for stage in ("profiles", "diss", "chi"):
        if stage in dirs:
            xr.Dataset(
                {
                    "depth": (("time",), np.arange(1.0, 6.0)),
                    "T": (("time",), np.full(5, value)),
                    "lat": ((), 15.0),
                    "lon": ((), 145.0),
                    "stime": ((), t0),
                    "etime": ((), t0 + np.timedelta64(5, "m")),
                },
                coords={"time": np.arange(5.0)},
            ).to_netcdf(dirs[stage] / "cast_0000_prof001.nc")
    if "ctd" in dirs:
        xr.Dataset(
            {"T": (("time",), np.full(6, value))},
            coords={"time": t0 + np.arange(6) * np.timedelta64(1, "s")},
        ).to_netcdf(dirs["ctd"] / "cast_0000.nc")


def _binned_value(root: Path, stage: str, cfg: dict) -> float | None:
    directory = _dir_for(root, stage, cfg)
    if directory is None or not (directory / "binned.nc").exists():
        return None
    with xr.open_dataset(directory / "binned.nc") as ds:
        return float(np.nanmax(ds["T"]))


def _names(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir())


def _info_args(yaml_path: Path) -> Namespace:
    return Namespace(config=str(yaml_path), output=None, stdout=False, log_level="INFO")


@pytest.fixture
def engine(monkeypatch):
    """Set the code fingerprint the signatures carry; restored afterwards."""
    from odas_tpw.perturb import config as C

    def _set(name: str) -> None:
        monkeypatch.setenv(C._ENGINE_OVERRIDE_ENV, name)
        C.engine_fingerprint.cache_clear()

    yield _set
    monkeypatch.delenv(C._ENGINE_OVERRIDE_ENV, raising=False)
    C.engine_fingerprint.cache_clear()


def test_partial_set_as_given_does_not_shadow_a_complete_standalone_set(tmp_path):
    """`perturb run` with chi off, then chi enabled in the YAML and
    `perturb chi`: the configuration as given finds profiles and diss (the
    run's) but no chi; with trim/merge false it finds all three. The complete
    reading is the one to use, for every stage."""
    root = tmp_path / "out"
    root.mkdir()
    off = _yaml(root, tmp_path, "off", chi={"enable": False})
    on = _yaml(root, tmp_path, "on", chi={"enable": True})
    _fill(pl._setup_output_dirs(_loaded(off)), 1.0)  # perturb run, chi off
    standalone = _standalone(_loaded(on))
    dirs = pl._setup_output_dirs(standalone)  # perturb chi -c on.yaml
    _fill(dirs, 9.0)
    assert dirs["profiles"].name == "profiles_01" and dirs["chi"].name == "chi_00"

    cli._cmd_bin(_args(on))
    for stage in ("profiles_binned", "diss_binned", "chi_binned"):
        assert _binned_value(root, stage, standalone) == 9.0, stage
    # ... and nothing was filed under the reading that was not used.
    assert _dir_for(root, "profiles_binned", _loaded(on)) is None


def test_current_code_set_outranks_another_code_versions_set(tmp_path, engine, caplog):
    """An old-code `perturb run` set (found as given, by the fallback) must
    not be preferred to a current-code `perturb profiles|diss|chi` set (found
    exactly, with trim/merge false)."""
    import logging

    root = tmp_path / "out"
    root.mkdir()
    path = _write_yaml("A", root, tmp_path)
    engine("engine-old")
    _fill(pl._setup_output_dirs(_loaded(path)), 1.0)
    engine("engine-new")
    standalone = _standalone(_loaded(path))
    _fill(pl._setup_output_dirs(standalone), 9.0)

    with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.cli"):
        cli._cmd_bin(_args(path))
    assert _binned_value(root, "diss_binned", standalone) == 9.0
    assert _dir_for(root, "diss_binned", _loaded(path)) is None
    assert "another code version" not in caplog.text


def test_refusal_lists_what_each_reading_found_once_and_writes_nothing(
    tmp_path, capsys, caplog
):
    """Neither reading is complete: say what each found, once, on stderr, and
    leave the output root exactly as it was (no logs/ either)."""
    import logging

    root = tmp_path / "out"
    root.mkdir()
    path = _write_yaml("A", root, tmp_path)
    as_given = pl._setup_output_dirs(_loaded(path))
    for stage in ("diss", "chi"):  # as given: profiles only
        (as_given[stage] / next(as_given[stage].glob(".params_sha256_*")).name).unlink()
        as_given[stage].rmdir()
    standalone = pl._setup_output_dirs(_standalone(_loaded(path)))
    standalone["profiles"].joinpath(
        next(standalone["profiles"].glob(".params_sha256_*")).name
    ).unlink()
    standalone["profiles"].rmdir()  # trim/merge false: diss and chi only
    before = _names(root)
    assert "logs" not in before

    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as exc:
        cli._cmd_bin(_args(path))
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert err.count("Error: perturb bin") == 1
    given, _, forced = err.partition("configuration with files.trim/merge false")
    assert "configuration as given" in given
    assert "    profiles: profiles_00\n" in given
    assert "    diss: holds diss_00, none with this configuration's signature" in given
    assert "    profiles: holds profiles_00, none with" in forced
    assert "    diss: diss_00\n" in forced and "    chi: chi_00\n" in forced
    assert not [r for r in caplog.records if r.name.startswith("odas_tpw")]
    assert _names(root) == before

    # A root that does not exist is not created by the refusal.
    gone = tmp_path / "never"
    with pytest.raises(SystemExit):
        cli._cmd_combo(_args(_write_yaml("A", gone, tmp_path)))
    assert not gone.exists()


@pytest.mark.parametrize(
    "option, value",
    [("--p-file-root", "/data/elsewhere"), ("--hotel-file", "/data/hotel.nc")],
)
def test_bin_and_combo_take_the_run_options_that_are_hashed(tmp_path, option, value):
    """`perturb run --p-file-root X` / `--hotel-file F` rewrite hashed config;
    `perturb bin|combo` given the same option find that run's directories."""
    root = tmp_path / "out"
    root.mkdir()
    path = _yaml(root, tmp_path, "opt", hotel={"max_gap": 10})
    cfg = _loaded(path)
    if option == "--p-file-root":
        cfg.setdefault("files", {})["p_file_root"] = value
    else:
        cfg.setdefault("hotel", {}).update({"enable": True, "file": value})
    dirs = pl._setup_output_dirs(cfg)  # what `perturb run <option> <value>` made
    _fill(dirs, 3.0)

    common = ["-c", str(path), "--log-level", "WARNING"]
    with pytest.raises(SystemExit):  # without the option: another configuration
        cli.main(["bin", *common])
    cli.main(["bin", *common, option, value])
    assert _binned_value(root, "diss_binned", cfg) == 3.0
    with pytest.raises(SystemExit):
        cli.main(["combo", *common])
    cli.main(["combo", *common, option, value])
    for stage in ("combo", "diss_combo", "chi_combo", "ctd_combo"):
        directory = _dir_for(root, stage, cfg)
        assert directory is not None and (directory / "combo.nc").exists(), stage


def test_run_bin_and_combo_apply_the_hashed_options_with_one_function():
    """One function, so `bin`/`combo` cannot drift from `run`."""
    args = Namespace(p_file_root="/p", output="/o", hotel_file="/h.nc")
    cfg: dict = {}
    cli._apply_run_overrides(args, cfg)
    assert cfg == {
        "files": {"p_file_root": "/p", "output_root": "/o"},
        "hotel": {"enable": True, "file": "/h.nc"},
    }
    import inspect

    for func in (cli._cmd_run, cli._cmd_bin, cli._cmd_combo):
        assert "_apply_run_overrides(args, config)" in inspect.getsource(func)


@pytest.mark.parametrize("stage", ["chi", "ctd"])
def test_directory_of_a_disabled_stage_made_by_its_subcommand_is_included(
    tmp_path, caplog, stage
):
    """`perturb chi` / `perturb ctd` force their stage on whatever the YAML
    says. With the stage disabled in the YAML, `perturb bin|combo` look for the
    directory under the same forcing and include it when it is there."""
    import logging

    root = tmp_path / "out"
    root.mkdir()
    path = _yaml(root, tmp_path, "off", chi={"enable": False}, ctd={"enable": False})
    forced = _standalone(_loaded(path), **{stage: {"enable": True}})
    dirs = pl._setup_output_dirs(forced)  # perturb <stage> -c off.yaml
    assert stage in dirs
    _fill(dirs, 4.0)

    with caplog.at_level(logging.INFO, logger="odas_tpw.perturb.cli"):
        cli._cmd_bin(_info_args(path))
        cli._cmd_combo(_info_args(path))
    combo = _dir_for(root, f"{stage}_combo", forced)
    assert combo is not None and (combo / "combo.nc").exists()
    if stage == "chi":
        assert _binned_value(root, "chi_binned", forced) == 4.0
    included = [
        r.getMessage() for r in caplog.records
        if f"{stage}.enable false" in r.getMessage()
    ]
    # bin + combo for chi; combo alone reads ctd.
    assert len(included) == (2 if stage == "chi" else 1)
    assert all(r.levelno == logging.INFO for r in caplog.records if "enable false" in r.message)
    assert "is included although" in included[0] and f"{stage}_00" in included[0]
    other = "ctd" if stage == "chi" else "chi"
    assert not list(root.glob(f"{other}_combo_*"))


def test_disabled_stage_without_a_matching_directory_is_skipped_silently(
    tmp_path, caplog, capsys
):
    """A chi directory of ANOTHER configuration is not a matching directory."""
    import logging

    root = tmp_path / "out"
    root.mkdir()
    path = _yaml(root, tmp_path, "off", chi={"enable": False})
    _fill(pl._setup_output_dirs(_loaded(path)), 1.0)  # perturb run, chi off
    other = _write_yaml("B", root, tmp_path)  # config B, chi on
    _fill(pl._setup_output_dirs(_loaded(other)), 7.0)
    assert list(root.glob("chi_[0-9]*"))

    with caplog.at_level(logging.INFO, logger="odas_tpw.perturb.cli"):
        cli._cmd_bin(_info_args(path))
        cli._cmd_combo(_info_args(path))
    assert not list(root.glob("chi_binned_*")) and not list(root.glob("chi_combo_*"))
    assert "enable false" not in caplog.text
    assert "chi" not in capsys.readouterr().err


def test_other_code_version_warning_is_once_per_directory(tmp_path, engine, caplog):
    """`perturb combo` with nothing binned looks the per-file directories up
    again as feeders, and each lookup used to repeat the warning. A directory
    that is only consulted is not warned about; one that is read is, once."""
    import logging

    root = tmp_path / "out"
    root.mkdir()
    path = _yaml(root, tmp_path, "noctd", ctd={"enable": False})
    engine("engine-old")
    dirs = pl._setup_output_dirs(_loaded(path))  # profiles/diss/chi, no .nc yet
    engine("engine-new")

    def warned() -> list[str]:
        return [
            r.getMessage().split(" was written by another code version")[0]
            for r in caplog.records
            if "another code version" in r.getMessage()
        ]

    with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.cli"):
        cli._cmd_combo(_args(path))
        assert warned() == []
        _fill(dirs, 1.0)
        cli._cmd_bin(_args(path))
    assert sorted(warned()) == sorted(str(dirs[s]) for s in ("profiles", "diss", "chi"))


def test_another_spelling_of_the_output_root_is_not_called_another_code_version(
    tmp_path, caplog
):
    """`-o root/` then `-o root`: the root text is hashed verbatim, so the
    signatures differ, but the code is the same and the message must say so."""
    import logging

    from odas_tpw.perturb import config as C

    root = tmp_path / "out"
    root.mkdir()
    path = _write_yaml("A", root, tmp_path)
    slashed = _loaded(path)
    slashed["files"]["output_root"] = f"{root}/"
    dirs = pl._setup_output_dirs(slashed)
    _fill(dirs, 2.0)
    # Why the root is not normalized before hashing instead: that would change
    # every signature already on disk (the default root is "results/").
    plain = _loaded(path)
    sig = [C.compute_hash(s, p, upstream=u)
           for s, p, u in (C.stage_signature("profiles", c) for c in (slashed, plain))]
    assert sig[0] != sig[1]

    with caplog.at_level(logging.INFO, logger="odas_tpw.perturb.cli"):
        cli._cmd_bin(_info_args(path))
    assert _binned_value(root, "diss_binned", plain) == 2.0
    assert "another code version" not in caplog.text
    assert f"{dirs['diss']} was written by the current code" in caplog.text
    assert "another output root path" in caplog.text
