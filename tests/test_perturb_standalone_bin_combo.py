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
