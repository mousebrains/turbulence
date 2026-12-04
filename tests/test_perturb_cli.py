# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Tests for perturb.cli — subcommand argument parsing and init."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from odas_tpw.perturb.cli import _load_and_merge, build_parser, main


def _stage_dirs_for(output_root, config_path=None, stages=()):
    """The directories `perturb run -c config_path -o output_root` resolves.

    Standalone `perturb bin` / `perturb combo` read only the directories whose
    signature is the config's own (issue #284 H7), so a test can no longer
    hand-make an unsigned ``profiles_00``: the pipeline's resolver makes the
    per-file stage directories here, and *stages* adds binned ones.
    """
    from odas_tpw.perturb import config as C
    from odas_tpw.perturb.pipeline import _setup_output_dirs

    config = _load_and_merge(None if config_path is None else str(config_path))
    config.setdefault("files", {})["output_root"] = str(output_root)
    dirs = _setup_output_dirs(config)
    for stage in stages:
        section, params, upstream = C.stage_signature(stage, config)
        dirs[stage] = C.resolve_output_dir(
            output_root, stage, section, params, upstream=upstream
        )
    return dirs


class TestBuildParser:
    def test_all_subcommands_exist(self):
        parser = build_parser()
        # Parser should have all expected subcommands
        # Parse each one to verify it's registered
        expected = [
            "init",
            "run",
            "trim",
            "merge",
            "profiles",
            "diss",
            "chi",
            "ctd",
            "bin",
            "combo",
        ]
        for cmd in expected:
            args = parser.parse_args([cmd])
            assert args.command == cmd

    def test_init_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["init"])
        assert args.path == "config.yaml"
        assert args.force is False

    def test_init_custom_path(self):
        parser = build_parser()
        args = parser.parse_args(["init", "my_config.yaml"])
        assert args.path == "my_config.yaml"

    def test_init_force(self):
        parser = build_parser()
        args = parser.parse_args(["init", "--force"])
        assert args.force is True

    def test_run_common_args(self):
        parser = build_parser()
        args = parser.parse_args(["run", "-c", "config.yaml", "-o", "out/", "-j", "4"])
        assert args.config == "config.yaml"
        assert args.output == "out/"
        assert args.jobs == 4

    def test_run_file_args(self):
        parser = build_parser()
        args = parser.parse_args(["run", "VMP/*.p"])
        assert args.files == ["VMP/*.p"]

    def test_bin_has_no_jobs(self):
        parser = build_parser()
        args = parser.parse_args(["bin", "-c", "config.yaml"])
        assert args.config == "config.yaml"
        assert not hasattr(args, "jobs")

    def test_combo_has_no_jobs(self):
        parser = build_parser()
        args = parser.parse_args(["combo", "-o", "out/"])
        assert args.output == "out/"
        assert not hasattr(args, "jobs")

    def test_no_command_exits_zero(self):
        with pytest.raises(SystemExit) as exc_info:
            main([])
        assert exc_info.value.code == 0


class TestCmdInit:
    def test_creates_template(self, tmp_path):
        out = tmp_path / "test_config.yaml"
        main(["init", str(out)])
        assert out.exists()
        content = out.read_text()
        # Should contain all 13 sections
        for section in [
            "files:",
            "gps:",
            "profiles:",
            "fp07:",
            "ct:",
            "bottom:",
            "top_trim:",
            "epsilon:",
            "chi:",
            "ctd:",
            "binning:",
            "netcdf:",
            "parallel:",
        ]:
            assert section in content

    def test_refuses_overwrite(self, tmp_path):
        out = tmp_path / "exists.yaml"
        out.write_text("existing")
        with pytest.raises(SystemExit):
            main(["init", str(out)])

    def test_force_overwrites(self, tmp_path):
        out = tmp_path / "exists.yaml"
        out.write_text("existing")
        main(["init", str(out), "--force"])
        assert "files:" in out.read_text()


class TestLoadAndMerge:
    def test_none_returns_empty(self):
        assert _load_and_merge(None) == {}

    def test_loads_config(self, tmp_path):
        cfg = tmp_path / "test.yaml"
        cfg.write_text("files:\n  p_file_root: myroot/\n")
        result = _load_and_merge(str(cfg))
        assert result["files"]["p_file_root"] == "myroot/"


class TestCmdRun:
    def test_no_files_exits(self):
        """Explicit glob that matches nothing should exit with error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["run", "/nonexistent_dir_xyz/*.p"])
        assert exc_info.value.code == 1

    def test_config_overrides(self, tmp_path):
        """CLI --output and --p-file-root override config values."""
        cfg = tmp_path / "test.yaml"
        cfg.write_text("files:\n  p_file_root: original/\n")
        with patch("odas_tpw.perturb.pipeline.run_pipeline") as mock_rp:
            main(["run", "-c", str(cfg), "-o", "myout/", "--p-file-root", "myroot/"])
        called_config = mock_rp.call_args[0][0]
        assert called_config["files"]["output_root"] == "myout/"
        assert called_config["files"]["p_file_root"] == "myroot/"


class TestCmdTrim:
    def test_dispatches(self, tmp_path):
        """Verify trim subcommand dispatches to run_trim."""
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("files:\n  p_file_root: VMP/\n")
        with patch("odas_tpw.perturb.pipeline.run_trim", return_value=[]) as mock_rt:
            main(["trim", "-c", str(cfg)])
        mock_rt.assert_called_once()


class TestCmdMerge:
    def test_dispatches(self, tmp_path):
        """Verify merge subcommand dispatches to run_merge."""
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("files:\n  p_file_root: VMP/\n")
        with patch("odas_tpw.perturb.pipeline.run_merge", return_value=[]) as mock_rm:
            main(["merge", "-c", str(cfg)])
        mock_rm.assert_called_once()


class TestCmdBin:
    def test_empty_dirs(self, tmp_path, capsys):
        """With the config's stage dirs present but empty, bin should print
        the completion message and not crash."""
        _stage_dirs_for(tmp_path)
        main(["bin", "-o", str(tmp_path)])
        captured = capsys.readouterr()
        assert "Binning complete." in captured.out

    def test_no_upstream_dirs_is_refused(self, tmp_path, capsys):
        """No per-profile directory for this config: name the missing stages
        and exit 1 (issue #284 H7; it printed "Binning complete." before)."""
        with pytest.raises(SystemExit) as exc:
            main(["bin", "-o", str(tmp_path)])
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert "profiles: no profiles_NN directory at all" in err
        assert "diss: no diss_NN directory at all" in err

    def test_bin_writes_signatures_with_full_upstream_chain(self, tmp_path):
        """`perturb bin` with populated upstream dirs writes binned dirs whose
        ``.params_sha256_*`` includes the full upstream chain — covers the
        three ``_upstream_for(...)`` call sites in ``_cmd_bin`` (profiles,
        diss, chi)."""
        import json

        import numpy as np
        import xarray as xr

        # chi is off by default, and bin only reads the stages the config runs.
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("chi:\n  enable: true\n", encoding="utf-8")
        dirs = _stage_dirs_for(tmp_path, cfg)

        # Build a minimal profile NetCDF the binner will accept.
        prof = dirs["profiles"]
        depth = np.linspace(1.0, 5.0, 5)
        prof_ds = xr.Dataset(
            {
                "depth": (["time"], depth),
                "T1": (["time"], np.ones(5)),
                "lat": ((), 10.0),
                "lon": ((), 100.0),
                "stime": ((), 0.0),
                "etime": ((), 5.0),
            },
        )
        prof_ds.to_netcdf(prof / "p001.nc")

        # Diss profile: bin_diss expects 1-D epsilonMean(depth) per profile NC.
        diss = dirs["diss"]
        diss_ds = xr.Dataset(
            {
                "depth": (["time"], depth),
                "epsilonMean": (["time"], np.full(5, 1e-9)),
                "lat": ((), 10.0),
                "lon": ((), 100.0),
                "stime": ((), 0.0),
                "etime": ((), 5.0),
            },
        )
        diss_ds.to_netcdf(diss / "p001.nc")

        # Chi profile: bin_chi expects 1-D chi/kB per depth.
        chi = dirs["chi"]
        chi_ds = xr.Dataset(
            {
                "depth": (["time"], depth),
                "chi_1": (["time"], np.full(5, 1e-9)),
                "kB_1": (["time"], np.full(5, 100.0)),
                "lat": ((), 10.0),
                "lon": ((), 100.0),
                "stime": ((), 0.0),
                "etime": ((), 5.0),
            },
        )
        chi_ds.to_netcdf(chi / "p001.nc")

        main(["bin", "-c", str(cfg), "-o", str(tmp_path)])

        for sub, must_contain in (
            ("profiles_binned_00", {"binning", "profiles"}),
            ("diss_binned_00", {"binning", "epsilon", "profiles"}),
            ("chi_binned_00", {"binning", "chi", "epsilon", "profiles"}),
        ):
            sigs = list((tmp_path / sub).glob(".params_sha256_*"))
            assert len(sigs) == 1, f"{sub} should have a signature"
            body = json.loads(sigs[0].read_text())
            assert must_contain.issubset(body.keys()), (
                f"{sub} missing sections: {must_contain - body.keys()}"
            )


class TestCmdCombo:
    def test_empty_dirs(self, tmp_path, capsys):
        """With the config's stage dirs present but empty (nothing to bin, so
        no binned dirs), combo should print the completion message and not crash."""
        _stage_dirs_for(tmp_path)
        main(["combo", "-o", str(tmp_path)])
        captured = capsys.readouterr()
        assert "Combo assembly complete." in captured.out

    def test_no_upstream_dirs_is_refused(self, tmp_path, capsys):
        """No binned/ctd directory for this config: name them and exit 1
        (issue #284 H7; it printed "Combo assembly complete." before)."""
        with pytest.raises(SystemExit) as exc:
            main(["combo", "-o", str(tmp_path)])
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert "diss_binned: no diss_binned_NN directory at all" in err
        assert "ctd: no ctd_NN directory at all" in err

    def test_combo_writes_signature_for_each_combo_dir(self, tmp_path):
        """`perturb combo` writes a `.params_sha256_*` file in each combo dir
        it produces — covers all four write_signature branches in
        ``_cmd_combo`` (combo / diss_combo / chi_combo / ctd_combo)."""
        import numpy as np
        import xarray as xr

        # Create one populated upstream binned dir for each of the four
        # combo flavors; the schema is loose enough that combo will accept
        # any 2-D var with bin/profile dims.
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("chi:\n  enable: true\n", encoding="utf-8")
        dirs = _stage_dirs_for(
            tmp_path, cfg, ("profiles_binned", "diss_binned", "chi_binned")
        )
        for sub in ("profiles_binned", "diss_binned", "chi_binned"):
            d = dirs[sub]
            ds = xr.Dataset(
                {"depth": (["bin", "profile"], np.ones((3, 1)))},
                coords={"bin": np.arange(3.0), "profile": np.arange(1)},
            )
            ds.to_netcdf(d / "binned.nc")

        ctd = dirs["ctd"]
        ds = xr.Dataset(
            {"JAC_T": (["time"], np.arange(5.0))},
            coords={"time": np.arange(5.0)},
        )
        ds.to_netcdf(ctd / "file.nc")

        main(["combo", "-c", str(cfg), "-o", str(tmp_path)])

        for combo_name in ("combo", "diss_combo", "chi_combo", "ctd_combo"):
            dirs = sorted(tmp_path.glob(f"{combo_name}_[0-9][0-9]"))
            assert len(dirs) == 1, f"exactly one versioned {combo_name}_NN expected"
            sigs = list(dirs[0].glob(".params_sha256_*"))
            assert len(sigs) == 1, f"{combo_name} should have exactly one signature file"

    def test_combo_follows_binning_method_time(self, tmp_path):
        """When ``binning.method=time`` is set in the config, ``perturb
        combo`` must glue the diss/chi/profile combos lengthwise (CF
        ``featureType=trajectory``) — the layout for moored/AUV runs.

        Sanity-check against the depth default which produces ``profile``."""
        import numpy as np
        import xarray as xr

        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("binning:\n  method: time\n", encoding="utf-8")
        prof_dir = _stage_dirs_for(tmp_path, cfg, ("profiles_binned",))["profiles_binned"]
        for i, t0 in enumerate([0.0, 10.0]):
            ds = xr.Dataset(
                {"T": (["time"], np.arange(5.0))},
                coords={"time": t0 + np.arange(5.0)},
            )
            ds.to_netcdf(prof_dir / f"f{i}.nc")

        # The CI environment doesn't carry PyYAML — and ``perturb`` parses
        # configs with ruamel.yaml — so write the config as a plain text
        # YAML literal instead of pulling in a serializer.
        main(["combo", "-c", str(cfg), "-o", str(tmp_path)])

        combo_dir = sorted(tmp_path.glob("combo_[0-9][0-9]"))[-1]
        combo = xr.open_dataset(combo_dir / "combo.nc")
        assert combo.attrs["featureType"] == "trajectory"
        assert combo.sizes["time"] == 10
        combo.close()


class TestCmdProfiles:
    def test_dispatches(self):
        """profiles subcommand dispatches to run_pipeline with trim/merge disabled."""
        with patch("odas_tpw.perturb.pipeline.run_pipeline") as mock_rp:
            main(["profiles", "/nonexistent_xyz/*.p"])
        called_config = mock_rp.call_args[0][0]
        assert called_config["files"]["trim"] is False
        assert called_config["files"]["merge"] is False


class TestCmdDiss:
    def test_dispatches(self):
        """diss subcommand dispatches to run_pipeline."""
        with patch("odas_tpw.perturb.pipeline.run_pipeline") as mock_rp:
            main(["diss", "/nonexistent_xyz/*.p"])
        mock_rp.assert_called_once()


class TestCmdChi:
    def test_dispatches(self):
        """chi subcommand enables chi.enable=True in config."""
        with patch("odas_tpw.perturb.pipeline.run_pipeline") as mock_rp:
            main(["chi", "/nonexistent_xyz/*.p"])
        called_config = mock_rp.call_args[0][0]
        assert called_config["chi"]["enable"] is True


class TestCmdCtd:
    def test_dispatches(self):
        """ctd subcommand enables ctd.enable=True in config."""
        with patch("odas_tpw.perturb.pipeline.run_pipeline") as mock_rp:
            main(["ctd", "/nonexistent_xyz/*.p"])
        called_config = mock_rp.call_args[0][0]
        assert called_config["ctd"]["enable"] is True


def test_trim_passes_its_positional_files_through(monkeypatch, tmp_path):
    """`perturb trim -c cfg one/file.p` must trim THAT file.

    The parser advertises `FILE ...` for trim exactly as for run, but the
    handler called run_trim(config, jobs=jobs) and dropped them -- so the
    command silently operated on the whole configured root instead.
    """
    from odas_tpw.perturb import cli

    target = tmp_path / "AIOP2_SL685_0100.p"
    target.write_bytes(b"x")
    seen = {}

    def _fake_run_trim(config, p_files=None, *, jobs=1, errors=None):
        seen["p_files"] = p_files
        return []

    monkeypatch.setattr("odas_tpw.perturb.pipeline.run_trim", _fake_run_trim)
    monkeypatch.setattr(cli, "_load_and_merge", lambda _c: {"files": {}, "parallel": {}})
    monkeypatch.setattr(cli, "_install_logging", lambda *a, **k: tmp_path / "log")

    args = argparse.Namespace(
        config=None, p_file_root=None, output=None, jobs=1,
        files=[str(target)], stdout=False, log_level="INFO",
    )
    cli._cmd_trim(args)
    assert seen["p_files"] == [target]


def test_cli_module_is_runnable_with_dash_m():
    """`python -m odas_tpw.perturb.cli` imported the module and exited 0 with
    no output, which reads exactly like "it ran and found nothing"."""
    source = (
        Path(cli_module_path := __import__(
            "odas_tpw.perturb.cli", fromlist=["x"]
        ).__file__)
    ).read_text()
    assert '__name__ == "__main__"' in source, cli_module_path
