"""mr-clocksync paths added by #284 M21 that the main suite does not reach.

``solve`` on a current cache goes on to solve and write the CSV; a cache entry
that cannot be read is refused as "unreadable"; and the config validator's
mapping checks.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_clocksync import FS, synthetic_sea, tide


def _cache_entry(path, t0, p, version):
    with open(path, "wb") as fh:
        np.savez_compressed(fh, version=version, t0=t0, fs=FS, rate=FS, channel="P",
                            p=p.astype(np.float32), mtime=0.0, source=f"{path.stem}.p")


def _config(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "reference:\n  file: ref.nc\n"
        "targets:\n  - {name: MR, glob: 'a/*.p'}\n"
        "cache: cache\noutput: out\n"
        "analysis:\n  max_lag: 60.0\n  window: 600.0\n",
        encoding="utf-8",
    )
    return cfg


def test_solve_on_a_current_cache_solves(tmp_path, capsys):
    """Every entry on CACHE_VERSION: nothing is refused, the offset is solved."""
    import netCDF4

    from odas_tpw.clocksync.cli import main
    from odas_tpw.clocksync.extract import CACHE_VERSION

    n = int(FS * 3600)
    t0 = 1.7e9
    wave = synthetic_sea(n, seed=7) + tide(n)
    tref = t0 + np.arange(n) / FS
    with netCDF4.Dataset(tmp_path / "ref.nc", "w") as nc:
        nc.createDimension("t", n)
        nc.createVariable("T", "f8", ("t",))[:] = tref
        nc.createVariable("P", "f8", ("t",))[:] = wave
    offset = -4.25  # the target's clock reads tt when the true time is tt + offset
    tt = t0 + 100 + np.arange(int(FS * 2400)) / FS
    (tmp_path / "cache" / "MR").mkdir(parents=True)
    _cache_entry(tmp_path / "cache" / "MR" / "mr_0001.npz", tt[0],
                 np.interp(tt + offset, tref, wave), CACHE_VERSION)

    assert main(["solve", "-c", str(_config(tmp_path))]) == 0
    assert "were not solved" not in capsys.readouterr().err
    rows = (tmp_path / "out" / "clock_offsets.csv").read_text().splitlines()
    head = rows[0].split(",")
    row = dict(zip(head, rows[1].split(","), strict=True))
    assert row["file"] == "mr_0001.p"
    assert float(row["offset_s"]) == pytest.approx(offset, abs=0.01)  # seconds to ADD
    assert row["ok"] == "1"


def test_solve_refuses_an_unreadable_cache_entry(tmp_path, capsys):
    from odas_tpw.clocksync.cli import _stale_entries, main

    cache = tmp_path / "cache" / "MR"
    cache.mkdir(parents=True)
    bad = cache / "broken_0001.npz"
    bad.write_bytes(b"not an npz archive")
    assert _stale_entries(tmp_path / "cache", ["MR"]) == [(bad, -1)]
    assert main(["solve", "-c", str(_config(tmp_path))]) == 1
    err = capsys.readouterr().err
    assert f"{bad} (unreadable)" in err
    assert "mr-clocksync extract" in err
    assert not (tmp_path / "out" / "clock_offsets.csv").exists()


class TestConfigMappings:
    def _write(self, tmp_path, body):
        p = tmp_path / "c.yaml"
        p.write_text("reference:\n  file: ref.nc\ntargets:\n  - {name: MR, glob: '*.p'}\n" + body,
                     encoding="utf-8")
        return p

    def test_an_empty_section_keeps_its_defaults(self, tmp_path):
        from odas_tpw.clocksync.config import DEFAULTS, load_config

        cfg = load_config(self._write(tmp_path, "analysis:\ngates:\n"))
        assert cfg["analysis"] == DEFAULTS["analysis"]
        assert cfg["gates"] == DEFAULTS["gates"]

    def test_a_section_that_is_not_a_mapping(self, tmp_path):
        from odas_tpw.clocksync.config import load_config

        with pytest.raises(ValueError, match=r"\[analysis\] must be a mapping"):
            load_config(self._write(tmp_path, "analysis: 16.0\n"))

    def test_a_target_that_is_not_a_mapping(self, tmp_path):
        from odas_tpw.clocksync.config import validate_config

        with pytest.raises(ValueError, match=r"c\.yaml: targets\[1\] must be a mapping"):
            validate_config({"targets": [{"name": "MR", "glob": "*.p"}, "MR/*.p"]}, "c.yaml")
