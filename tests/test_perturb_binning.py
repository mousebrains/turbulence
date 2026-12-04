# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Tests for perturb.binning — depth/time binning."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from odas_tpw.perturb import binning
from odas_tpw.perturb.binning import (
    _bin_array,
    bin_by_depth,
    bin_by_time,
    bin_chi,
    bin_diss,
)
from odas_tpw.perturb.plot import layout


class TestBinArray:
    def test_basic_mean(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        coords = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
        bin_edges = np.array([0.0, 2.0, 4.0, 6.0])
        binned, counts = _bin_array(values, coords, bin_edges, np.nanmean)
        assert counts[0] == 2
        assert counts[1] == 2
        assert counts[2] == 1
        np.testing.assert_allclose(binned[0], 1.5)  # mean(1,2)
        np.testing.assert_allclose(binned[1], 3.5)  # mean(3,4)
        np.testing.assert_allclose(binned[2], 5.0)

    def test_median(self):
        values = np.array([1.0, 2.0, 100.0, 4.0])
        coords = np.array([0.5, 1.5, 2.0, 3.5])
        bin_edges = np.array([0.0, 5.0])
        binned, counts = _bin_array(values, coords, bin_edges, np.nanmedian)
        assert counts[0] == 4
        np.testing.assert_allclose(binned[0], np.median([1.0, 2.0, 100.0, 4.0]))

    def test_empty_bin(self):
        values = np.array([1.0, 2.0])
        coords = np.array([0.5, 1.5])
        bin_edges = np.array([0.0, 1.0, 5.0, 10.0])
        binned, counts = _bin_array(values, coords, bin_edges, np.nanmean)
        assert counts[0] == 1
        assert counts[1] == 1
        assert counts[2] == 0
        assert np.isnan(binned[2])

    def test_nan_values(self):
        values = np.array([1.0, np.nan, 3.0])
        coords = np.array([0.5, 1.5, 2.5])
        bin_edges = np.array([0.0, 3.0])
        binned, counts = _bin_array(values, coords, bin_edges, np.nanmean)
        assert counts[0] == 3
        np.testing.assert_allclose(binned[0], 2.0)  # nanmean(1, nan, 3) = 2


class TestBinByDepth:
    def test_lnsigma_quadrature_holds_under_median(self, tmp_path):
        """*LnSigma vars combine as RMS = sqrt(mean(sigma^2)) regardless of the
        dataset aggregation. Under median binning the old code computed
        sqrt(median(sigma^2)) and silently mis-stated the uncertainty (#81)."""
        n = 3
        # All three samples land in one wide depth bin.
        depth = np.array([1.0, 2.0, 3.0])
        sig = np.array([0.2, 0.4, 3.0])
        ds = xr.Dataset(
            {
                "epsilonLnSigma": (["time_slow"], sig),
                "depth": (["time_slow"], depth),
            },
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof00.nc")
        files = sorted(tmp_path.glob("*.nc"))
        result = bin_by_depth(files, bin_width=100.0, aggregation="median")
        val = float(np.asarray(result["epsilonLnSigma"].values).ravel()[0])
        rms = float(np.sqrt(np.mean(sig**2)))      # 1.751
        assert abs(val - rms) < 1e-9
        assert abs(val - float(np.median(sig))) > 1.0  # not the median (0.4)

    def test_two_profiles(self, tmp_path):
        # Create two synthetic profile NetCDFs
        for i in range(2):
            n = 100
            depth = np.linspace(0, 50, n)
            T = 20.0 - 0.1 * depth + np.random.randn(n) * 0.01
            ds = xr.Dataset(
                {"T": (["time_slow"], T), "depth": (["time_slow"], depth)},
                coords={"time_slow": np.arange(n, dtype=float)},
            )
            ds.to_netcdf(tmp_path / f"prof{i:02d}.nc")

        files = sorted(tmp_path.glob("*.nc"))
        result = bin_by_depth(files, bin_width=5.0)
        assert "T" in result
        assert result["T"].dims == ("bin", "profile")
        assert result.sizes["profile"] == 2
        assert result.sizes["bin"] > 0

    def test_non_binary_exact_bin_width_no_spurious_trailing_bin(self, tmp_path):
        """np.arange edge construction emitted a spurious extra trailing bin for
        non-binary-exact bin_width (e.g. 0.7), stealing the deepest boundary
        sample into a near-empty bin past d_max.

        Depths 0..7 m at bin_width=0.7 must yield 10 bins (edges 0,0.7,...,7.0),
        not 11 (the old np.arange added a spurious [7.0,7.7) bin). The deepest
        sample at depth==7.0 must land in the last real bin [6.3,7.0).
        On the OLD code result.sizes['bin']==11 and that sample lands in the
        spurious bin, so both assertions below fail.
        """
        depth = np.arange(0.0, 7.0 + 0.001, 0.1)  # 0.0 .. 7.0 m, includes 7.0
        # Tag each sample by depth so we can identify where 7.0 landed.
        T = depth.copy()
        ds = xr.Dataset(
            {"T": (["time_slow"], T), "depth": (["time_slow"], depth)},
            coords={"time_slow": np.arange(len(depth), dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof00.nc")
        files = sorted(tmp_path.glob("*.nc"))

        result = bin_by_depth(files, bin_width=0.7)
        assert result.sizes["bin"] == 10
        # Last bin center is 6.65 (bin [6.3, 7.0)); it must be populated by the
        # deepest samples including depth==7.0, not left near-empty.
        centers = result.coords["bin"].values
        np.testing.assert_allclose(centers[-1], 6.65, atol=1e-9)
        last_bin_mean = float(np.asarray(result["T"].values)[-1, 0])
        # Samples in [6.3, 7.0] (inclusive upper edge): mean of 6.3..7.0 by 0.1.
        in_last = depth[(depth >= 6.3 - 1e-9) & (depth <= 7.0 + 1e-9)]
        np.testing.assert_allclose(last_bin_mean, float(np.mean(in_last)), atol=1e-9)

    def test_per_profile_scalars_propagate(self, tmp_path):
        """Scalar lat/lon/stime/etime on each per-profile NetCDF should
        appear as 1-D ``(profile,)`` vars on the binned output."""
        # 2026-01-01 00:00:00 UTC in epoch seconds
        t0 = 1767225600.0
        lats = [10.0, 20.0]
        lons = [-150.0, -140.0]
        stimes = [t0, t0 + 100.0]
        etimes = [t0 + 60.0, t0 + 200.0]
        for i in range(2):
            n = 50
            depth = np.linspace(0, 50, n)
            T = 20.0 - 0.1 * depth
            ds = xr.Dataset(
                {
                    "T": (["time_slow"], T),
                    "depth": (["time_slow"], depth),
                    "lat": ((), lats[i]),
                    "lon": ((), lons[i]),
                    "stime": ((), stimes[i]),
                    "etime": ((), etimes[i]),
                },
                coords={"time_slow": np.arange(n, dtype=float)},
            )
            ds.to_netcdf(tmp_path / f"prof{i:02d}.nc")

        files = sorted(tmp_path.glob("*.nc"))
        result = bin_by_depth(files, bin_width=5.0)
        for v in ("lat", "lon", "stime", "etime"):
            assert v in result.data_vars, f"{v} missing from binned output"
            assert result[v].dims == ("profile",)
        np.testing.assert_allclose(result["lat"].values, lats)
        np.testing.assert_allclose(result["lon"].values, lons)
        np.testing.assert_allclose(result["stime"].values, stimes)
        np.testing.assert_allclose(result["etime"].values, etimes)

    def test_curated_datavar_attrs_survive_binning(self, tmp_path):
        """A data variable's ``calibration`` provenance attr is carried through
        depth-binning to the combo; non-allow-listed attrs (e.g. sensor_type)
        are dropped."""
        n = 50
        depth = np.linspace(0, 50, n)
        ds = xr.Dataset(
            {
                "T1": (["time_slow"], 20.0 - 0.1 * depth,
                       {"calibration": "in-situ (Steinhart-Hart order 1 vs JAC_T)",
                        "sensor_type": "therm"}),
                "depth": (["time_slow"], depth),
            },
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof00.nc")
        result = bin_by_depth([tmp_path / "prof00.nc"], bin_width=5.0)
        assert (result["T1"].attrs.get("calibration")
                == "in-situ (Steinhart-Hart order 1 vs JAC_T)")
        assert "sensor_type" not in result["T1"].attrs  # allow-list keeps it out

    def test_qc_flag_cf_attrs_survive_binning(self, tmp_path):
        """#104 U5-3: a qc_drop flag's CF bitfield metadata (flag_meanings /
        flag_masks) is carried through binning, so the combo's flag stays
        decodable rather than becoming an attr-less integer."""
        n = 50
        depth = np.linspace(0, 50, n)
        ds = xr.Dataset(
            {
                "qc_drop_epsilon": (
                    ["time_slow"],
                    np.zeros(n, dtype=np.int32),
                    {
                        "flag_meanings": "fom kmax_ratio",
                        "flag_masks": np.array([1, 2], dtype=np.int32),
                    },
                ),
                "depth": (["time_slow"], depth),
            },
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof00.nc")
        result = bin_by_depth([tmp_path / "prof00.nc"], bin_width=5.0)
        attrs = result["qc_drop_epsilon"].attrs
        assert attrs.get("flag_meanings") == "fom kmax_ratio"
        np.testing.assert_array_equal(attrs.get("flag_masks"), [1, 2])

    def test_datetime64_stime_etime_decoded_to_epoch_seconds(self, tmp_path):
        """When stime/etime are written with CF units, xarray decodes them
        to datetime64 on read.  bin_by_depth must reduce back to epoch
        seconds — combo's auto-fill expects numeric timestamps."""
        import netCDF4 as nc

        for i in range(2):
            n = 30
            path = tmp_path / f"prof{i:02d}.nc"
            ds = nc.Dataset(str(path), "w")
            ds.createDimension("z", n)
            d = ds.createVariable("depth", "f8", ("z",))
            t = ds.createVariable("T", "f8", ("z",))
            d[:] = np.linspace(0, 50, n)
            t[:] = np.linspace(15, 5, n)
            for sname, val in (("stime", 1767225600.0 + i * 100.0),
                               ("etime", 1767225700.0 + i * 100.0)):
                v = ds.createVariable(sname, "f8", ())
                v[...] = val
                v.units = "seconds since 1970-01-01"
                v.calendar = "standard"
                v.standard_name = "time"
            ds.close()

        files = sorted(tmp_path.glob("*.nc"))
        result = bin_by_depth(files, bin_width=5.0)
        # After decode-then-reduce, values are float epoch seconds again.
        assert result["stime"].dtype.kind == "f"
        np.testing.assert_allclose(
            result["stime"].values, [1767225600.0, 1767225700.0], rtol=0, atol=1e-3
        )
        # ``units`` and ``calendar`` were stripped to avoid CF-encoder
        # conflicts when writing the combo.
        assert "units" not in result["stime"].attrs
        assert "calendar" not in result["stime"].attrs

    def test_mean_vs_median(self, tmp_path):
        n = 200
        depth = np.linspace(0, 20, n)
        T = np.ones(n) * 10.0
        T[50] = 100.0  # outlier
        ds = xr.Dataset(
            {"T": (["time_slow"], T), "depth": (["time_slow"], depth)},
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        mean_result = bin_by_depth([tmp_path / "prof.nc"], bin_width=20.0, aggregation="mean")
        median_result = bin_by_depth([tmp_path / "prof.nc"], bin_width=20.0, aggregation="median")
        # Median should be more robust
        assert median_result["T"].values[0, 0] < mean_result["T"].values[0, 0]

    def test_uses_P_when_no_depth(self, tmp_path):
        """When 'depth' is absent, bin_by_depth falls back to 'P'."""
        n = 50
        P = np.linspace(0, 20, n)
        T = 15.0 - 0.2 * P
        ds = xr.Dataset(
            {"T": (["time_slow"], T), "P": (["time_slow"], P)},
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        result = bin_by_depth([tmp_path / "prof.nc"], bin_width=5.0)
        assert "T" in result
        assert result["T"].dims == ("bin", "profile")
        assert result.sizes["bin"] > 0
        # Verify actual values are reasonable (first bin centered near 2.5 m)
        np.testing.assert_allclose(result["T"].values[0, 0], 15.0 - 0.2 * P[:13].mean(), atol=0.5)

    def test_no_depth_returns_empty(self, tmp_path):
        """Profile with neither 'depth' nor 'P' returns an empty Dataset."""
        n = 30
        ds = xr.Dataset(
            {"T": (["time_slow"], np.ones(n))},
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        result = bin_by_depth([tmp_path / "prof.nc"], bin_width=1.0)
        assert len(result.data_vars) == 0

    def test_diagnostics(self, tmp_path):
        """diagnostics=True produces *_std and n_samples variables."""
        n = 100
        depth = np.linspace(0, 10, n)
        T = 20.0 + np.random.randn(n) * 0.5
        ds = xr.Dataset(
            {"T": (["time_slow"], T), "depth": (["time_slow"], depth)},
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        result = bin_by_depth([tmp_path / "prof.nc"], bin_width=5.0, diagnostics=True)
        assert "T" in result
        assert "T_std" in result
        assert "n_samples" in result
        assert int(result["n_samples"].sum()) == n
        # T_std values should be finite where data exists
        assert np.any(np.isfinite(result["T_std"].values))

    def test_skips_multidim(self, tmp_path):
        """A 2D variable is skipped; 1D variables are still binned."""
        n = 50
        depth = np.linspace(0, 10, n)
        T = 10.0 * np.ones(n)
        matrix = np.ones((n, 3))  # 2D — should be skipped
        ds = xr.Dataset(
            {
                "T": (["time_slow"], T),
                "depth": (["time_slow"], depth),
                "matrix": (["time_slow", "col"], matrix),
            },
            coords={
                "time_slow": np.arange(n, dtype=float),
                "col": np.arange(3),
            },
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        result = bin_by_depth([tmp_path / "prof.nc"], bin_width=5.0)
        assert "T" in result
        assert "matrix" not in result


class TestBinByTime:
    def test_basic(self, tmp_path):
        """Create profile NC with t_slow + T variable and verify time-binned output."""
        n = 200
        t_slow = np.linspace(0, 10, n)
        T = 20.0 + 0.1 * t_slow
        ds = xr.Dataset(
            {"T": (["time_slow"], T), "t_slow": (["time_slow"], t_slow)},
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        result = bin_by_time([tmp_path / "prof.nc"], bin_width=2.0)
        assert "T" in result
        assert "time" in result.dims
        assert result.sizes["time"] > 0

    def test_cf_time_units_use_common_epoch_seconds(self, tmp_path):
        """Decoded CF time variables with different origins should bin without crashing."""
        starts = [
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:10",
        ]
        for i, units_start in enumerate(starts):
            ds = xr.Dataset(
                {
                    "T": (["sample"], np.array([10.0 + i, 11.0 + i, 12.0 + i])),
                    "t_slow": (["sample"], np.array([0.0, 1.0, 2.0])),
                },
                coords={"sample": np.arange(3)},
            )
            ds["t_slow"].attrs["units"] = f"seconds since {units_start}"
            ds["t_slow"].attrs["calendar"] = "standard"
            ds.to_netcdf(tmp_path / f"prof{i}.nc")

        result = bin_by_time(sorted(tmp_path.glob("prof*.nc")), bin_width=1.0)
        assert "T" in result
        assert result["time"].dtype.kind == "f"
        assert float(result["time"].min()) > 1_700_000_000.0

    def test_no_time_coord(self, tmp_path):
        """Profile NC without any recognized time coord returns empty Dataset."""
        n = 30
        ds = xr.Dataset(
            {"T": (["samples"], np.ones(n))},
            coords={"samples": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        result = bin_by_time([tmp_path / "prof.nc"], bin_width=1.0)
        assert len(result.data_vars) == 0


def _diss_layout(data: dict, t_seconds: np.ndarray) -> xr.Dataset:
    """A dataset laid out like perturb's per-profile diss and chi files.

    Window time is the CF-time coordinate ``t`` on the dimension ``time``;
    there is no variable called ``time``, ``t_slow`` or ``t_fast``.
    """
    t = np.datetime64("2025-01-14T00:00:00", "ns") + (
        np.asarray(t_seconds) * 1e9
    ).astype("timedelta64[ns]")
    return xr.Dataset(
        {k: (["time"], v) for k, v in data.items()},
        coords={"t": (["time"], t)},
    )


class TestTimeBinningFindsTheTimeAxis:
    """#284 M17: ``binning.method: time`` wrote no diss or chi product."""

    def test_no_time_coordinate_is_an_error_and_is_reported(self, tmp_path, caplog):
        n = 20
        ds = xr.Dataset({"epsilonMean": (["obs"], np.ones(n))})
        ds.to_netcdf(tmp_path / "notime.nc")
        skipped: list[str] = []
        with caplog.at_level("ERROR", logger="odas_tpw.perturb.binning"):
            out = bin_diss(
                [tmp_path / "notime.nc"], bin_width=5.0, method="time", skipped=skipped
            )
        assert not out.data_vars
        assert skipped == ["notime.nc"]
        assert any(
            r.levelname == "ERROR" and "notime.nc" in r.getMessage() for r in caplog.records
        )

    def test_run_summary_notice_names_the_files(self):
        from odas_tpw.perturb.pipeline import _time_bin_skipped_notices

        assert _time_bin_skipped_notices({"diss": [], "profiles": []}) == []
        (line,) = _time_bin_skipped_notices({"diss": ["a.nc", "b.nc"], "chi": []})
        assert "2 diss file(s)" in line and "a.nc, b.nc" in line

    def test_a_cf_time_variable_under_another_name_is_found(self, tmp_path):
        n = 40
        ds = _diss_layout({"epsilonMean": np.arange(n, dtype=float)}, np.arange(n))
        ds = ds.rename({"t": "when"})
        ds.to_netcdf(tmp_path / "d.nc")
        out = bin_diss([tmp_path / "d.nc"], bin_width=10.0, method="time")
        assert out.sizes["time"] == 4

    def test_a_time_axis_nothing_sits_on_is_an_error_and_is_reported(self, tmp_path, caplog):
        """A time axis was found, but no variable has its length: not silent."""
        ds = _diss_layout({}, np.arange(20)).assign(epsilonMean=(["obs"], np.ones(30)))
        ds.to_netcdf(tmp_path / "offaxis.nc")
        _diss_layout({"epsilonMean": np.ones(40)}, np.arange(40)).to_netcdf(tmp_path / "ok.nc")
        skipped: list[str] = []
        with caplog.at_level("ERROR", logger="odas_tpw.perturb.binning"):
            out = bin_diss(
                [tmp_path / "offaxis.nc", tmp_path / "ok.nc"],
                bin_width=10.0,
                method="time",
                skipped=skipped,
            )
        assert out.sizes["time"] == 4  # the placeable file is still binned
        assert skipped == ["offaxis.nc"]
        assert any(
            r.levelname == "ERROR" and "offaxis.nc" in r.getMessage() for r in caplog.records
        )
        # the product itself records what is not in it (read back by a rerun
        # that finds it up to date), and survives a NetCDF round trip
        import json

        from odas_tpw.perturb.binning import TIME_BIN_SKIPPED_ATTR
        from odas_tpw.perturb.pipeline import _recorded_time_bin_skipped

        assert json.loads(out.attrs[TIME_BIN_SKIPPED_ATTR]) == ["offaxis.nc"]
        out.to_netcdf(tmp_path / "binned.nc")
        assert _recorded_time_bin_skipped(tmp_path / "binned.nc") == ["offaxis.nc"]
        # nothing dropped: no attribute, and nothing to report
        clean = bin_diss([tmp_path / "ok.nc"], bin_width=10.0, method="time")
        assert TIME_BIN_SKIPPED_ATTR not in clean.attrs
        clean.to_netcdf(tmp_path / "clean.nc")
        assert _recorded_time_bin_skipped(tmp_path / "clean.nc") == []
        assert _recorded_time_bin_skipped(tmp_path / "absent.nc") == []

    def test_the_fallback_prefers_a_time_axis_the_data_share(self, tmp_path):
        """Two CF-time variables: the first found is not the data's axis."""
        n = 40
        day = np.datetime64("2025-01-14T00:00:00", "ns")
        ds = xr.Dataset(
            {"epsilonMean": (["obs"], np.arange(n, dtype=float))},
            coords={
                "clock": (["tick"], day + np.arange(7).astype("timedelta64[h]")),
                "when": (["obs"], day + np.arange(n).astype("timedelta64[s]")),
            },
        )
        ds.to_netcdf(tmp_path / "d.nc")
        with xr.open_dataset(tmp_path / "d.nc") as back:  # the premise: found first
            assert next(n for n, v in back.variables.items() if v.dtype.kind == "M") == "clock"
        skipped: list[str] = []
        out = bin_diss([tmp_path / "d.nc"], bin_width=10.0, method="time", skipped=skipped)
        assert skipped == []
        assert out.sizes["time"] == 4
        np.testing.assert_allclose(out["epsilonMean"].values[0], np.arange(10).mean())

    def test_missing_binned_product_is_a_stage_error(self, tmp_path):
        from odas_tpw.perturb.pipeline import _missing_binned_stage_errors

        there, gone = tmp_path / "diss_binned_00", tmp_path / "chi_binned_00"
        there.mkdir()
        gone.mkdir()
        (there / "binned.nc").write_bytes(b"x")
        errors = _missing_binned_stage_errors(
            {"profiles": (None, 0), "diss": (there, 3), "chi": (gone, 3)},
            {"chi": ["a.nc", "b.nc", "c.nc"]},
        )
        (line,) = errors
        assert "chi_binned_00" in line and "binned.nc was not written" in line
        assert "3 could not be placed on a time axis" in line

    def test_perturb_products_are_time_binned(self, tmp_path):
        """A real perturb run: its own diss and chi files must reach the bins."""
        from odas_tpw.perturb.config import load_config
        from odas_tpw.perturb.pipeline import run_pipeline

        p_file = Path(__file__).parent / "data" / "SN479_0006.p"
        if not p_file.exists():
            pytest.skip("Test data not available")
        cfg_path = tmp_path / "c.yaml"
        cfg_path.write_text(
            f"files:\n  output_root: {(tmp_path / 'out').as_posix()}\n"
            "binning:\n  method: time\n  width: 5.0\n"
            "chi:\n  enable: true\nparallel:\n  jobs: 1\n",
            encoding="utf-8",
        )
        outcome = run_pipeline(load_config(cfg_path), p_files=[p_file])
        assert outcome.ok
        assert not [n for n in outcome.notices if "time coordinate" in n]
        for stage, name in (("diss", "epsilonMean"), ("chi", "chiMean")):
            (src,) = sorted((tmp_path / "out" / f"{stage}_00").glob("*.nc"))
            binned = tmp_path / "out" / f"{stage}_binned_00" / "binned.nc"
            assert binned.exists(), f"no time-binned {stage} product"
            with xr.open_dataset(src) as d, xr.open_dataset(binned) as b:
                assert "t" in d.coords and "time" not in d.variables  # the real schema
                assert b.sizes["time"] > 1
                # truth: the arithmetic mean of the windows in the first 5 s bin
                t = (d["t"].values - d["t"].values[0]) / np.timedelta64(1, "s")
                want = np.nanmean(d[name].values[t < 5.0])
                np.testing.assert_allclose(b[name].values[0], want, rtol=1e-10)
            combo = tmp_path / "out" / f"{stage}_combo_00" / "combo.nc"
            assert combo.exists()
            # per-window metadata is in the product and in no bin or combo (#284 M3)
            with xr.open_dataset(src) as d, xr.open_dataset(binned) as b:
                assert "diss_length_window" in d
                assert not {"diss_length_window", "dof_spec_window"} & set(b.variables)
            with xr.open_dataset(combo) as c:
                assert not {"diss_length_window", "dof_spec_window"} & set(c.variables)

    def test_unplaceable_files_fail_the_run_or_keep_being_reported(self, tmp_path, monkeypatch):
        """A real perturb run whose time binning cannot place a diss file.

        (a) none placed: no binned diss product, so the run is NOT ok;
        (c) one of two placed: the product is written, and a rerun that finds
        it up to date repeats the notice instead of going quiet.
        """
        from odas_tpw.perturb import binning
        from odas_tpw.perturb.config import load_config
        from odas_tpw.perturb.pipeline import run_pipeline

        p_file = Path(__file__).parent / "data" / "SN479_0006.p"
        if not p_file.exists():
            pytest.skip("Test data not available")
        cfg_path = tmp_path / "c.yaml"
        cfg_path.write_text(
            f"files:\n  output_root: {(tmp_path / 'out').as_posix()}\n"
            "binning:\n  method: time\n  width: 5.0\n"
            "chi:\n  enable: true\nparallel:\n  jobs: 1\n",
            encoding="utf-8",
        )
        config = load_config(cfg_path)
        binned = tmp_path / "out" / "diss_binned_00" / "binned.nc"
        real = binning._find_time_values

        # (a) every diss file unplaceable
        monkeypatch.setattr(
            binning,
            "_find_time_values",
            lambda ds: None if "epsilonMean" in ds else real(ds),
        )
        outcome = run_pipeline(config, p_files=[p_file])
        assert not binned.exists()
        assert (tmp_path / "out" / "chi_binned_00" / "binned.nc").exists()
        assert not outcome.ok
        (err,) = [e for e in outcome.stage_errors if "diss_binned_00" in e]
        assert "binned.nc was not written" in err
        assert [n for n in outcome.notices if "NOT in the time-binned diss product" in n]
        assert not [e for e in outcome.stage_errors if "chi_binned" in e]
        monkeypatch.setattr(binning, "_find_time_values", real)

        # (c) a second diss file with no time axis beside the real one
        xr.Dataset({"epsilonMean": (["obs"], np.ones(8))}).to_netcdf(
            tmp_path / "out" / "diss_00" / "data__SN479_0006_prof002.nc"
        )
        written: list[int] = []
        for rerun in (False, True):
            outcome = run_pipeline(config, p_files=[p_file])
            assert outcome.ok, outcome.stage_errors
            assert binned.exists()
            (line,) = [n for n in outcome.notices if "NOT in the time-binned diss product" in n]
            assert "data__SN479_0006_prof002.nc" in line, f"rerun={rerun}"
            written.append(binned.stat().st_mtime_ns)
        assert written[0] == written[1]  # the rerun found it up to date: not re-binned


class TestPerWindowMetadataIsNotBinned:
    """diss_length_window / dof_spec_window describe ONE window (#284 M3)."""

    def _file(self, tmp_path):
        n = 40
        ds = _diss_layout(
            {
                "epsilonMean": np.full(n, 1e-8),
                "depth": np.linspace(1.0, 20.0, n),
                "diss_length_window": np.where(np.arange(n) < 30, 1024, 512).astype(np.int32),
                "dof_spec_window": np.where(np.arange(n) < 30, 9.5, 1.9),
            },
            np.arange(n),
        )
        ds.to_netcdf(tmp_path / "d_prof001.nc")
        return tmp_path / "d_prof001.nc"

    @pytest.mark.parametrize("method", ["depth", "time"])
    def test_not_in_the_binned_product(self, tmp_path, method):
        out = bin_diss([self._file(tmp_path)], bin_width=10.0, method=method)
        assert "epsilonMean" in out
        assert not {"diss_length_window", "dof_spec_window"} & set(out.variables)


class TestBinDiss:
    def test_depth_method(self, tmp_path):
        """bin_diss with method='depth' delegates to bin_by_depth."""
        n = 80
        depth = np.linspace(0, 40, n)
        epsilon = np.random.lognormal(-20, 1, n)
        ds = xr.Dataset(
            {"epsilon": (["time_slow"], epsilon), "depth": (["time_slow"], depth)},
            coords={"time_slow": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "diss.nc")

        result = bin_diss([tmp_path / "diss.nc"], bin_width=10.0, method="depth")
        assert "epsilon" in result
        assert result["epsilon"].dims == ("bin", "profile")

    def test_time_method(self, tmp_path):
        """bin_diss with method='time' delegates to bin_by_time."""
        # The diss product's own layout: window time is the coordinate ``t``
        # on the dimension ``time`` (#284 M17; this fixture used ``t_slow``,
        # which no diss file has, and so hid that ``t`` was never looked for).
        n = 80
        epsilon = np.random.lognormal(-20, 1, n)
        ds = _diss_layout({"epsilonMean": epsilon}, np.linspace(0, 20, n))
        ds.to_netcdf(tmp_path / "diss.nc")

        result = bin_diss([tmp_path / "diss.nc"], bin_width=5.0, method="time")
        assert "epsilonMean" in result
        assert "time" in result.dims
        assert result.sizes["time"] == 4
        np.testing.assert_allclose(
            result["epsilonMean"].values[0], epsilon[:20].mean(), rtol=1e-12
        )


class TestBinChi:
    def test_time_method(self, tmp_path):
        """bin_chi with method='time' delegates to bin_by_time."""
        n = 60
        chi = np.random.lognormal(-14, 1, n)
        ds = _diss_layout({"chiMean": chi}, np.linspace(0, 15, n))
        ds.to_netcdf(tmp_path / "chi.nc")

        result = bin_chi([tmp_path / "chi.nc"], bin_width=5.0, method="time")
        assert "chiMean" in result
        assert "time" in result.dims


# ---------------------------------------------------------------------------
# Edge cases for bin_by_depth and bin_by_time
# ---------------------------------------------------------------------------


class TestBinByDepthEdges:
    def test_skip_profile_with_no_depth_var(self, tmp_path):
        """A profile NC with no depth/P/P_mean is silently skipped (line 148)."""
        # Profile with depth/P/P_mean
        good = xr.Dataset(
            {
                "P": (["t"], np.linspace(5, 50, 30)),
                "epsilon": (["t"], np.random.lognormal(-20, 1, 30)),
            }
        )
        good.to_netcdf(tmp_path / "good.nc")
        # Profile without any pressure/depth variable → skipped
        bad = xr.Dataset({"epsilon": (["t"], np.full(10, 1e-8))})
        bad.to_netcdf(tmp_path / "bad.nc")

        result = bin_by_depth(
            [tmp_path / "good.nc", tmp_path / "bad.nc"], bin_width=5.0
        )
        # The skipped profile leaves NaNs in its column; the good one populates
        assert "epsilon" in result
        assert result.sizes["profile"] == 2

    def test_skip_datetime_variable(self, tmp_path):
        """Datetime64 data variables are skipped in bin_by_depth (line 180)."""
        from datetime import datetime, timedelta

        n = 30
        dts = np.array(
            [datetime(2025, 1, 1) + timedelta(seconds=i) for i in range(n)],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "P": (["t"], np.linspace(5, 50, n)),
                "epsilon": (["t"], np.random.lognormal(-20, 1, n)),
                "ts": (["t"], dts),  # datetime64 → skipped
            }
        )
        ds.to_netcdf(tmp_path / "p.nc")
        result = bin_by_depth([tmp_path / "p.nc"], bin_width=5.0)
        # The datetime variable should not appear as a binned data variable
        assert "ts" not in result.data_vars
        assert "epsilon" in result

    def test_fill_value_and_packing_are_cf_decoded(self, tmp_path):
        """CF `_FillValue` sentinels and `scale_factor` packing must be decoded
        before binning — not averaged as raw values.

        Regression for the 2026-07-03 review (GPT-5.5 F2): the raw netCDF4 read
        had mask+scale disabled, so a `-999` fill was averaged as data and a
        packed int16 was averaged in raw counts.
        """
        import netCDF4 as nc

        # (a) a -999 fill on a data var -> the filled cell drops out (NaN), so the
        #     bin is the mean of the two real values (1, 3) = 2, not -331.7.
        p1 = tmp_path / "fill.nc"
        ds = nc.Dataset(str(p1), "w")
        ds.createDimension("z", 3)
        ds.createVariable("depth", "f8", ("z",))[:] = [0.0, 1.0, 2.0]
        t = ds.createVariable("T", "f8", ("z",), fill_value=-999.0)
        t[0] = 1.0
        t[1] = t._FillValue
        t[2] = 3.0
        ds.close()
        assert bin_by_depth([p1], bin_width=10.0)["T"].values.ravel()[0] == pytest.approx(2.0)

        # (b) a packed int16 (scale_factor=0.1): physical values [10,20] are
        #     stored as counts [100,200] and must read back as [10,20] -> binned
        #     15.0, not the raw-count mean 150.
        p2 = tmp_path / "packed.nc"
        ds = nc.Dataset(str(p2), "w")
        ds.createDimension("z", 2)
        ds.createVariable("depth", "f8", ("z",))[:] = [0.0, 1.0]
        tp = ds.createVariable("T", "i2", ("z",))
        tp.scale_factor = 0.1
        tp[:] = [10.0, 20.0]  # physical; stored as packed counts 100, 200
        ds.close()
        assert bin_by_depth([p2], bin_width=5.0)["T"].values.ravel()[0] == pytest.approx(15.0)

    def test_nan_fill_happy_path_and_int_flag_dtype_preserved(self, tmp_path):
        """The package's own files (NaN fill, unpacked int flags) are unchanged:
        NaN cells drop out and integer qc flags keep their integer dtype."""
        import netCDF4 as nc

        from odas_tpw.perturb.binning import _load_profile_snapshot

        p = tmp_path / "happy.nc"
        ds = nc.Dataset(str(p), "w")
        ds.createDimension("z", 3)
        ds.createVariable("depth", "f8", ("z",))[:] = [0.0, 1.0, 2.0]
        e = ds.createVariable("epsilonMean", "f8", ("z",), fill_value=np.nan)
        e[:] = [1e-8, np.nan, 3e-8]
        ds.createVariable("qc_drop_epsilon", "i4", ("z",))[:] = [0, 1, 0]
        ds.close()

        snap = _load_profile_snapshot(p)
        assert snap["vars"]["qc_drop_epsilon"].dtype.kind in ("i", "u")  # not widened
        binned = bin_by_depth([p], bin_width=10.0)["epsilonMean"].values.ravel()[0]
        assert binned == pytest.approx(2e-8)

    def test_uint8_qc_flag_255_is_or_pooled_not_averaged(self, tmp_path):
        """A uint8 qc bitfield whose value equals the type's default fill (255,
        all 8 flags set) must be OR-pooled, not masked-and-averaged.

        Regression for the adversarial review of F2: enabling CF decode made
        netCDF4 auto-mask cells == the uint8 default fill (255) even with NO
        explicit _FillValue, widening the bitfield to float and averaging it
        (e.g. [1,255,2] -> ~86) instead of OR-pooling to 255.
        """
        import netCDF4 as nc

        from odas_tpw.perturb.binning import _load_profile_snapshot

        p = tmp_path / "qc255.nc"
        ds = nc.Dataset(str(p), "w")
        ds.createDimension("z", 3)
        ds.createVariable("depth", "f8", ("z",))[:] = [0.0, 1.0, 2.0]
        ds.createVariable("epsilonMean", "f8", ("z",))[:] = [1e-8, 2e-8, 3e-8]
        # uint8 flag, NO explicit _FillValue; 255 is a legal all-flags-set value.
        ds.createVariable("qc_drop_epsilon", "u1", ("z",))[:] = [1, 255, 2]
        ds.close()

        snap = _load_profile_snapshot(p)
        # Read raw, dtype preserved, the legal 255 not masked away.
        assert snap["vars"]["qc_drop_epsilon"].dtype.kind == "u"
        assert 255 in snap["vars"]["qc_drop_epsilon"]
        # All three depths fall in one bin -> OR-pool 1|255|2 == 255 (not ~86).
        binned = bin_by_depth([p], bin_width=10.0)["qc_drop_epsilon"].values.ravel()[0]
        assert binned == 255


class TestBinByTimeEdges:
    def test_short_time_range_pads_bin_edges(self, tmp_path):
        """When (t_max - t_min) < bin_width, bin_edges has only 1 entry → pad."""
        n = 5
        ds = xr.Dataset(
            {
                "epsilon": (["t"], np.full(n, 1e-8)),
                "t_slow": (["t"], np.linspace(0.0, 0.1, n)),
            },
            coords={"t": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "tiny.nc")
        # bin_width=10.0 >> t-range (0..0.1), triggering the padding fallback
        result = bin_by_time([tmp_path / "tiny.nc"], bin_width=10.0)
        # Should not crash; should produce a single-time-bin dataset
        assert "epsilon" in result
        assert result.sizes["time"] >= 1

    def test_skip_mismatched_length_var(self, tmp_path):
        """A variable whose length doesn't match the time coord is skipped."""
        n = 30
        ds = xr.Dataset(
            {
                "epsilon": (["t"], np.full(n, 1e-8)),
                "t_slow": (["t"], np.linspace(0, 1, n)),
                # mismatched_var on a different dim — skipped at line 264
                "mismatched_var": (["other"], np.zeros(5)),
            }
        )
        ds.to_netcdf(tmp_path / "p.nc")
        result = bin_by_time([tmp_path / "p.nc"], bin_width=0.1)
        assert "epsilon" in result
        assert "mismatched_var" not in result.data_vars

    def test_skip_datetime_variable_in_bin_by_time(self, tmp_path):
        """Datetime64 vars are skipped in bin_by_time (line 266)."""
        from datetime import datetime, timedelta

        n = 30
        dts = np.array(
            [datetime(2025, 1, 1) + timedelta(seconds=i) for i in range(n)],
            dtype="datetime64[ns]",
        )
        ds = xr.Dataset(
            {
                "epsilon": (["t"], np.full(n, 1e-8)),
                "t_slow": (["t"], np.linspace(0, 1, n)),
                "stime": (["t"], dts),
            }
        )
        ds.to_netcdf(tmp_path / "p.nc")
        result = bin_by_time([tmp_path / "p.nc"], bin_width=0.1)
        assert "epsilon" in result
        assert "stime" not in result.data_vars

    def test_diagnostics_unsupported_warns_once(self, tmp_path, caplog):
        """diagnostics=True on time binning warns that *_std / *_n / n_samples
        are not produced (the depth path emits them; the time path does not),
        and the data is still binned to means (#40/#53)."""
        n = 30
        ds = xr.Dataset(
            {
                "epsilon": (["t"], np.full(n, 1e-8)),
                "t_slow": (["t"], np.linspace(0.0, 5.0, n)),
            }
        )
        ds.to_netcdf(tmp_path / "p.nc")
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.binning"):
            result = bin_by_time([tmp_path / "p.nc"], bin_width=1.0, diagnostics=True)
        assert "epsilon" in result  # means still produced
        assert "epsilon_std" not in result.data_vars
        assert "epsilon_n" not in result.data_vars
        assert "n_samples" not in result.data_vars
        assert "not produced for time binning" in caplog.text

    def test_diagnostics_warns_on_dropped_file_no_time_coord(self, tmp_path, caplog):
        """diagnostics=True surfaces the silent drop of a file lacking any time
        coordinate; without diagnostics the drop stays quiet (#18/#24)."""
        n = 30
        ds = xr.Dataset(
            {"T": (["samples"], np.ones(n))},
            coords={"samples": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        with caplog.at_level("WARNING", logger="odas_tpw.perturb.binning"):
            result = bin_by_time(
                [tmp_path / "prof.nc"], bin_width=1.0, diagnostics=True
            )
        assert len(result.data_vars) == 0
        assert "no time coordinate" in caplog.text
        assert "prof.nc" in caplog.text

    def test_dropped_file_is_logged_without_diagnostics_too(self, tmp_path, caplog):
        """The same dropped file IS logged, at ERROR, when diagnostics is off.

        Until #284 M17 this test asserted the opposite (the drop "stays
        quiet"): that silence is how ``binning.method: time`` lost every diss
        and chi file without a message.
        """
        n = 30
        ds = xr.Dataset(
            {"T": (["samples"], np.ones(n))},
            coords={"samples": np.arange(n, dtype=float)},
        )
        ds.to_netcdf(tmp_path / "prof.nc")

        with caplog.at_level("WARNING", logger="odas_tpw.perturb.binning"):
            bin_by_time([tmp_path / "prof.nc"], bin_width=1.0, diagnostics=False)
        assert "no time coordinate" in caplog.text
        assert any(r.levelname == "ERROR" for r in caplog.records)

    def test_diagnostics_warns_on_no_finite_times(self, tmp_path, caplog):
        """A file whose times are all NaN is dropped; diagnostics warns (#18/#24)."""
        n = 10
        ds = xr.Dataset(
            {
                "epsilon": (["t"], np.full(n, 1e-8)),
                "t_slow": (["t"], np.full(n, np.nan)),
            }
        )
        ds.to_netcdf(tmp_path / "allnan.nc")

        with caplog.at_level("WARNING", logger="odas_tpw.perturb.binning"):
            bin_by_time([tmp_path / "allnan.nc"], bin_width=1.0, diagnostics=True)
        assert "no finite times" in caplog.text
        assert "allnan.nc" in caplog.text


class TestAltitudeCoordinate:
    """Binning on height above the seabed.

    `altitude` is NOT a relabelling of the depth axis: within one SUNRISE leg
    the seabed moves from 21.5 to 34.5 m (p10-p90), so a fixed depth bin sits
    12 m above the bed in one cast and 1 m above it in the next. The
    conversion must precede the bin assignment, which is what these pin.
    """

    def _snap(self, depth, bottom=None):
        """*depth* and *bottom* in METERS. The datum is stored the way every
        product stores it, as a pressure in dbar (issue #284 H4), so these
        tests give it in meters and convert."""
        import gsw

        scalars = {}
        if bottom is not None:
            scalars["bottom_depth"] = float(
                gsw.p_from_z(-float(bottom), binning._DEFAULT_BIN_LATITUDE)
            )
        return {"depth": np.asarray(depth, float), "scalars": scalars}

    def test_datum_in_dbar_is_converted_to_meters(self):
        """The defect of #284 H4: dbar minus meters. 100 m of water is
        100.69 dbar at 30 N, so the old subtraction read 0.69 m high."""
        import gsw

        lat = 30.0
        snap = {
            "depth": np.array([95.0, 99.0, 100.0]),
            "scalars": {"bottom_depth": float(gsw.p_from_z(-100.0, lat)), "lat": lat},
        }
        out = binning._coordinate_from_snapshot(snap, "altitude")
        assert np.allclose(out, [5.0, 1.0, 0.0], atol=1e-6)

    def test_datum_already_in_meters_is_not_converted(self):
        snap = {
            "depth": np.array([95.0, 100.0]),
            "scalars": {"bottom_depth": 100.0, "lat": 30.0},
            "bottom_depth_units": "m",
        }
        out = binning._coordinate_from_snapshot(snap, "altitude")
        assert np.allclose(out, [5.0, 0.0], atol=1e-12)

    def test_datum_in_unknown_units_is_refused(self):
        snap = {
            "depth": np.array([95.0]),
            "scalars": {"bottom_depth": 100.0},
            "bottom_depth_units": "fathoms",
        }
        with pytest.raises(ValueError, match="fathoms"):
            binning._coordinate_from_snapshot(snap, "altitude")

    @pytest.mark.parametrize("water_depth", [20.0, 100.0])
    @pytest.mark.parametrize("lat", [28.5, None])
    def test_altitude_bins_from_per_profile_files(self, tmp_path, water_depth, lat):
        """End to end through the files perturb writes: `P_mean` in dbar, the
        datum in dbar, the profile's own latitude (or none: the default).
        Windows are placed at exactly known heights above the seabed; each
        must land in the bin holding that height, to the millimeter."""
        import gsw
        import netCDF4

        from odas_tpw.rsi.profile import BOTTOM_DEPTH_ATTRS

        used_lat = binning._DEFAULT_BIN_LATITUDE if lat is None else lat
        heights = np.array([0.30, 0.55, 0.80, 1.05, 2.30, 4.80])
        p_mean = gsw.p_from_z(-(water_depth - heights), used_lat)
        path = tmp_path / "cast_prof001.nc"
        with netCDF4.Dataset(str(path), "w") as ds:
            ds.createDimension("time", heights.size)
            v = ds.createVariable("P_mean", "f8", ("time",))
            v[:] = p_mean
            v.units = "dbar"
            v = ds.createVariable("height_truth", "f8", ("time",))
            v[:] = heights
            if lat is not None:
                ds.createVariable("lat", "f8", ())[...] = lat
            v = ds.createVariable("bottom_depth", "f8", ())
            v[...] = float(gsw.p_from_z(-water_depth, used_lat))
            for key, val in BOTTOM_DEPTH_ATTRS.items():
                v.setncattr(key, val)

        snap = binning._load_profile_snapshot(path)
        alt = binning._coordinate_from_snapshot(snap, "altitude")
        assert np.max(np.abs(alt - heights)) < 1e-3

        out = bin_by_depth([path], bin_width=0.25, coordinate="altitude")
        binned = out["height_truth"].values[:, 0]
        ok = np.isfinite(binned)
        assert ok.sum() == heights.size
        # every window alone in its bin, and the bin is the one holding it
        assert np.allclose(np.sort(binned[ok]), heights, atol=1e-9)
        assert np.all(np.abs(out["bin"].values[ok] - binned[ok]) <= 0.125 + 1e-9)
        assert "z(bottom_depth) - z(P)" in out["bin"].attrs["comment"]

    def test_bottom_depth_attrs_say_pressure_not_depth(self):
        """`units: dbar` must not sit under a CF depth standard_name."""
        from odas_tpw.perturb.netcdf_schema import COMBO_SCHEMA
        from odas_tpw.rsi.profile import BOTTOM_DEPTH_ATTRS

        for attrs in (BOTTOM_DEPTH_ATTRS, COMBO_SCHEMA["bottom_depth"]):
            assert attrs["units"] == "dbar"
            assert "standard_name" not in attrs
            assert "pressure" in attrs["long_name"]
            assert "z(bottom_depth) - z(P)" in attrs["comment"]

    def test_depth_is_passed_through_unchanged(self):
        s = self._snap([1.0, 2.0, 3.0], bottom=20.0)
        out = binning._coordinate_from_snapshot(s, "depth")
        assert np.array_equal(out, [1.0, 2.0, 3.0])

    def test_altitude_is_height_above_the_seabed(self):
        s = self._snap([18.0, 19.0, 20.0], bottom=20.0)
        out = binning._coordinate_from_snapshot(s, "altitude")
        assert np.allclose(out, [2.0, 1.0, 0.0])

    def test_altitude_runs_opposite_to_depth(self):
        s = self._snap([10.0, 15.0], bottom=20.0)
        d = binning._coordinate_from_snapshot(s, "depth")
        a = binning._coordinate_from_snapshot(s, "altitude")
        assert (d[1] > d[0]) and (a[1] < a[0])

    def test_two_casts_with_different_seabeds_share_an_altitude_frame(self):
        """The whole point: the same HEIGHT from two different DEPTHS."""
        shallow = binning._coordinate_from_snapshot(self._snap([20.0], 21.0), "altitude")
        deep = binning._coordinate_from_snapshot(self._snap([33.0], 34.0), "altitude")
        assert shallow[0] == pytest.approx(deep[0]) == pytest.approx(1.0)

    def test_missing_datum_refuses_rather_than_guessing(self):
        s = self._snap([1.0, 2.0])
        with pytest.raises(binning.MissingSeabedDatum, match="bottom_depth"):
            binning._coordinate_from_snapshot(s, "altitude")

    def test_nan_datum_yields_no_altitude_rather_than_aborting(self):
        """A cast that never reached the seabed contributes nothing. Raising
        here would let one 3 m cast kill a 78-file deployment."""
        s = self._snap([1.0, 2.0], bottom=float("nan"))
        out = binning._coordinate_from_snapshot(s, "altitude")
        assert out.shape == (2,) and np.all(np.isnan(out))

    def test_absent_datum_still_refuses(self):
        """Distinct from NaN: the product predates the feature."""
        with pytest.raises(binning.MissingSeabedDatum, match="rebuild"):
            binning._coordinate_from_snapshot(self._snap([1.0, 2.0]), "altitude")

    def test_unknown_coordinate_rejected(self):
        with pytest.raises(ValueError, match="coordinate"):
            binning._coordinate_from_snapshot(self._snap([1.0], 2.0), "sideways")

    def test_bottom_depth_is_a_carried_scalar(self):
        assert "bottom_depth" in binning._SCALAR_NAMES


class TestVerticalAxisLabelling:
    def test_depth_is_inverted(self):
        label, invert = layout.vertical_axis({"coordinate_kind": "depth"})
        assert invert is True and "Depth" in label

    def test_altitude_is_not_inverted(self):
        label, invert = layout.vertical_axis({"coordinate_kind": "altitude"})
        assert invert is False and "above bottom" in label

    def test_missing_attrs_defaults_to_depth(self):
        """A product written before the coordinate was labelled."""
        assert layout.vertical_axis(None) == ("Depth (m)", True)
        assert layout.vertical_axis({}) == ("Depth (m)", True)

    def test_unknown_kind_is_refused_not_guessed(self):
        with pytest.raises(ValueError, match="coordinate_kind"):
            layout.vertical_axis({"coordinate_kind": "sideways"})


# --- altitude must be routed as a VERTICAL method, never as time -------------
#
# Regression for the defect that made the SUNRISE hab tree wrong in silence:
# every routing site tested ``method == "depth"`` and fell through to the TIME
# branch for "altitude". Products were complete and writable but time-binned,
# glued lengthwise, carrying featureType "trajectory" — and on the largest
# deployment the time path died with a bare SIGSEGV.


def test_altitude_is_a_vertical_bin_method():
    from odas_tpw.perturb.binning import BIN_METHODS, VERTICAL_BIN_METHODS

    assert "altitude" in VERTICAL_BIN_METHODS
    assert "depth" in VERTICAL_BIN_METHODS
    assert "time" not in VERTICAL_BIN_METHODS
    assert set(BIN_METHODS) == {"depth", "altitude", "time"}


def test_coordinate_for_method_maps_both_vertical_methods():
    from odas_tpw.perturb.binning import coordinate_for_method

    assert coordinate_for_method("depth") == "depth"
    assert coordinate_for_method("altitude") == "altitude"


def test_coordinate_for_method_refuses_time_and_typos():
    import pytest

    from odas_tpw.perturb.binning import coordinate_for_method

    for bad in ("time", "altitiude", "Altitude", ""):
        with pytest.raises(ValueError, match="not a vertical binning method"):
            coordinate_for_method(bad)


def test_bin_diss_routes_altitude_to_the_altitude_coordinate(monkeypatch):
    """bin_diss/bin_chi must reach bin_by_depth with coordinate='altitude' --
    NOT bin_by_time. Asserted on the actual kwarg, because the failure mode is
    a silently different product, not an exception."""
    from pathlib import Path

    from odas_tpw.perturb import binning

    seen = {}

    def fake_depth(files, *a, **kw):
        seen["coordinate"] = kw.get("coordinate")
        return xr.Dataset()

    def fake_time(*a, **kw):
        seen["coordinate"] = "TIME-BRANCH"
        return xr.Dataset()

    monkeypatch.setattr(binning, "bin_by_depth", fake_depth)
    monkeypatch.setattr(binning, "bin_by_time", fake_time)

    for fn in (binning.bin_diss, binning.bin_chi):
        seen.clear()
        fn([Path("x.nc")], 0.25, "mean", "altitude")
        assert seen["coordinate"] == "altitude"
        seen.clear()
        fn([Path("x.nc")], 0.25, "mean", "depth")
        assert seen["coordinate"] == "depth"
        seen.clear()
        fn([Path("x.nc")], 0.25, "mean", "time")
        assert seen["coordinate"] == "TIME-BRANCH"
