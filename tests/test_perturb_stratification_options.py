"""perturb wiring of stratification.sort / dTdz_source and the kappa notices."""

import json
import logging
from typing import ClassVar

import gsw
import numpy as np
import pytest
import xarray as xr

from odas_tpw.perturb import config as cfg
from odas_tpw.perturb.pipeline import (
    _stratification_notices,
    _validate_stratification_options,
    _window_stratification_for_profile,
)

N = 1280  # 20 s at 64 Hz


def _profile_nc(path, *, fp07=("T1", "T2"), t2_flat=False, salinity_noise=0.0, fast=False):
    """A synthetic profile NetCDF: JAC_T/JAC_C plus FP07 channels.

    The FP07s read 3.1 K warm (nominal coefficients), which must not matter.
    """
    rng = np.random.default_rng(3)
    t_slow = np.arange(N) / 64.0
    P = 100.0 + 0.8 * t_slow
    z = -gsw.z_from_p(P, 0.0)
    T = 18.0 - 0.07 * (z - z[0])
    S = 36.0 - 0.0037 * (z - z[0])
    if salinity_noise:
        k = np.exp(-np.arange(-128, 129) ** 2 / (2 * 32.0**2))
        noise = np.convolve(rng.normal(size=N + 256), k / k.sum(), mode="valid")[:N]
        S = S + salinity_noise * noise / noise.std()
    C = gsw.C_from_SP(S, T, P)
    data = {
        "t_slow": ("time_slow", t_slow),
        "P": ("time_slow", P),
        "JAC_T": ("time_slow", T),
        "JAC_C": ("time_slow", C),
    }
    attrs = {"fs_fast": 512.0, "fs_slow": 64.0}
    if fast:
        t_fast = np.arange(8 * N) / 512.0
        data["t_fast"] = ("time_fast", t_fast)
    for i, name in enumerate(fp07):
        x = T + 3.1 + 0.6 * i
        if t2_flat and name == "T2":
            x = np.full(N, 16.145)  # a test plug reads the config's T_0
        dim = "time_slow"
        if fast:
            x = np.interp(np.arange(8 * N) / 512.0, t_slow, x)
            dim = "time_fast"
        data[name] = xr.Variable(
            dim, x, attrs={"sensor_type": "therm", "calibration": f"in-situ {name}"}
        )
    xr.Dataset(data, attrs=attrs).to_netcdf(path)
    return t_slow, P, z, T


class TestConfig:
    # main's (cc5107d) canonical stratification section, engine fingerprint
    # excluded. Its products are density-sorted.
    MAIN: ClassVar[dict] = {"enable": True, "salinity": None, "window": 2}

    def _canon(self, user):
        merged = cfg.merge_config("stratification", user)
        return json.loads(cfg.canonicalize("stratification", merged))["stratification"]

    # What the code did before stratification.sort_resolution / significance
    # existed (2026-12, #284 H3).
    PRE_284: ClassVar[dict] = {"sort_resolution": "sample", "significance": 0}

    def test_density_keeps_mains_canonical_form(self):
        # sort: density with the raw-sample sort and no significance gate is what
        # main computed, so it keeps main's stage signature and its products
        # stay valid.
        assert self._canon({"sort": "density", **self.PRE_284}) == self.MAIN
        assert self._canon({"sort": "density", "dTdz_source": "ct", **self.PRE_284}) == self.MAIN
        # The significance gate moves K_T/Gamma/K_rho under every sort, so
        # sort: density alone no longer reuses main's products.
        assert self._canon({"sort": "density"}) != self.MAIN

    def test_default_hashes_apart_from_main(self):
        # The default is now the temperature sort: a config that leaves sort
        # unset must not reuse a density-sorted product from before the change.
        assert self._canon(self.PRE_284) == {**self.MAIN, "sort": "temperature"}
        assert self._canon({"sort": None, **self.PRE_284}) == self._canon(self.PRE_284)
        assert self._canon({"sort": "temperature", **self.PRE_284}) == self._canon(self.PRE_284)

    def test_noise_keys_hash_apart_from_products_before_them(self):
        # Unset = the new defaults, which are NOT what the older products used.
        default = {
            **self.MAIN, "sort": "temperature", "sort_resolution": "noise", "significance": 3.0,
        }
        assert self._canon({}) == default
        assert self._canon({"sort_resolution": None, "significance": None}) == default
        assert self._canon({"significance": 3}) == default  # int and float hash alike
        assert self._canon({"significance": 0.0}) == self._canon({"significance": 0})
        assert self._canon({"sort_resolution": "sample"}) != default
        assert self._canon({"significance": 0}) != default

    @pytest.mark.parametrize(
        "strat",
        [
            {"sort_resolution": "Noise"},
            {"sort_resolution": 8},
            {"significance": -1},
            {"significance": "3"},
            {"significance": True},
            {"significance": float("nan")},
            {"significance": float("inf")},
        ],
    )
    def test_bad_noise_keys_rejected_at_load_and_per_file(self, strat):
        with pytest.raises(ValueError, match="stratification"):
            cfg.validate_config({"stratification": strat})
        with pytest.raises(ValueError, match="stratification"):
            _validate_stratification_options({"stratification": strat})

    def test_setting_a_key_changes_the_canonical_form(self):
        a = self._canon({})
        for extra in ({"sort": "density"}, {"dTdz_source": "fp07"}, {"sort": "none"}):
            assert self._canon(extra) != a, extra

    @pytest.mark.parametrize(
        "strat",
        [{"sort": "Density"}, {"sort": "salinity"}, {"dTdz_source": "FP07"}, {"dTdz_source": "T1"}],
    )
    def test_bad_values_rejected_at_load_and_per_file(self, strat):
        with pytest.raises(ValueError, match="stratification"):
            cfg.validate_config({"stratification": strat})
        with pytest.raises(ValueError, match="stratification"):
            _validate_stratification_options({"stratification": strat})

    def test_good_values_accepted(self):
        for strat in (
            {},
            {"sort": "temperature", "dTdz_source": "fp07"},
            {"sort": "none"},
            {"sort_resolution": "sample", "significance": 0},
            {"sort_resolution": "noise", "significance": 2.5},
        ):
            cfg.validate_config({"stratification": strat})
            _validate_stratification_options({"stratification": strat})


class TestWindowFp07:
    WIN = np.array([4.0, 8.0, 12.0, 16.0])

    def test_fp07_gradient_used_and_named(self, tmp_path):
        prof = tmp_path / "p.nc"
        _profile_nc(prof)
        diag: dict = {}
        N2, dTdz, _ = _window_stratification_for_profile(
            prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", dTdz_source="fp07", diag=diag
        )
        np.testing.assert_allclose(dTdz, -0.07, rtol=0.01)  # the 3 K offsets don't matter
        assert "T1 (in-situ T1)" in diag["dTdz_comment"]
        assert "T2 (in-situ T2)" in diag["dTdz_comment"]
        assert diag["stratification"] == "sort=temperature; dTdz_source=fp07 (T1, T2)"
        assert np.all(N2 > 0)

    def test_fast_fp07_channels(self, tmp_path):
        prof = tmp_path / "p.nc"
        _profile_nc(prof, fast=True)
        diag: dict = {}
        _, dTdz, _ = _window_stratification_for_profile(
            prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", dTdz_source="fp07", diag=diag
        )
        np.testing.assert_allclose(dTdz, -0.07, rtol=0.01)
        assert "fp07" in diag["stratification"]

    def test_flat_probe_is_dropped_not_averaged(self, tmp_path, caplog):
        prof = tmp_path / "p.nc"
        _profile_nc(prof, t2_flat=True)
        diag: dict = {}
        with caplog.at_level(logging.WARNING):
            _, dTdz, _ = _window_stratification_for_profile(
                prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", dTdz_source="fp07", diag=diag
            )
        # Averaging the flat bead in would halve dT/dz and put K_T 4x high.
        np.testing.assert_allclose(dTdz, -0.07, rtol=0.01)
        assert "T2" in diag["fp07_dropped"]
        assert "does not track the reference" in diag["fp07_dropped"]["T2"]
        assert "FP07 dT/dz dropped T2" in caplog.text

    def test_no_fp07_falls_back_to_ct(self, tmp_path, caplog):
        prof = tmp_path / "p.nc"
        _profile_nc(prof, fp07=())
        diag: dict = {}
        with caplog.at_level(logging.WARNING):
            out = _window_stratification_for_profile(
                prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", dTdz_source="fp07", diag=diag
            )
        assert out is not None
        np.testing.assert_allclose(out[1], -0.07, rtol=0.01)
        assert "fell back to JAC_T" in diag["dTdz_comment"]
        assert diag["fp07_fallback"]
        assert "falls back to JAC_T" in caplog.text

    def test_fp07_path_raising_falls_back(self, tmp_path, monkeypatch):
        # A stratification problem must not cost the diss/chi product.
        import odas_tpw.perturb.pipeline as pl

        def boom(*a, **k):
            raise RuntimeError("synthetic")

        monkeypatch.setattr(pl, "_window_fp07_gradient", boom)
        prof = tmp_path / "p.nc"
        _profile_nc(prof)
        diag: dict = {}
        out = _window_stratification_for_profile(
            prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", dTdz_source="fp07", diag=diag
        )
        assert out is not None and np.isfinite(out[1]).all()
        assert "synthetic" in diag["fp07_fallback"]

    def test_reader_raising_falls_back(self, tmp_path, monkeypatch):
        import odas_tpw.perturb.pipeline as pl

        monkeypatch.setattr(pl, "_profile_fp07_series", lambda *a: 1 / 0)
        prof = tmp_path / "p.nc"
        _profile_nc(prof)
        diag: dict = {}
        out = _window_stratification_for_profile(
            prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", dTdz_source="fp07", diag=diag
        )
        assert out is not None
        assert "ZeroDivisionError" in diag["fp07_fallback"]


class TestWindowSortAndKappa:
    WIN = np.arange(1.5, 19.0, 0.75)  # 24 windows

    def test_ct_comment_names_the_sort(self, tmp_path):
        prof = tmp_path / "p.nc"
        _profile_nc(prof)
        for sort, phrase in (
            ("density", "density-sorted (Thorpe)"),
            ("temperature", "temperature-sorted"),
            ("none", "unsorted"),
        ):
            diag: dict = {}
            _window_stratification_for_profile(
                prof, self.WIN, 0.75, "JAC_T", "JAC_C", "p.nc", sort=sort, diag=diag
            )
            assert phrase in diag["dTdz_comment"], sort
            assert "in-situ" not in diag["dTdz_comment"]

    @pytest.mark.parametrize(
        ("sort", "phrase"),
        [
            (None, "a density-sorted dT/dz would be"),  # the default, temperature
            ("density", "the density-sorted dT/dz is"),
        ],
    )
    def test_noisy_salinity_sets_kappa_and_notice(self, tmp_path, caplog, sort, phrase):
        from odas_tpw.perturb.pipeline import _attach_window_stratification

        prof = tmp_path / "p.nc"
        _profile_nc(prof, salinity_noise=0.2)
        ds = xr.Dataset(coords={"t": ("time", self.WIN)})
        notices: list = []
        kw = {} if sort is None else {"sort": sort}
        with caplog.at_level(logging.WARNING):
            _attach_window_stratification(
                ds, prof, 0.75, "JAC_T", "JAC_C", "p.nc", "dissipation", notices=notices, **kw
            )
        assert ds["N2"].attrs["sort_kappa"] < 0.8
        assert ds["N2"].attrs["stratification"] == (
            f"sort={sort or 'temperature'}; dTdz_source=ct (JAC_T)"
        )
        assert phrase in caplog.text
        assert notices and notices[0]["kappa"] < 0.8

    def test_fp07_gradient_is_not_called_density_biased(self, tmp_path, caplog):
        # sort: density with dTdz_source: fp07 writes a temperature-sorted FP07
        # gradient, so the warning must not call that dT/dz biased low (nor
        # advise the fp07 source it already uses).
        from odas_tpw.perturb.pipeline import _attach_window_stratification

        prof = tmp_path / "p.nc"
        _profile_nc(prof, salinity_noise=0.2)
        ds = xr.Dataset(coords={"t": ("time", self.WIN)})
        with caplog.at_level(logging.WARNING):
            _attach_window_stratification(
                ds, prof, 0.75, "JAC_T", "JAC_C", "p.nc", "dissipation",
                sort="density", dTdz_source="fp07",
            )
        assert ds["N2"].attrs["sort_kappa"] < 0.8
        assert "a density-sorted dT/dz would be" in caplog.text
        assert "biased low" not in caplog.text

    def test_fixed_salinity_has_no_kappa(self, tmp_path):
        prof = tmp_path / "p.nc"
        _profile_nc(prof, salinity_noise=0.2)
        diag: dict = {}
        _window_stratification_for_profile(
            prof, self.WIN, 0.75, "JAC_T", "JAC_C", "p.nc", 35.0, diag=diag
        )
        assert diag["kappa"] is None


class TestNotices:
    def test_quiet_when_nothing_to_say(self):
        assert _stratification_notices({"a.p": {"windows": []}}) == []

    def test_kappa_fallback_and_dropped_lines(self):
        out = _stratification_notices(
            {
                "a.p": {
                    "profile": {"kappa": {"n_low": 2, "n": 3, "worst": 0.4, "worst_P": 175.0}},
                    "windows": [{"kappa": 0.6, "where": "x"}],
                },
                "b.p": {"windows": [{"fp07_fallback": "no FP07 channel", "where": "y"}]},
                "c.p": {"windows": [{"fp07_dropped": {"T2": "flat"}, "where": "z"}]},
            }
        )
        text = "\n".join(out)
        assert "scrambles the density order in 1 file(s)" in text and "lowest 0.40" in text
        assert "(temperature-sorted) is spared" in text  # the default sort
        assert "fell back to the CT temperature in 1 file(s)" in text
        assert "FP07 T2 dropped from dT/dz in 1 file(s): c.p" in text

    def test_kappa_line_follows_the_sort(self):
        rec = {"a.p": {"windows": [{"kappa": 0.6, "where": "x"}]}}
        dens = "\n".join(_stratification_notices(rec, "density"))
        assert "dT/dz is biased low" in dens
        assert "biased low" not in "\n".join(_stratification_notices(rec, "temperature"))
        assert "(in measured order) is spared" in "\n".join(_stratification_notices(rec, "none"))


class TestProfileProduct:
    def _pf(self, salinity_noise=0.0, t2_flat=False):
        from unittest.mock import MagicMock

        rng = np.random.default_rng(5)
        n = 64 * 150
        t = np.arange(n) / 64.0
        P = 150.0 + 0.8 * t
        z = -gsw.z_from_p(P, 0.0)
        T = 18.0 - 0.07 * (z - z[0])
        S = 36.0 - 0.0037 * (z - z[0])
        if salinity_noise:
            k = np.exp(-np.arange(-256, 257) ** 2 / (2 * 64.0**2))
            noise = np.convolve(rng.normal(size=n + 512), k / k.sum(), mode="valid")[:n]
            S = S + salinity_noise * noise / noise.std()
        pf = MagicMock()
        pf.channels = {
            "P": P,
            "JAC_T": T,
            "JAC_C": gsw.C_from_SP(S, T, P),
            "T1": T + 3.1,
            "T2": np.full(n, 16.145) if t2_flat else T + 3.7,
        }
        pf.channel_info = {
            "T1": {"type": "therm", "calibration": "in-situ (Steinhart-Hart order 2 vs JAC_T)"},
            "T2": {"type": "therm"},
        }
        pf.is_fast = lambda name: False
        pf.t_slow, pf.t_fast = t, np.arange(8 * n) / 512.0
        pf.fs_slow, pf.fs_fast = 64.0, 512.0
        return pf, n

    def test_fp07_source_in_profile_product(self):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = self._pf(t2_flat=True)
        out = _inject_slow_stratification(
            pf, [(0, n - 1)], {"window": 2.0, "dTdz_source": "fp07"}, {}, "f.p"
        )
        d = pf.channels["dTdz"]
        np.testing.assert_allclose(np.nanmedian(d), -0.07, rtol=0.01)
        info = pf.channel_info["dTdz"]
        assert info["stratification"] == "sort=temperature; dTdz_source=fp07 (T1)"
        assert "T1 (in-situ (Steinhart-Hart order 2 vs JAC_T))" in info["comment"]
        assert "Dropped: T2" in info["comment"]
        assert out["fp07_dropped"].keys() == {"T2"}
        assert np.isfinite(pf.channels["N2"]).any()

    def test_kappa_recorded_for_noisy_salinity(self, caplog):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = self._pf(salinity_noise=0.2)
        with caplog.at_level(logging.WARNING):
            out = _inject_slow_stratification(
                pf, [(0, n - 1)], {"window": 2.0, "sort": "density"}, {}, "f.p"
            )
        assert out["kappa"]["worst"] < 0.8
        assert "sort_kappa" in pf.channel_info["N2"]["comment"]
        assert "the density-sorted dT/dz is" in caplog.text
        dens = np.nanmedian(pf.channels["dTdz"])
        # ...and the default (temperature) sort brings dT/dz back, with the same
        # kappa and a warning worded for it.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            out_t = _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0}, {}, "f.p")
        np.testing.assert_allclose(np.nanmedian(pf.channels["dTdz"]), -0.07, rtol=0.03)
        assert abs(dens) < 0.9 * abs(np.nanmedian(pf.channels["dTdz"]))
        assert out_t["kappa"] == out["kappa"]
        assert "a density-sorted dT/dz would be" in caplog.text


DATA = __import__("pathlib").Path(__file__).parent / "data"


class TestDensityPathIdentity:
    """N2/dTdz under sort="density" must equal origin/main's (cc5107d) on real data.

    main's default was the density sort; the fixture was made with main's code.
    """

    def test_matches_stored_main_result(self):
        from odas_tpw.processing.mixing import profile_stratification, sorted_stratification
        from odas_tpw.rsi import PFile

        ref = np.load(DATA / "strat_main_cc5107d_SN479_0006.npz")
        pf = PFile(DATA / "SN479_0006.p")
        P = np.asarray(pf.channels["P"], float)
        T = np.asarray(pf.channels["JAC_T"], float)
        SP = gsw.SP_from_C(np.asarray(pf.channels["JAC_C"], float), T, P)
        t = np.asarray(pf.t_slow, float)
        sel = P > 3.0
        tp, N2p, dTp = profile_stratification(P[sel], T[sel], SP[sel], window=2.0, sort="density")
        w = sorted_stratification(ref["win_t"], 1.0, t, P, T, S=SP, sort="density")
        w35 = sorted_stratification(ref["win_t"], 1.0, t, P, T, S=None, sort="density")
        # rtol, not equality: LAPACK may differ in the last bits across platforms.
        for got, key in (
            (tp, "profile_P"), (N2p, "profile_N2"), (dTp, "profile_dTdz"),
            (w.N2, "window_N2"), (w.dTdz, "window_dTdz"),
            (w35.N2, "window35_N2"), (w35.dTdz, "window35_dTdz"),
        ):
            np.testing.assert_allclose(got, ref[key], rtol=1e-10, atol=0, equal_nan=True,
                                       err_msg=key)
        # The default (temperature) sort really is a different computation here:
        # SN479's JAC salinity reorders a density sort (sort_kappa ~0.75).
        wt = sorted_stratification(ref["win_t"], 1.0, t, P, T, S=SP)
        ok = np.isfinite(wt.dTdz) & np.isfinite(ref["window_dTdz"])
        assert np.median(np.abs(wt.dTdz[ok])) > np.median(np.abs(ref["window_dTdz"][ok]))


class TestProcessFileEndToEnd:
    def _run(self, tmp_path, strat):
        import warnings

        from odas_tpw.perturb.gps import GPSFixed
        from odas_tpw.perturb.pipeline import process_file

        dirs = {k: tmp_path / k for k in ("profiles", "diss", "chi")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = process_file(
                DATA / "SN479_0006.p",
                {"chi": {"enable": True}, "stratification": strat},
                GPSFixed(15.0, 145.0),
                dirs,
            )
        return res, dirs

    def test_options_reach_every_product(self, tmp_path):
        res, dirs = self._run(tmp_path, {"sort": "temperature", "dTdz_source": "fp07"})
        assert not res.get("errors")
        for stage in ("profiles", "diss", "chi"):
            files = sorted(dirs[stage].glob("*.nc"))
            assert files, stage
            with xr.open_dataset(files[0]) as ds:
                assert ds["dTdz"].attrs["stratification"] == (
                    "sort=temperature; dTdz_source=fp07 (T1, T2)"
                ), stage
                # The in-situ tag exists only after fp07_calibrate: the profile
                # product's stratification now runs after the calibration.
                assert "in-situ (Steinhart-Hart" in ds["dTdz"].attrs["comment"], stage

    def test_defaults_are_labeled(self, tmp_path):
        _, dirs = self._run(tmp_path, {})
        for stage in ("profiles", "diss", "chi"):
            with xr.open_dataset(sorted(dirs[stage].glob("*.nc"))[0]) as ds:
                assert ds["dTdz"].attrs["stratification"] == (
                    "sort=temperature; dTdz_source=ct (JAC_T)"
                ), stage
                assert "temperature-sorted" in ds["dTdz"].attrs["comment"], stage
                if stage != "profiles":
                    # sort_kappa is computed under every sort (JAC salinity is
                    # per-sample), so the default products keep the diagnostic.
                    assert "sort_kappa" in ds["N2"].attrs, stage

    def test_standard_errors_and_conventions_reach_every_product(self, tmp_path):
        # #284 H3: N2_se/dTdz_se beside N2/dTdz in every product, the sort
        # resolution on them, and the significance gate on the coefficients.
        _, dirs = self._run(tmp_path, {})
        for stage in ("profiles", "diss", "chi"):
            with xr.open_dataset(sorted(dirs[stage].glob("*.nc"))[0]) as ds:
                for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
                    assert name in ds, (stage, name)
                    assert ds[name].attrs["sort_resolution"] == "noise", (stage, name)
                assert ds["N2_se"].dims == ds["N2"].dims, stage
                assert ds["N2_se"].attrs["units"] == "s-2", stage
                assert ds["dTdz_se"].attrs["units"] == "K m-1", stage
                ok = np.isfinite(ds["dTdz"].values)
                assert np.all(ds["dTdz_se"].values[ok] > 0), stage
                assert "noise-limited" in ds["dTdz"].attrs["comment"], stage
        with xr.open_dataset(sorted(dirs["chi"].glob("*.nc"))[0]) as ds:
            for name in ("K_T", "Gamma", "K_rho"):
                assert ds[name].attrs["significance"] == 3.0
            assert "3 x dTdz_se" in ds["K_T"].attrs["comment"]
            assert "3 x N2_se" in ds["K_rho"].attrs["comment"]
            weak = np.abs(ds["dTdz"].values) < 3 * ds["dTdz_se"].values
            assert not np.isfinite(ds["K_T"].values[weak]).any()
            flat = ds["N2"].values < 3 * ds["N2_se"].values
            assert not np.isfinite(ds["K_rho"].values[flat]).any()
            assert not np.isfinite(ds["Gamma"].values[weak | flat]).any()

    def test_pre_284_values_are_labeled_and_ungated(self, tmp_path):
        _, dirs = self._run(tmp_path, {"sort_resolution": "sample", "significance": 0})
        with xr.open_dataset(sorted(dirs["chi"].glob("*.nc"))[0]) as ds:
            assert ds["dTdz"].attrs["sort_resolution"] == "sample"
            assert "raw samples" in ds["dTdz"].attrs["comment"]
            assert ds["K_T"].attrs["significance"] == 0.0
            assert "dTdz_se" not in ds["K_T"].attrs["comment"]
            # No gate: the 1e-4 K/m floor is all that stands between dT/dz and K_T.
            kt = ds["K_T"].values
            assert np.isfinite(kt).any()
            assert np.all(np.abs(ds["dTdz"].values[np.isfinite(kt)]) >= 1e-4)

    def test_fp07_source_carries_its_own_standard_error(self, tmp_path):
        _, dirs = self._run(tmp_path, {"dTdz_source": "fp07"})
        _, dirs_ct = self._run(tmp_path / "ct", {})
        for stage in ("profiles", "diss", "chi"):
            with xr.open_dataset(sorted(dirs[stage].glob("*.nc"))[0]) as ds, xr.open_dataset(
                sorted(dirs_ct[stage].glob("*.nc"))[0]
            ) as ct:
                ok = np.isfinite(ds["dTdz"].values) & np.isfinite(ct["dTdz"].values)
                assert ok.sum() > 10, stage
                se = ds["dTdz_se"].values
                assert np.all(se[ok] > 0), stage
                # The FP07s' own error, not the JAC_T's...
                assert not np.array_equal(se[ok], ct["dTdz_se"].values[ok]), stage
                # ...and on this strongly stratified cast it is the water's misfit
                # to a line, which both probes and the JAC_T share: the mean of
                # two probes does not average it down. The independent-probes
                # form read 0.72-0.73 of the JAC_T's here.
                ratio = np.nanmedian(se[ok] / ct["dTdz_se"].values[ok])
                assert 0.9 < ratio < 1.15, (stage, ratio)
                # N2 stays on the CT pair, and so does its error.
                np.testing.assert_array_equal(ds["N2_se"].values, ct["N2_se"].values)


class TestFastChannelRails:
    def test_rail_is_gated_before_the_boxcar(self, tmp_path):
        # A 58 C rail sample in a fast FP07 channel, box-car averaged first, would
        # become an in-range spike and steepen the gradient several-fold.
        prof = tmp_path / "p.nc"
        _profile_nc(prof, fast=True)
        with xr.open_dataset(prof) as ds:
            ds = ds.load()
        x = ds["T1"].values.copy()
        x[1000::4000] = 58.46
        ds["T1"] = ds["T1"].copy(data=x)
        prof2 = tmp_path / "p2.nc"
        ds.to_netcdf(prof2)
        diag: dict = {}
        _, dTdz, _ = _window_stratification_for_profile(
            prof2, TestWindowFp07.WIN, 2.0, "JAC_T", "JAC_C", "p2.nc", dTdz_source="fp07",
            diag=diag,
        )
        np.testing.assert_allclose(dTdz, -0.07, rtol=0.01)


def _noisy_nc(path, *, ct="own", fp07="own", seconds=60):
    """A profile with real sensor noise; ``"hotel"`` = a 0.5 Hz record interpolated to 64 Hz."""
    rng = np.random.default_rng(11)
    n = 64 * seconds
    t = np.arange(n) / 64.0
    P = 100.0 + 0.7 * t
    z = -gsw.z_from_p(P, 0.0)
    T0 = 18.0 - 0.02 * (z - z[0])
    S = 36.0 - 0.0037 * (z - z[0])

    def hotel(x):
        return np.interp(t, t[::128], x[::128])

    T = T0 + 2e-3 * rng.standard_normal(n)
    C = gsw.C_from_SP(S, T0, P) + 5.5e-3 * rng.standard_normal(n)
    data = {
        "t_slow": ("time_slow", t),
        "P": ("time_slow", P),
        "JAC_T": ("time_slow", hotel(T) if ct == "hotel" else T),
        "JAC_C": ("time_slow", C),
    }
    for i, name in enumerate(("T1", "T2")):
        x = T0 + 3.1 + 0.6 * i + 1e-4 * rng.standard_normal(n)
        data[name] = xr.Variable(
            "time_slow", hotel(x) if fp07 == "hotel" else x, attrs={"sensor_type": "therm"}
        )
    xr.Dataset(data, attrs={"fs_fast": 512.0, "fs_slow": 64.0}).to_netcdf(path)


class TestNoSampleNoise:
    """A channel interpolated onto the slow grid gets no standard error (#284 review)."""

    WIN = np.arange(6.0, 55.0, 2.0)

    def _run(self, tmp_path, **kw):
        from odas_tpw.perturb.pipeline import _window_se_specs, _window_strat_extra

        nc_kw = {k: kw.pop(k) for k in ("ct", "fp07") if k in kw}
        prof = tmp_path / "p.nc"
        _noisy_nc(prof, **nc_kw)
        diag: dict = {}
        out = _window_stratification_for_profile(
            prof, self.WIN, 1.0, "JAC_T", "JAC_C", "p.nc", diag=diag, **kw
        )
        sort = kw.get("sort", "temperature")
        return out, diag, _window_strat_extra(diag, sort), _window_se_specs(diag, sort)

    def test_the_instruments_own_channels_keep_their_errors(self, tmp_path, caplog):
        from odas_tpw.perturb.pipeline import _StratNotices, _window_strat_notice

        with caplog.at_level(logging.WARNING):
            (_, dTdz, _), diag, (n2x, dx), specs = self._run(tmp_path)
            rec = _window_strat_notice(diag, "f.p", "temperature", _StratNotices())
        assert diag["N2_se_void"] == "" and diag["dTdz_se_void"] == ""
        assert np.isfinite(diag["dTdz_se"]).all() and np.isfinite(diag["N2_se"]).all()
        assert "se_void" not in n2x and "se_void" not in dx
        assert "se_void" not in specs["dTdz_se"][1]
        assert not (rec or {}).get("se_void")
        assert "NaN" not in caplog.text
        np.testing.assert_allclose(np.median(dTdz), -0.02, rtol=0.05)

    def test_interpolated_ct_temperature_has_none(self, tmp_path):
        # Before: finite standard errors, a fraction of the honest ones, under
        # a `sort_resolution: noise` label for a sort that had nothing to resolve.
        (N2, dTdz, _), diag, (n2x, dx), specs = self._run(tmp_path, ct="hotel")
        assert np.isfinite(dTdz).all() and np.isfinite(N2).all()
        assert not np.isfinite(diag["dTdz_se"]).any()
        assert not np.isfinite(diag["N2_se"]).any()
        assert diag["dTdz_se_void"].startswith("temperature: no measurable")
        assert diag["N2_se_void"] == diag["dTdz_se_void"]
        for extra in (n2x, dx):
            assert extra["se_void"] == diag["dTdz_se_void"]
        for name in ("N2_se", "dTdz_se"):
            assert specs[name][1]["se_void"] == diag["dTdz_se_void"]

    def test_fp07_gradient_keeps_its_own_error_beside_a_hotel_ct(self, tmp_path):
        _, diag, (n2x, dx), _ = self._run(tmp_path, ct="hotel", dTdz_source="fp07")
        assert np.isfinite(diag["dTdz_se"]).all()
        assert diag["dTdz_se_void"] == "" and "se_void" not in dx
        assert n2x["se_void"].startswith("temperature: ")
        assert not np.isfinite(diag["N2_se"]).any()

    def test_interpolated_fp07_has_none(self, tmp_path):
        _, diag, (n2x, dx), _ = self._run(tmp_path, fp07="hotel", dTdz_source="fp07")
        assert not np.isfinite(diag["dTdz_se"]).any()
        assert "T1: " in dx["se_void"] and "T2: " in dx["se_void"]
        assert "se_void" not in n2x and np.isfinite(diag["N2_se"]).all()

    def test_one_warning_per_file_and_a_run_notice(self, tmp_path, caplog):
        from odas_tpw.perturb.pipeline import _StratNotices, _window_strat_notice

        _, diag, _, _ = self._run(tmp_path, ct="hotel")
        notices = _StratNotices()
        with caplog.at_level(logging.WARNING):
            recs = [_window_strat_notice(diag, "f.p", "temperature", notices) for _ in range(6)]
        hits = [r for r in caplog.records if "N2_se and dTdz_se are NaN" in r.getMessage()]
        assert len(hits) == 1
        assert "significance > 0" in hits[0].getMessage()
        assert all(r["se_void"].startswith("N2_se and dTdz_se are NaN") for r in recs)
        lines = _stratification_notices(
            {"f.p": {"windows": recs}, "g.p": {"windows": []}}
        )
        text = "\n".join(lines)
        assert "1 file(s)" in text and "Files: f.p" in text
        assert "significance > 0" in text

    def test_profile_product(self, caplog):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = TestProfileProduct()._pf()
        rng = np.random.default_rng(4)
        t = pf.t_slow
        T = pf.channels["JAC_T"] + 2e-3 * rng.standard_normal(n)
        pf.channels["JAC_T"] = T
        out = _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0}, {}, "f.p")
        assert "se_void" not in out
        assert "se_void" not in pf.channel_info["dTdz_se"]
        assert np.isfinite(pf.channels["dTdz_se"]).any()
        pf.channels["JAC_T"] = np.interp(t, t[::128], T[::128])
        with caplog.at_level(logging.WARNING):
            out = _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0}, {}, "f.p")
        assert out["se_void"].startswith("N2_se and dTdz_se are NaN (temperature: ")
        for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
            assert pf.channel_info[name]["se_void"].startswith("temperature: "), name
        assert not np.isfinite(pf.channels["dTdz_se"]).any()
        assert not np.isfinite(pf.channels["N2_se"]).any()
        assert np.isfinite(pf.channels["dTdz"]).any()
        assert caplog.text.count("N2_se and dTdz_se are NaN") == 1


class TestSortResolutionLabel:
    """`sort_resolution` is stamped only where a temperature sort ran."""

    WIN = np.array([4.0, 8.0, 12.0, 16.0])

    @pytest.mark.parametrize(("sort", "source", "on_n2", "on_dtdz"), [
        ("temperature", "ct", True, True),
        ("density", "ct", False, False),
        ("none", "ct", False, False),
        ("density", "fp07", False, True),  # an FP07 gradient is temperature-sorted
        ("none", "fp07", False, False),
    ])
    def test_window_products(self, tmp_path, sort, source, on_n2, on_dtdz):
        from odas_tpw.perturb.pipeline import _window_se_specs, _window_strat_attrs

        prof = tmp_path / "p.nc"
        _profile_nc(prof)
        diag: dict = {}
        _, _, note = _window_stratification_for_profile(
            prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc",
            sort=sort, dTdz_source=source, diag=diag,
        )
        n2_attrs, dtdz_attrs = _window_strat_attrs(diag, sort, "dissipation", note)
        specs = _window_se_specs(diag, sort)
        assert ("sort_resolution" in n2_attrs) == on_n2
        assert ("sort_resolution" in specs["N2_se"][1]) == on_n2
        assert ("sort_resolution" in dtdz_attrs) == on_dtdz
        assert ("sort_resolution" in specs["dTdz_se"][1]) == on_dtdz
        if not on_n2:
            assert "sort_resolution" not in n2_attrs.get("comment", "")

    @pytest.mark.parametrize("sort", ["density", "none"])
    def test_profile_product(self, sort):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = TestProfileProduct()._pf()
        _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0, "sort": sort}, {}, "f.p")
        for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
            assert "sort_resolution" not in pf.channel_info[name], name
        _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0}, {}, "f.p")
        for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
            assert pf.channel_info[name]["sort_resolution"] == "noise", name


class TestMeanSe:
    """The FP07 dTdz_se: probes share the water, so their errors do not average down."""

    def test_is_the_mean_of_the_probes(self):
        from odas_tpw.perturb.pipeline import _mean_se

        se = _mean_se([[1.0, 2.0, np.nan, np.nan], [3.0, np.nan, 5.0, np.nan]])
        np.testing.assert_array_equal(se, [2.0, 2.0, 5.0, np.nan])
        # The independent-probes form gave sqrt(1 + 9) / 2 = 1.58 in column 0.
        assert se[0] > np.hypot(1.0, 3.0) / 2

    @pytest.mark.parametrize(("shared", "own", "lo", "hi"), [
        (1e-3, 2e-5, 0.85, 1.15),  # the water's misfit dominates: honest
        (0.0, 1e-3, 0.60, 0.82),  # sensor noise alone: conservative by sqrt(2)
    ])
    def test_z_scores(self, shared, own, lo, hi):
        from odas_tpw.perturb.pipeline import _mean_se
        from odas_tpw.processing.mixing import window_temperature_gradient

        rng = np.random.default_rng(8)
        n = 64 * 60
        t = np.arange(n) / 64.0
        P = 100.0 + 0.7 * t
        tau = np.arange(6.0, 55.0, 2.0)
        z, z_old = [], []
        for _ in range(40):
            water = 18.0 - 0.02 * 0.7 * t + shared * rng.standard_normal(n)
            d, se = zip(*(
                window_temperature_gradient(
                    tau, 1.0, t, P, water + own * rng.standard_normal(n),
                    sort="none", return_se=True,
                )
                for _ in range(2)
            ), strict=True)
            mean = np.nanmean(d, axis=0)
            truth = np.median(mean)  # the estimate is unbiased; CT vs T scales it
            z.append((mean - truth) / _mean_se(se))
            z_old.append((mean - truth) / (np.sqrt(np.nansum(np.square(se), axis=0)) / 2))
        sd, sd_old = np.std(np.concatenate(z)), np.std(np.concatenate(z_old))
        assert lo < sd < hi, sd
        assert sd_old == pytest.approx(np.sqrt(2.0) * sd, rel=0.05)
        if shared:
            assert sd_old > 1.25  # what the independent-probes form claimed
