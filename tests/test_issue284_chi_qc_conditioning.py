"""Issue #284 H2 / M29: chi's default spectral QC conditions K_T and Gamma on epsilon.

The gate itself is unchanged; these tests hold that the products now SAY what
it did (per-window flag, per-bin counts, gate attributes, a run notice) and
that the documented numbers are the package's own.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from odas_tpw.chi.l4_chi import _CHI_FOM_LIMIT, _CHI_K_MAX_RATIO_MIN
from odas_tpw.processing.chi_combine import mk_chi_mean

REPO = Path(__file__).resolve().parents[1]
UNITS = "seconds since 2025-01-16T01:57:58"
NU, KAPPA_T = 1.0e-6, 1.4e-7
K_MAX = 80.0  # cpm: the FP07 band of a ~1 m/s profiler


def _kB(eps):
    return (eps / (NU * KAPPA_T**2)) ** 0.25 / (2 * np.pi)


def _method1_chi_ds(eps):
    """A 2-probe Method-1 chi dataset: kB from epsilon, K_max capped by the band."""
    n = len(eps)
    kmr = np.tile(K_MAX / _kB(eps), (2, 1))
    kmr[1] *= 0.9  # probe 2's band is a little shorter
    win_t = 8.0 + 4.0 * np.arange(n)
    return xr.Dataset(
        {
            "chi": (("probe", "time"), np.array([np.full(n, 1e-8), np.full(n, 4e-8)])),
            "fom": (("probe", "time"), np.ones((2, n))),
            "K_max_ratio": (("probe", "time"), kmr),
            "P_mean": ("time", 10.0 + 0.7 * win_t),
        },
        coords={"t": ("time", win_t, {"units": UNITS}), "probe": np.arange(2)},
        attrs={"diss_length": 2048, "fs_fast": 512.0},
    )


def _profile(tmp_path):
    import gsw

    t = np.arange(8000) / 64.0
    P = 10.0 + 0.7 * t
    T = 20.0 - 0.05 * -gsw.z_from_p(P, 0.0)
    prof = xr.Dataset(
        {
            "P": (["time_slow"], P),
            "JAC_T": (["time_slow"], T),
            "JAC_C": (["time_slow"], gsw.C_from_SP(np.full(t.size, 35.0), T, P)),
        }
    )
    prof["t_slow"] = xr.DataArray(t, dims=["time_slow"], attrs={"units": UNITS})
    path = tmp_path / "prof.nc"
    prof.to_netcdf(path)
    return path


def _mixed(tmp_path, eps, **kwargs):
    from odas_tpw.perturb.pipeline import _add_mixing_quantities

    chi_ds = _method1_chi_ds(eps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi_ds = mk_chi_mean(
            chi_ds, fom_limit=_CHI_FOM_LIMIT, k_max_ratio_min=_CHI_K_MAX_RATIO_MIN
        )
    diss_ds = xr.Dataset(
        {"epsilonMean": (["time"], eps)},
        coords={"t": ("time", chi_ds["t"].values, {"units": UNITS})},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _add_mixing_quantities(chi_ds, diss_ds, _profile(tmp_path), file_label="t", **kwargs)


EPS = np.array([1e-10, 1e-9, 1e-8, 2e-8, 1e-7, 1e-6, 1e-5])
# K_max/kB >= 0.5 on the better probe  <=>  kB <= 160 cpm  <=>  epsilon <= this.
EPS_CEILING = NU * KAPPA_T**2 * (2 * np.pi * K_MAX / _CHI_K_MAX_RATIO_MIN) ** 4


class TestFallbackReason:
    def test_reason_names_the_limit(self):
        n = 5
        fom = np.ones((2, n))
        kmr = np.full((2, n), 0.8)
        fom[:, 1] = 100.0  # no probe in the fom band
        kmr[:, 2] = 0.1  # no probe with K_max_ratio
        fom[:, 3], kmr[:, 3] = 100.0, 0.1  # neither
        fom[0, 4], kmr[1, 4] = 100.0, 0.1  # each limit met, by different probes
        ds = xr.Dataset(
            {
                "chi": (("probe", "time"), np.array([[1e-7] * n, [4e-7] * n])),
                "fom": (("probe", "time"), fom),
                "K_max_ratio": (("probe", "time"), kmr),
            },
            coords={"time": np.arange(float(n)), "probe": np.arange(2)},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = mk_chi_mean(ds, fom_limit=1.15, k_max_ratio_min=0.5)
        reason = out["chiQCFallbackReason"]
        np.testing.assert_array_equal(reason.values, [0, 1, 2, 3, 4])
        assert reason.dtype == np.uint8  # a bitfield: the binners OR-pool uint
        np.testing.assert_array_equal(reason.attrs["flag_masks"], [1, 2, 4])
        assert len(reason.attrs["flag_meanings"].split()) == 3
        np.testing.assert_array_equal(out["chiQCFallback"].values, [0, 1, 1, 1, 1])
        # The gate is unchanged: a fallback window keeps the mean of all probes.
        np.testing.assert_allclose(out["chiMean"].values, 2e-7)
        assert out.attrs["chi_spectral_qc"] == "true"
        assert out.attrs["chi_spectral_qc_fom_limit"] == 1.15
        assert out.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5

    def test_qc_off_says_so(self):
        ds = _method1_chi_ds(EPS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = mk_chi_mean(ds)
        assert out.attrs["chi_spectral_qc"] == "false"
        assert "chi_spectral_qc_fom_limit" not in out.attrs
        assert not out["chiQCFallbackReason"].values.any()


class TestMixingFlag:
    def test_k_max_ratio_gate_is_an_epsilon_ceiling_and_is_flagged(self, tmp_path):
        out = _mixed(tmp_path, EPS)
        above = EPS > EPS_CEILING
        assert above.sum() == 3 and (~above).sum() == 4  # 3.8e-8 W/kg splits EPS
        flag = out["mixing_flag"].values
        assert out["mixing_flag"].dtype == np.uint8
        # Bit 2, and only bit 2, exactly above the analytic ceiling.
        np.testing.assert_array_equal(flag, np.where(above, 2, 0))
        # The gate as it was: no K_T or Gamma above the ceiling, K_rho everywhere.
        np.testing.assert_array_equal(np.isfinite(out["K_T"].values), ~above)
        np.testing.assert_array_equal(np.isfinite(out["Gamma"].values), ~above)
        assert np.isfinite(out["K_rho"].values).all()
        np.testing.assert_array_equal(
            out["epsilon_paired_K_T"].values, np.where(above, np.nan, EPS)
        )
        assert out.attrs["chi_mixing_use_qc_fallback"] == "false"
        for v in ("K_T", "Gamma"):
            assert "K_max_ratio >= 0.5" in out[v].attrs["comment"]
        assert "NOT gated" in out["K_rho"].attrs["comment"]

    def test_fallback_allowed_sets_no_chi_bits(self, tmp_path):
        out = _mixed(tmp_path, EPS, use_chi_qc_fallback=True)
        assert not out["mixing_flag"].values.any()
        assert np.isfinite(out["K_T"].values).all()
        assert out.attrs["chi_mixing_use_qc_fallback"] == "true"
        assert "INCLUDED" in out["K_T"].attrs["comment"]

    def test_zero_iff_all_three_present(self):
        """Every other reason, on random inputs through the real masking."""
        from odas_tpw.perturb.pipeline import _mixing_flag
        from odas_tpw.processing.mixing import mixing_coefficients

        rng = np.random.default_rng(284)
        n = 4000
        chi = 10 ** rng.uniform(-11, -5, n)
        eps = 10 ** rng.uniform(-11, -5, n)
        N2 = 10 ** rng.uniform(-10, -3, n)
        dTdz = 10 ** rng.uniform(-5, -1, n) * rng.choice([-1, 1], n)
        for arr in (chi, eps, N2, dTdz):
            arr[rng.random(n) < 0.05] = np.nan
        fb = rng.random(n) < 0.3
        ds = xr.Dataset({"chiQCFallbackReason": ("time", np.where(fb, 2, 0).astype(np.uint8))})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mix = mixing_coefficients(eps, np.where(fb, np.nan, chi), N2, dTdz)
        flag, attrs = _mixing_flag(ds, chi, fb, eps, N2, dTdz, mix)
        all_three = np.isfinite(mix.K_T) & np.isfinite(mix.Gamma) & np.isfinite(mix.K_rho)
        np.testing.assert_array_equal(flag == 0, all_three)
        assert all_three.sum() > 100 and (flag & 128).any()  # the test has power
        # Each coefficient's own absence is explained by a bit that applies to it.
        k_t_bits = (flag & (1 | 2 | 4 | 8 | 16 | 128)) != 0
        assert k_t_bits[~np.isfinite(mix.K_T)].all()
        assert not (np.isfinite(mix.K_rho) & ((flag & (32 | 64)) != 0)).any()
        assert not (np.isfinite(mix.K_T) & ((flag & (2 | 8 | 16)) != 0)).any()
        assert len(attrs["flag_meanings"].split()) == len(attrs["flag_masks"]) == 8

    def test_legacy_chi_dataset_without_the_reason(self, tmp_path):
        """A chi dataset from before chiQCFallbackReason still gets its flag."""
        from odas_tpw.perturb.pipeline import _add_mixing_quantities

        chi_ds = xr.Dataset(
            {"chiMean": (["time"], np.full(4, 1e-8)),
             "chiQCFallback": (["time"], np.array([0, 1, 0, 0], dtype=np.int8))},
            coords={"t": ("time", 8.0 + 4.0 * np.arange(4), {"units": UNITS})},
            attrs={"diss_length": 2048, "fs_fast": 512.0},
        )
        diss_ds = xr.Dataset(
            {"epsilonMean": (["time"], np.full(4, 1e-9))}, coords={"t": chi_ds["t"]}
        )
        out = _add_mixing_quantities(chi_ds, diss_ds, _profile(tmp_path), file_label="t")
        np.testing.assert_array_equal(np.isfinite(out["K_T"].values), [True, False, True, True])
        # No reason to copy: the window is unexplained by a bit, never mis-explained.
        np.testing.assert_array_equal(out["mixing_flag"].values, [0, 0, 0, 0])


class TestBinnedCounts:
    def _chi_files(self, tmp_path):
        files = []
        for i, eps in enumerate((EPS, EPS[::-1].copy())):
            d = tmp_path / f"p{i}"
            d.mkdir()
            out = _mixed(d, eps)
            path = tmp_path / f"f_prof{i:03d}.nc"
            out.to_netcdf(path)
            files.append(path)
        return files

    @pytest.mark.parametrize("diagnostics", [False, True])
    def test_depth_bins_count_each_coefficients_windows(self, tmp_path, diagnostics):
        from odas_tpw.perturb.binning import bin_chi

        files = self._chi_files(tmp_path)
        b = bin_chi(files, bin_width=100.0, diagnostics=diagnostics)  # one bin holds a cast
        n_low = int((EPS <= EPS_CEILING).sum())
        for v, want in (("n_samples", len(EPS)), ("K_T_n", n_low), ("Gamma_n", n_low),
                        ("K_rho_n", len(EPS))):
            np.testing.assert_array_equal(b[v].values.sum(axis=0), [want, want], err_msg=v)
            assert b[v].attrs["long_name"]
        # One bin, two populations: K_rho's epsilon is not K_T's.
        assert np.all(b["epsilon_paired_K_T"].values[0] < 0.01 * b["epsilon_paired"].values[0])
        assert np.all(b["mixing_flag"].values[0] == 2)  # OR over the bin
        assert b.attrs["chi_spectral_qc"] == "true"
        assert b.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5
        assert b.attrs["chi_spectral_qc_fom_limit"] == 1.15
        assert b.attrs["chi_mixing_use_qc_fallback"] == "false"

    def test_time_bins_count_too(self, tmp_path):
        from odas_tpw.perturb.binning import bin_by_time

        files = self._chi_files(tmp_path)
        for f in files:  # the time binner reads a variable named `time`
            with xr.open_dataset(f, decode_times=False) as ds:
                ds = ds.load()
            ds["time"] = ("time", ds["t"].values)
            ds.to_netcdf(f)
        b = bin_by_time(files, bin_width=1000.0)
        n_low = int((EPS <= EPS_CEILING).sum())
        assert b["n_samples"].values.sum() == 2 * len(EPS)
        assert b["K_T_n"].values.sum() == 2 * n_low
        assert b["K_rho_n"].values.sum() == 2 * len(EPS)
        assert b.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5

    def test_products_without_mixing_gain_nothing(self, tmp_path):
        from odas_tpw.perturb.binning import bin_by_depth

        ds = xr.Dataset({"T": ("time", np.arange(10.0)), "depth": ("time", np.arange(10.0))})
        ds.to_netcdf(tmp_path / "a_prof001.nc")
        b = bin_by_depth([tmp_path / "a_prof001.nc"])
        assert set(b.data_vars) == {"T"}
        assert not any(k.startswith("chi_") for k in b.attrs)

    def test_disagreeing_inputs_are_marked_mixed(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        got = _merge_global_attrs(
            [{"chi_spectral_qc": "true", "chi_spectral_qc_K_max_ratio_min": 0.5},
             {},
             {"chi_spectral_qc": "false", "chi_spectral_qc_K_max_ratio_min": 0.5}]
        )
        assert got == {"chi_spectral_qc": "mixed", "chi_spectral_qc_K_max_ratio_min": 0.5}

    def test_combo_schema_covers_the_new_variables(self):
        from odas_tpw.perturb.netcdf_schema import CHI_SCHEMA

        for v in ("mixing_flag", "chiQCFallbackReason", "epsilon_paired_K_T", "n_samples",
                  "K_T_n", "Gamma_n", "K_rho_n"):
            assert CHI_SCHEMA[v]["long_name"] and CHI_SCHEMA[v]["units"]


class TestRunNotice:
    def test_tally_and_notice(self, tmp_path):
        from odas_tpw.perturb.pipeline import _mixing_gate_notices, _tally_mixing_gate

        result: dict = {}
        _tally_mixing_gate(result, _mixed(tmp_path, EPS))
        rec = result["chi_mixing_gate"]
        assert rec["n"] == 7 and rec["n_kmr"] == 3
        assert rec["eps_max_gamma"] == 2e-8  # the largest epsilon below the ceiling
        (line,) = _mixing_gate_notices({"a": rec})
        assert "3 of 7 chi windows (43%)" in line and "2.0e-08 W/kg" in line
        assert "K_max_ratio" in line and "K_rho is not gated" in line

    def test_quiet_run_is_silent(self):
        from odas_tpw.perturb.pipeline import _mixing_gate_notices

        assert _mixing_gate_notices({}) == []
        assert _mixing_gate_notices({"a": {"n": 0, "n_kmr": 0, "eps_max_gamma": 0.0}}) == []
        # 10% exactly is not "more than 10%"; the files are pooled, not judged singly.
        quiet = {"a": {"n": 90, "n_kmr": 10, "eps_max_gamma": 1e-8},
                 "b": {"n": 10, "n_kmr": 0, "eps_max_gamma": 3e-8}}
        assert _mixing_gate_notices(quiet) == []
        quiet["b"]["n_kmr"] = 1
        (line,) = _mixing_gate_notices(quiet)
        assert "11 of 100" in line and "3.0e-08" in line

    def test_no_mixing_no_tally(self):
        from odas_tpw.perturb.pipeline import _tally_mixing_gate

        result: dict = {}
        _tally_mixing_gate(result, xr.Dataset({"chiMean": ("time", np.ones(3))}))
        assert result == {}


class TestDocumentation:
    def test_template_and_defaults_carry_the_keys(self):
        import yaml

        from odas_tpw.perturb.config import _TEMPLATE, DEFAULTS

        chi = yaml.safe_load(_TEMPLATE)["chi"]
        assert chi["spectral_qc"] is DEFAULTS["chi"]["spectral_qc"] is True
        assert chi["mixing_use_qc_fallback"] is DEFAULTS["chi"]["mixing_use_qc_fallback"] is False

    def test_config_reference_has_the_rows(self):
        text = (REPO / "docs" / "perturb" / "configuration.md").read_text(encoding="utf-8")
        chi = text.split("### `chi`")[1].split("### `ctd`")[0]
        assert "| `spectral_qc` | bool | `true` |" in chi
        assert "| `mixing_use_qc_fallback` | bool | `false` |" in chi
        assert f"[1/{_CHI_FOM_LIMIT:g}, {_CHI_FOM_LIMIT:g}]" in chi
        assert f"`K_max_ratio >= {_CHI_K_MAX_RATIO_MIN:g}`" in chi

    def test_docs_no_longer_say_the_wrong_things(self):
        for rel in ("docs/chi_mathematics.md", "docs/epsilon_mathematics.md", "CLAUDE.md"):
            text = (REPO / rel).read_text(encoding="utf-8")
            assert "0.5 mean most variance is extrapolated" not in text, rel
            assert "not yet enforced as hard filters" not in text, rel
            assert "77%" in text, rel
        for rel in ("docs/mixing_efficiency.md", "docs/validation_and_limitations.md"):
            text = (REPO / rel).read_text(encoding="utf-8")
            assert "39%" in text and "45x" in text and "25%" in text and "11x" in text, rel

    def test_resolved_fraction_at_the_gate_is_77_percent(self):
        """The documented numbers, from the package's own model spectra."""
        from scipy.integrate import cumulative_trapezoid

        from odas_tpw.chi.batchelor import kraichnan_grad
        from odas_tpw.scor160.nasmyth import X_95, nasmyth_nondim

        def cdf(x, s):
            c = cumulative_trapezoid(s, x, initial=0.0)
            return c / c[-1]

        k = np.logspace(-4, 2, 200001)  # in units of kB
        c = cdf(k, kraichnan_grad(k, 1.0, 1.0))
        assert np.interp(_CHI_K_MAX_RATIO_MIN, k, c) == pytest.approx(0.770, abs=0.002)
        assert np.interp(0.5, c, k) == pytest.approx(0.30, abs=0.005)
        x = np.logspace(-6, 1, 200001)
        c = cdf(x, nasmyth_nondim(x))
        assert np.interp(0.5 * X_95, x, c) == pytest.approx(0.77, abs=0.005)
        assert np.interp(0.5, c, x) / X_95 == pytest.approx(0.30, abs=0.005)
