"""rsi-tpw pipeline: what its background stratification is computed from (#284).

The pipeline handed the stratification the slow temperature, salinity and
pressure as interpolated onto the fast grid. On that grid the noise-resolved
sort is inert (no sample noise is left to measure) and a fitted line counts
every slow sample fs_fast/fs_slow times, so the product was stamped
``sort_resolution = noise`` over values identical to the raw-sample sort's and
standard errors ~sqrt(8) too small.
"""

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

SAMPLE_FILE = Path(__file__).parent / "data" / "SN479_0006.p"

# N2 and dTdz of main (27aeaa1, before either key existed) on SAMPLE_FILE's
# 49 chi windows, at windows 0, 10, 31 and 48, and the medians. The legacy
# settings reproduced all 49 bit for bit on the machine that wrote this; the
# tolerance below is for other platforms' linear algebra.
MAIN = {
    "N2": ([1.2408562797128918e-05, 7.256157590144181e-05, 2.488703657218946e-05,
            0.0001644344153312856], 0.0001271963403334425),
    "dTdz": ([-0.005191683188987393, -0.01862856125952552, -0.008369774809019678,
              -0.082150615907379], -0.044882385781796805),
}
# K_T (through Method-1 chi's kB) and K_rho use epsilon, and this pipeline has
# no option for the epsilon estimator of before #284 (H5, M1, M2). So these are
# NOT main's values: they are the legacy stratification with the present
# epsilon, pinned when the two changes met. Against main (27aeaa1) they are
# 1.009x in K_T and 1.04-1.15x in K_rho at these windows (medians 1.009, 1.004).
LEGACY_STRAT_PRESENT_EPSILON = {
    "K_T": ([np.nan, np.nan, 0.0003044171731626154, 3.2660498223682446e-05],
            7.742484939111518e-05),
    "K_rho": ([1.7341537854357405, np.nan, 6.32138503428439e-05, 4.026749100115379e-06],
              9.52160900454792e-05),
}
AT = [0, 10, 31, 48]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    if not SAMPLE_FILE.exists():
        pytest.skip("Test data not available")
    from odas_tpw.rsi.pipeline import run_pipeline

    out = {}
    for label, kw in (
        ("default", {}),
        # main also predates the resolution criterion of chi's soft QC
        # (2026-12): its K_T is gated on K_max_ratio >= 0.5.
        (
            "legacy",
            {"sort_resolution": "sample", "significance": 0, "chi_qc_criterion": "k_max_ratio"},
        ),
        ("sample", {"sort_resolution": "sample"}),
    ):
        d = tmp_path_factory.mktemp(label)
        handler = _Capture()
        log = logging.getLogger("odas_tpw.rsi.pipeline")
        log.addHandler(handler)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_pipeline([SAMPLE_FILE], d, **kw)
        finally:
            log.removeHandler(handler)
        path = d / SAMPLE_FILE.stem / "profile_001" / "L4_chi_epsilon.nc"
        with xr.open_dataset(path) as ds:
            out[label] = (ds.load(), [r.getMessage() for r in handler.records])
    return out


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _void_warnings(messages):
    return [m for m in messages if "N2_se and/or dTdz_se are NaN" in m]


class TestDefault:
    def test_stratification_is_no_longer_the_interpolated_grids(self, runs):
        ds, _ = runs["default"]
        assert ds.sizes["time"] == 49
        for name in ("N2", "dTdz"):
            at, median = MAIN[name]
            got = ds[name].values
            # Every pinned window moved (before the fix: bit-identical to main)...
            assert not np.any(np.isclose(got[AT], at, rtol=1e-9, atol=0)), name
            # ...by little: the cast is strongly stratified, so the raw-sample
            # sort had little noise to order. Measured 0.982-1.009 (N2) and
            # 0.996-1.004 (dTdz) over the 49 windows.
            np.testing.assert_allclose(got[AT], at, rtol=0.03, err_msg=name)
            assert np.median(got) == pytest.approx(median, rel=0.01), name

    def test_standard_errors_come_from_the_slow_samples(self, runs):
        ds, messages = runs["default"]
        se = ds["dTdz_se"].values
        assert np.isfinite(se).all() and np.isfinite(ds["N2_se"].values).all()
        # 6.1e-4 K/m; the interpolated grid gave 2.1e-4 (1/2.84, 2.72-3.06).
        assert 5.0e-4 < np.median(se) < 7.5e-4
        # A JAC_T's 2.1 mK cannot do better than sigma / sqrt(Sxx): 2.9e-5 K/m
        # for the 512 slow samples of an 8-s chi window at this cast's 1.4 m/s
        # (11 m). The interpolated grid claimed 2.0e-5 in the quietest window.
        assert se.min() > 2.9e-5
        for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
            assert "se_void" not in ds[name].attrs, name
        assert not _void_warnings(messages)

    def test_attributes_describe_what_ran(self, runs):
        ds, _ = runs["default"]
        for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
            assert ds[name].attrs["sort_resolution"] == "noise", name
        assert "slow-rate samples" in ds["N2"].attrs["comment"]
        assert "noise-limited" in ds["dTdz"].attrs["comment"]
        for name in ("K_T", "Gamma", "K_rho"):
            assert ds[name].attrs["significance"] == 3.0, name
        weak = np.abs(ds["dTdz"].values) < 3 * ds["dTdz_se"].values
        flat = ds["N2"].values < 3 * ds["N2_se"].values
        assert not np.isfinite(ds["K_T"].values[weak]).any()
        assert not np.isfinite(ds["K_rho"].values[flat]).any()
        assert np.isfinite(ds["K_T"].values).sum() >= 10


class TestLegacy:
    def test_reproduces_main(self, runs):
        ds, _ = runs["legacy"]
        for name, (at, median) in {**MAIN, **LEGACY_STRAT_PRESENT_EPSILON}.items():
            got = ds[name].values
            np.testing.assert_allclose(got[AT], at, rtol=1e-9, atol=0, err_msg=name)
            assert np.nanmedian(got) == pytest.approx(median, rel=1e-9), name
        assert np.isfinite(ds["K_T"].values).sum() == 15
        assert np.isfinite(ds["K_rho"].values).sum() == 46

    def test_says_what_it_is(self, runs):
        ds, messages = runs["legacy"]
        for name in ("N2", "dTdz", "N2_se", "dTdz_se"):
            assert ds[name].attrs["sort_resolution"] == "sample", name
        assert "fast grid" in ds["N2"].attrs["comment"]
        assert ds["K_T"].attrs["significance"] == 0.0
        assert "dTdz_se" not in ds["K_T"].attrs["comment"]
        # The interpolated grid gives no standard error, and says so, once.
        for name in ("N2_se", "dTdz_se"):
            assert not np.isfinite(ds[name].values).any(), name
            assert ds[name].attrs["se_void"].startswith("temperature: "), name
        hits = _void_warnings(messages)
        assert len(hits) == 1
        assert "gate is off" in hits[0]

    def test_sample_with_the_gate_on_passes_nothing_and_warns(self, runs):
        ds, messages = runs["sample"]
        np.testing.assert_array_equal(ds["N2"].values, runs["legacy"][0]["N2"].values)
        for name in ("K_T", "Gamma", "K_rho"):
            assert not np.isfinite(ds[name].values).any(), name
            assert ds[name].attrs["significance"] == 3.0
        hits = _void_warnings(messages)
        assert len(hits) == 1
        assert "K_T, Gamma and K_rho are NaN" in hits[0] and "significance: 0" in hits[0]


class TestOptions:
    @pytest.mark.parametrize(("res", "sig"), [
        ("block", None), (None, -1.0), (None, float("nan")), (None, True), (None, "3"),
    ])
    def test_bad_values_are_rejected_before_any_work(self, tmp_path, res, sig):
        from odas_tpw.rsi.pipeline import resolve_stratification_options, run_pipeline

        with pytest.raises(ValueError, match=r"sort_resolution|significance"):
            resolve_stratification_options(res, sig)
        with pytest.raises(ValueError, match=r"sort_resolution|significance"):
            run_pipeline([tmp_path / "absent.p"], tmp_path, sort_resolution=res, significance=sig)

    def test_defaults(self):
        from odas_tpw.rsi.config import DEFAULTS
        from odas_tpw.rsi.pipeline import resolve_stratification_options

        assert resolve_stratification_options(None, None) == ("noise", 3.0)
        assert resolve_stratification_options("sample", 0) == ("sample", 0.0)
        assert DEFAULTS["stratification"] == {"sort_resolution": "noise", "significance": 3.0}

    def test_config_section(self, tmp_path):
        from odas_tpw.rsi.config import generate_template, load_config, validate_config

        cfg = load_config(generate_template(tmp_path / "t.yaml"))
        assert cfg["stratification"] == {"sort_resolution": "noise", "significance": 3.0}
        validate_config({"stratification": {"sort_resolution": "sample", "significance": 0}})
        with pytest.raises(ValueError, match=r"\[stratification\].*sort_resolution"):
            validate_config({"stratification": {"sort_resolution": "blocks"}})
        with pytest.raises(ValueError, match=r"\[stratification\].*significance"):
            validate_config({"stratification": {"significance": -2}})
        with pytest.raises(ValueError):
            validate_config({"stratification": {"sort": "density"}})

    def test_cli_flags_override_the_config(self, tmp_path):
        from odas_tpw.rsi.cli import _extract_cli_overrides, _merge_for_section

        cfg = tmp_path / "c.yaml"
        cfg.write_text("stratification:\n  sort_resolution: sample\n  significance: 0\n")
        args = argparse.Namespace(config=str(cfg), sort_resolution=None, significance=None)
        assert _extract_cli_overrides(args, "stratification") == {}
        merged = _merge_for_section(args, "stratification")
        assert (merged["sort_resolution"], merged["significance"]) == ("sample", 0)
        args = argparse.Namespace(config=str(cfg), sort_resolution="noise", significance=2.5)
        merged = _merge_for_section(args, "stratification")
        assert (merged["sort_resolution"], merged["significance"]) == ("noise", 2.5)
        args = argparse.Namespace(config=None, sort_resolution=None, significance=None)
        merged = _merge_for_section(args, "stratification")
        assert (merged["sort_resolution"], merged["significance"]) == ("noise", 3.0)
