"""rsi paths added by the #284 fixes that the main suites do not reach.

``rsi-tpw pipeline`` refuses a bad stratification or soft-QC option before any
work; the pipeline's stratification inputs (slow samples, with a salinity
read at the slow sample times) and its one WARNING per file for void standard
errors; the per-profile NetCDF writer's seabed datum, hotel-measured index and
``se_void`` attribute; and the chi dataset's shape check.
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

DATA = Path(__file__).parent / "data"
SN479 = DATA / "SN479_0006.p"
BENCH = DATA / "VMP142_bench.p"


# --- rsi-tpw pipeline: refused before any work -------------------------------------------


class TestPipelineRefusesBadOptions:
    @pytest.fixture
    def run(self, tmp_path, monkeypatch, capsys):
        from odas_tpw.rsi import pipeline as rp
        from odas_tpw.rsi.cli import main

        (tmp_path / "x.p").write_bytes(b"")  # never opened: refused first

        def no_work(*a, **kw):
            raise AssertionError("run_pipeline must not be reached")

        monkeypatch.setattr(rp, "run_pipeline", no_work)

        def _run(*flags: str) -> str:
            argv = ["rsi-tpw", "pipeline", str(tmp_path / "x.p"), "-o", str(tmp_path / "o")]
            monkeypatch.setattr(sys, "argv", [*argv, *flags])
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 2
            return capsys.readouterr().err

        return _run

    def test_negative_significance(self, run):
        err = run("--significance", "-1")
        assert "Error: significance=-1.0: expected a finite number >= 0" in err

    def test_non_finite_significance(self, run):
        err = run("--significance", "nan")
        assert "Error: significance=nan: expected a finite number >= 0" in err

    def test_var_resolved_min_above_one(self, run):
        err = run("--var-resolved-min", "1.5")
        assert "Error: var_resolved_min: a fraction of the model variance, at most 1" in err

    def test_k_max_ratio_min_not_positive(self, run):
        err = run("--k-max-ratio-min", "0")
        assert "Error: k_max_ratio_min: must be a positive finite number, got 0.0" in err


# --- the stratification inputs -----------------------------------------------------------


def _l1(n_fast=80, n_slow=10, salinity_slow_size=None):
    t = np.arange(n_fast) / 8.0
    ts = t[::8]
    assert ts.size == n_slow
    sal = 34.0 + 0.01 * np.arange(n_fast)
    return SimpleNamespace(
        time=t, pres=t * 0.5, temp=10.0 - t * 0.1, salinity=sal, n_time=n_fast,
        time_slow=ts, pres_slow=ts * 0.5, temp_slow=10.0 - ts * 0.1,
        salinity_slow=sal[::8][: salinity_slow_size if salinity_slow_size is not None else n_slow],
    )


class TestStratificationInputs:
    def test_scalar_salinity_rides_with_the_slow_samples(self):
        from odas_tpw.rsi.pipeline import _stratification_inputs

        l1 = _l1()
        t, P, T, S = _stratification_inputs(l1, 35.0)
        assert t is l1.time_slow and P is l1.pres_slow and T is l1.temp_slow
        assert S == 35.0

    def test_a_fast_grid_salinity_is_read_at_the_slow_times(self):
        from odas_tpw.rsi.pipeline import _stratification_inputs

        l1 = _l1()
        user = 30.0 + 0.5 * l1.time  # not L1's own series, on the fast grid
        t, _P, _T, S = _stratification_inputs(l1, user)
        assert t is l1.time_slow
        np.testing.assert_allclose(S, 30.0 + 0.5 * l1.time_slow)

    def test_l1_salinity_without_a_slow_twin_is_interpolated(self):
        from odas_tpw.rsi.pipeline import _stratification_inputs

        l1 = _l1(salinity_slow_size=3)  # salinity_slow does not match the slow grid
        _t, _P, _T, S = _stratification_inputs(l1, l1.salinity)
        np.testing.assert_allclose(S, np.interp(l1.time_slow, l1.time, l1.salinity))

    def test_l1_salinity_with_its_slow_twin_uses_it(self):
        from odas_tpw.rsi.pipeline import _stratification_inputs

        l1 = _l1()
        _t, _P, _T, S = _stratification_inputs(l1, l1.salinity)
        assert S is l1.salinity_slow

    def test_a_salinity_on_neither_grid_passes_through(self):
        from odas_tpw.rsi.pipeline import _stratification_inputs

        l1 = _l1()
        odd = np.full(7, 33.0)
        _t, _P, _T, S = _stratification_inputs(l1, odd)
        assert S is odd


@pytest.mark.skipif(not SN479.exists(), reason="SN479 fixture missing")
def test_void_standard_errors_warn_once_per_file(tmp_path, monkeypatch):
    """Two profiles of one file, both on the fast grid (sort_resolution: sample,
    which gives no standard errors): each product says so in ``se_void``, and
    the file gets ONE warning, not one per profile."""
    import odas_tpw.rsi.profile as rprof
    from odas_tpw.rsi.pipeline import run_pipeline

    orig = rprof.get_profiles

    def two(*a, **kw):
        s, e = orig(*a, **kw)[0]
        m = (s + e) // 2
        return [(s, m), (m + 1, e)]

    monkeypatch.setattr(rprof, "get_profiles", two)
    msgs: list[str] = []

    class _H(logging.Handler):
        def emit(self, record):
            msgs.append(record.getMessage())

    h = _H(level=logging.WARNING)
    log = logging.getLogger("odas_tpw.rsi.pipeline")
    log.addHandler(h)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_pipeline([SN479], tmp_path, sort_resolution="sample", significance=0)
    finally:
        log.removeHandler(h)
    products = sorted((tmp_path / SN479.stem).glob("profile_*/L4_chi_epsilon.nc"))
    assert [p.parent.name for p in products] == ["profile_001", "profile_002"]
    for p in products:
        with xr.open_dataset(p) as ds:
            assert ds["N2_se"].attrs["se_void"].startswith("temperature: ")
    void = [m for m in msgs if "N2_se and/or dTdz_se are NaN" in m]
    assert len(void) == 1
    assert void[0].startswith("SN479_0006.p: ") and "gate is off" in void[0]


# --- the per-profile NetCDF writer --------------------------------------------------------


@pytest.mark.skipif(not BENCH.exists(), reason="VMP142 bench fixture missing")
class TestProfileWriter:
    def _extract(self, tmp_path, **kw):
        from odas_tpw.rsi.p_file import PFile
        from odas_tpw.rsi.profile import extract_profiles

        pf = PFile(BENCH)
        n = pf.t_slow.size
        s, e = 1000, 2000
        inside = np.zeros(n, dtype=bool)
        inside[s + 5 :: 64] = True  # real samples within the profile
        outside = np.zeros(n, dtype=bool)
        outside[:s:64] = True  # real samples only BEFORE the profile
        pf.hotel_measured = {"JAC_T": inside, "JAC_C": outside}
        paths = extract_profiles(pf, tmp_path, profiles=[(s, e)], **kw)
        assert len(paths) == 1
        return paths[0], inside[s : e + 1]

    def test_bottom_depth_carries_its_attributes(self, tmp_path):
        from odas_tpw.rsi.profile import BOTTOM_DEPTH_ATTRS

        path, _ = self._extract(tmp_path, bottom_depths=[123.4])
        with xr.open_dataset(path) as ds:
            assert float(ds["bottom_depth"]) == pytest.approx(123.4)
            for k, v in BOTTOM_DEPTH_ATTRS.items():
                assert ds["bottom_depth"].attrs[k] == v, k

    def test_hotel_measured_index_only_where_the_profile_has_real_samples(self, tmp_path):
        from odas_tpw.rsi.profile import HOTEL_MEASURED_ATTR

        path, local = self._extract(tmp_path)
        with xr.open_dataset(path) as ds:
            np.testing.assert_array_equal(
                ds["JAC_T"].attrs[HOTEL_MEASURED_ATTR], np.flatnonzero(local)
            )
            # No real sample of JAC_C inside the profile: no (empty) index.
            assert HOTEL_MEASURED_ATTR not in ds["JAC_C"].attrs


def test_channel_attrs_carry_se_void():
    from odas_tpw.rsi.profile import _channel_attrs

    info = {"units": "s-2", "type": "derived", "se_void": "temperature: interpolated"}
    attrs = _channel_attrs("N2_se", "time_slow", info, None)
    assert attrs["se_void"] == "temperature: interpolated"
    assert "se_void" not in _channel_attrs("N2_se", "time_slow", {"units": "s-2", "type": "x"},
                                           None)


# --- the chi dataset's shape check --------------------------------------------------------


def test_chi_dataset_refuses_a_misshapen_var_resolved_sensor():
    import inspect

    from odas_tpw.rsi.chi_io import _build_chi_dataset

    params = inspect.signature(_build_chi_dataset).parameters
    kw = {name: np.zeros((2, 4)) for name, p in params.items() if p.default is inspect._empty}
    kw.update(therm_names=["T1", "T2"], fp07_model="single_pole", spectrum_model="kraichnan",
              fit_method="iterative", fft_length=256, diss_length=1024, overlap=512,
              fs_fast=512.0, dof_spec=13.3, f_AA=98.0)
    want = r"var_resolved_sensor shape \(2, 3\) != fom shape \(2, 4\)"
    with pytest.raises(ValueError, match=want):
        _build_chi_dataset(**kw, var_resolved_sensor_out=np.zeros((2, 3)))
