# Dec-2026, Claude and Pat Welch, pat@mousebrains.com
"""Branches of the issue-#284 perturb changes that no other test reaches.

Each test asserts what the branch does: the text, mask, attribute or count it
produces, on small synthetic inputs.
"""

import numpy as np
import pytest
import xarray as xr

from odas_tpw.perturb import pipeline as pl
from odas_tpw.processing import mixing as mx
from odas_tpw.rsi.profile import BOTTOM_DEPTH_ATTRS, HOTEL_MEASURED_ATTR

# ---------------------------------------------------------------------------
# Small helpers of the stratification standard errors
# ---------------------------------------------------------------------------


class TestSeVoidText:
    def test_only_the_dtdz_error_void(self):
        assert pl._se_void_text("", "temperature: held") == "dTdz_se is NaN (temperature: held)"

    def test_each_combination_names_what_is_void(self):
        assert pl._se_void_text("a", "b") == "N2_se and dTdz_se are NaN (a)"
        assert pl._se_void_text("a", "") == "N2_se is NaN (a)"
        assert pl._se_void_text("", "") == ""


class TestProfileMeasuredMask:
    def _prof(self, n=8):
        ds = xr.Dataset({"sal": ("time_slow", np.arange(float(n)))})
        ds["sal"].attrs[HOTEL_MEASURED_ATTR] = np.array([1, 4, 99, -3], dtype=np.int32)
        return ds

    @pytest.mark.parametrize("name", [None, "", "JAC_C"])
    def test_no_name_or_a_name_not_in_the_profile_is_none(self, name):
        assert pl._profile_measured_mask(self._prof(), name, 8) is None

    def test_a_marked_variable_gives_its_in_range_indices(self):
        mask = pl._profile_measured_mask(self._prof(), "sal", 8)
        np.testing.assert_array_equal(np.flatnonzero(mask), [1, 4])


def test_bottom_depth_scalar_carries_its_attrs():
    out = pl._scalars_to_dataarrays({"lat": 15.0, "bottom_depth": 812.5})
    assert set(out) == {"lat", "bottom_depth"}
    assert float(out["bottom_depth"].values) == 812.5
    assert out["bottom_depth"].values.dtype == np.float64
    assert out["bottom_depth"].attrs == BOTTOM_DEPTH_ATTRS
    # A copy: editing the product's attributes leaves the shared constant alone.
    out["bottom_depth"].attrs["units"] = "m"
    assert BOTTOM_DEPTH_ATTRS["units"] == "dbar"


# ---------------------------------------------------------------------------
# _slow_fp07_gradient: each cast's own void reason, pooled over the casts
# ---------------------------------------------------------------------------


class _PF:
    """The PFile attributes _slow_fp07_gradient reads."""

    def __init__(self, P, channels, t_slow):
        self.channels = {"P": P, **channels}
        self.channel_info = {name: {"type": "therm"} for name in channels}
        self.fs_fast, self.fs_slow = 512.0, 64.0
        self.t_slow = t_slow
        self.t_fast = None


def test_slow_fp07_void_reason_is_each_casts():
    # Two casts of one probe, neither with measurable sample noise, for
    # different reasons: a held 1 Hz record, then a linearly interpolated one.
    # Each cast's void states its own reason; the file's pools them, the
    # first reason with the count.
    n1 = 64 * 60
    rng = np.random.default_rng(0)
    cast_P = 10.0 + 0.5 * np.arange(n1) / 64.0
    P = np.concatenate([cast_P, cast_P])
    truth = 18.0 - 0.05 * (cast_P - 10.0)
    real = np.arange(0, n1, 64)
    held = np.repeat(truth[real] + 1e-3 * rng.standard_normal(real.size), 64)
    interp = np.interp(np.arange(n1), real, truth[real] + 1e-3 * rng.standard_normal(real.size))
    first, second = mx.sample_independence(held), mx.sample_independence(interp)
    assert first and second and first != second  # the premise
    assert "repeat the one before" in first

    pf = _PF(P, {"T1": np.concatenate([held, interp])}, np.arange(2 * n1) / 64.0)
    dTdz, info = pl._slow_fp07_gradient(
        pf, [(0, n1 - 1), (n1, 2 * n1 - 1)], 2.0, "temperature", None, "f.p", None
    )
    # Both casts gave a gradient, so both reached the void check.
    assert np.isfinite(dTdz[:n1]).any() and np.isfinite(dTdz[n1:]).any()
    assert info["probes"] == [("T1", "embedded coefficients")] and info["dropped"] == {}
    assert info["cast_se_void"] == [f"T1: {first}", f"T1: {second}"]
    assert info["se_void"] == f"T1: {first} (all 2 profiles)" and info["se_basis"] == ""
    assert not np.isfinite(info["se"]).any()


# ---------------------------------------------------------------------------
# _window_stratification_for_profile: a refilled hotel salinity sample is not real
# ---------------------------------------------------------------------------


def test_refilled_hotel_salinity_samples_are_not_counted_as_real(tmp_path):
    # A 1 Hz salinity interpolated to 64 Hz, every real sample marked, two of
    # them NaN in the per-profile file. The window path interp-fills those two,
    # and the standard error must not rest on them: 58 real samples, not 60.
    n = 64 * 60
    t = np.arange(n) / 64.0
    P = 100.0 + 0.3 * t
    rng = np.random.default_rng(1)
    T = 18.0 - 0.03 * (P - 100.0) + 5e-4 * rng.standard_normal(n)
    real = np.arange(0, n, 64)
    S = np.interp(
        t, t[real], 35.0 - 0.004 * (P[real] - 100.0) + 2e-3 * rng.standard_normal(real.size)
    )
    S[real[[10, 20]]] = np.nan
    ds = xr.Dataset({"P": ("time_slow", P), "JAC_T": ("time_slow", T), "SP": ("time_slow", S)})
    ds["t_slow"] = xr.DataArray(t, dims=["time_slow"])
    ds["SP"].attrs[HOTEL_MEASURED_ATTR] = real.astype(np.int32)
    ds.to_netcdf(tmp_path / "p.nc")

    diag: dict = {}
    _, _, sal_note = pl._window_stratification_for_profile(
        tmp_path / "p.nc", np.arange(4.0, 56.0, 2.0), 2.0, "JAC_T", "JAC_C", "p.nc",
        "hotel:SP", diag=diag,
    )
    assert sal_note.startswith("salinity from hotel channel 'SP'")
    assert "2/3840 non-finite salinity samples interpolated" in sal_note
    basis = diag["N2_se_basis"]
    assert basis.startswith(mx.SALINITY_BASIS)
    assert f"from its {real.size - 2} real samples" in basis
    assert diag["N2_se_void"] == ""


# ---------------------------------------------------------------------------
# _tally_mixing_gate: a product without a Gamma leaves the epsilon ceiling alone
# ---------------------------------------------------------------------------


def _chi_product(eps, gamma, flag, method="epsilon"):
    n = len(eps)
    return xr.Dataset(
        {
            "mixing_flag": ("time", np.asarray(flag, dtype=np.uint8)),
            "chiMean": ("time", np.full(n, 1e-9)),
            "epsilon_paired": ("time", np.asarray(eps, dtype=float)),
            "Gamma": ("time", np.asarray(gamma, dtype=float)),
        },
        attrs={"chi_method": method, "chi_spectral_qc_criterion": "var_resolved"},
    )


def test_tally_without_a_gamma_keeps_the_largest_epsilon_seen():
    result: dict = {}
    pl._tally_mixing_gate(result, _chi_product([1e-9, 3e-8], [0.2, 0.1], [0, 0]))
    assert result["chi_mixing_gate"]["eps_max_gamma"] == pytest.approx(3e-8)
    # A product in which no window carries a Gamma (all withheld by bit 2): its
    # windows are counted, and its larger epsilons do not become the ceiling.
    pl._tally_mixing_gate(result, _chi_product([1e-6, 2e-6], [np.nan, np.nan], [2, 2]))
    rec = result["chi_mixing_gate"]
    assert rec["eps_max_gamma"] == pytest.approx(3e-8)
    assert rec["n"] == 4 and rec["n_kmr"] == 2
    assert rec["methods"] == ["epsilon"] and rec["criteria"] == ["var_resolved"]


def test_tally_of_a_first_product_without_a_gamma_is_zero():
    result: dict = {}
    pl._tally_mixing_gate(result, _chi_product([1e-6], [np.nan], [2]))
    assert result["chi_mixing_gate"]["eps_max_gamma"] == 0.0
    assert result["chi_mixing_gate"]["n_kmr"] == 1


# ---------------------------------------------------------------------------
# hotel._measured_mask and binning.pool_se_attrs_dataset
# ---------------------------------------------------------------------------


class TestHotelMeasuredMaskEmpty:
    def test_an_empty_target_axis_gives_an_empty_mask(self):
        from odas_tpw.perturb.hotel import _measured_mask

        mask = _measured_mask(np.array([1.0, 2.0]), np.empty(0), np.empty(0))
        assert mask.dtype == bool and mask.shape == (0,)

    def test_no_source_samples_marks_nothing(self):
        from odas_tpw.perturb.hotel import _measured_mask

        target = np.arange(5.0)
        mask = _measured_mask(np.empty(0), target, np.ones(5))
        assert mask.dtype == bool and mask.shape == (5,) and not mask.any()
        # ... and a source sample on the axis does mark one.
        np.testing.assert_array_equal(
            _measured_mask(np.array([2.1]), target, np.ones(5)), [0, 0, 1, 0, 0]
        )


def test_pool_se_attrs_dataset_leaves_a_variable_no_input_carries():
    from odas_tpw.perturb.binning import pool_se_attrs_dataset

    void = "temperature: no measurable sample-to-sample noise"
    inputs = [
        xr.Dataset({"dTdz_se": ("t", [1.0])}),
        xr.Dataset({"dTdz_se": ("t", [2.0])}),
    ]
    for ds in inputs:
        ds["dTdz_se"].attrs["se_void"] = void
    out = xr.Dataset({"dTdz_se": ("t", [1.0, 2.0]), "N2_se": ("t", [3.0, 4.0])})
    out["dTdz_se"].attrs["se_void"] = "first input only"
    out["N2_se"].attrs["se_basis"] = "set by the caller"
    pool_se_attrs_dataset(out, inputs)
    _, pooled_void = mx.pool_se_basis(["", ""], [void, void])
    assert pooled_void and out["dTdz_se"].attrs["se_void"] == pooled_void
    # No input has N2_se: its attributes are not touched.
    assert out["N2_se"].attrs == {"se_basis": "set by the caller"}
