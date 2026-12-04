"""The resolution criterion of chi's soft spectral QC (2026-12).

Method 1 is gated on the wavenumber-only resolved fraction ``var_resolved``
(default >= 0.5), Method 2 on ``K_max_ratio`` as before, and the
``k_max_ratio`` setting reproduces a Method 1 product from before the key.
``var_resolved_sensor`` is reported beside ``var_resolved`` and never gated.
"""

import json
import logging
import warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

from odas_tpw.chi import chi as C
from odas_tpw.chi import l4_chi as L4
from odas_tpw.chi.batchelor import kraichnan_grad
from odas_tpw.chi.fp07 import fp07_transfer
from odas_tpw.processing import chi_combine as CC
from odas_tpw.processing.chi_combine import mk_chi_mean

REPO = Path(__file__).resolve().parents[1]
SN479 = REPO / "tests" / "data" / "SN479_0006.p"
UNITS = "seconds since 2025-01-16T01:57:58"


def _flat(F, tau0):
    """A sensor with no attenuation."""
    return np.ones_like(np.asarray(F, dtype=float))


# ---------------------------------------------------------------------------
# var_resolved_sensor: the definition
# ---------------------------------------------------------------------------


class TestSensorResolvedFraction:
    KB, K_MIN, K_MAX, W, TAU = 100.0, 2.0, 60.0, 1.0, 0.010

    def test_flat_response_equals_var_resolved(self):
        """|H|^2 = 1: the sensor-weighted fraction IS the wavenumber-only one."""
        corr = C._variance_correction(
            self.KB, self.K_MAX, self.W, self.TAU, _flat, kraichnan_grad, K_min=self.K_MIN
        )
        v_k = C._batchelor_resolved_fraction(self.KB, self.K_MAX, kraichnan_grad, K_min=self.K_MIN)
        assert C._sensor_resolved_fraction(corr) == pytest.approx(v_k, rel=1e-12)
        assert 0.5 < v_k < 1.0  # a truncated band, not a trivial 1

    def test_is_the_attenuated_band_integral_over_the_total(self):
        """Hand-checkable: int_band B |H|^2 dk / int_0^inf B dk, on an independent grid."""
        k = np.linspace(1e-3, 40 * self.KB, 2_000_001)
        B = kraichnan_grad(k, self.KB, 1.0)
        band = (k >= self.K_MIN) & (k <= self.K_MAX)
        expect = np.trapezoid(B[band] * fp07_transfer(k[band] * self.W, self.TAU), k[band])
        expect /= np.trapezoid(B, k)
        corr = C._variance_correction(
            self.KB, self.K_MAX, self.W, self.TAU, fp07_transfer, kraichnan_grad, K_min=self.K_MIN
        )
        v_s = C._sensor_resolved_fraction(corr)
        assert v_s == pytest.approx(expect, rel=2e-3)
        v_k = C._batchelor_resolved_fraction(self.KB, self.K_MAX, kraichnan_grad, K_min=self.K_MIN)
        assert v_s < v_k  # the sensor only removes variance

    @pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -2.0])
    def test_no_correction_no_fraction(self, bad):
        assert np.isnan(C._sensor_resolved_fraction(bad))

    @pytest.mark.parametrize("noise_subtraction", ["signed", "clipped"])
    def test_estimators_report_the_correction_they_applied(self, noise_subtraction):
        """chi * V_s = 6 kappa x the band variance the estimate integrated (Method 1),
        and V_s <= V_k on every path."""
        fs, n_fft, W, nu, kappa = 512.0, 1024, 1.0, 1.0e-6, 1.4e-7
        F = np.arange(n_fft // 2 + 1) * fs / n_fft
        K = F / W
        tau0 = 0.010
        H2 = fp07_transfer(F, tau0)
        eps, chi_true = 1e-8, 1e-7
        kB = float(C.batchelor_kB(eps, nu, kappa))
        noise = np.full_like(K, 1e-9)
        spec = kraichnan_grad(K, kB, chi_true, kappa_T=kappa) * H2 + noise
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1 = C._chi_from_epsilon(
                spec, K, eps, nu, noise, H2, tau0, fp07_transfer, 88.2, W, "kraichnan",
                kappa, noise_subtraction=noise_subtraction,
            )
            m2 = C._iterative_fit(
                spec, K, nu, noise, H2, tau0, fp07_transfer, 88.2, W, "kraichnan",
                kappa, noise_subtraction=noise_subtraction,
            )
            mle = C._mle_fit_kB(
                spec, K, m1.chi, nu, noise, H2, tau0, fp07_transfer, 88.2, W, "kraichnan",
                kappa, noise_subtraction=noise_subtraction,
            )
        for res in (m1, m2, mle):
            assert 0 < res.var_resolved_sensor <= res.var_resolved <= 1
        band = (K >= K[C.FIRST_BIN]) & (K <= m1.K_max)  # noqa: SIM300
        var = np.trapezoid(spec[band] - noise[band], K[band])
        assert m1.chi * m1.var_resolved_sensor == pytest.approx(6 * kappa * var, rel=1e-9)
        assert m1.chi == pytest.approx(chi_true, rel=0.02)

    def test_result_field_is_last_and_defaults_to_nan(self):
        assert C.ChiEpsilonResult._fields[-1] == "var_resolved_sensor"
        assert C.ChiFitResult._fields[-1] == "var_resolved_sensor"
        r = C.ChiEpsilonResult(np.nan, 1.0, np.nan, np.zeros(2), np.nan, np.nan)
        assert np.isnan(r.var_resolved_sensor)


# ---------------------------------------------------------------------------
# Criterion selection and the two thresholds
# ---------------------------------------------------------------------------


class TestCriterion:
    def test_auto_follows_the_method(self):
        assert L4.resolve_qc_criterion("auto", "epsilon") == "var_resolved"
        assert L4.resolve_qc_criterion("auto", "fit") == "k_max_ratio"
        # A product that does not say keeps the criterion every product had.
        for unknown in (None, "", "unknown", "Method 1"):
            assert L4.resolve_qc_criterion("auto", unknown) == "k_max_ratio"
            assert not L4.qc_method_known(unknown)
        assert L4.qc_method_known("epsilon") and L4.qc_method_known("fit")

    @pytest.mark.parametrize("method", ["epsilon", "fit", None])
    def test_explicit_criterion_wins(self, method):
        assert L4.resolve_qc_criterion("k_max_ratio", method) == "k_max_ratio"
        assert L4.resolve_qc_criterion("var_resolved", method) == "var_resolved"

    def test_defaults(self):
        assert L4.CHI_QC_CRITERION == "auto"
        assert L4._CHI_VAR_RESOLVED_MIN == 0.5 == L4._CHI_K_MAX_RATIO_MIN
        assert L4.CHI_QC_CRITERIA == ("auto", "var_resolved", "k_max_ratio")

    @pytest.mark.parametrize("bad", ["K_max_ratio", "vk", "", None, 1, True])
    def test_bad_criterion_is_refused(self, bad):
        with pytest.raises(ValueError, match="spectral_qc_criterion"):
            L4.validate_qc_criterion(bad)

    @pytest.mark.parametrize("bad", [0, -0.5, np.nan, np.inf, "0.5", None, True])
    def test_bad_minimum_is_refused(self, bad):
        for where in ("chi.var_resolved_min", "chi.k_max_ratio_min"):
            with pytest.raises(ValueError, match=where.replace(".", r"\.")):
                L4.validate_qc_minimum(bad, where)

    def test_var_resolved_min_is_a_fraction(self):
        with pytest.raises(ValueError, match="at most 1"):
            L4.validate_qc_minimum(1.5, "chi.var_resolved_min")
        assert L4.validate_qc_minimum(1.5, "chi.k_max_ratio_min") == 1.5
        assert L4.validate_qc_minimum(1, "var_resolved_min") == 1.0
        assert L4.validate_qc_minimum(np.float32(0.3), "var_resolved_min") == pytest.approx(0.3)


class TestChiFinal:
    # Two probes, four windows. K_max_ratio and var_resolved disagree on purpose.
    chi = np.array([[1e-8, 1e-8, 1e-8, 1e-8], [4e-8, 4e-8, 4e-8, 4e-8]])
    fom = np.ones((2, 4))
    kmr = np.array([[0.6, 0.4, 0.4, 0.2], [0.6, 0.4, 0.2, 0.2]])
    vr = np.array([[0.8, 0.6, 0.6, 0.4], [0.8, 0.6, 0.4, 0.2]])

    def test_k_max_ratio_is_the_function_default(self):
        """The positional call of before 2026-12 is unchanged."""
        old = L4.chi_final_and_fallback(self.chi, self.fom, self.kmr)
        np.testing.assert_array_equal(old.qc_fallback, [False, True, True, True])
        np.testing.assert_allclose(old.chi_final, 2e-8)
        same = L4.chi_final_and_fallback(
            self.chi, self.fom, self.kmr, var_resolved=self.vr, criterion="k_max_ratio"
        )
        np.testing.assert_array_equal(same.chi_final, old.chi_final)
        np.testing.assert_array_equal(same.qc_fallback, old.qc_fallback)

    def test_var_resolved_threshold(self):
        res = L4.chi_final_and_fallback(
            self.chi, self.fom, self.kmr, var_resolved=self.vr, criterion="var_resolved"
        )
        np.testing.assert_array_equal(res.qc_fallback, [False, False, False, True])
        # Window 2: only probe 0 passes, so chi_final is its chi alone.
        np.testing.assert_allclose(res.chi_final, [2e-8, 2e-8, 1e-8, 2e-8])

    def test_both_minima_are_arguments(self):
        loose = L4.chi_final_and_fallback(
            self.chi, self.fom, self.kmr, var_resolved=self.vr, criterion="var_resolved",
            var_resolved_min=0.3,
        )
        np.testing.assert_array_equal(loose.qc_fallback, [False, False, False, False])
        np.testing.assert_allclose(loose.chi_final, [2e-8, 2e-8, 2e-8, 1e-8])
        strict = L4.chi_final_and_fallback(self.chi, self.fom, self.kmr, k_max_ratio_min=1.0)
        assert strict.qc_fallback.all()
        easy = L4.chi_final_and_fallback(self.chi, self.fom, self.kmr, k_max_ratio_min=0.4)
        np.testing.assert_array_equal(easy.qc_fallback, [False, False, False, True])

    def test_fom_band_applies_under_both(self):
        fom = self.fom.copy()
        fom[:, 0] = 2.0
        for criterion in ("k_max_ratio", "var_resolved"):
            res = L4.chi_final_and_fallback(
                self.chi, fom, self.kmr, var_resolved=self.vr, criterion=criterion
            )
            assert res.qc_fallback[0]

    def test_auto_and_a_missing_array_are_refused(self):
        with pytest.raises(ValueError, match="resolve_qc_criterion"):
            L4.chi_final_and_fallback(self.chi, self.fom, self.kmr, criterion="auto")
        with pytest.raises(ValueError, match="needs the var_resolved"):
            L4.chi_final_and_fallback(self.chi, self.fom, self.kmr, criterion="var_resolved")


# ---------------------------------------------------------------------------
# The L4 path (rsi-tpw pipeline's chi_final)
# ---------------------------------------------------------------------------


class _FakeL3:
    """Just enough of L3ChiData for _process_l4_chi with a canned chi_func."""

    fp07_model = "single_pole"
    slow_factor: ClassVar[list] = []
    response_factor: ClassVar[list] = []
    n_gradt = 2

    def __init__(self, n):
        self.n_spectra = n
        self.kcyc = np.tile(np.arange(5.0)[:, None], (1, n))
        self.freq = np.arange(5.0)
        self.pspd_rel = np.ones(n)
        self.nu = np.full(n, 1e-6)
        self.kappa_T = np.full(n, 1.4e-7)
        self.gradt_spec = np.ones((2, 5, n))
        self.noise_spec = np.ones((2, 5, n))
        self.time = np.arange(float(n))
        self.pres = np.arange(float(n))
        self.section_number = np.ones(n)
        self.bad_fraction = np.zeros((0,))
        self.interp_fraction = np.zeros((0,))

    def tau0_for(self, ci, j):
        return 0.01

    def H2_for(self, ci, j):
        return np.ones(5)


def _canned(n_values=9):
    kmr = TestChiFinal.kmr
    vr = TestChiFinal.vr

    def chi_func(j, ci, *a):
        out = (TestChiFinal.chi[ci, j], 1e-9, 100.0, 50.0, 1.0, kmr[ci, j], vr[ci, j], 0.1,
               0.5 * vr[ci, j])
        return out[:n_values]

    return chi_func


class TestL4:
    @pytest.mark.parametrize(
        "method, expect", [("epsilon", "var_resolved"), ("fit", "k_max_ratio")]
    )
    def test_auto_by_method_and_the_record(self, method, expect):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = L4._process_l4_chi(_FakeL3(4), _canned(), method, 98.0)
        assert res.qc_criterion == expect
        assert res.qc_fom_limit == L4._CHI_FOM_LIMIT
        assert res.qc_var_resolved_min == 0.5 and res.qc_k_max_ratio_min == 0.5
        fallback = {"var_resolved": [0, 0, 0, 1], "k_max_ratio": [0, 1, 1, 1]}[expect]
        np.testing.assert_array_equal(res.chi_qc_fallback, np.array(fallback, dtype=bool))
        np.testing.assert_allclose(res.var_resolved_sensor, 0.5 * TestChiFinal.vr)

    def test_legacy_setting_is_the_old_chi_final(self):
        """Method 1 under k_max_ratio: chi_final and its flag as before the key,
        and the per-probe arrays do not depend on the criterion at all."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = L4._process_l4_chi(_FakeL3(4), _canned(), "epsilon", 98.0)
            old = L4._process_l4_chi(
                _FakeL3(4), _canned(), "epsilon", 98.0, qc_criterion="k_max_ratio"
            )
        ref = L4.chi_final_and_fallback(TestChiFinal.chi, TestChiFinal.fom, TestChiFinal.kmr)
        np.testing.assert_array_equal(old.chi_final, ref.chi_final)
        np.testing.assert_array_equal(old.chi_qc_fallback, ref.qc_fallback)
        assert old.qc_criterion == "k_max_ratio"
        for f in ("chi", "kB", "K_max", "fom", "K_max_ratio", "var_resolved", "epsilon_T"):
            np.testing.assert_array_equal(getattr(old, f), getattr(new, f), err_msg=f)

    def test_limits_reach_chi_final(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1 = L4._process_l4_chi(
                _FakeL3(4), _canned(), "epsilon", 98.0, var_resolved_min=0.3
            )
            m2 = L4._process_l4_chi(_FakeL3(4), _canned(), "fit", 98.0, k_max_ratio_min=1.0)
        assert not m1.chi_qc_fallback.any() and m1.qc_var_resolved_min == 0.3
        assert m2.chi_qc_fallback.all() and m2.qc_k_max_ratio_min == 1.0

    def test_an_8_value_chi_func_still_runs(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = L4._process_l4_chi(_FakeL3(4), _canned(8), "fit", 98.0)
        assert np.isnan(res.var_resolved_sensor).all()
        np.testing.assert_array_equal(res.var_resolved, TestChiFinal.vr)

    def test_bad_settings_are_refused(self):
        with pytest.raises(ValueError, match="spectral_qc_criterion"):
            L4._process_l4_chi(_FakeL3(1), _canned(), "fit", 98.0, qc_criterion="nope")
        with pytest.raises(ValueError, match="var_resolved_min"):
            L4._process_l4_chi(_FakeL3(1), _canned(), "fit", 98.0, var_resolved_min=2.0)


# ---------------------------------------------------------------------------
# mk_chi_mean (perturb's chiMean)
# ---------------------------------------------------------------------------


def _chi_ds(method=None, with_vr=True):
    data = {
        "chi": (("probe", "time"), TestChiFinal.chi.copy()),
        "fom": (("probe", "time"), TestChiFinal.fom.copy()),
        "K_max_ratio": (("probe", "time"), TestChiFinal.kmr.copy()),
    }
    if with_vr:
        data["var_resolved"] = (("probe", "time"), TestChiFinal.vr.copy())
    attrs = {} if method is None else {"chi_method": method}
    return xr.Dataset(data, coords={"time": np.arange(4.0), "probe": np.arange(2)}, attrs=attrs)


def _mean(ds, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mk_chi_mean(ds, fom_limit=1.15, k_max_ratio_min=0.5, **kw)


class TestMkChiMean:
    def test_method_1_is_gated_on_var_resolved(self):
        out = _mean(_chi_ds("epsilon"))
        np.testing.assert_array_equal(out["chiQCFallback"].values, [0, 0, 0, 1])
        np.testing.assert_array_equal(out["chiQCFallbackReason"].values, [0, 0, 0, 2])
        np.testing.assert_allclose(out["chiMean"].values, [2e-8, 2e-8, 1e-8, 2e-8])
        assert out.attrs["chi_spectral_qc"] == "true"
        assert out.attrs["chi_spectral_qc_criterion"] == "var_resolved"
        assert out.attrs["chi_spectral_qc_var_resolved_min"] == 0.5
        assert out.attrs["chi_spectral_qc_fom_limit"] == 1.15
        # Only the limit that was applied is stated.
        assert "chi_spectral_qc_K_max_ratio_min" not in out.attrs
        assert "var_resolved >= 0.5" in out["chiMean"].attrs["comment"]

    def test_method_2_keeps_k_max_ratio(self):
        out = _mean(_chi_ds("fit"))
        np.testing.assert_array_equal(out["chiQCFallback"].values, [0, 1, 1, 1])
        assert out.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
        assert out.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5
        assert "chi_spectral_qc_var_resolved_min" not in out.attrs
        assert "K_max_ratio >= 0.5" in out["chiMean"].attrs["comment"]

    def test_legacy_setting_is_bit_identical_for_method_1(self):
        """criterion = k_max_ratio on a Method 1 dataset: every variable as
        from a dataset the criterion cannot see (no chi_method, no var_resolved)."""
        new = _mean(_chi_ds("epsilon"), criterion="k_max_ratio")
        old = _mean(_chi_ds(None, with_vr=False), criterion="k_max_ratio")
        for v in ("chiMean", "chiQCFallback", "chiQCFallbackReason", "chi_1", "chi_2"):
            np.testing.assert_array_equal(new[v].values, old[v].values, err_msg=v)
        np.testing.assert_array_equal(new["chiQCFallback"].values, [0, 1, 1, 1])
        assert new.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
        assert new.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5
        assert new["chiQCFallbackReason"].attrs["flag_meanings"] == CC.QC_REASON_MEANINGS

    def test_thresholds(self):
        loose = _mean(_chi_ds("epsilon"), var_resolved_min=0.3)
        assert not loose["chiQCFallback"].values.any()
        assert loose.attrs["chi_spectral_qc_var_resolved_min"] == 0.3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            strict = mk_chi_mean(_chi_ds("fit"), fom_limit=1.15, k_max_ratio_min=1.0)
        assert strict["chiQCFallback"].values.all()
        assert strict.attrs["chi_spectral_qc_K_max_ratio_min"] == 1.0

    def test_var_resolved_may_be_forced_on_method_2(self):
        out = _mean(_chi_ds("fit"), criterion="var_resolved")
        assert out.attrs["chi_spectral_qc_criterion"] == "var_resolved"
        np.testing.assert_array_equal(out["chiQCFallback"].values, [0, 0, 0, 1])

    def test_unknown_method_keeps_k_max_ratio_and_says_so(self):
        with pytest.warns(UserWarning, match="does not record its chi_method"):
            out = mk_chi_mean(_chi_ds(None), fom_limit=1.15, k_max_ratio_min=0.5)
        assert out.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
        np.testing.assert_array_equal(out["chiQCFallback"].values, [0, 1, 1, 1])
        assert "does not record its chi_method" in out["chiMean"].attrs["comment"]
        # Asked for by name, there is nothing to say.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mk_chi_mean(_chi_ds(None), fom_limit=1.15, k_max_ratio_min=0.5,
                        criterion="k_max_ratio")
        assert not any("chi_method" in str(w.message) for w in caught)

    def test_no_var_resolved_falls_back_and_says_so(self):
        with pytest.warns(UserWarning, match="no per-probe var_resolved"):
            out = mk_chi_mean(_chi_ds("epsilon", with_vr=False), fom_limit=1.15,
                              k_max_ratio_min=0.5)
        assert out.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
        assert out.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5

    def test_flag_meanings_name_the_criterion(self):
        m1 = _mean(_chi_ds("epsilon"))["chiQCFallbackReason"]
        m2 = _mean(_chi_ds("fit"))["chiQCFallbackReason"]
        assert m1.attrs["flag_meanings"].split()[1] == "no_probe_with_var_resolved"
        assert m2.attrs["flag_meanings"].split()[1] == "no_probe_with_K_max_ratio"
        # The bit VALUE is the same under both.
        for v in (m1, m2):
            np.testing.assert_array_equal(v.attrs["flag_masks"], [1, 2, 4])
        assert CC.QC_NO_RESOLUTION == CC.QC_NO_K_MAX_RATIO == 2
        assert "var_resolved" in m1.attrs["comment"] and m1.attrs["criterion"] == "var_resolved"
        assert m2.attrs["criterion"] == "k_max_ratio"

    def test_qc_off_states_no_criterion(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = mk_chi_mean(_chi_ds("epsilon"))
        assert out.attrs["chi_spectral_qc"] == "false"
        assert not any(k.startswith("chi_spectral_qc_") for k in out.attrs)

    def test_bad_settings_are_refused(self):
        with pytest.raises(ValueError, match="criterion"):
            mk_chi_mean(_chi_ds("fit"), fom_limit=1.15, k_max_ratio_min=0.5, criterion="x")
        with pytest.raises(ValueError, match="var_resolved_min"):
            mk_chi_mean(_chi_ds("fit"), fom_limit=1.15, k_max_ratio_min=0.5,
                        var_resolved_min=0.0)


# ---------------------------------------------------------------------------
# perturb: mixing_flag, gate note, K_rho_K_T, notices
# ---------------------------------------------------------------------------


class TestPerturbMixing:
    def _mixed(self, tmp_path, method, **mean_kw):
        from odas_tpw.perturb.pipeline import _add_mixing_quantities
        from tests.test_issue284_chi_qc_conditioning import EPS, _method1_chi_ds, _profile

        chi_ds = _method1_chi_ds(EPS)
        # var_resolved falls with epsilon more slowly than K_max_ratio does.
        kmr = chi_ds["K_max_ratio"].values
        chi_ds["var_resolved"] = (("probe", "time"), np.clip(1.6 * kmr, 0, 0.97))
        chi_ds.attrs["chi_method"] = method
        chi_ds = _mean(chi_ds, **mean_kw)
        diss_ds = xr.Dataset(
            {"epsilonMean": (["time"], EPS)},
            coords={"t": ("time", chi_ds["t"].values, {"units": UNITS})},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _add_mixing_quantities(
                chi_ds, diss_ds, _profile(tmp_path), file_label="t", significance=0.0
            )

    def test_var_resolved_moves_the_epsilon_ceiling_and_is_flagged(self, tmp_path):
        new = self._mixed(tmp_path, "epsilon")
        old = self._mixed(tmp_path, "epsilon", criterion="k_max_ratio")
        got_new, got_old = np.isfinite(new["K_T"].values), np.isfinite(old["K_T"].values)
        assert got_old.sum() == 4 and got_new.sum() == 5  # one more decade of epsilon
        assert not (got_old & ~got_new).any()  # nothing is lost
        # Where both gates keep the same probes K_T is the same number. At the
        # old ceiling (index 3) K_max_ratio kept the first probe only and var_resolved
        # keeps both, so chiMean, and K_T with it, is the pair's mean there.
        np.testing.assert_array_equal(new["K_T"].values[:3], old["K_T"].values[:3])
        assert new["K_T"].values[3] == pytest.approx(2 * old["K_T"].values[3], rel=1e-9)
        np.testing.assert_array_equal(new["K_rho"].values, old["K_rho"].values)
        # Bit 2 keeps its value; its meaning names the criterion.
        np.testing.assert_array_equal((new["mixing_flag"].values & 2) != 0, ~got_new)
        assert "chi_qc_no_probe_with_var_resolved" in new["mixing_flag"].attrs["flag_meanings"]
        assert "chi_qc_no_probe_with_K_max_ratio" in old["mixing_flag"].attrs["flag_meanings"]
        assert "here var_resolved" in new["mixing_flag"].attrs["comment"]
        assert "here K_max_ratio" in old["mixing_flag"].attrs["comment"]
        for ds, text in ((new, "var_resolved >= 0.5 (the var_resolved criterion)"),
                         (old, "K_max_ratio >= 0.5 (the k_max_ratio criterion)")):
            for v in ("K_T", "Gamma", "K_rho_K_T", "epsilon_paired_K_T"):
                assert text in ds[v].attrs["comment"], v
            assert "upper limit on EPSILON" in ds["K_T"].attrs["comment"]

    def test_k_rho_on_k_ts_windows(self, tmp_path):
        ds = self._mixed(tmp_path, "epsilon")
        kt, krho, both = ds["K_T"].values, ds["K_rho"].values, ds["K_rho_K_T"].values
        np.testing.assert_array_equal(both, np.where(np.isfinite(kt), krho, np.nan))
        assert np.isfinite(krho).sum() > np.isfinite(both).sum() > 0
        assert ds["K_rho_K_T"].attrs["units"] == "m2 s-1"

    def test_gate_note_for_a_file_from_before_the_attribute(self):
        from odas_tpw.perturb.pipeline import _chi_gate_note, _chi_qc_criterion

        old = {"chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
               "chi_spectral_qc_K_max_ratio_min": 0.5}
        assert _chi_qc_criterion(old) == "k_max_ratio"
        note = _chi_gate_note(old, False)
        assert "K_max_ratio >= 0.5" in note and "var_resolved" not in note
        new = {"chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
               "chi_spectral_qc_criterion": "var_resolved",
               "chi_spectral_qc_var_resolved_min": 0.3}
        assert "var_resolved >= 0.3 (the var_resolved criterion)" in _chi_gate_note(new, False)
        # A criterion without its limit (an aggregate's "mixed"): no invented number.
        assert "does not record the limits" in _chi_gate_note(
            {"chi_spectral_qc": "true", "chi_spectral_qc_criterion": "mixed"}, False
        )

    def test_notice_names_the_criterion(self, tmp_path):
        from odas_tpw.perturb.pipeline import _mixing_gate_notices, _tally_mixing_gate

        recs = {}
        for name, kw in (("new", {}), ("old", {"criterion": "k_max_ratio"})):
            result: dict = {}
            _tally_mixing_gate(result, self._mixed(tmp_path, "epsilon", **kw))
            recs[name] = result["chi_mixing_gate"]
        assert recs["new"]["criteria"] == ["var_resolved"]
        assert recs["old"]["criteria"] == ["k_max_ratio"]
        assert recs["new"]["n_kmr"] == 2 and recs["old"]["n_kmr"] == 3
        (new,) = _mixing_gate_notices({"a": recs["new"]})
        assert "reached the var_resolved minimum" in new and "Method 1" in new
        (old,) = _mixing_gate_notices({"a": recs["old"]})
        assert "reached the K_max_ratio minimum" in old
        (both,) = _mixing_gate_notices(recs)
        assert "criteria differ between files" in both
        # An outcome recorded before the key existed is K_max_ratio.
        legacy = {k: v for k, v in recs["old"].items() if k != "criteria"}
        (line,) = _mixing_gate_notices({"a": legacy})
        assert "reached the K_max_ratio minimum" in line


# ---------------------------------------------------------------------------
# Attribute merging (binned and combo products)
# ---------------------------------------------------------------------------


class TestAttributeMerging:
    VR: ClassVar[dict] = {"chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
          "chi_spectral_qc_criterion": "var_resolved",
          "chi_spectral_qc_var_resolved_min": 0.5, "chi_mixing_use_qc_fallback": "false"}
    KMR: ClassVar[dict] = {"chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
           "chi_spectral_qc_criterion": "k_max_ratio",
           "chi_spectral_qc_K_max_ratio_min": 0.5, "chi_mixing_use_qc_fallback": "false"}
    OLD: ClassVar[dict] = {k: v for k, v in KMR.items() if k != "chi_spectral_qc_criterion"}

    def test_new_attributes_are_preserved(self):
        from odas_tpw.perturb.binning import _PRESERVE_GLOBAL_ATTRS, _merge_global_attrs

        for key in ("chi_spectral_qc_criterion", "chi_spectral_qc_var_resolved_min",
                    "chi_spectral_qc_K_max_ratio_min"):
            assert key in _PRESERVE_GLOBAL_ATTRS
        assert _merge_global_attrs([self.VR, dict(self.VR)]) == self.VR
        assert _merge_global_attrs([self.KMR, dict(self.KMR)]) == self.KMR

    def test_disagreeing_criteria_are_mixed(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        got = _merge_global_attrs([self.VR, self.KMR])
        assert got["chi_spectral_qc_criterion"] == "mixed"
        # Each limit as applied where it applied: the other input has none to state.
        assert got["chi_spectral_qc_var_resolved_min"] == 0.5
        assert got["chi_spectral_qc_K_max_ratio_min"] == 0.5
        assert got["chi_spectral_qc"] == "true" and got["chi_spectral_qc_fom_limit"] == 1.15

    def test_disagreeing_limits_are_mixed(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        got = _merge_global_attrs([self.VR, {**self.VR, "chi_spectral_qc_var_resolved_min": 0.3}])
        assert got == {**self.VR, "chi_spectral_qc_var_resolved_min": "mixed"}

    def test_a_file_from_before_the_criterion_is_k_max_ratio(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        # With a new K_max_ratio input: the same gate, not "mixed".
        assert _merge_global_attrs([self.OLD, self.KMR]) == self.KMR
        # With a var_resolved input: two criteria.
        got = _merge_global_attrs([self.OLD, self.VR])
        assert got["chi_spectral_qc_criterion"] == "mixed"
        assert got["chi_spectral_qc_K_max_ratio_min"] == 0.5
        # Old inputs alone gain nothing (absent still means K_max_ratio).
        assert _merge_global_attrs([self.OLD, dict(self.OLD)]) == self.OLD

    def test_qc_off_input_states_no_criterion(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        off = {"chi_spectral_qc": "false", "chi_mixing_use_qc_fallback": "false"}
        assert _merge_global_attrs([self.VR, off]) == {**self.VR, "chi_spectral_qc": "mixed"}

    def test_a_silent_input_is_mixed(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        assert _merge_global_attrs([self.VR, {}]) == dict.fromkeys(self.VR, "mixed")

    def test_rsi_l6_merges_the_gate(self):
        from odas_tpw.rsi.combine import combine_profiles

        def binned(**attrs):
            return xr.Dataset(
                {"chi": (["depth_bin"], np.array([1e-8, 2e-8]))},
                coords={"depth_bin": [0.5, 1.5]},
                attrs=attrs,
            )

        vr = {k: v for k, v in self.VR.items() if k != "chi_mixing_use_qc_fallback"}
        kmr = {k: v for k, v in self.KMR.items() if k != "chi_mixing_use_qc_fallback"}
        same = combine_profiles([binned(**vr), binned(**vr)])
        assert same.attrs["chi_spectral_qc_criterion"] == "var_resolved"
        assert same.attrs["chi_spectral_qc_var_resolved_min"] == 0.5
        assert same.attrs["chi_spectral_qc_fom_limit"] == 1.15
        both = combine_profiles([binned(**vr), binned(**kmr)])
        assert both.attrs["chi_spectral_qc_criterion"] == "mixed"
        assert "chi_spectral_qc_criterion" not in combine_profiles([binned(), binned()]).attrs


# ---------------------------------------------------------------------------
# Configuration: validation, hash, template, CLI
# ---------------------------------------------------------------------------


def _view(**chi):
    from odas_tpw.perturb import config as cfg

    return json.loads(cfg.canonicalize("chi", chi))["chi"]


def _hash(**chi):
    from odas_tpw.perturb import config as cfg

    return cfg.compute_hash("chi", chi)


GATE_KEYS = ("spectral_qc_criterion", "var_resolved_min", "k_max_ratio_min")


class TestPerturbConfig:
    def test_defaults_and_template_agree(self):
        import yaml

        from odas_tpw.perturb.config import _TEMPLATE, DEFAULTS

        chi = yaml.safe_load(_TEMPLATE)["chi"]
        assert chi["spectral_qc_criterion"] == DEFAULTS["chi"]["spectral_qc_criterion"] == "auto"
        assert chi["var_resolved_min"] == DEFAULTS["chi"]["var_resolved_min"] == 0.5
        assert chi["k_max_ratio_min"] == DEFAULTS["chi"]["k_max_ratio_min"] == 0.5

    @pytest.mark.parametrize(
        "chi, match",
        [
            ({"spectral_qc_criterion": "K_max_ratio"}, r"chi\.spectral_qc_criterion"),
            ({"spectral_qc_criterion": True}, r"chi\.spectral_qc_criterion"),
            ({"var_resolved_min": 1.2}, r"chi\.var_resolved_min.*at most 1"),
            ({"var_resolved_min": 0}, r"chi\.var_resolved_min"),
            ({"var_resolved_min": "half"}, r"chi\.var_resolved_min"),
            ({"k_max_ratio_min": -1}, r"chi\.k_max_ratio_min"),
            ({"k_max_ratio_min": float("nan")}, r"chi\.k_max_ratio_min"),
        ],
    )
    def test_bad_values_are_refused_at_load(self, chi, match):
        from odas_tpw.perturb.config import validate_config

        with pytest.raises(ValueError, match=match):
            validate_config({"chi": chi})

    def test_good_values_load(self):
        from odas_tpw.perturb.config import validate_config

        for chi in ({"spectral_qc_criterion": "var_resolved", "var_resolved_min": 0.3},
                    {"spectral_qc_criterion": "k_max_ratio", "k_max_ratio_min": 1.0},
                    {"spectral_qc_criterion": "auto"}):
            validate_config({"chi": chi})

    def test_legacy_setting_has_the_hash_view_of_before_the_keys(self):
        """k_max_ratio at 0.5 is what the code did before: no gate key in the hash."""
        legacy = _view(spectral_qc_criterion="k_max_ratio")
        assert not any(k in legacy for k in GATE_KEYS)
        # The inert var_resolved_min cannot change it.
        assert _hash(spectral_qc_criterion="k_max_ratio") == _hash(
            spectral_qc_criterion="k_max_ratio", var_resolved_min=0.3
        )

    def test_method_2_defaults_keep_their_hash_view(self):
        """auto under use_epsilon: false is K_max_ratio >= 0.5, as before."""
        m2 = _view(use_epsilon=False)
        assert not any(k in m2 for k in GATE_KEYS)
        assert _hash(use_epsilon=False) == _hash(
            use_epsilon=False, spectral_qc_criterion="k_max_ratio"
        )
        assert _hash(use_epsilon=False) == _hash(use_epsilon=False, var_resolved_min=0.3)

    def test_method_1_default_is_a_new_hash(self):
        default = _view()
        assert default["spectral_qc_criterion"] == "var_resolved"
        assert default["var_resolved_min"] == 0.5 and "k_max_ratio_min" not in default
        assert _hash() != _hash(spectral_qc_criterion="k_max_ratio")
        # auto and the explicit name are one effective gate.
        assert _hash() == _hash(spectral_qc_criterion="var_resolved")
        # The inert K_max_ratio minimum cannot change it.
        assert _hash() == _hash(k_max_ratio_min=1.0)

    def test_an_effective_change_changes_the_hash(self):
        assert _hash() != _hash(var_resolved_min=0.3)
        assert _hash(use_epsilon=False) != _hash(use_epsilon=False, k_max_ratio_min=1.0)
        assert _hash(spectral_qc_criterion="k_max_ratio") != _hash(
            spectral_qc_criterion="k_max_ratio", k_max_ratio_min=1.0
        )
        assert _hash(use_epsilon=False) != _hash(
            use_epsilon=False, spectral_qc_criterion="var_resolved"
        )
        assert _view(use_epsilon=False, k_max_ratio_min=1)["k_max_ratio_min"] == 1.0

    def test_qc_off_drops_every_gate_key(self):
        off = _view(spectral_qc=False, var_resolved_min=0.3, k_max_ratio_min=1.0)
        assert not any(k in off for k in GATE_KEYS)
        assert _hash(spectral_qc=False) == _hash(
            spectral_qc=False, spectral_qc_criterion="var_resolved", var_resolved_min=0.3
        )

    def test_effective_criterion(self):
        from odas_tpw.perturb.config import effective_chi_qc_criterion as eff

        assert eff({}) == "var_resolved"
        assert eff({"use_epsilon": False}) == "k_max_ratio"
        assert eff({"spectral_qc_criterion": "k_max_ratio"}) == "k_max_ratio"
        assert eff({"use_epsilon": False, "spectral_qc_criterion": "var_resolved"}) == (
            "var_resolved"
        )
        assert eff({"spectral_qc": False}) is None

    def test_keys_never_reach_compute_chi(self):
        from odas_tpw.perturb.pipeline import _CHI_KWARG_EXCLUDE

        for key in GATE_KEYS:
            assert key in _CHI_KWARG_EXCLUDE


class TestRsiConfig:
    def test_defaults(self):
        from odas_tpw.rsi.config import CHI_PIPELINE_ONLY_KEYS, DEFAULTS

        assert DEFAULTS["chi"]["spectral_qc_criterion"] == "auto"
        assert DEFAULTS["chi"]["var_resolved_min"] == 0.5
        assert DEFAULTS["chi"]["k_max_ratio_min"] == 0.5
        assert set(CHI_PIPELINE_ONLY_KEYS) == set(GATE_KEYS)

    def test_rsi_chi_hash_ignores_the_pipeline_only_keys(self):
        """`rsi-tpw chi` writes per-probe chi and applies no gate."""
        from odas_tpw.rsi import config as cfg

        view = json.loads(cfg.canonicalize("chi", {}))["chi"]
        assert not any(k in view for k in GATE_KEYS)
        assert cfg.compute_hash("chi", {}) == cfg.compute_hash(
            "chi", {"spectral_qc_criterion": "k_max_ratio", "var_resolved_min": 0.3,
                    "k_max_ratio_min": 1.0}
        )

    @pytest.mark.parametrize(
        "chi, match",
        [
            ({"spectral_qc_criterion": "kmr"}, r"\[chi\] spectral_qc_criterion"),
            ({"var_resolved_min": 2}, r"\[chi\] var_resolved_min"),
            ({"k_max_ratio_min": 0}, r"\[chi\] k_max_ratio_min"),
        ],
    )
    def test_bad_values_are_refused_at_load(self, chi, match):
        from odas_tpw.rsi.config import validate_config

        with pytest.raises(ValueError, match=match):
            validate_config({"chi": chi})

    def test_run_pipeline_refuses_bad_values_before_any_file(self, tmp_path):
        from odas_tpw.rsi.pipeline import run_pipeline

        with pytest.raises(ValueError, match="chi_qc_criterion"):
            run_pipeline([], tmp_path, chi_qc_criterion="nope")
        with pytest.raises(ValueError, match="chi_var_resolved_min"):
            run_pipeline([], tmp_path, chi_var_resolved_min=1.5)
        with pytest.raises(ValueError, match="chi_k_max_ratio_min"):
            run_pipeline([], tmp_path, chi_k_max_ratio_min=0)

    def test_pipeline_cli_flags_reach_the_chi_section(self):
        from types import SimpleNamespace

        from odas_tpw.rsi.cli import _merge_for_section

        args = SimpleNamespace(config=None, chi_qc_criterion="k_max_ratio",
                               var_resolved_min=0.3, k_max_ratio_min=1.0)
        merged = _merge_for_section(args, "chi_pipeline")
        assert merged["spectral_qc_criterion"] == "k_max_ratio"
        assert merged["var_resolved_min"] == 0.3 and merged["k_max_ratio_min"] == 1.0
        # `rsi-tpw chi` takes no such flag; its defaults are stripped before the splat.
        assert _merge_for_section(SimpleNamespace(config=None), "chi")[
            "spectral_qc_criterion"] == "auto"

    def test_l4_writer_records_the_gate_and_both_fractions(self, tmp_path):
        from odas_tpw.rsi.pipeline import _chi_qc_attrs, _write_l4_chi

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1 = L4._process_l4_chi(_FakeL3(4), _canned(), "epsilon", 98.0)
            m2 = L4._process_l4_chi(_FakeL3(4), _canned(), "fit", 98.0, k_max_ratio_min=1.0)
        for res, crit, limit in ((m1, "var_resolved", "chi_spectral_qc_var_resolved_min"),
                                 (m2, "k_max_ratio", "chi_spectral_qc_K_max_ratio_min")):
            path = tmp_path / f"{crit}.nc"
            _write_l4_chi(res, path, "2025-01-16T01:57:58Z")
            with xr.open_dataset(path, decode_times=False) as ds:
                np.testing.assert_array_equal(ds["var_resolved"].values, TestChiFinal.vr)
                np.testing.assert_allclose(ds["var_resolved_sensor"].values,
                                           0.5 * TestChiFinal.vr)
                assert ds.attrs["chi_spectral_qc_criterion"] == crit
                assert ds.attrs[limit] == (0.5 if crit == "var_resolved" else 1.0)
                assert ds.attrs["chi_spectral_qc_fom_limit"] == 1.15
                assert crit.replace("k_max", "K_max") in ds["chi_qc_fallback"].attrs["comment"]
        # An L4ChiData built without the record is the gate of before 2026-12.
        m1.qc_criterion = m1.qc_var_resolved_min = m1.qc_k_max_ratio_min = None
        assert _chi_qc_attrs(m1) == {
            "chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
            "chi_spectral_qc_criterion": "k_max_ratio", "chi_spectral_qc_K_max_ratio_min": 0.5,
        }


# ---------------------------------------------------------------------------
# A real file, both pipelines
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SN479.exists(), reason="SN479 test data not available")
class TestRealFile:
    @pytest.fixture(scope="class")
    def perturb(self, tmp_path_factory):
        from odas_tpw.perturb import pipeline as pl

        out = {}
        for label, chi in (("default", {}),
                           ("legacy", {"spectral_qc_criterion": "k_max_ratio"}),
                           ("method2", {"use_epsilon": False})):
            root = tmp_path_factory.mktemp(label)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                outcome = pl.run_pipeline({
                    "files": {"p_file_root": str(SN479.parent), "output_root": str(root),
                              "trim": False, "merge": False},
                    "chi": {"enable": True, **chi}, "ctd": {"enable": False},
                    "parallel": {"jobs": 1},
                }, p_files=[SN479])
            assert outcome.ok, outcome.summary()
            (path,) = sorted((root / "chi_00").glob("*.nc"))
            with xr.open_dataset(path, decode_times=False) as ds:
                chi_ds = ds.load()
            with xr.open_dataset(root / "chi_combo_00" / "combo.nc", decode_times=False) as ds:
                combo = ds.load()
            out[label] = (chi_ds, combo, outcome)
        return out

    def test_method_1_default_is_var_resolved(self, perturb):
        ds, combo, outcome = perturb["default"]
        assert ds.attrs["chi_method"] == "epsilon"
        for d in (ds, combo):
            assert d.attrs["chi_spectral_qc_criterion"] == "var_resolved"
            assert d.attrs["chi_spectral_qc_var_resolved_min"] == 0.5
            assert "chi_spectral_qc_K_max_ratio_min" not in d.attrs
            assert "K_rho_K_T" in d
        assert "no_probe_with_var_resolved" in ds["chiQCFallbackReason"].attrs["flag_meanings"]
        (line,) = [x for x in outcome.notices if x.startswith("chi spectral QC:")]
        assert "var_resolved minimum" in line

    def test_legacy_setting_reproduces_the_k_max_ratio_gate(self, perturb):
        """Under k_max_ratio the fallback flag is K_max_ratio >= 0.5 on the product's
        own per-probe arrays, exactly as before the key."""
        ds, combo, _ = perturb["legacy"]
        assert ds.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
        assert ds.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5
        assert combo.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
        chi = np.where(ds["chi"].values > 1e-13, ds["chi"].values, np.nan)
        ref = L4.chi_final_and_fallback(chi, ds["fom"].values, ds["K_max_ratio"].values)
        np.testing.assert_array_equal(ds["chiQCFallback"].values.astype(bool), ref.qc_fallback)
        np.testing.assert_allclose(ds["chiMean"].values, ref.chi_final, rtol=1e-12)

    def test_default_only_adds_windows(self, perturb):
        """The per-probe estimates are the same; the default gate keeps every
        window the K_max_ratio gate kept and adds higher-epsilon ones."""
        new, _, _ = perturb["default"]
        old, _, _ = perturb["legacy"]
        for v in ("chi", "fom", "K_max_ratio", "var_resolved", "var_resolved_sensor",
                  "epsilon_paired", "K_rho", "N2", "dTdz"):
            np.testing.assert_array_equal(new[v].values, old[v].values, err_msg=v)
        got_new, got_old = np.isfinite(new["K_T"].values), np.isfinite(old["K_T"].values)
        assert not (got_old & ~got_new).any()
        assert got_new.sum() > got_old.sum()
        np.testing.assert_array_equal(new["K_T"].values[got_old], old["K_T"].values[got_old])
        eps = new["epsilon_paired"].values
        assert eps[got_new].max() > 3 * eps[got_old].max()

    def test_both_fractions_are_stored_and_ordered(self, perturb):
        ds, _, _ = perturb["default"]
        vk, vs = ds["var_resolved"].values, ds["var_resolved_sensor"].values
        ok = np.isfinite(ds["chi"].values)
        assert np.isfinite(vs[ok]).all() and np.isfinite(vk[ok]).all()
        assert (vs[ok] > 0).all() and (vs[ok] <= vk[ok]).all() and (vk[ok] <= 1).all()
        assert "REPORTED, NOT GATED" in ds["var_resolved_sensor"].attrs["comment"]

    def test_method_2_default_is_unchanged(self, perturb):
        ds, combo, _ = perturb["method2"]
        assert ds.attrs["chi_method"] == "fit"
        for d in (ds, combo):
            assert d.attrs["chi_spectral_qc_criterion"] == "k_max_ratio"
            assert d.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5
            assert "chi_spectral_qc_var_resolved_min" not in d.attrs
        chi = np.where(ds["chi"].values > 1e-13, ds["chi"].values, np.nan)
        ref = L4.chi_final_and_fallback(chi, ds["fom"].values, ds["K_max_ratio"].values)
        np.testing.assert_array_equal(ds["chiQCFallback"].values.astype(bool), ref.qc_fallback)
        assert "no_probe_with_K_max_ratio" in ds["chiQCFallbackReason"].attrs["flag_meanings"]
        assert np.isfinite(ds["var_resolved_sensor"].values).any()


# ---------------------------------------------------------------------------
# Review follow-ups (2026-12-04)
# ---------------------------------------------------------------------------

MAIN_REF = REPO / "tests" / "data" / "chi_gate_main_bdeeba5_SN479_0006.npz"
MR_GLIDER = REPO / "tests" / "data" / "MR_SL685_climb.p"
REF_VARS = ("chiMean", "chiQCFallback", "chiQCFallbackReason", "K_T", "Gamma", "K_rho",
            "mixing_flag")


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _run_perturb(p_file, root, chi, **extra):
    """perturb on one file; (per-profile chi dataset, WARNING texts, outcome)."""
    from odas_tpw.perturb import pipeline as pl

    handler = _Records()
    top = logging.getLogger("odas_tpw")
    top.addHandler(handler)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outcome = pl.run_pipeline({
                "files": {"p_file_root": str(p_file.parent), "output_root": str(root),
                          "trim": False, "merge": False},
                "chi": {"enable": True, **chi}, "ctd": {"enable": False},
                "parallel": {"jobs": 1}, **extra,
            }, p_files=[p_file])
    finally:
        top.removeHandler(handler)
    assert outcome.ok, outcome.summary()
    (path,) = sorted((Path(root) / "chi_00").glob("*.nc"))
    with xr.open_dataset(path, decode_times=False) as ds:
        return ds.load(), handler.messages, outcome


@pytest.mark.skipif(not (SN479.exists() and MAIN_REF.exists()), reason="SN479 data not available")
class TestAgainstMain:
    """The k_max_ratio criterion and the Method 2 defaults against what main
    bdeeba5 wrote (tests/data/make_chi_gate_main_fixture.py), not against this
    code's own legacy mode."""

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        return {
            "m1": _run_perturb(SN479, tmp_path_factory.mktemp("m1"),
                               {"spectral_qc_criterion": "k_max_ratio"}),
            "m2": _run_perturb(SN479, tmp_path_factory.mktemp("m2"), {"use_epsilon": False}),
            "default": _run_perturb(SN479, tmp_path_factory.mktemp("default"), {}),
        }

    @pytest.mark.parametrize("label", ["m1", "m2"])
    def test_values_are_mains(self, runs, label):
        ds = runs[label][0]
        with np.load(MAIN_REF) as ref:
            for v in REF_VARS:
                want, got = ref[f"{label}_{v}"], ds[v].values
                assert got.dtype == want.dtype, v
                if want.dtype.kind == "f":
                    # Same NaNs exactly; values to the tolerance the other
                    # stored-reference tests use across platforms (identical
                    # bit for bit where the reference was made).
                    np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=v)
                    np.testing.assert_allclose(got, want, rtol=1e-10, atol=0, equal_nan=True,
                                               err_msg=v)
                else:
                    np.testing.assert_array_equal(got, want, err_msg=v)

    def test_the_default_is_not_mains(self, runs):
        """The reference would catch a legacy mode that silently ran the new gate."""
        ds = runs["default"][0]
        with np.load(MAIN_REF) as ref:
            assert ds["chiQCFallback"].values.sum() < ref["m1_chiQCFallback"].sum()
            assert np.isfinite(ds["K_T"].values).sum() > np.isfinite(ref["m1_K_T"]).sum()

    @pytest.mark.parametrize(
        "label, limit, other",
        [("m1", "K_max_ratio >= 0.5", "var_resolved >="),
         ("default", "var_resolved >= 0.5", "K_max_ratio >="),
         ("m2", "K_max_ratio >= 0.5", "var_resolved >=")],
    )
    def test_log_states_the_gate_the_product_holds(self, runs, label, limit, other):
        """perturb's fallback WARNING: the configured criterion, the product's
        own count, perturb's variable name (review M1)."""
        ds, messages, _ = runs[label]
        n = int(ds["chiQCFallback"].values.sum())
        lines = [m for m in messages if "soft-QC fallback" in m]
        assert len(lines) == 1, lines
        (line,) = lines
        assert f": {n} of {ds.sizes['time']} chi window(s)" in line
        assert limit in line and other not in line
        assert "chiQCFallback" in line and "chi_qc_fallback" not in line


class TestFallbackLog:
    def test_l4_warning_can_be_silenced(self, caplog):
        with caplog.at_level(logging.WARNING, logger="odas_tpw"):
            L4._process_l4_chi(_FakeL3(4), _canned(), "epsilon", 98.0, warn_fallback=False)
        assert not [r for r in caplog.records if "soft-QC fallback" in r.getMessage()]
        with caplog.at_level(logging.WARNING, logger="odas_tpw"):
            L4._process_l4_chi(_FakeL3(4), _canned(), "epsilon", 98.0)
        (rec,) = [r for r in caplog.records if "soft-QC fallback" in r.getMessage()]
        assert "1 chi window(s)" in rec.getMessage() and "var_resolved >= 0.5" in rec.getMessage()

    def test_perturb_line(self, caplog):
        from odas_tpw.perturb.pipeline import _log_chi_qc_fallback

        for kw, n, text in (({}, 1, "var_resolved >= 0.5"),
                            ({"criterion": "k_max_ratio"}, 3, "K_max_ratio >= 0.5"),
                            ({"var_resolved_min": 0.45}, 1, "var_resolved >= 0.45")):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="odas_tpw"):
                _log_chi_qc_fallback(_mean(_chi_ds("epsilon"), **kw), "f_prof001.nc")
            (rec,) = caplog.records
            assert f"f_prof001.nc: {n} of 4 chi window(s)" in rec.getMessage()
            assert text in rec.getMessage() and "flagged in chiQCFallback" in rec.getMessage()

    def test_perturb_is_silent_without_fallback_or_qc(self, caplog):
        from odas_tpw.perturb.pipeline import _log_chi_qc_fallback

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            off = mk_chi_mean(_chi_ds("epsilon"))
        with caplog.at_level(logging.WARNING, logger="odas_tpw"):
            _log_chi_qc_fallback(off, "f")
            _log_chi_qc_fallback(_mean(_chi_ds("epsilon"), var_resolved_min=0.1), "f")
        assert not caplog.records


class TestQcOff:
    """spectral_qc: false applies no criterion, and nothing says one was (review M2)."""

    def _off(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return mk_chi_mean(_chi_ds("epsilon"))

    def test_no_criterion_is_recorded(self):
        out = self._off()
        assert out.attrs["chi_spectral_qc"] == "false"
        assert not any(k.startswith("chi_spectral_qc_") for k in out.attrs)
        reason, fb = out["chiQCFallbackReason"], out["chiQCFallback"]
        assert reason.attrs["criterion"] == "none"
        assert reason.attrs["flag_meanings"] == CC.QC_REASON_MEANINGS_NEUTRAL
        assert len(reason.attrs["flag_meanings"].split()) == len(reason.attrs["flag_masks"])
        assert not reason.values.any() and not fb.values.any()
        for comment in (reason.attrs["comment"], fb.attrs["comment"]):
            assert "NOT applied" in comment and "chi_spectral_qc = 'false'" in comment
            assert "criterion applied" not in comment
        assert "no global attribute chi_spectral_qc_criterion" in reason.attrs["comment"]
        assert "comment" not in out["chiMean"].attrs

    def test_a_second_pass_without_qc_drops_the_first_statement(self):
        out = _mean(_chi_ds("epsilon"))
        assert out.attrs["chi_spectral_qc_criterion"] == "var_resolved"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = mk_chi_mean(out)
        assert again.attrs["chi_spectral_qc"] == "false"
        assert not any(k.startswith("chi_spectral_qc_") for k in again.attrs)

    def test_qc_on_comments_still_name_the_criterion(self):
        out = _mean(_chi_ds("epsilon"))
        assert "sufficient var_resolved (the resolution criterion applied" in (
            out["chiQCFallback"].attrs["comment"])
        assert "chi_spectral_qc = 'true' and no criterion" in (
            out["chiQCFallbackReason"].attrs["comment"])

    def test_mixing_flag_names_no_criterion(self, tmp_path):
        from odas_tpw.perturb.pipeline import _add_mixing_quantities
        from tests.test_issue284_chi_qc_conditioning import EPS, _method1_chi_ds, _profile

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chi_ds = mk_chi_mean(_method1_chi_ds(EPS))
            diss_ds = xr.Dataset(
                {"epsilonMean": (["time"], EPS)},
                coords={"t": ("time", chi_ds["t"].values, {"units": UNITS})},
            )
            out = _add_mixing_quantities(
                chi_ds, diss_ds, _profile(tmp_path), file_label="t", significance=0.0
            )
        flag = out["mixing_flag"]
        assert "chi_qc_no_probe_with_resolution_criterion" in flag.attrs["flag_meanings"]
        assert "K_max_ratio" not in flag.attrs["flag_meanings"]
        assert len(flag.attrs["flag_meanings"].split()) == len(flag.attrs["flag_masks"])
        assert "here none: chi's soft spectral QC was off" in flag.attrs["comment"]
        assert not (flag.values & 7).any()

    def test_schema_comments_cover_qc_off(self):
        from odas_tpw.perturb.netcdf_schema import CHI_SCHEMA

        for v in ("mixing_flag", "chiQCFallbackReason"):
            comment = CHI_SCHEMA[v]["comment"]
            assert "absent = k_max_ratio" not in comment
            assert "the QC was off, no criterion was applied" in comment


class TestMixedFlagMeanings:
    """Binned and combo flag_meanings come from the first input (review LOW g)."""

    def _ds(self, **attrs):
        from odas_tpw.perturb.pipeline import _MIX_FLAG_MEANINGS_VAR_RESOLVED

        return xr.Dataset(
            {
                "chiQCFallbackReason": ("bin", np.zeros(2, np.uint8), {
                    "flag_meanings": CC.QC_REASON_MEANINGS_BY_CRITERION["var_resolved"]}),
                "mixing_flag": ("bin", np.zeros(2, np.uint8), {
                    "flag_meanings": _MIX_FLAG_MEANINGS_VAR_RESOLVED}),
            },
            attrs=attrs,
        )

    def test_one_criterion_keeps_its_name(self):
        from odas_tpw.perturb.binning import neutralize_mixed_gate_flags

        ds = self._ds(chi_spectral_qc="true", chi_spectral_qc_criterion="var_resolved")
        neutralize_mixed_gate_flags(ds)
        assert "no_probe_with_var_resolved" in ds["chiQCFallbackReason"].attrs["flag_meanings"]
        assert "chi_qc_no_probe_with_var_resolved" in ds["mixing_flag"].attrs["flag_meanings"]

    @pytest.mark.parametrize(
        "attrs",
        [{"chi_spectral_qc": "true", "chi_spectral_qc_criterion": "mixed"},
         {"chi_spectral_qc": "mixed", "chi_spectral_qc_criterion": "var_resolved"}],
    )
    def test_mixed_inputs_get_a_neutral_name(self, attrs):
        from odas_tpw.perturb.binning import neutralize_mixed_gate_flags

        ds = self._ds(**attrs)
        neutralize_mixed_gate_flags(ds)
        reason = ds["chiQCFallbackReason"].attrs["flag_meanings"]
        assert reason == CC.QC_REASON_MEANINGS_NEUTRAL
        mix = ds["mixing_flag"].attrs["flag_meanings"].split()
        assert mix[1] == "chi_qc_no_probe_with_resolution_criterion" and len(mix) == 8

    def test_binned_product_of_two_criteria(self, tmp_path):
        """End to end: one profile gated on each criterion, binned together."""
        from odas_tpw.perturb.binning import bin_by_depth

        files = []
        for i, kw in enumerate(({}, {"criterion": "k_max_ratio"})):
            ds = _mean(_chi_ds("epsilon"), **kw)
            ds["P_mean"] = ("time", np.array([1.2, 2.2, 3.2, 4.2]))
            path = tmp_path / f"p{i}.nc"
            ds.to_netcdf(path)
            files.append(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = bin_by_depth(files, bin_width=1.0)
        assert out.attrs["chi_spectral_qc_criterion"] == "mixed"
        assert out.attrs["chi_spectral_qc_var_resolved_min"] == 0.5
        assert out.attrs["chi_spectral_qc_K_max_ratio_min"] == 0.5
        assert out["chiQCFallbackReason"].attrs["flag_meanings"] == CC.QC_REASON_MEANINGS_NEUTRAL


class TestL6OneMergeRule:
    """rsi L6 merges the gate with perturb's rule (review M3)."""

    VR: ClassVar[dict] = {k: v for k, v in TestAttributeMerging.VR.items()
                          if k != "chi_mixing_use_qc_fallback"}
    KMR: ClassVar[dict] = {k: v for k, v in TestAttributeMerging.KMR.items()
                           if k != "chi_mixing_use_qc_fallback"}

    @staticmethod
    def _l6(*attr_sets):
        from odas_tpw.rsi.combine import combine_profiles

        return combine_profiles([
            xr.Dataset({"chi": (["depth_bin"], np.array([1e-8, 2e-8]))},
                       coords={"depth_bin": [0.5, 1.5]}, attrs=dict(a))
            for a in attr_sets
        ]).attrs

    def _gate(self, attrs):
        return {k: v for k, v in attrs.items() if k.startswith("chi_spectral_qc")}

    def test_two_criteria_keep_each_limit(self):
        from odas_tpw.perturb.binning import _merge_global_attrs

        got = self._gate(self._l6(self.VR, self.KMR))
        assert got == {
            "chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
            "chi_spectral_qc_criterion": "mixed",
            "chi_spectral_qc_var_resolved_min": 0.5,
            "chi_spectral_qc_K_max_ratio_min": 0.5,
        }
        assert got == _merge_global_attrs([self.VR, self.KMR])  # perturb's answer

    def test_differing_limits_are_mixed(self):
        got = self._gate(self._l6(self.VR, {**self.VR, "chi_spectral_qc_var_resolved_min": 0.3}))
        assert got == {**self.VR, "chi_spectral_qc_var_resolved_min": "mixed"}
        got = self._gate(self._l6(self.KMR, {**self.KMR, "chi_spectral_qc_K_max_ratio_min": 1.0}))
        assert got == {**self.KMR, "chi_spectral_qc_K_max_ratio_min": "mixed"}

    def test_an_l5_from_before_the_attributes_was_k_max_ratio_at_0p5(self):
        from odas_tpw.rsi.combine import LEGACY_L5_GATE

        assert LEGACY_L5_GATE == self.KMR
        # Beside a new K_max_ratio file: the same gate, nothing mixed.
        assert self._gate(self._l6({}, self.KMR)) == self.KMR
        # Beside a var_resolved file: two criteria, the QC and fom limit agree.
        assert self._gate(self._l6({}, self.VR)) == {
            "chi_spectral_qc": "true", "chi_spectral_qc_fom_limit": 1.15,
            "chi_spectral_qc_criterion": "mixed",
            "chi_spectral_qc_var_resolved_min": 0.5,
            "chi_spectral_qc_K_max_ratio_min": 0.5,
        }
        # Beside a K_max_ratio file with another minimum: that limit is mixed.
        got = self._gate(self._l6({}, {**self.KMR, "chi_spectral_qc_K_max_ratio_min": 1.0}))
        assert got == {**self.KMR, "chi_spectral_qc_K_max_ratio_min": "mixed"}
        # Old files alone gain nothing.
        assert self._gate(self._l6({}, {})) == {}

    def test_profiles_without_chi_do_not_vote(self):
        from odas_tpw.rsi.combine import combine_profiles

        eps_only = xr.Dataset({"epsilon": (["depth_bin"], np.array([1e-8, 2e-8]))},
                              coords={"depth_bin": [0.5, 1.5]})
        chi = xr.Dataset({"chi": (["depth_bin"], np.array([1e-8, 2e-8]))},
                         coords={"depth_bin": [0.5, 1.5]}, attrs=dict(self.VR))
        assert self._gate(combine_profiles([eps_only, chi]).attrs) == self.VR


class TestSensorFractionFollowsChi:
    """var_resolved_sensor is NaN wherever chi is (review LOW a, b)."""

    def test_no_chi_no_fraction(self):
        assert np.isnan(C._sensor_resolved_fraction(2.0, np.nan))
        assert C._sensor_resolved_fraction(2.0, 1e-9) == 0.5
        assert C._sensor_resolved_fraction(2.0) == 0.5

    @pytest.mark.parametrize("noise_subtraction", ["signed", "clipped"])
    def test_estimators(self, noise_subtraction):
        fs, n_fft, nu, kappa = 512.0, 512, 1.0e-6, 1.4e-7
        rng = np.random.default_rng(11)
        n_nan = n_fin = 0
        for W in (0.3, 0.7):
            F = np.arange(n_fft // 2 + 1) * fs / n_fft
            K = F / W
            tau0 = 0.010 * W**-0.5
            H2 = fp07_transfer(F, tau0)
            noise = np.full_like(K, 3e-8)
            for chi_true in (0.0, 1e-12, 1e-10, 1e-8):
                kB = float(C.batchelor_kB(1e-8, nu, kappa))
                for _ in range(12):
                    spec = kraichnan_grad(K, kB, chi_true, kappa_T=kappa) * H2 + noise
                    spec = spec * rng.chisquare(9.5, K.size) / 9.5
                    args = (nu, noise, H2, tau0, fp07_transfer, 88.2, W, "kraichnan", kappa)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        results = [
                            C._chi_from_epsilon(spec, K, 1e-8, *args,
                                                noise_subtraction=noise_subtraction),
                            C._iterative_fit(spec, K, *args,
                                             noise_subtraction=noise_subtraction),
                            C._mle_fit_kB(spec, K, 1e-10, *args,
                                          noise_subtraction=noise_subtraction),
                        ]
                    for r in results:
                        if np.isfinite(r.chi):
                            n_fin += 1
                        else:
                            n_nan += 1
                            assert np.isnan(r.var_resolved_sensor)
        assert n_nan > 10 and n_fin > 10  # both branches were exercised


@pytest.mark.skipif(not MR_GLIDER.exists(), reason="glider fixture not available")
class TestSlowPlatformLowEpsilonEdge:
    """On a slow platform the Method 1 default withholds the QUIETEST windows:
    the band's low edge (bin first_bin) caps var_resolved from above when kB is
    small (docs/chi_mathematics.md, "The low-wavenumber cap on var_resolved").
    The gate is the PI's decision; this pins what it does on the glider fixture
    so a change in it is seen."""

    SIX = (33, 35, 36, 40, 52, 66)

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        speed = {"speed": {"method": "em"}}
        return {
            "default": _run_perturb(MR_GLIDER, tmp_path_factory.mktemp("gl_def"), {}, **speed)[0],
            "legacy": _run_perturb(MR_GLIDER, tmp_path_factory.mktemp("gl_leg"),
                                   {"spectral_qc_criterion": "k_max_ratio"}, **speed)[0],
            "loose": _run_perturb(MR_GLIDER, tmp_path_factory.mktemp("gl_03"),
                                  {"var_resolved_min": 0.3}, **speed)[0],
        }

    def test_the_six_lowest_epsilon_windows_lose_their_pass(self, runs):
        ds = runs["default"]
        assert ds.attrs["chi_method"] == "epsilon" and ds.sizes["time"] == 74
        assert ds.attrs["chi_spectral_qc_criterion"] == "var_resolved"
        fallback = np.flatnonzero(ds["chiQCFallback"].values)
        assert tuple(fallback) == self.SIX
        np.testing.assert_array_equal(ds["chiQCFallbackReason"].values[fallback], 2)
        eps = ds["epsilon_T"].values[0]  # Method 1: the shear epsilon behind kB
        assert set(np.argsort(eps)[:6]) == set(self.SIX)
        assert eps[fallback].min() > 4e-13 and eps[fallback].max() < 1.4e-12
        # Resolved by K_max/kB about four times over, and still under 0.5:
        kmr = ds["K_max_ratio"].values[:, fallback]
        vk = ds["var_resolved"].values[:, fallback]
        assert kmr.min() > 1.9 and kmr.max() < 2.6
        assert vk.min() > 0.37 and vk.max() < 0.5
        passing = np.setdiff1d(np.arange(74), fallback)
        assert np.nanmax(ds["var_resolved"].values[:, passing], axis=0).min() > 0.52
        assert 0.45 < float(np.median(ds["speed"].values)) < 0.55

    def test_k_max_ratio_and_0p3_keep_them(self, runs):
        for label in ("legacy", "loose"):
            assert not runs[label]["chiQCFallback"].values.any(), label
        np.testing.assert_array_equal(runs["legacy"]["chi"].values, runs["default"]["chi"].values)

    def test_noise_free_spectra_show_the_cap(self):
        """chi is right, K_max/kB is ~2.5, and var_resolved is under 0.5."""
        fs, nu, kappa = 512.0, 1.2e-6, 1.4e-7
        for n_fft, W, eps, vk_want, passes in (
            (512, 0.3, 3e-12, 0.351, False), (512, 0.3, 1e-11, 0.512, True),
            (512, 0.2, 3e-11, 0.443, False), (256, 1.0, 1e-12, 0.478, False),
        ):
            F = np.arange(n_fft // 2 + 1) * fs / n_fft
            K = F / W
            tau0 = 0.010 * W**-0.5
            H2 = fp07_transfer(F, tau0)
            noise = np.full_like(K, 1e-9 / W)
            kB = float(C.batchelor_kB(eps, nu, kappa))
            spec = kraichnan_grad(K, kB, 1e-9, kappa_T=kappa) * H2 + noise
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = C._chi_from_epsilon(spec, K, eps, nu, noise, H2, tau0, fp07_transfer,
                                        0.9 * 98, W, "kraichnan", kappa, dof=9.5,
                                        noise_subtraction="signed")
            assert r.chi / 1e-9 == pytest.approx(1.0, abs=0.05)
            assert r.K_max_ratio > 2.0
            assert r.var_resolved == pytest.approx(vk_want, abs=2e-3)
            assert (r.var_resolved >= 0.5) is passes
