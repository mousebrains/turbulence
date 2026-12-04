"""Paths of the #284 chi estimator that the main suites do not reach.

``_signed_amplitude`` refuses a band where the model is unusable; Method 1 and
the Method-2 MLE say so and return NaN; the clipped MLE without an integrable
variance correction keeps the initial estimate; and the clipped iterative fit
reports the correction of the band its chi came from (``var_resolved_sensor``),
NaN where that band's correction was not integrable.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

from odas_tpw.chi import chi as C
from odas_tpw.chi.batchelor import batchelor_kB, kraichnan_grad
from odas_tpw.chi.fp07 import fp07_tau, fp07_transfer, gradT_noise

FS, NU, KAP, F_AA, DOF = 512.0, 1.2e-6, 1.44e-7, 0.9 * 98.0, 9.5
W, EPS = 0.7, 1e-9


def _grid():
    F = np.arange(129) * FS / 256
    K = F / W
    tau = float(fp07_tau(W))
    H2 = fp07_transfer(F, tau)
    N, _ = gradT_noise(F, 15.0, W, fs=FS)
    return K, H2, N, tau


def _strong_spectrum(K, H2, N, chi=1e-8):
    """A model-consistent spectrum far above the noise (every gate passes)."""
    kB = float(batchelor_kB(EPS, NU, KAP))
    return kraichnan_grad(K, kB, chi, KAP) * H2 + N


def _caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn(*args, **kw)
    return out, [str(w.message) for w in rec]


# --- _signed_amplitude: a model it cannot use ------------------------------------------


class TestSignedAmplitudeUnusableModel:
    """Docstring: NaN chi and hi = -1 when "the model is not usable there"."""

    # No test for the "no usable bin" return (``not np.any(ok)``) alone: with
    # every bin unusable the weight sum below is a sum over nothing, 0, and the
    # denominator check returns the identical result, so no input tells the two
    # apart (reported, not covered by a test of its own).

    def test_matched_filter_weights_underflow(self):
        # B = 1e-170 against N = 1: the weight sum B^2 / N^2 underflows to 0,
        # so the matched-filter amplitude has no denominator.
        K = np.arange(64, dtype=float)
        N = np.ones_like(K)

        def tiny(k, kB, chi):
            return np.full(np.shape(k), 1e-170)

        amp = C._signed_amplitude(
            3 * N, N, K, np.ones_like(K), 50.0, 2, 40, 1.0, 0.01, fp07_transfer, tiny, KAP
        )
        assert np.isnan(amp.chi)
        assert amp.hi == -1
        assert np.isnan(amp.correction)

    def test_same_band_with_a_usable_model_is_computed(self):
        # Control: the same call with B = 1 gives a finite band and amplitude.
        K = np.arange(64, dtype=float)
        N = np.ones_like(K)

        def flat(k, kB, chi):
            return np.ones(np.shape(k))

        amp = C._signed_amplitude(
            3 * N, N, K, np.ones_like(K), 50.0, 2, 40, 1.0, 0.01, fp07_transfer, flat, KAP
        )
        assert amp.hi >= 4 and np.isfinite(amp.chi) and amp.chi > 0


# --- Method 1 and the Method-2 MLE: no band from the model -----------------------------


class TestNoModelBand:
    """|H|^2 = 0 everywhere: the data pass every gate, the model gives no band."""

    def test_method1_is_nan_and_says_why(self):
        K, H2, N, tau = _grid()
        obs = _strong_spectrum(K, H2, N)
        # Control: the same window with the real response is a finite chi.
        ok, _ = _caught(
            C._chi_from_epsilon, obs, K, EPS, NU, N, H2, tau, fp07_transfer, F_AA, W,
            "kraichnan", KAP, DOF,
        )
        assert np.isfinite(ok.chi) and ok.chi > 0
        res, msgs = _caught(
            C._chi_from_epsilon, obs, K, EPS, NU, N, np.zeros_like(H2), tau, fp07_transfer,
            F_AA, W, "kraichnan", KAP, DOF,
        )
        assert "Too few valid wavenumber points for chi integration" in msgs
        assert np.isnan(res.chi)
        assert np.isnan(res.K_max)
        assert res.kB == pytest.approx(float(batchelor_kB(EPS, NU, KAP)))
        assert not res.spec_batch.any()

    def test_mle_is_nan_and_says_why(self):
        K, H2, N, tau = _grid()
        obs = _strong_spectrum(K, H2, N)
        H0 = np.zeros_like(H2)
        gf = functools.partial(kraichnan_grad, kappa_T=KAP)
        # The kB search itself succeeds on these data (the "too few points" of
        # the search is NOT what fails here) ...
        kB_best, _mask, K_fit = C._mle_find_kB(obs, K, 1e-8, N, H0, F_AA, W, gf)
        assert np.isfinite(kB_best) and K_fit.size >= 6
        # ... it is the signed amplitude at that kB that has no band.
        res, msgs = _caught(
            C._mle_fit_kB, obs, K, 1e-8, NU, N, H0, tau, fp07_transfer, F_AA, W,
            "kraichnan", KAP, DOF,
        )
        assert "Too few valid points for MLE fit" in msgs
        for v in (res.kB, res.chi, res.epsilon, res.K_max, res.fom, res.K_max_ratio):
            assert np.isnan(v)
        assert not res.spec_batch.any()


class TestMleClippedWithoutCorrection:
    """Clipped MLE: where the variance correction cannot be integrated, chi is the
    caller's initial estimate ``chi_obs`` (no correction applied), and the
    sensor-resolved fraction it would describe is NaN."""

    def test_chi_is_the_initial_estimate(self):
        K, H2, N, tau = _grid()
        obs = _strong_spectrum(K, H2, N)

        def blind(F, tau):  # a response that resolves nothing: V_resolved = 0
            return np.zeros(np.shape(F))

        res, _ = _caught(
            C._mle_fit_kB, obs, K, 3.3e-9, NU, N, H2, tau, blind, F_AA, W,
            "kraichnan", KAP, DOF, noise_subtraction="clipped",
        )
        assert np.isfinite(res.kB)
        assert res.chi == 3.3e-9
        assert np.isnan(res.var_resolved_sensor)

    def test_control_with_the_real_response_is_the_corrected_integral(self):
        K, H2, N, tau = _grid()
        obs = _strong_spectrum(K, H2, N)
        res, _ = _caught(
            C._mle_fit_kB, obs, K, 3.3e-9, NU, N, H2, tau, fp07_transfer, F_AA, W,
            "kraichnan", KAP, DOF, noise_subtraction="clipped",
        )
        assert np.isfinite(res.chi) and res.chi != 3.3e-9
        assert 0 < res.var_resolved_sensor < 1


# --- the clipped iterative fit: which band's correction is reported ---------------------


_KL_PER_KB = 3 * 0.04 * np.sqrt(KAP / NU)  # k_l = 3 k_star = this * kB


def _kB_at(k_l: float) -> float:
    """The kB whose refined lower limit k_l = 3 k_star is *k_l* [cpm]."""
    return k_l / _KL_PER_KB


def _brick(Fc: float):
    """A sensor that passes everything below Fc and nothing above."""

    def h2(F, tau):
        return (np.asarray(F) < Fc).astype(float)

    return h2


class TestClippedIterativeCorrectionBookkeeping:
    """var_resolved_sensor is the correction of the band the returned chi came from.

    The kB of each pass is set (the MLE search is replaced by a sequence) so the
    refined lower limit k_l = 3 k_star lands where the test needs it; K is 1 cpm
    per bin at 1 m/s, so K = F. Three bins (100-102 cpm) sit at 3x the noise,
    the rest at half of it: the detection gate passes and the fit band falls
    back to every usable bin up to K_AA = 150 cpm.
    """

    K = np.arange(200, dtype=float)

    def _run(self, monkeypatch, kBs, h2):
        N = np.ones_like(self.K)
        obs = 0.5 * N
        obs[100:103] = 3.0
        seq = iter(kBs)
        orig = C._mle_find_kB
        self.chi_seen: list[float] = []  # the chi_obs each kB fit is shaped with

        def fake(spec_obs, K, chi_obs, *a, **kw):
            self.chi_seen.append(chi_obs)
            _kB, mask, K_fit = orig(spec_obs, K, chi_obs, *a, **kw)
            return next(seq), mask, K_fit

        monkeypatch.setattr(C, "_mle_find_kB", fake)
        res, _ = _caught(
            C._iterative_fit, obs, self.K, NU, N, np.ones_like(N), 0.01, h2, 150.0, 1.0,
            "kraichnan", KAP, 0.0, noise_subtraction="clipped",
        )
        return res, obs, N

    def _chi_uncorrected(self, obs, N, k_l):
        m = (k_l <= self.K) & (self.K <= 150)
        return 6 * KAP * np.trapezoid(np.maximum(obs[m] - N[m], 0), self.K[m])

    def test_refinement_without_a_correction_shapes_the_next_fit_only(self, monkeypatch):
        """Pass 0: k_l = 50, finite correction. Pass 1: k_l = 101.9, the band
        lies wholly above the sensor's 90 Hz cutoff, so no correction can be
        integrated: the uncorrected band integral is what shapes the next kB
        fit. Pass 2 converges (kB +0.5%) with k_l = 102.4 above every signal
        bin: the band at the returned kB holds no signal, so there is no chi
        (pass 1's value came from another kB's band).
        """
        res, obs, N = self._run(
            monkeypatch, [_kB_at(50), _kB_at(101.9), _kB_at(101.9) * 1.005], _brick(90.0)
        )
        assert len(self.chi_seen) == 3
        assert self.chi_seen[2] == pytest.approx(
            self._chi_uncorrected(obs, N, 101.9), rel=1e-12, abs=0
        )
        assert np.isfinite(res.kB) and np.isnan(res.chi)
        for v in (res.fom, res.mad_shape, res.var_resolved_sensor):
            assert np.isnan(v)

    def test_final_band_without_a_correction_is_nan(self, monkeypatch):
        """Pass 0: k_l = 50, finite correction. Pass 1 converges (kB +0.5%,
        k_l = 50.25), and the final band's correction is not integrable, so chi
        is its uncorrected integral and the correction it carries is NaN, not
        pass 0's.

        The correction integrates on a grid of kB/2000 from its own band edge
        k_l = 83.14 grid steps: the first grid point in the band is step 84 at
        either kB. The cutoff sits at step 84.2 of pass 0's grid, so pass 0's
        band holds one point below it and the final band (a grid 0.5% coarser,
        its step 84 at 84.42) holds none.
        """
        kB0 = _kB_at(50)
        kB1 = kB0 * 1.005
        h2 = _brick(84.2 * kB0 / 2000)
        gf = functools.partial(kraichnan_grad, kappa_T=KAP)
        assert np.isfinite(C._variance_correction(kB0, 150.0, 1.0, 0.01, h2, gf, K_min=50.0))
        k_l1 = kB1 * _KL_PER_KB
        assert np.isnan(C._variance_correction(kB1, 150.0, 1.0, 0.01, h2, gf, K_min=k_l1))
        res, obs, N = self._run(monkeypatch, [kB0, kB1], h2)
        assert res.chi == pytest.approx(self._chi_uncorrected(obs, N, k_l1), rel=1e-12, abs=0)
        assert np.isnan(res.var_resolved_sensor)

    def test_control_with_a_flat_response_reports_the_final_correction(self, monkeypatch):
        res, obs, N = self._run(monkeypatch, [_kB_at(50), _kB_at(50) * 1.005], _brick(1e9))
        assert np.isfinite(res.var_resolved_sensor) and 0 < res.var_resolved_sensor <= 1
        assert res.chi * res.var_resolved_sensor == pytest.approx(
            self._chi_uncorrected(obs, N, 50 * 1.005), rel=1e-9, abs=0
        )
