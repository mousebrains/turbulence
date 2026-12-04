"""Branches the #284 stratification-error work added to ``processing.mixing``.

Each test pins what a guard promises: a verdict withheld, a window left
without a standard error, a degenerate fit refused, or a pooled sentence.
"""

import warnings

import gsw
import numpy as np
import pytest

from odas_tpw.processing import mixing as mx

FS = 64.0


# ---------------------------------------------------------------------------
# sample_independence: no verdict where the lag-1 correlation cannot be formed
# ---------------------------------------------------------------------------


class TestSampleIndependenceNoVerdict:
    def test_an_exact_polynomial_gets_no_verdict(self):
        # Second differences are all exactly 2: nothing scatters about their
        # median, so their lag-1 correlation is 0/0. "Too exactly a polynomial
        # to say" (docstring), not a refusal and not a crash.
        x = np.arange(400.0) ** 2
        assert mx.sample_independence(x) is None

    def test_no_two_adjacent_second_differences_gets_no_verdict(self):
        x = np.sin(2 * np.pi * np.arange(400) / 100.0)
        assert mx.sample_independence(x) is not None  # a smooth curve is refused
        # A gap every 4th sample leaves ~99 finite second differences (enough
        # for a verdict on the ratio) but never two adjacent ones, so the
        # correlation that decides it cannot be measured.
        x[::4] = np.nan
        assert mx.sample_independence(x) is None


# ---------------------------------------------------------------------------
# _bracket_scatter / _line_se / _trend: degenerate depth spans
# ---------------------------------------------------------------------------


def test_a_bracket_at_one_depth_keeps_the_per_sample_scatter():
    sigma = 2e-3
    x = np.array([0.0, 0.05, -0.04])  # misfit far above sigma
    # No line can be fitted through three samples at one depth: sigma stands.
    assert mx._bracket_scatter(np.full(3, 12.5), x, sigma) == sigma
    # Spread in depth, the line's misfit replaces it.
    assert mx._bracket_scatter(np.array([12.0, 12.5, 13.0]), x, sigma) > 10 * sigma


def test_a_line_through_one_depth_has_no_standard_error():
    s, sxx = mx._line_se(np.full(5, 30.0), np.arange(5.0), 1e-3)
    assert np.isnan(s) and np.isnan(sxx)
    s, sxx = mx._line_se(30.0 + np.arange(5.0), np.arange(5.0), 1e-3)
    assert s == pytest.approx(1e-3) and sxx == pytest.approx(10.0)


def test_a_trend_span_at_one_depth_keeps_the_measured_order_without_a_fit():
    # A quadratic through one depth is singular (np.polyfit raises
    # LinAlgError on it): no fit is made, c1 is 0.0, direction 0.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mx._trend(np.full(10, 5.0), np.arange(10.0), 5.0, 5.0) == (0, 0.0)


class TestTooFewSamplesForATrend:
    """Fewer than six finite samples in the trend span: keep the measured order."""

    @staticmethod
    def _run(n, resolution="sample"):
        t = np.arange(float(n))
        P = 10.0 + 0.5 * t
        T = 20.0 - 0.1 * (P - 10.0)
        T[[2, 3]] = T[[3, 2]]  # one inversion
        res = mx.sorted_stratification(
            [t.mean()], 0.5 * n, t, P, T, S=35.0, sort="temperature", resolution=resolution
        )
        z = -gsw.z_from_p(P, 0.0)
        SA = gsw.SA_from_SP(np.full(n, 35.0), P, 0.0, 0.0)
        ct = gsw.CT_from_t(np.full(n, np.median(SA)), T, P)
        measured = np.polyfit(z, ct, 1)[0]
        ordered = np.polyfit(z, np.sort(ct)[::-1], 1)[0]  # warm on top
        return float(res.dTdz[0]), measured, ordered

    def test_five_samples_are_left_in_measured_order(self):
        dTdz, measured, ordered = self._run(5)
        assert dTdz == pytest.approx(measured, rel=1e-12)
        assert abs(dTdz - ordered) > 0.05 * abs(ordered)

    def test_six_samples_are_sorted(self):
        dTdz, measured, ordered = self._run(6)
        assert dTdz == pytest.approx(ordered, rel=1e-12)
        assert abs(dTdz - measured) > 0.05 * abs(measured)


# ---------------------------------------------------------------------------
# _resolved_key: where the noise-resolved key falls back
# ---------------------------------------------------------------------------


class TestResolvedKeyFallbacks:
    def test_unmeasurable_noise_sorts_the_raw_samples(self):
        # Six samples give four second differences, under the eight
        # _noise_sigma needs: the scatter is unknown, so the raw samples are
        # sorted, exactly as under resolution="sample".
        noise = TestTooFewSamplesForATrend._run(6, resolution="noise")
        sample = TestTooFewSamplesForATrend._run(6, resolution="sample")
        assert noise[0] == sample[0] == pytest.approx(noise[2], rel=1e-12)

    @staticmethod
    def _spiky(resolution="noise", sort="temperature"):
        # A 0.01 K/m trend with +-50 mK spikes on every third sample (+, -
        # alternately). Most residuals are zero, so the five-window trend
        # passes its gate; the spikes' second differences put the noise at
        # ~30 mK, which needs a key of ~50 samples in a 33-sample window.
        fs = 16.0
        t = np.arange(int(60 * fs)) / fs
        z = 50.0 + 0.25 * t
        T = 20.0 - 0.01 * (z - z[0])
        T[::6] += 0.05
        T[3::6] -= 0.05
        tau = np.arange(10.0, 50.0, 4.0)
        return mx.sorted_stratification(
            tau, 1.0, t, gsw.p_from_z(-z, 0.0), T, S=35.0, sort=sort, resolution=resolution
        ).dTdz

    def test_a_key_longer_than_the_window_keeps_the_measured_order(self):
        noise = self._spiky()
        measured = self._spiky(sort="none")
        # As measured (the two differ only in the salinity CT is formed with) ...
        np.testing.assert_allclose(noise, measured, rtol=0, atol=1e-6)
        # ... where sorting the raw samples orders the spikes into a gradient
        # sixteen times the trend.
        assert np.all(np.abs(self._spiky(resolution="sample")) > 10 * np.abs(noise))

    def test_a_key_length_too_large_for_an_integer_is_not_sorted(self):
        # "Also keeps the integer below finite": m_raw is inf here, and
        # int(np.ceil(inf)) would raise OverflowError.
        rng = np.random.default_rng(4)
        zw = 10.0 + 0.01 * np.arange(20)
        key_ext = 20.0 - 0.01 * zw + 1e-3 * rng.standard_normal(zw.size)
        assert mx._resolved_key(key_ext, np.arange(20), -1e-310, zw, -1) == (0, None)


# ---------------------------------------------------------------------------
# _real_sample_errors: windows whose value no real sample sets
# ---------------------------------------------------------------------------


def _hotel_windows():
    """Sixty-four samples, a real one every fourth, and four windows.

    A: down 2 m and back between two real samples, symmetric in time, so the
       fitted dT/dz takes weight zero from every real sample.
    B: an ordinary descending window.
    C: eight samples at one pressure (a stall).
    D: half-means whose difference takes weight zero from every real sample.
    """
    rng = np.random.default_rng(3)
    n = 64
    P = np.empty(n)
    P[:] = 30.0 + 0.1 * np.arange(n)
    P[0:5] = [10.0, 12.0, 11.0, 12.0, 10.0]  # A
    P[40:48] = 34.0  # C
    P[48:56] = 40.0 + np.array([2.0, 0.0, 0.5, 2.5, 1.0, 3.0, 3.5, 1.5])  # D
    z = P.copy()
    sample = np.arange(n)
    T_real = np.zeros(n, dtype=bool)
    T_real[::4] = True
    real = np.flatnonzero(T_real)
    CT = 20.0 - 0.01 * z
    CT[real] += 1e-3 * rng.standard_normal(real.size)
    SA = np.full(n, 35.1)
    windows = {"A": np.arange(0, 5), "B": np.arange(16, 32), "C": np.arange(40, 48),
               "D": np.arange(48, 56)}
    wins = [(k, idx, np.argsort(P[idx], kind="stable"))  # the "none" sort's order
            for k, idx in enumerate(windows.values())]
    out = mx._real_sample_errors(
        wins, len(wins), sample, z, P, SA, CT, 0.0, T_real, T_real
    )
    return dict(zip(windows, range(4))), out, mx._noise_sigma(CT[real]), real.size


class TestWindowsNoRealSampleSets:
    def test_a_slope_no_real_sample_sets_has_no_error_and_no_count(self):
        k, (_, dTdz_se, basis, why_not, short), sigma, n_real = _hotel_windows()
        assert np.isnan(dTdz_se[k["A"]])
        assert np.isfinite(dTdz_se[k["B"]]) and dTdz_se[k["B"]] > 0.0
        assert np.isfinite(dTdz_se[k["D"]]) and dTdz_se[k["D"]] > 0.0
        # Every window holds two real samples, so none is short; the median
        # counts only B (5: four inside and the bracket) and D (3), not A.
        assert why_not == "" and short == (0, 4)
        assert basis == mx.se_basis_text(n_real, 4, sigma, (0, 4))

    def test_a_stalled_window_has_no_errors(self):
        k, (N2_se, dTdz_se, *_), _, _ = _hotel_windows()
        assert np.isnan(N2_se[k["C"]]) and np.isnan(dTdz_se[k["C"]])
        assert np.isfinite(N2_se[k["B"]]) and N2_se[k["B"]] > 0.0

    def test_half_means_no_real_sample_sets_have_no_n2_error(self):
        k, (N2_se, dTdz_se, *_), _, _ = _hotel_windows()
        assert np.isnan(N2_se[k["D"]])
        assert np.isfinite(dTdz_se[k["D"]])  # its slope is set by real samples


# ---------------------------------------------------------------------------
# sorted_stratification with an interpolated salinity (S_measured only)
# ---------------------------------------------------------------------------


def _sensor_cast(seconds=40, seed=7):
    """A real 64 Hz temperature sensor on a 0.5 m/s descent."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    P = 20.0 + 0.5 * t
    z = -gsw.z_from_p(P, 0.0)
    T = 18.0 - 0.02 * (z - z[0]) + 1e-3 * rng.standard_normal(t.size)
    return t, P, z, T


class TestInterpolatedSalinity:
    WIN = np.array([2.0, 10.0, 20.0, 30.0])

    def test_nine_real_salinity_samples_cannot_give_n2_an_error(self):
        t, P, z, T = _sensor_cast()
        real = np.arange(32, 32 * 10, 32)  # nine, 0.5 s apart, from 0.5 s
        mask = np.zeros(t.size, dtype=bool)
        mask[real] = True
        S = np.interp(t, t[real], 34.5 + 2e-3 * (z[real] - z[0]))
        res = mx.sorted_stratification(self.WIN, 1.0, t, P, T, S, S_measured=mask)
        plain = mx.sorted_stratification(self.WIN, 1.0, t, P, T, S)
        assert res.N2_se_note == (
            f"salinity: {mx.MARKED_NOTE}, but its 9 real sample(s) in the cast are "
            "too few to measure their scatter (ten are needed)"
        )
        assert not np.isfinite(res.N2_se).any()
        # The window at 2 s holds four of them; the other three none.
        assert res.se_short == (3, 4)
        # dT/dz's error is the real sensor's own, untouched.
        assert res.dTdz_se_note == "" and res.se_basis == ""
        assert np.isfinite(res.dTdz_se).all()
        np.testing.assert_array_equal(res.dTdz_se, plain.dTdz_se)

    def test_an_interpolated_unmarked_temperature_voids_both(self):
        t, P, z, T = _sensor_cast()
        T = np.interp(t, t[::64], T[::64])  # 1 Hz, interpolated, no mask
        why = mx.sample_independence(T)
        assert why is not None
        mask = np.zeros(t.size, dtype=bool)
        mask[::32] = True
        S = np.interp(t, t[mask], 34.5 + 2e-3 * (z[mask] - z[0]))
        res = mx.sorted_stratification(self.WIN, 1.0, t, P, T, S, S_measured=mask)
        assert res.N2_se_note == res.dTdz_se_note == f"temperature: {why}"
        assert not np.isfinite(res.N2_se).any() and not np.isfinite(res.dTdz_se).any()
        assert np.isfinite(res.dTdz).all()  # the values themselves stand
        assert res.se_basis == "" and res.se_short == (0, 0)


# ---------------------------------------------------------------------------
# pool_se_basis
# ---------------------------------------------------------------------------


def test_pooled_salinity_bases_carry_no_scatter_clause():
    # The salinity basis has no per-sample scatter in mK to quote a range of.
    a = mx.SALINITY_BASIS + (
        ": N2_se propagated from its 50 real samples (median 6 set each window's "
        "value); 1 of 10 windows hold fewer than 2 real samples and have none"
    )
    b = a.replace("50 real", "41 real").replace("1 of 10", "2 of 8")
    assert mx.pool_se_basis([a, b], ["", ""]) == (
        f"{mx.SALINITY_BASIS}: N2_se propagated from its real samples in 2 of 2 "
        "profiles; 3 of 18 windows hold fewer than 2 real samples and have none",
        "",
    )
