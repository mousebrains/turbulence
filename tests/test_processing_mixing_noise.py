"""The temperature sort must not order sensor noise; the mixing gates must be
significance tests on a validated standard error (issue #284, finding H3).

Every test has a Monte Carlo or analytic truth: a linear (or overturned) field
whose noise-free sorted gradient is known exactly.
"""

import warnings

import gsw
import numpy as np
import pytest

from odas_tpw.processing import mixing
from odas_tpw.processing.mixing import (
    mixing_coefficients,
    profile_stratification_full,
    profile_temperature_gradient,
    sorted_stratification,
    window_temperature_gradient,
)

FS = 64.0  # slow rate of a JAC_T [Hz]
JAC_NOISE = 2.0e-3  # K per sample, measured on four instruments
JAC_C_NOISE = 5.5e-3  # mS/cm per sample


def _grid(win_s=2.0, W=1.0):
    """Time, depth, pressure and the centered window of a 7-window record."""
    n = int(7 * win_s * FS)
    t = np.arange(n) / FS
    z = 100.0 + W * t
    P = gsw.p_from_z(-z, 0.0)
    return t, z, P, np.array([t[n // 2]]), win_s / 2.0


def _flip(rng, T, n_patch):
    """Solid-body overturns: patches of *n_patch* samples reversed in place.

    A reversed linear patch of height H has Thorpe scale H / sqrt(3).
    """
    T = T.copy()
    i = int(rng.integers(0, n_patch))
    while i + n_patch <= len(T):
        T[i : i + n_patch] = T[i : i + n_patch][::-1].copy()
        i += n_patch + int(rng.exponential(n_patch))
    return T


def _truth(t, z, P, tau, hw, T0):
    """N2 and dTdz of the noise-free field, fully sorted along the background."""
    sel = np.abs(t - tau[0]) <= hw
    SA = gsw.SA_from_SP(np.full(sel.sum(), 35.0), P[sel], 0.0, 0.0)
    CT = gsw.CT_from_t(SA, T0[sel], P[sel])
    out = mixing._stable_window(
        P[sel], z[sel], T0[sel], SA, CT, gsw.sigma0(SA, CT), 0.0, 0.2,
        sort="temperature", direction=-1, want_kappa=False,
    )
    return out[0], out[1]


def _mc(g, sigma, n, *, win_s=2.0, W=1.0, L_T=0.0, seed=0, **kw):
    """Median N2 and dTdz over *n* noise draws, each over the truth's median."""
    rng = np.random.default_rng(seed)
    t, z, P, tau, hw = _grid(win_s, W)
    est, tru = [], []
    for _ in range(n):
        T0 = 20.0 - g * (z - z[0])
        if L_T:
            T0 = _flip(rng, T0, round(np.sqrt(3.0) * L_T * FS / W))
        T = T0 + sigma * rng.standard_normal(len(t))
        r = sorted_stratification(tau, hw, t, P, T, S=35.0, **kw)
        est.append((r.N2[0], r.dTdz[0]))
        tru.append(_truth(t, z, P, tau, hw, T0))
    est, tru = np.array(est), np.array(tru)
    return np.median(est, axis=0) / np.median(tru, axis=0)


class TestSortDoesNotOrderNoise:
    @pytest.mark.parametrize(("g", "sigma"), [(3e-3, JAC_NOISE), (1e-2, JAC_NOISE), (1e-3, 5e-4)])
    def test_linear_profile_is_unbiased(self, g, sigma):
        # The defect: sorting 2 mK of white noise gave dT/dz 1.78x at 3e-3 K/m
        # and 1.10x at 1e-2 K/m (2-s window at 1 m/s).
        n2, dtdz = _mc(g, sigma, 300)
        assert abs(dtdz - 1.0) < 0.03, dtdz
        assert abs(n2 - 1.0) < 0.03, n2

    def test_sample_resolution_reproduces_the_old_inflation(self):
        n2, dtdz = _mc(3e-3, JAC_NOISE, 200, resolution="sample")
        assert dtdz > 1.3
        assert n2 > 1.25

    @pytest.mark.parametrize(("g", "L_T", "win_s", "W"), [
        (1e-2, 0.3, 2.0, 1.0), (3e-2, 1.0, 4.0, 0.6), (1e-2, 0.1, 2.0, 0.6),
    ])
    def test_resolved_overturns_are_still_sorted_out(self, g, L_T, win_s, W):
        kw = {"win_s": win_s, "W": W, "L_T": L_T}
        n2, dtdz = _mc(g, JAC_NOISE, 300, **kw)
        assert abs(dtdz - 1.0) < 0.03, dtdz
        assert abs(n2 - 1.0) < 0.03, n2
        if L_T >= 0.3:  # the measured order keeps the inversions
            assert _mc(g, JAC_NOISE, 100, sort="none", **kw)[1] < 0.96

    def test_quiet_sensor_gets_the_plain_sample_sort(self):
        # Noise far below the gradient per sample: m = 1, bit-identical.
        rng = np.random.default_rng(1)
        t, z, P, tau, hw = _grid()
        T = _flip(rng, 20.0 - 3e-2 * (z - z[0]), 20) + 2e-5 * rng.standard_normal(len(t))
        a = sorted_stratification(tau, hw, t, P, T, S=35.0)
        b = sorted_stratification(tau, hw, t, P, T, S=35.0, resolution="sample")
        assert a.dTdz[0] == b.dTdz[0]
        assert a.N2[0] == b.N2[0]
        # ...and the sort did something: the unsorted slope is weaker.
        c = sorted_stratification(tau, hw, t, P, T, S=35.0, sort="none")
        assert abs(c.dTdz[0]) < 0.99 * abs(a.dTdz[0])

    def test_unresolved_trend_keeps_the_measured_order(self):
        # 1e-3 K/m across 2 m is 2 mK: the same as one sample's noise. The
        # old sort still ran here whenever the 5-window trend passed its gate.
        rng = np.random.default_rng(2)
        t, z, P, tau, hw = _grid()
        same = 0
        for _ in range(40):
            T = 20.0 - 1e-3 * (z - z[0]) + 5e-4 * rng.standard_normal(len(t))
            a = sorted_stratification(tau, hw, t, P, T, S=35.0)
            c = sorted_stratification(tau, hw, t, P, T, S=35.0, sort="none")
            T2 = 20.0 - 1e-4 * (z - z[0]) + 5e-4 * rng.standard_normal(len(t))
            a2 = sorted_stratification(tau, hw, t, P, T2, S=35.0)
            c2 = sorted_stratification(tau, hw, t, P, T2, S=35.0, sort="none")
            # Nothing to resolve: as measured (the two differ only in the
            # salinity CT is formed with, ~1e-7 K/m).
            assert a2.dTdz[0] == pytest.approx(c2.dTdz[0], abs=1e-6)
            same += bool(np.isclose(a.dTdz[0], c.dTdz[0], rtol=0, atol=1e-6))
        assert same < 40  # at 1e-3 K/m and 0.5 mK the sort does run

    @pytest.mark.parametrize("sort", ["none", "density"])
    def test_other_sorts_do_not_depend_on_the_resolution(self, sort):
        rng = np.random.default_rng(3)
        t, z, P, _, hw = _grid()
        T = 20.0 - 3e-3 * (z - z[0]) + JAC_NOISE * rng.standard_normal(len(t))
        S = 35.0 + 1e-3 * (z - z[0]) + 5e-3 * rng.standard_normal(len(t))
        tau = t[len(t) // 2] + np.array([-2.0, 0.0, 2.0])
        a = sorted_stratification(tau, hw, t, P, T, S=S, sort=sort, resolution="noise")
        b = sorted_stratification(tau, hw, t, P, T, S=S, sort=sort, resolution="sample")
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_kappa_gradients_do_not_depend_on_the_resolution(self):
        # sort_kappa's thresholds were calibrated on the raw-sample orders.
        rng = np.random.default_rng(4)
        t, z, P, _, hw = _grid()
        T = 20.0 - 3e-3 * (z - z[0]) + JAC_NOISE * rng.standard_normal(len(t))
        S = 35.0 + 1e-3 * (z - z[0]) + 5e-3 * rng.standard_normal(len(t))
        tau = t[len(t) // 2] + np.array([-2.0, 0.0, 2.0])
        a = sorted_stratification(tau, hw, t, P, T, S=S)
        b = sorted_stratification(tau, hw, t, P, T, S=S, resolution="sample")
        assert np.isfinite(a.dTdz_T).all()
        np.testing.assert_array_equal(a.dTdz_T, b.dTdz_T)
        np.testing.assert_array_equal(a.dTdz_rho, b.dTdz_rho)
        assert np.all(np.abs(a.dTdz) < np.abs(b.dTdz))  # the product did change

    def test_profile_and_fp07_twins(self):
        rng = np.random.default_rng(5)
        n = int(60 * FS)
        t = np.arange(n) / FS
        z = 100.0 + t
        P = gsw.p_from_z(-z, 0.0)
        T = 20.0 - 3e-3 * (z - z[0]) + JAC_NOISE * rng.standard_normal(n)
        true = -3e-3 - 1.7e-4  # in-situ slope plus the adiabatic lapse to CT
        new = profile_stratification_full(P, T, S=35.0)
        old = profile_stratification_full(P, T, S=35.0, resolution="sample")
        assert np.nanmedian(new.dTdz) / true == pytest.approx(1.0, abs=0.05)
        assert np.nanmedian(old.dTdz) / true > 1.25
        assert np.isfinite(new.dTdz_se[np.isfinite(new.dTdz)]).all()
        _, d, se = profile_temperature_gradient(P, T, return_se=True)
        assert np.nanmedian(d) / true == pytest.approx(1.0, abs=0.05)
        assert se.shape == d.shape
        wt = np.arange(8.0, 52.0, 2.0)
        d, se = window_temperature_gradient(wt, 1.0, t, P, T, return_se=True)
        d_old = window_temperature_gradient(wt, 1.0, t, P, T, resolution="sample")
        assert np.median(d) / true == pytest.approx(1.0, abs=0.05)
        assert np.median(d_old) / true > 1.25
        # 2 mK over 128 samples and ~2 m: sigma * sqrt(12 / N) / span.
        assert np.median(se) == pytest.approx(2.9e-4, rel=0.15)

    def test_bad_resolution_is_rejected(self):
        t, z, P, tau, hw = _grid()
        with pytest.raises(ValueError, match="resolution"):
            sorted_stratification(tau, hw, t, P, 20.0 - 0.01 * z, resolution="fine")
        with pytest.raises(ValueError, match="resolution"):
            profile_stratification_full(P, 20.0 - 0.01 * z, resolution="fine")


class TestNoiseSigma:
    @pytest.mark.parametrize("sigma", [1e-4, 5e-4, 2e-3])
    def test_white_noise_on_a_gradient(self, sigma):
        rng = np.random.default_rng(6)
        z = np.arange(640) / FS
        got = [
            mixing._noise_sigma(20.0 - 1e-2 * z + sigma * rng.standard_normal(640))
            for _ in range(100)
        ]
        assert np.median(got) == pytest.approx(sigma, rel=0.05)

    def test_sheets_do_not_raise_it(self):
        # Twenty 10 mK steps (sheets) in the span: the MAD ignores them.
        rng = np.random.default_rng(7)
        z = np.arange(640) / FS
        got = []
        for _ in range(100):
            T = 20.0 - 1e-2 * z
            for i in rng.integers(0, 640, 20):
                T[i:] -= 10e-3
            got.append(mixing._noise_sigma(T + 1e-4 * rng.standard_normal(640)))
        assert np.median(got) == pytest.approx(1e-4, rel=0.15)

    def test_gaps_short_and_quantized_series(self):
        rng = np.random.default_rng(8)
        x = 1e-3 * rng.standard_normal(400)
        x[50:60] = np.nan
        assert mixing._noise_sigma(x) == pytest.approx(1e-3, rel=0.2)
        assert np.isnan(mixing._noise_sigma(np.arange(6.0)))
        assert mixing._noise_sigma(np.repeat(np.arange(50.0), 8)) == 0.0


class TestStandardErrors:
    def _draws(self, g, dSdz, n, sort="temperature", win_s=2.0, W=1.0, seed=9):
        rng = np.random.default_rng(seed)
        t, z, P, tau, hw = _grid(win_s, W)
        T0 = 20.0 - g * (z - z.mean())
        S0 = 35.0 + dSdz * (z - z.mean())
        C0 = gsw.C_from_SP(S0, T0, P)
        true = sorted_stratification(tau, hw, t, P, T0, S=S0, sort="none")
        rows = []
        for _ in range(n):
            T = T0 + JAC_NOISE * rng.standard_normal(len(t))
            C = C0 + JAC_C_NOISE * rng.standard_normal(len(t))
            r = sorted_stratification(tau, hw, t, P, T, S=gsw.SP_from_C(C, T, P), sort=sort)
            rows.append((r.N2[0], r.dTdz[0], r.N2_se[0], r.dTdz_se[0]))
        a = np.array(rows)
        return (a[:, 0] - true.N2[0]) / a[:, 2], (a[:, 1] - true.dTdz[0]) / a[:, 3], a

    @pytest.mark.parametrize(("g", "dSdz", "sort", "win_s", "W"), [
        (0.0, 0.0, "temperature", 2.0, 1.0),
        (1e-2, 1e-3, "temperature", 2.0, 1.0),
        (3e-2, 5e-3, "temperature", 2.0, 0.4),
        (1e-2, 1e-3, "temperature", 4.0, 0.6),
        (1e-2, 1e-3, "none", 2.0, 1.0),
    ])
    def test_z_scores_are_standard_normal(self, g, dSdz, sort, win_s, W):
        # Salinity per sample from a noisy conductivity AND the noisy
        # temperature, so the N2 error carries their correlation.
        zN, zT, _ = self._draws(g, dSdz, 500, sort, win_s, W)
        assert 0.85 < zN.std() < 1.15, zN.std()
        assert 0.85 < zT.std() < 1.15, zT.std()
        assert abs(zN.mean()) < 0.3
        assert abs(zT.mean()) < 0.3
        assert np.mean(np.abs(zT) > 3) < 0.02

    def test_sizes_on_a_production_window(self):
        # 2 s, 128 samples, ~2 m: the fitted slope's noise is 2.9e-4 K/m and
        # N2's ~6e-6 s^-2, far above the 1e-4 K/m and 1e-9 s^-2 floors.
        _, _, a = self._draws(1e-2, 1e-3, 200)
        assert np.median(a[:, 3]) == pytest.approx(a[:, 1].std(), rel=0.15)
        assert np.median(a[:, 2]) == pytest.approx(a[:, 0].std(), rel=0.15)
        assert 2.5e-4 < np.median(a[:, 3]) < 3.5e-4
        assert 5e-6 < np.median(a[:, 2]) < 8e-6

    def test_scatter_is_the_residual_but_not_below_the_noise(self):
        # A sort can take the noise out of the residuals (noise sorted along a
        # weak trend lies on a smooth curve), so they are floored at the
        # measured noise; structure the line does not fit raises them above it.
        z = np.linspace(0.0, 2.0, 128)
        sxx = float(((z - z.mean()) ** 2).sum())
        s, got_sxx = mixing._line_se(z, 3e-3 * z, 2e-3)  # an exact line
        assert s == 2e-3
        assert got_sxx == pytest.approx(sxx)
        step = np.where(z > 1.0, 0.05, 0.0)
        s, _ = mixing._line_se(z, step, 2e-3)
        assert s > 5 * 2e-3
        s_nan, _ = mixing._line_se(z, step, float("nan"))  # noise not measurable
        assert s_nan == s
        assert np.isnan(mixing._line_se(z[:2], step[:2], 2e-3)[0])

    def test_nan_where_the_value_is(self):
        t, z, P, _, hw = _grid()
        r = sorted_stratification(np.array([1e6]), hw, t, P, 20.0 - 0.01 * z)
        assert np.isnan(r.N2_se[0])
        assert np.isnan(r.dTdz_se[0])
        w = mixing.window_stratification(np.array([t[300]]), hw, t, P, 20.0 - 0.01 * z)
        assert np.isnan(w.N2_se).all()
        assert np.isnan(w.dTdz_se).all()


class TestSignificanceGate:
    def _mixed_layer(self, n=600):
        """A perfectly mixed column (CT and SA constant) seen through sensor noise."""
        rng = np.random.default_rng(11)
        t, _, P, tau, hw = _grid(W=1.05)
        SA = gsw.SA_from_SP(np.full(len(t), 35.0), P, 0.0, 0.0)
        T0 = gsw.t_from_CT(SA, np.full(len(t), 20.0), P)
        C0 = gsw.C_from_SP(np.full(len(t), 35.0), T0, P)
        rows = []
        for _ in range(n):
            T = T0 + JAC_NOISE * rng.standard_normal(len(t))
            C = C0 + JAC_C_NOISE * rng.standard_normal(len(t))
            r = sorted_stratification(tau, hw, t, P, T, S=gsw.SP_from_C(C, T, P))
            rows.append((r.N2[0], r.dTdz[0], r.N2_se[0], r.dTdz_se[0]))
        return np.array(rows).T

    def test_mixed_layer_reports_no_diffusivity(self):
        N2, dTdz, N2_se, dTdz_se = self._mixed_layer()
        eps = np.full(len(N2), 1e-9)
        chi = np.full(len(N2), 1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            floors = mixing_coefficients(eps, chi, N2, dTdz)
            gated = mixing_coefficients(eps, chi, N2, dTdz, N2_se=N2_se, dTdz_se=dTdz_se)
        # The floors alone pass most of the noise (the defect) ...
        assert np.isfinite(floors.K_T).mean() > 0.6
        assert np.isfinite(floors.K_rho).mean() > 0.4
        # ... the significance gate passes what 3 sigma lets through.
        assert np.isfinite(gated.K_T).mean() < 0.02
        assert np.isfinite(gated.K_rho).mean() < 0.01
        assert not np.isfinite(gated.Gamma).any()

    def test_significant_gradients_pass_untouched(self):
        eps, chi = np.full(3, 1e-8), np.full(3, 1e-7)
        N2, dTdz = np.full(3, 1e-4), np.array([-1e-2, 1e-2, -2e-2])
        ref = mixing_coefficients(eps, chi, N2, dTdz)
        got = mixing_coefficients(
            eps, chi, N2, dTdz, N2_se=np.full(3, 6e-6), dTdz_se=np.full(3, 3e-4)
        )
        for a, b in zip(ref, got):
            np.testing.assert_array_equal(a, b)

    def test_each_gate_masks_its_own_coefficients(self):
        eps, chi = np.full(4, 1e-8), np.full(4, 1e-7)
        N2 = np.array([1e-4, 1e-4, 1e-5, 1e-4])
        dTdz = np.array([1e-2, 5e-4, 1e-2, 1e-2])
        N2_se = np.array([6e-6, 6e-6, 6e-6, np.nan])
        dTdz_se = np.array([3e-4, 3e-4, 3e-4, 3e-4])
        m = mixing_coefficients(eps, chi, N2, dTdz, N2_se=N2_se, dTdz_se=dTdz_se)
        assert np.isfinite([m.K_T[0], m.Gamma[0], m.K_rho[0]]).all()
        # |dTdz| = 1.7 se: K_T and Gamma go, K_rho stays.
        assert np.isnan(m.K_T[1]) and np.isnan(m.Gamma[1]) and np.isfinite(m.K_rho[1])
        # N2 = 1.7 se: Gamma and K_rho go, K_T stays.
        assert np.isfinite(m.K_T[2]) and np.isnan(m.Gamma[2]) and np.isnan(m.K_rho[2])
        # A standard error that could not be computed shows no significance.
        assert np.isfinite(m.K_T[3]) and np.isnan(m.Gamma[3]) and np.isnan(m.K_rho[3])
        # k is the caller's: 1.5 lets both through.
        m = mixing_coefficients(
            eps, chi, N2, dTdz, N2_se=N2_se, dTdz_se=dTdz_se, significance=1.5
        )
        assert np.isfinite(m.K_T[1]) and np.isfinite(m.K_rho[2])

    def test_zero_or_no_standard_error_reproduces_the_floors_only(self):
        N2, dTdz, N2_se, dTdz_se = self._mixed_layer(100)
        eps = np.full(len(N2), 1e-9)
        chi = np.full(len(N2), 1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = mixing_coefficients(eps, chi, N2, dTdz)
            off = mixing_coefficients(
                eps, chi, N2, dTdz, N2_se=N2_se, dTdz_se=dTdz_se, significance=0
            )
        for a, b in zip(ref, off):
            np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("k", [-1.0, np.nan, np.inf])
    def test_bad_significance_is_rejected(self, k):
        with pytest.raises(ValueError, match="significance"):
            mixing_coefficients([1e-8], [1e-7], [1e-4], [1e-2], significance=k)
