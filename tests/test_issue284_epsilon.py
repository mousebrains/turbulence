"""Issue #284, epsilon estimator: findings H5, M1 and M2.

M2  the first estimate ``e_1`` used a viscosity-independent constant; Lueck et
    al. (2024) eq. 19 has ``a = 1.25e-9 nu^-3`` and an ``exp(-b e_10) - 1``
    term.  The method switch moved with temperature, and a 1.6 margin fitted to
    the ATOMIX benchmark hid it at the benchmark's viscosities.
M1  the shear spectra were never corrected for the L2 high-pass (their Sec.
    3.3.3), which leaves the first FFT bin at 0.64 of its value.
H5  the inertial-subrange fit averages the LOG of chi-squared spectral
    estimates and never removed its expectation, so it read low by
    ``exp(1.5 (psi(d/2) - ln(d/2)))``.

Truth here is analytic (the exact integral of the Nasmyth spectrum, the filter
run on a sinusoid, the digamma function) or Monte Carlo with a fixed seed.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate
from scipy.special import digamma

from odas_tpw.scor160.io import L1Data, L2Params, L3Params
from odas_tpw.scor160.l2 import _hp_filter, process_l2
from odas_tpw.scor160.l3 import process_l3
from odas_tpw.scor160.l4 import E_ISR_THRESHOLD, _estimate_epsilon
from odas_tpw.scor160.nasmyth import _nasmyth_g2, nasmyth

SAMPLE = Path(__file__).parent / "data" / "SN479_0006.p"
# What origin/main 27aeaa1 (before issue #284) computed; see
# tests/data/make_epsilon_main_fixture.py.
LEGACY_REF = Path(__file__).parent / "data" / "epsilon_main_27aeaa1_SN479_0006.npz"
LEGACY = {"e10_model": "odas", "isr_margin": 1.6, "isr_log_bias_correction": False}

NU_WARM = 0.85e-6  # 28 degC
NU_10C = 1.35e-6
NU_COLD = 1.83e-6  # 0 degC


def _nasmyth_on_grid(eps: float, nu: float, nfft: int = 1024, W: float = 0.7):
    K = np.arange(nfft // 2 + 1) * 512.0 / nfft / W
    spec = np.zeros_like(K)
    spec[1:] = nasmyth(eps, nu, K[1:])
    return K, spec, 0.9 * 98.0 / W


# ---------------------------------------------------------------------------
# M2: e/e_10 (Lueck et al. 2024, eq. 19)
# ---------------------------------------------------------------------------


class TestE10Model:
    @pytest.mark.parametrize("nu", [NU_WARM, NU_10C, NU_COLD])
    def test_eq19_recovers_epsilon_from_the_10_cpm_integral(self, nu):
        """Exact integral of the package's own Nasmyth form to 10 cpm."""
        from odas_tpw.scor160.nasmyth import e10_to_e1

        total = integrate.quad(_nasmyth_g2, 0, np.inf, limit=500)[0]
        for eps in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
            ks = (eps / nu**3) ** 0.25
            e10 = eps * integrate.quad(_nasmyth_g2, 0, 10 / ks, limit=200)[0] / total
            assert e10_to_e1(e10, nu) / eps == pytest.approx(1.0, abs=0.08)

    def test_odas_constant_is_eq19_at_one_viscosity_only(self):
        from odas_tpw.scor160.nasmyth import E10_A, LUECK_A, e10_to_e1

        assert pytest.approx(1.05e-6, rel=0.01) == (E10_A / LUECK_A) ** (1 / 3)
        total = integrate.quad(_nasmyth_g2, 0, np.inf, limit=500)[0]
        eps = 1e-5
        ks = (eps / NU_COLD**3) ** 0.25
        e10 = eps * integrate.quad(_nasmyth_g2, 0, 10 / ks, limit=200)[0] / total
        assert e10_to_e1(e10, NU_COLD, "odas") / eps > 2.0

    def test_unknown_model_is_refused(self):
        from odas_tpw.scor160.nasmyth import e10_to_e1

        with pytest.raises(ValueError, match="e10_model"):
            e10_to_e1(1e-8, 1e-6, "lueck2022")

    def test_cold_water_below_the_threshold_stays_on_the_variance_method(self):
        """1.2e-5 W/kg is below 1.5e-5.  The constant read it as 2.9e-5 at 0 degC."""
        K, spec, K_AA = _nasmyth_on_grid(1.2e-5, NU_COLD)
        assert _estimate_epsilon(K, spec, NU_COLD, K_AA, 3)[3] == 0

    def test_warm_water_above_the_threshold_goes_to_the_isr_fit(self):
        """2.2e-5 W/kg is above 1.5e-5.  The constant read it as 1.7e-5 at 28
        degC, under the 1.6 margin."""
        K, spec, K_AA = _nasmyth_on_grid(2.2e-5, NU_WARM)
        assert _estimate_epsilon(K, spec, NU_WARM, K_AA, 3)[3] == 1

    def test_the_switch_sits_at_the_threshold_at_every_viscosity(self):
        for nu in (NU_WARM, NU_10C, NU_COLD):
            lo = _estimate_epsilon(*_split(_nasmyth_on_grid(0.8 * E_ISR_THRESHOLD, nu), nu))[3]
            hi = _estimate_epsilon(*_split(_nasmyth_on_grid(1.25 * E_ISR_THRESHOLD, nu), nu))[3]
            assert (lo, hi) == (0, 1), nu

    def test_legacy_options_send_the_cold_case_back_to_the_isr_fit(self):
        K, spec, K_AA = _nasmyth_on_grid(1.2e-5, NU_COLD)
        out = _estimate_epsilon(K, spec, NU_COLD, K_AA, 3, e10_model="odas", isr_margin=1.6)
        assert out[3] == 1

    def test_older_products_are_reproducible(self):
        """The legacy options give the numbers of the code before the change.

        The reference was computed with origin/main 27aeaa1 itself
        (tests/data/make_epsilon_main_fixture.py): every output of
        ``_estimate_epsilon`` for 21 spectra on both sides of the old and the
        new switch, at three viscosities.  The two agree bit for bit where the
        fixture was made; the tolerance is for other platforms' libm.
        """
        ref = np.load(LEGACY_REF)
        assert set(ref["synth_out"][:, 3]) == {0.0, 1.0}  # both methods are in it
        for (eps, nu), want in zip(ref["synth_cases"], ref["synth_out"], strict=True):
            K = np.arange(513) * 512.0 / 1024 / 0.7
            spec = np.zeros_like(K)
            spec[1:] = nasmyth(eps, nu, K[1:])
            spec *= np.exp(0.35 * np.sin(1.7 * np.arange(K.size)))
            r = _estimate_epsilon(
                K, spec, nu, 0.9 * 98.0 / 0.7, 3, num_ffts=5, n_v=2, **LEGACY
            )
            got = [float(r[i]) for i in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)]
            np.testing.assert_allclose(got, want, rtol=1e-10, atol=0, err_msg=f"{eps} {nu}")

    def test_new_defaults_do_not_reproduce_them(self):
        """Guards the test above against a reference the defaults also match."""
        ref = np.load(LEGACY_REF)
        differ = 0
        for (eps, nu), want in zip(ref["synth_cases"], ref["synth_out"], strict=True):
            K = np.arange(513) * 512.0 / 1024 / 0.7
            spec = np.zeros_like(K)
            spec[1:] = nasmyth(eps, nu, K[1:])
            spec *= np.exp(0.35 * np.sin(1.7 * np.arange(K.size)))
            r = _estimate_epsilon(K, spec, nu, 0.9 * 98.0 / 0.7, 3, num_ffts=5, n_v=2)
            differ += not np.isclose(r[0], want[0], rtol=1e-10, atol=0)
        assert differ >= 5

    def test_older_products_are_reproducible_from_a_p_file(self):
        """Whole chain (.p -> L2 -> L3 -> L4) with all four legacy options
        against main 27aeaa1's product of the same file: epsilon and its QC."""
        from odas_tpw.rsi.dissipation import _compute_epsilon

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        ref = np.load(LEGACY_REF)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            old = _compute_epsilon(SAMPLE, fft_length=512, hp_correction=False, **LEGACY)
        for name in ("epsilon", "K_max", "fom", "FM", "mad", "var_resolved"):
            got = np.concatenate([d[name].values for d in old], axis=1)
            assert np.isfinite(ref[f"file_{name}"]).sum() > 150
            np.testing.assert_allclose(
                got, ref[f"file_{name}"], rtol=1e-10, atol=0, equal_nan=True, err_msg=name
            )
        got_m = np.concatenate([d["method"].values for d in old], axis=1)
        np.testing.assert_array_equal(got_m, ref["file_method"])


def _split(grid, nu):
    K, spec, K_AA = grid
    return K, spec, nu, K_AA, 3


# ---------------------------------------------------------------------------
# M1: high-pass correction (Lueck et al. 2024, Sec. 3.3.3)
# ---------------------------------------------------------------------------


def _white_l1(n: int, fs: float, seed: int, n_vib: int = 2) -> L1Data:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return L1Data(
        time=t / 86400.0,
        pres=10 + 0.7 * t,
        shear=rng.standard_normal((2, n)),
        vib=rng.standard_normal((n_vib, n)),
        vib_type="ACC" if n_vib else "NONE",
        fs_fast=fs,
        f_AA=98.0,
        vehicle="vmp",
        profile_dir="down",
        time_reference_year=2025,
        pspd_rel=np.full(n, 0.7),
        temp=np.full(n, 10.0),
    )


def _params(fs: float, fft: int, hp: float, **l3_kwargs):
    l2p = L2Params(
        HP_cut=hp,
        despike_sh=np.array([np.inf, 0.5, 0.04]),
        despike_A=np.array([np.inf, 0.5, 0.04]),
        profile_min_W=0.05,
        profile_min_P=0.0,
        profile_min_duration=0.0,
        speed_tau=0.0,
    )
    l3p = L3Params(
        fft_length=fft,
        diss_length=4 * fft,
        overlap=2 * fft,
        HP_cut=hp,
        fs_fast=fs,
        goodman=True,
        **l3_kwargs,
    )
    return l2p, l3p


class TestHighPassCorrection:
    def test_response_is_that_of_the_filter_l2_runs(self):
        """A sinusoid through ``_hp_filter`` loses exactly the stated power."""
        from odas_tpw.scor160.l2 import hp_power_response

        fs, f_hp = 512.0, 0.5
        t = np.arange(int(400 * fs)) / fs
        for f in (0.5, 1.0, 2.0, 5.0):
            y = _hp_filter(np.sin(2 * np.pi * f * t), fs, f_hp)
            mid = slice(len(t) // 4, 3 * len(t) // 4)  # clear of the edge transient
            measured = np.var(y[mid]) / 0.5
            assert hp_power_response(np.array([f]), fs, f_hp)[0] == pytest.approx(
                measured, rel=2e-3
            )

    def test_response_matches_the_paper_formula(self):
        """[1 + (f_HP/f)^2]^-2: 0.64 at twice the cutoff, (4/5)^2."""
        from odas_tpw.scor160.l2 import hp_power_response

        f = np.array([1.0, 2.0, 3.0, 10.0])
        got = hp_power_response(f, 512.0, 0.5)
        assert got == pytest.approx((1 + (0.5 / f) ** 2) ** -2, rel=1e-4)
        assert got[0] == pytest.approx(0.64, rel=1e-4)

    def test_zero_frequency_and_no_filter(self):
        from odas_tpw.scor160.l2 import hp_power_response
        from odas_tpw.scor160.l3 import hp_spectral_correction

        F = np.arange(5) * 1.0
        corr = hp_spectral_correction(F, 512.0, 0.5)
        assert np.all(np.isfinite(corr))
        assert corr[0] == 1.0  # the response is 0 there; never divided by
        assert corr[1] == pytest.approx(1.5625, rel=1e-4)
        assert np.all(hp_spectral_correction(F, 512.0, 0.0) == 1.0)
        assert np.all(hp_power_response(F, 512.0, 0.0) == 1.0)

    def test_l3_spectrum_of_white_noise_is_flat_at_the_low_bins(self):
        """White shear of unit variance has the PSD 2/fs at every frequency.

        Bin 1 still loses ~15% to the per-segment detrend (documented, not
        corrected), so the test reads bins 2-5.  Without the correction bin 2
        sits at 0.886 x 0.95 = 0.84.
        """
        fs, fft = 512.0, 512
        l1 = _white_l1(int(400 * fs), fs, seed=5)
        l2p, l3p = _params(fs, fft, hp=0.5 * fs / fft)
        l3 = process_l3(process_l2(l1, l2p), l1, l3p)
        W = 0.7
        psd_k = 2.0 / fs * W  # per cpm
        ml = 1 + (l3.kcyc[1:6, 0] / 48.0) ** 2
        ratio = l3.sh_spec_clean[:, 1:6, :].mean(axis=(0, 2)) / (psd_k * ml)
        assert np.all(np.isfinite(l3.sh_spec_clean))
        assert ratio[1] > 0.92
        assert ratio[1:] == pytest.approx(1.0, abs=0.08)

    def test_factor_applied_is_exactly_the_filter_response(self):
        from odas_tpw.scor160.l2 import hp_power_response

        fs, fft = 512.0, 512
        hp = 0.5 * fs / fft
        l1 = _white_l1(int(40 * fs), fs, seed=6)
        l2p, on = _params(fs, fft, hp)
        _, off = _params(fs, fft, hp, hp_correction=False)
        l2 = process_l2(l1, l2p)
        a, b = process_l3(l2, l1, on), process_l3(l2, l1, off)
        F = np.arange(1, 6) * fs / fft
        expect = 1.0 / hp_power_response(F, fs, hp)
        for spec_on, spec_off in ((a.sh_spec, b.sh_spec), (a.sh_spec_clean, b.sh_spec_clean)):
            got = spec_on[:, 1:6, :] / spec_off[:, 1:6, :]
            assert got == pytest.approx(np.broadcast_to(expect[None, :, None], got.shape))
            np.testing.assert_array_equal(spec_on[:, 0, :], spec_off[:, 0, :])


# ---------------------------------------------------------------------------
# H5: log bias of the inertial-subrange fit
# ---------------------------------------------------------------------------


def _isr_monte_carlo(num_ffts: int, n: int = 400, seed: int = 11, **kwargs) -> np.ndarray:
    """Exact Nasmyth spectrum x chi2_d/d noise; ISR estimate over truth."""
    eps = 1e-3
    K, spec, K_AA = _nasmyth_on_grid(eps, NU_10C)
    dof = 1.9 * num_ffts
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        noisy = spec * rng.chisquare(dof, size=len(K)) / dof
        out[i] = _estimate_epsilon(K, noisy, NU_10C, K_AA, 3, num_ffts=num_ffts, **kwargs)[9]
    return out / eps


def _gmean(x: np.ndarray) -> float:
    return float(np.exp(np.mean(np.log(x))))


class TestIsrLogBias:
    @pytest.mark.parametrize("dof", [1.9, 5.7, 9.5, 13.3, 70.3])
    def test_expectation_is_the_digamma_form(self, dof):
        from odas_tpw.scor160.l4 import isr_log_bias

        overall, kept = isr_log_bias(dof)
        assert overall == pytest.approx((digamma(dof / 2) - np.log(dof / 2)) / np.log(10))
        assert overall < kept < 0  # dropping the long low tail raises the mean

    def test_conditional_expectations_match_sampling(self):
        from odas_tpw.scor160.l4 import isr_log_bias

        dof = 5.7
        x = np.log10(np.random.default_rng(2).chisquare(dof, size=2_000_000) / dof)
        overall, kept = isr_log_bias(dof)
        assert overall == pytest.approx(x.mean(), abs=2e-3)
        assert kept == pytest.approx(x[np.abs(x) <= 0.5].mean(), abs=2e-3)

    @pytest.mark.parametrize("dof", [0.0, -1.0, float("nan"), float("inf")])
    def test_bad_dof_is_refused(self, dof):
        from odas_tpw.scor160.l4 import isr_log_bias

        with pytest.raises(ValueError, match="dof"):
            isr_log_bias(dof)

    @pytest.mark.parametrize("num_ffts", [3, 5, 7, 10])
    def test_corrected_fit_is_unbiased(self, num_ffts):
        """d = 5.7, 9.5, 13.3, 19: geometric mean and median within 3% of the
        truth (measured 0.99-1.00, n = 1000; the uncorrected fit gives
        0.82, 0.88, 0.90, 0.93)."""
        r = _isr_monte_carlo(num_ffts)
        assert _gmean(r) == pytest.approx(1.0, abs=0.03)
        assert np.median(r) == pytest.approx(1.0, abs=0.03)

    @pytest.mark.parametrize(("num_ffts", "theory"), [(5, 0.849), (7, 0.891)])
    def test_uncorrected_fit_carries_the_bias(self, num_ffts, theory):
        """The ODAS convention, kept for the ATOMIX comparison.  The flyer rule
        drops the low tail, so the fit sits a little above the bare theory."""
        r = _isr_monte_carlo(num_ffts, isr_log_bias_correction=False)
        assert theory - 0.01 < _gmean(r) < theory + 0.05

    def test_without_num_ffts_nothing_is_corrected(self):
        """The degrees of freedom are unknown then."""
        K, spec, K_AA = _nasmyth_on_grid(1e-3, NU_10C)
        rng = np.random.default_rng(1)
        noisy = spec * rng.chisquare(9.5, size=len(K)) / 9.5
        a = _estimate_epsilon(K, noisy, NU_10C, K_AA, 3)
        b = _estimate_epsilon(K, noisy, NU_10C, K_AA, 3, isr_log_bias_correction=False)
        assert a[9] == b[9] and a[0] == b[0]

    def test_noise_free_spectrum_is_untouched_at_high_dof(self):
        """The correction vanishes as 1/d: no noise, nothing to remove."""
        K, spec, K_AA = _nasmyth_on_grid(1e-3, NU_10C)
        out = _estimate_epsilon(K, spec, NU_10C, K_AA, 3, num_ffts=100000)
        assert out[9] / 1e-3 == pytest.approx(1.0, abs=2e-3)

    def test_no_step_at_the_method_switch(self):
        """Same spectra, both estimators: the ISR fit over the variance method
        was 0.85-0.88 at d = 9.5; now within 3%."""
        eps = 1e-4
        K, spec, K_AA = _nasmyth_on_grid(eps, NU_10C)
        rng = np.random.default_rng(7)
        ratio = []
        for _ in range(400):
            noisy = spec * rng.chisquare(9.5, size=len(K)) / 9.5
            out = _estimate_epsilon(K, noisy, NU_10C, K_AA, 3, num_ffts=5)
            ratio.append(out[9] / out[10])
        assert np.median(ratio) == pytest.approx(1.0, abs=0.03)

    def test_a_misfit_is_not_corrected_as_if_it_were_noise(self):
        """A third of the bins a factor of 20 low is not chi-squared noise at
        d = 9.5 (noise puts < 2% of bins beyond the flyer band).  The
        correction must stay at what noise explains, not grow with the misfit
        (it was x1.5-2.3 on such real windows with a tail expectation)."""
        from odas_tpw.scor160.l4 import isr_log_bias

        K, spec, K_AA = _nasmyth_on_grid(1e-3, NU_10C)
        bad = spec.copy()
        bad[2::3] *= 0.05  # flyers with or without the correction
        on = _estimate_epsilon(K, bad, NU_10C, K_AA, 3, num_ffts=5)[9]
        off = _estimate_epsilon(K, bad, NU_10C, K_AA, 3, isr_log_bias_correction=False)[9]
        noise_only = 10 ** (-1.5 * isr_log_bias(9.5)[0])
        assert 1.0 < on / off <= noise_only * 1.02

    def test_zero_bins_do_not_break_the_corrected_fit(self):
        K, spec, K_AA = _nasmyth_on_grid(1e-3, NU_10C)
        noisy = spec * np.random.default_rng(3).chisquare(9.5, size=len(K)) / 9.5
        noisy[[3, 7]] = 0.0
        out = _estimate_epsilon(K, noisy, NU_10C, K_AA, 3, num_ffts=5)
        assert np.isfinite(out[9]) and out[9] > 0


# ---------------------------------------------------------------------------
# Threading: options, product attributes, config
# ---------------------------------------------------------------------------


class TestOptions:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hp_correction": "false"},
            {"isr_log_bias_correction": 1},
            {"e10_model": "lueck2022"},
            {"isr_margin": 0},
            {"isr_margin": float("nan")},
            {"isr_margin": True},
        ],
    )
    def test_bad_value_fails_before_any_file_access(self, tmp_path, kwargs):
        from odas_tpw.rsi.dissipation import _compute_epsilon

        with pytest.raises(ValueError, match=next(iter(kwargs))):
            _compute_epsilon(tmp_path / "does_not_exist.p", **kwargs)

    def test_product_records_the_conventions_and_legacy_set_differs(self):
        from odas_tpw.rsi.dissipation import _compute_epsilon

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = _compute_epsilon(SAMPLE, fft_length=512)
            old = _compute_epsilon(
                SAMPLE,
                fft_length=512,
                hp_correction=False,
                e10_model="odas",
                isr_margin=1.6,
                isr_log_bias_correction=False,
            )
        assert len(new) == len(old) >= 1
        a, b = new[0].attrs, old[0].attrs
        assert (a["hp_correction"], a["e10_model"], a["isr_margin"]) == (1, "lueck2024", 1.0)
        assert a["isr_log_bias_correction"] == 1
        assert a["HP_cut"] == pytest.approx(0.5 * a["fs_fast"] / 512)
        assert (b["hp_correction"], b["e10_model"], b["isr_margin"]) == (0, "odas", 1.6)
        assert b["isr_log_bias_correction"] == 0
        e_new = np.concatenate([d["epsilon"].values.ravel() for d in new])
        e_old = np.concatenate([d["epsilon"].values.ravel() for d in old])
        ok = np.isfinite(e_new) & np.isfinite(e_old)
        # The high-pass correction only adds variance at the lowest bins.
        assert np.median(e_new[ok] / e_old[ok]) > 1.0
        assert np.median(e_new[ok] / e_old[ok]) < 1.15


_CONFIG_KEYS = {
    "hp_correction": True,
    "e10_model": "lueck2024",
    "isr_margin": 1.0,
    "isr_log_bias_correction": True,
}


@pytest.mark.parametrize("front_end", ["rsi", "perturb"])
class TestConfig:

    def _cfg(self, front_end):
        if front_end == "rsi":
            from odas_tpw.rsi import config
        else:
            from odas_tpw.perturb import config  # type: ignore[no-redef]
        return config

    def test_in_defaults_and_template(self, front_end, tmp_path):
        cfg = self._cfg(front_end)
        text = cfg.generate_template(tmp_path / "config.yaml").read_text(encoding="utf-8")
        for key, value in _CONFIG_KEYS.items():
            assert cfg.DEFAULTS["epsilon"][key] == value
            shown = str(value).lower() if isinstance(value, bool) else value
            assert f"{key}: {shown}" in text

    def test_every_value_is_in_the_signature(self, front_end):
        """The defaults changed the numbers, so they re-version the stage; so
        does going back."""
        cfg = self._cfg(front_end)
        bare = cfg.canonicalize("epsilon", {})
        base = cfg.compute_hash("epsilon", {})
        legacy = {
            "hp_correction": False,
            "e10_model": "odas",
            "isr_margin": 1.6,
            "isr_log_bias_correction": False,
        }
        for key in _CONFIG_KEYS:
            assert key in bare
            assert cfg.compute_hash("epsilon", {key: legacy[key]}) != base

    @pytest.mark.parametrize(
        "line",
        [
            "hp_correction: 'no'",
            "e10_model: lueck2022",
            "isr_margin: 0",
            "isr_margin: -1.6",
            "isr_log_bias_correction: 2",
        ],
    )
    def test_bad_value_fails_at_load(self, front_end, tmp_path, line):
        cfg = self._cfg(front_end)
        path = tmp_path / "config.yaml"
        path.write_text(f"epsilon:\n  {line}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=line.split(":")[0]):
            cfg.load_config(path)

    def test_legacy_values_load(self, front_end, tmp_path):
        cfg = self._cfg(front_end)
        path = tmp_path / "config.yaml"
        path.write_text(
            "epsilon:\n  hp_correction: false\n  e10_model: odas\n  isr_margin: 1.6\n"
            "  isr_log_bias_correction: false\n",
            encoding="utf-8",
        )
        eps = cfg.load_config(path)["epsilon"]
        assert (eps["hp_correction"], eps["e10_model"], eps["isr_margin"]) == (False, "odas", 1.6)
        assert eps["isr_log_bias_correction"] is False


# ---------------------------------------------------------------------------
# Review of the above: BBL windows, the pipeline's products, a large
# high-pass factor, noise from real time series, the pipeline refusal
# ---------------------------------------------------------------------------


class TestBblWindowsUseTheirOwnSegmentCount:
    """A near-bed (``bbl_diss_length``) window averages fewer FFT segments, so
    the log bias its ISR fit removes is that of ITS degrees of freedom.  One
    ``num_ffts`` from the long window (7 where the window has 3) leaves the
    estimate at 0.95 of the rightly corrected one with no accelerometers and
    0.62 with two (time-series emulation, n = 1200)."""

    @pytest.mark.parametrize(("goodman", "n_v"), [(False, 0), (True, 2)])
    def test_each_window_is_estimated_with_its_group_s_count(self, monkeypatch, goodman, n_v):
        import odas_tpw.rsi.dissipation as diss

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        seen: list[tuple[int, int]] = []
        real = diss._estimate_epsilon

        def spy(*args, **kwargs):
            seen.append((kwargs["num_ffts"], kwargs["n_v"]))
            return real(*args, **kwargs)

        monkeypatch.setattr(diss, "_estimate_epsilon", spy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = diss._compute_epsilon(
                SAMPLE,
                fft_length=256,
                diss_length=1024,  # 7 segments
                anchor="bottom",
                bbl_diss_length=512,  # 3 segments
                bbl_overlap=256,
                bbl_extent=2048,  # room for 7 half-overlapped BBL windows
                goodman=goodman,
            )
        assert len(out) == 1
        ds = out[0]
        n_probe, n_win = ds["epsilon"].shape
        assert len(seen) == n_probe * n_win
        assert {v for _, v in seen} == {n_v}
        per_window = np.array([n for n, _ in seen]).reshape(n_win, n_probe)
        assert np.all(per_window == per_window[:, :1])  # both probes of a window alike
        num_ffts = per_window[:, 0]
        # The 7 BBL windows are the deepest ones; every other window is long.
        deepest = np.argsort(ds["P_mean"].values)[-7:]
        assert set(np.flatnonzero(num_ffts == 3)) == set(deepest)
        assert np.all(np.delete(num_ffts, deepest) == 7)
        # The file attribute still describes the regular window.
        assert ds.attrs["dof_spec"] == pytest.approx(1.9 * (7 - n_v))


class TestPipelineProductsRecordTheConventions:
    """``rsi-tpw pipeline`` runs with every correction on; a product without
    the attributes reads as one from before them."""

    def test_l4_products_carry_the_attributes(self, tmp_path):
        import xarray as xr

        from odas_tpw.rsi.pipeline import run_pipeline

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_pipeline(
                [SAMPLE],
                tmp_path,
                fft_length=256,
                diss_length=1024,
                overlap=512,
                chi_fft_length=256,
                chi_diss_length=1024,
                chi_overlap=512,
                compute_chi_epsilon=True,
                compute_chi_fit=True,
            )
        want = {
            "hp_correction": 1,
            "e10_model": "lueck2024",
            "isr_margin": 1.0,
            "isr_log_bias_correction": 1,
        }
        eps_files = sorted(tmp_path.rglob("L4_epsilon.nc"))
        chi_eps_files = sorted(tmp_path.rglob("L4_chi_epsilon.nc"))
        assert eps_files and chi_eps_files
        for path in eps_files + chi_eps_files:
            with xr.open_dataset(path) as ds:
                for key, value in want.items():
                    assert ds.attrs[key] == value, (path.name, key)
                assert ds.attrs["HP_cut"] == pytest.approx(0.5 * 512 / 256, rel=1e-3)
        # The Method-2 fit uses no epsilon, so it does not claim its conventions.
        for path in tmp_path.rglob("L4_chi_fit.nc"):
            with xr.open_dataset(path) as ds:
                assert "isr_margin" not in ds.attrs

    def test_same_attributes_as_the_dissipation_product(self):
        """One builder for both paths, so they cannot drift apart."""
        from odas_tpw.rsi.dissipation import _compute_epsilon
        from odas_tpw.scor160.l4 import estimator_attrs

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = _compute_epsilon(SAMPLE, fft_length=512)[0]
        built = estimator_attrs(ds.attrs["HP_cut"], True, "lueck2024", 1.0, True)
        assert {k: ds.attrs[k] for k in built} == built
        assert set(built) == {
            "HP_cut", "hp_correction", "e10_model", "isr_margin", "isr_log_bias_correction"
        }


class TestLargeHighPassCorrectionIsReported:
    """The recommended cutoff, half the first bin, gives x1.5625 there.  A
    cutoff at the first bin (an API ``HP_cut``, a benchmark file) gives x4 on
    bins the detrend has already depleted.  Reported, never capped."""

    def _run(self, hp, caplog, **l3_kwargs):
        import logging

        fs, fft = 512.0, 512
        l1 = _white_l1(int(60 * fs), fs, seed=8)
        l2p, l3p = _params(fs, fft, hp, **l3_kwargs)
        l2 = process_l2(l1, l2p)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="odas_tpw.scor160.l3"):
            l3 = process_l3(l2, l1, l3p)
        hits = [r for r in caplog.records if "High-pass correction" in r.getMessage()]
        return l3, hits

    def test_warns_once_per_call_with_the_factor(self, caplog):
        l3, hits = self._run(1.0, caplog)  # HP_cut = the first bin's frequency
        assert l3.n_spectra > 10  # many windows, one message
        assert len(hits) == 1
        text = hits[0].getMessage()
        assert "x4.00" in text and "detrend leakage" in text

    def test_recommended_cutoff_is_silent(self, caplog):
        assert self._run(0.5, caplog)[1] == []  # x1.5625

    def test_threshold_is_a_factor_of_two(self, caplog):
        # (1 + r^2)^2 = 2 at r = 0.6436
        assert self._run(0.60, caplog)[1] == []
        assert len(self._run(0.70, caplog)[1]) == 1

    def test_silent_when_the_correction_is_off(self, caplog):
        assert self._run(1.0, caplog, hp_correction=False)[1] == []

    def test_numbers_are_not_capped(self, caplog):
        from odas_tpw.scor160.l2 import hp_power_response

        on, _ = self._run(1.0, caplog)
        off, _ = self._run(1.0, caplog, hp_correction=False)
        ratio = on.sh_spec_clean[:, 1, :] / off.sh_spec_clean[:, 1, :]
        expect = 1.0 / hp_power_response(np.array([1.0]), 512.0, 1.0)[0]
        assert expect == pytest.approx(4.0, rel=1e-3)
        assert ratio == pytest.approx(np.full(ratio.shape, expect))


def _nasmyth_l1(eps: float, n: int, fs: float, seed: int, n_vib: int, W: float = 0.7) -> L1Data:
    """Gaussian shear whose spectrum is the Nasmyth one as a probe sees it
    (attenuated where L3 restores it), with white accelerometers."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / fs)
    k = f / W
    psd = np.zeros_like(f)
    psd[1:] = nasmyth(eps, NU_10C, k[1:]) / W  # per Hz
    low = k <= 150
    psd[low] /= 1 + (k[low] / 48.0) ** 2
    amp = np.sqrt(psd * n * fs / 2.0)
    shear = np.empty((2, n))
    for i in range(2):
        z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(2)
        z[0] = 0
        shear[i] = np.fft.irfft(amp * z, n)
    t = np.arange(n) / fs
    return L1Data(
        time=t / 86400.0,
        pres=10 + W * t,
        shear=shear,
        vib=rng.standard_normal((n_vib, n)),
        vib_type="ACC" if n_vib else "NONE",
        fs_fast=fs,
        f_AA=98.0,
        vehicle="vmp",
        profile_dir="down",
        time_reference_year=2025,
        pspd_rel=np.full(n, W),
        temp=np.full(n, 10.0),
    )


class TestIsrLogBiasOnRealSpectralEstimates:
    """The Monte Carlo above draws chi-squared noise AT the assumed degrees of
    freedom.  Here the noise comes from time series through L2, the Welch
    estimator and Goodman cleaning, so ``1.9 (num_ffts - n_v)`` is itself on
    trial.  1200 s at 0.7 m/s, 1 s FFTs, epsilon 1e-3 W/kg, independent
    windows; measured over three seeds: effective d 9.7-10.0 against 9.5 (7
    segments, 2 vibration signals), 13.4-13.7 against 13.3 (7, 0), 5.8-5.9
    against 5.7 (3, 0), 1.98-2.00 against 1.9 (3, 2)."""

    EPS = 1e-3

    def _spectra(self, n_segments_half: int, n_vib: int):
        fs, fft = 512.0, 512
        l1 = _nasmyth_l1(self.EPS, int(1200 * fs), fs, seed=21, n_vib=n_vib)
        l2p, l3p = _params(fs, fft, hp=0.5 * fs / fft)
        from dataclasses import replace

        l3p = replace(l3p, diss_length=n_segments_half * fft, overlap=0, goodman=bool(n_vib))
        return process_l3(process_l2(l1, l2p), l1, l3p)

    def _isr(self, l3, num_ffts, n_v, **kwargs):
        K_AA = 0.9 * 98.0 / 0.7
        return np.array(
            [
                _estimate_epsilon(
                    l3.kcyc[:, j], l3.sh_spec_clean[c, :, j], NU_10C, K_AA, 3,
                    num_ffts=num_ffts, n_v=n_v, **kwargs,
                )[9]
                for j in range(l3.n_spectra)
                for c in range(l3.n_shear)
            ]
        ) / self.EPS

    @pytest.mark.parametrize(("half", "n_vib"), [(4, 2), (4, 0), (2, 0), (2, 2)])
    def test_assumed_dof_is_the_estimator_s(self, half, n_vib):
        """Effective d from E[ln X] - ln E[X] of the ISR bins, within 8%."""
        from scipy.optimize import brentq

        l3 = self._spectra(half, n_vib)
        k = l3.kcyc[6:29, 0]
        x = l3.sh_spec_clean[:, 6:29, :] / nasmyth(self.EPS, NU_10C, k)[None, :, None]
        assert x.mean() == pytest.approx(1.0, abs=0.03)  # the level is right
        m = np.log(x).mean() - np.log(x.mean())
        d_eff = 2 * brentq(lambda h: digamma(h) - np.log(h) - m, 0.05, 500)
        assumed = 1.9 * (2 * half - 1 - n_vib)
        assert d_eff / assumed == pytest.approx(1.0, abs=0.08)

    @pytest.mark.parametrize(("half", "n_vib"), [(4, 2), (4, 0), (2, 0)])
    def test_corrected_fit_on_real_estimates(self, half, n_vib):
        """Measured 0.96-0.97 (7, 2), 0.97-0.98 (7, 0), 0.95-0.96 (3, 0),
        against 0.85, 0.88 and 0.80 uncorrected."""
        l3 = self._spectra(half, n_vib)
        num_ffts = 2 * half - 1
        on = _gmean(self._isr(l3, num_ffts, n_vib))
        off = _gmean(self._isr(l3, num_ffts, n_vib, isr_log_bias_correction=False))
        assert 0.93 < on < 1.02
        assert off < 0.90 and on / off > 1.08

    def test_three_segments_two_accelerometers_stays_low(self):
        """The known residual at d = 1.9: the conservative correction (a flyer
        the 20% cap leaves in is not treated as noise) leaves the fit 35-40%
        low (0.61-0.63, n = 1200; 0.30 uncorrected).  Pinned so the docs'
        number is a tested one; with the long window's count (the defect fixed
        above) it was 0.38."""
        l3 = self._spectra(2, 2)
        on = _gmean(self._isr(l3, 3, 2))
        off = _gmean(self._isr(l3, 3, 2, isr_log_bias_correction=False))
        wrong = _gmean(self._isr(l3, 7, 2))
        assert 0.55 < on < 0.72
        assert 0.25 < off < 0.35
        assert wrong < 0.45 < on


class TestPipelineRefusesEstimatorOptions:
    """``rsi-tpw pipeline`` runs on the estimator defaults: a config that asks
    for anything else is refused, not ignored."""

    @pytest.mark.parametrize(
        ("line", "key"),
        [
            ("hp_correction: false", "hp_correction"),
            ("e10_model: odas", "e10_model"),
            ("isr_margin: 1.6", "isr_margin"),
            ("isr_log_bias_correction: false", "isr_log_bias_correction"),
        ],
    )
    def test_non_default_value_exits_2(self, tmp_path, monkeypatch, capsys, line, key):
        import sys

        from odas_tpw.rsi.cli import main

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        cfg = tmp_path / "rsi.yaml"
        cfg.write_text(f"epsilon:\n  {line}\n", encoding="utf-8")
        out = tmp_path / "out"
        monkeypatch.setattr(
            sys, "argv", ["rsi-tpw", "-c", str(cfg), "pipeline", str(SAMPLE), "-o", str(out)]
        )
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert f"does not apply [epsilon] {key}" in err
        assert "rsi-tpw eps" in err
        assert not out.exists() or not any(out.rglob("*.nc"))  # refused before any work

    def test_every_changed_key_is_named(self, tmp_path, monkeypatch, capsys):
        import sys

        from odas_tpw.rsi.cli import main

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        cfg = tmp_path / "rsi.yaml"
        cfg.write_text("epsilon:\n  e10_model: odas\n  isr_margin: 1.6\n", encoding="utf-8")
        monkeypatch.setattr(
            sys,
            "argv",
            ["rsi-tpw", "-c", str(cfg), "pipeline", str(SAMPLE), "-o", str(tmp_path / "out")],
        )
        with pytest.raises(SystemExit):
            main()
        assert "e10_model, isr_margin" in capsys.readouterr().err

    def test_defaults_spelled_out_are_accepted(self, tmp_path, monkeypatch):
        """Writing the defaults into the config is not a request to change them."""
        import sys

        import odas_tpw.rsi.pipeline as pipeline
        from odas_tpw.rsi.cli import main

        if not SAMPLE.exists():
            pytest.skip("Test data not available")
        cfg = tmp_path / "rsi.yaml"
        cfg.write_text(
            "epsilon:\n  hp_correction: true\n  e10_model: lueck2024\n  isr_margin: 1.0\n"
            "  isr_log_bias_correction: true\n",
            encoding="utf-8",
        )
        called = []
        monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: called.append(a))
        monkeypatch.setattr(
            sys,
            "argv",
            ["rsi-tpw", "-c", str(cfg), "pipeline", str(SAMPLE), "-o", str(tmp_path / "out")],
        )
        main()
        assert len(called) == 1
