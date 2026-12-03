"""chi near the noise floor: signed noise subtraction over a model-set band (issue #284 H1).

Before the change every chi path integrated ``max(Phi_obs - Phi_noise, 0)`` over
the span of the bins of THE SAME WINDOW that exceeded 2x noise. Both choices
select on the window's own upward fluctuations, so chi read high wherever noise
mattered. The truth here is known: spectra are drawn from the model the
estimator assumes (Kraichnan x FP07 + the package's noise model) with
independent chi-squared bins, so the mean of chi_hat / chi must be 1.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest
import xarray as xr

from odas_tpw.chi import chi as C
from odas_tpw.chi.batchelor import batchelor_kB, kraichnan_grad
from odas_tpw.chi.fp07 import fp07_tau, fp07_transfer, gradT_noise

FS, NU, KAP, F_AA, DOF = 512.0, 1.2e-6, 1.44e-7, 0.9 * 98.0, 9.5


def _grid(nfft: int, W: float):
    F = np.arange(nfft // 2 + 1) * FS / nfft
    K = F / W
    tau = float(fp07_tau(W))
    H2 = fp07_transfer(F, tau)
    N, _ = gradT_noise(F, 15.0, W, fs=FS)
    return K, H2, N, tau


def _draws(nfft, W, eps, chi, n, seed):
    K, H2, N, tau = _grid(nfft, W)
    kB = float(batchelor_kB(eps, NU, KAP))
    mean = kraichnan_grad(K, kB, chi, KAP) * H2 + N
    rng = np.random.default_rng(seed)
    return K, H2, N, tau, kB, mean * rng.chisquare(DOF, size=(n, mean.size)) / DOF


def _method1(obs, K, eps, N, H2, tau, W, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return C._chi_from_epsilon(
            obs, K, eps, NU, N, H2, tau, fp07_transfer, F_AA, W, "kraichnan", KAP, DOF, **kw
        )


def _iterative(obs, K, N, H2, tau, W, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return C._iterative_fit(
            obs, K, NU, N, H2, tau, fp07_transfer, F_AA, W, "kraichnan", KAP, DOF, **kw
        )


# --- the regression: these fail on the clipped estimator ------------------------------


class TestUnbiasedNearTheFloor:
    """Mean chi_hat / chi over detected windows, where nearly every window is detected."""

    def test_method1_vmp(self):
        """VMP geometry (fft 256, 0.7 m/s), eps 1e-9, chi 1e-11: 98% detected.

        Clipped: 1.53. Signed: 1.00 +- 0.011 (n = 400).
        """
        W, eps, chi = 0.7, 1e-9, 1e-11
        K, H2, N, tau, _kB, obs = _draws(256, W, eps, chi, 400, 284)
        got = np.array([_method1(o, K, eps, N, H2, tau, W).chi for o in obs])
        assert np.isfinite(got).mean() > 0.9
        assert np.nanmean(got) / chi == pytest.approx(1.0, abs=0.05)

    def test_method1_clipped_is_the_old_bias(self):
        W, eps, chi = 0.7, 1e-9, 1e-11
        K, H2, N, tau, _kB, obs = _draws(256, W, eps, chi, 400, 284)
        got = np.array(
            [_method1(o, K, eps, N, H2, tau, W, noise_subtraction="clipped").chi for o in obs]
        )
        assert np.nanmean(got) / chi > 1.3

    def test_iterative_glider(self):
        """Glider geometry (fft 512, 0.4 m/s), eps 1e-10, chi 3e-11: all detected.

        Clipped: 1.78. Signed: 1.02 +- 0.009 (n = 300); the 2% is the kB fit,
        which reads 10% high there and is not this estimator's.
        """
        W, eps, chi = 0.4, 1e-10, 3e-11
        K, H2, N, tau, _kB, obs = _draws(512, W, eps, chi, 300, 285)
        got = np.array([_iterative(o, K, N, H2, tau, W).chi for o in obs])
        assert np.isfinite(got).mean() > 0.95
        assert np.nanmean(got) / chi == pytest.approx(1.0, abs=0.08)

    @pytest.mark.parametrize("chi", [1e-9, 1e-7])
    def test_method1_high_snr_is_where_it_was(self, chi):
        """Away from the floor the two estimators agree in the mean to 1%."""
        W, eps = 0.7, 1e-9
        K, H2, N, tau, _kB, obs = _draws(256, W, eps, chi, 300, 286)
        new = np.array([_method1(o, K, eps, N, H2, tau, W).chi for o in obs])
        old = np.array(
            [_method1(o, K, eps, N, H2, tau, W, noise_subtraction="clipped").chi for o in obs]
        )
        assert np.mean(new) / np.mean(old) == pytest.approx(1.0, abs=0.01)
        assert np.std(new / chi) <= 1.05 * np.std(old / chi)


class TestSignedAmplitude:
    """The amplitude itself, before any gate."""

    def _amps(self, nfft, W, eps, chi, n, seed):
        K, H2, N, tau, kB, obs = _draws(nfft, W, eps, chi, n, seed)
        gf = functools.partial(kraichnan_grad, kappa_T=KAP)
        use = np.flatnonzero(C._usable_bins(K) & (F_AA / W >= K))
        return np.array(
            [
                C._signed_amplitude(
                    o, N, K, H2, kB, use[0], use[-1], W, tau, fp07_transfer, gf, KAP
                ).chi
                for o in obs
            ]
        )

    @pytest.mark.parametrize(("nfft", "W"), [(256, 0.7), (512, 0.4)])
    def test_mean_zero_on_noise(self, nfft, W):
        a = self._amps(nfft, W, 1e-9, 0.0, 1000, 287)
        se = a.std() / np.sqrt(a.size)
        assert abs(a.mean()) < 3.5 * se
        # ... because it is signed: about half the windows are negative
        assert 0.35 < np.mean(a < 0) < 0.65

    @pytest.mark.parametrize("chi", [3e-12, 3e-11, 3e-10])
    def test_unbiased_without_the_gate(self, chi):
        """Below, at and above the detection limit, with no window dropped."""
        a = self._amps(256, 0.7, 1e-9, chi, 1000, 288)
        se = a.std() / np.sqrt(a.size)
        assert abs(a.mean() - chi) < 3.5 * se
        assert se / chi < 0.012

    def test_too_few_bins(self):
        K, H2, N, tau = _grid(256, 0.7)
        gf = functools.partial(kraichnan_grad, kappa_T=KAP)
        amp = C._signed_amplitude(N, N, K, H2, 50.0, 2, 3, 0.7, tau, fp07_transfer, gf, KAP)
        assert np.isnan(amp.chi) and amp.hi == -1
        amp = C._signed_amplitude(N, N, K, H2, np.inf, 2, 60, 0.7, tau, fp07_transfer, gf, KAP)
        assert np.isnan(amp.chi) and amp.hi == -1

    def test_band_never_under_three_bins(self):
        K, H2, N, tau = _grid(256, 0.7)
        gf = functools.partial(kraichnan_grad, kappa_T=KAP)
        amp = C._signed_amplitude(
            0.5 * N, N, K, H2, 50.0, 2, 60, 0.7, tau, fp07_transfer, gf, KAP
        )
        assert amp.hi == 4 and amp.chi < 0


# --- the band no longer follows the bins that fluctuated ------------------------------


class TestBandIsTheModels:
    W, EPS, CHI = 0.7, 1e-9, 1e-10

    def _clean(self):
        K, H2, N, tau = _grid(256, self.W)
        kB = float(batchelor_kB(self.EPS, NU, KAP))
        return K, H2, N, tau, kB, kraichnan_grad(K, kB, self.CHI, KAP) * H2 + N

    def test_one_high_bin_far_out_moves_only_the_clipped_band(self):
        K, H2, N, tau, _kB, S = self._clean()
        spike = S.copy()
        i = int(np.searchsorted(K, 0.9 * F_AA / self.W))
        spike[i] = 3.0 * N[i]
        res = {}
        for ns in C.NOISE_SUBTRACTIONS:
            a = _method1(S, K, self.EPS, N, H2, tau, self.W, noise_subtraction=ns)
            b = _method1(spike, K, self.EPS, N, H2, tau, self.W, noise_subtraction=ns)
            res[ns] = (a, b)
        a, b = res["clipped"]
        assert b.K_max == K[i] and b.K_max > 1.5 * a.K_max
        a, b = res["signed"]
        assert b.K_max == a.K_max
        assert b.chi == pytest.approx(a.chi, rel=1e-12)

    def test_recovers_a_noise_free_model_spectrum(self):
        K, H2, N, tau, kB, S = self._clean()
        r = _method1(S, K, self.EPS, N, H2, tau, self.W)
        assert r.chi == pytest.approx(self.CHI, rel=2e-3)
        assert r.kB == pytest.approx(kB)

    @pytest.mark.parametrize("name", ["method1", "mle", "iterative"])
    def test_chi_k_max_and_correction_share_one_band(self, name):
        """chi = 6 kappa int_{K_min}^{K_max} (S - N) dk * correction(K_min, K_max),
        and K_max_ratio / var_resolved are that band's."""
        K, H2, N, tau, _kB, obs = _draws(256, self.W, self.EPS, 1e-10, 1, 289)
        S = obs[0]
        gf = functools.partial(kraichnan_grad, kappa_T=KAP)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if name == "method1":
                r = _method1(S, K, self.EPS, N, H2, tau, self.W)
            elif name == "iterative":
                r = _iterative(S, K, N, H2, tau, self.W)
            else:
                r = C._mle_fit_kB(
                    S, K, 1e-10, NU, N, H2, tau, fp07_transfer, F_AA, self.W, "kraichnan",
                    KAP, DOF,
                )
        assert np.isfinite(r.chi)
        k_min = K[C.FIRST_BIN]
        if name == "iterative":
            k_min = max(k_min, 3 * 0.04 * r.kB * np.sqrt(KAP / NU))
        band = (k_min <= K) & (r.K_max >= K)
        k_lo = float(K[band][0])
        corr = C._variance_correction(r.kB, r.K_max, self.W, tau, fp07_transfer, gf, K_min=k_lo)
        want = 6 * KAP * np.trapezoid((S - N)[band], K[band]) * corr
        assert r.chi == pytest.approx(want, rel=1e-12)
        assert r.K_max_ratio == pytest.approx(r.K_max / r.kB, rel=1e-12)
        if name == "iterative":
            k_lo = k_min  # its V_f is over [k_l, K_max], k_l not rounded to a bin
        vf = C._batchelor_resolved_fraction(r.kB, r.K_max, gf, K_min=k_lo)
        assert r.var_resolved == pytest.approx(vf, rel=1e-12)
        # fom and mad_shape: the same band (the iterative fit's from bin
        # FIRST_BIN, below k_l), against model x H2 + noise
        fb = (K[C.FIRST_BIN] <= K) & (r.K_max >= K) if name == "iterative" else band
        model = r.spec_batch * H2 + N
        assert r.fom == pytest.approx(
            np.trapezoid(S[fb], K[fb]) / np.trapezoid(model[fb], K[fb]), rel=1e-12
        )
        assert r.mad_shape == pytest.approx(C._shape_mad(S[fb], model[fb]), rel=1e-12)


# --- a detected window whose signed estimate is not positive --------------------------


class TestNonPositiveIsNaN:
    """Enough bins clear 2x noise to pass the gate, but they are far out, where
    the model has no signal; the band the model sets holds less than noise."""

    def _spectrum(self):
        K, H2, N, tau = _grid(256, 0.7)
        S = 0.5 * N
        far = K > 0.7 * F_AA / 0.7
        S[far] = 3.0 * N[far]
        return K, H2, N, tau, S

    def test_method1(self):
        K, H2, N, tau, S = self._spectrum()
        assert not C._below_detection(S, N, K, F_AA / 0.7, dof=DOF)
        with pytest.warns(UserWarning, match="Noise-subtracted variance <= 0"):
            r = C._chi_from_epsilon(
                S, K, 1e-9, NU, N, H2, tau, fp07_transfer, F_AA, 0.7, "kraichnan", KAP, DOF
            )
        assert np.isnan(r.chi) and np.isnan(r.fom) and np.isnan(r.K_max_ratio)
        assert not np.any(r.spec_batch)
        # the clipped estimator reported a positive number for the same window
        old = _method1(S, K, 1e-9, N, H2, tau, 0.7, noise_subtraction="clipped")
        assert old.chi > 0

    def test_mle(self):
        K, H2, N, tau, S = self._spectrum()
        with pytest.warns(UserWarning, match="Noise-subtracted variance <= 0"):
            r = C._mle_fit_kB(
                S, K, 1e-10, NU, N, H2, tau, fp07_transfer, F_AA, 0.7, "kraichnan", KAP, DOF
            )
        assert np.isnan(r.chi) and np.isnan(r.fom)
        assert not np.any(r.spec_batch)

    def test_iterative_is_nan_never_the_sentinel(self):
        K, H2, N, tau, S = self._spectrum()
        r = _iterative(S, K, N, H2, tau, 0.7)
        assert np.isnan(r.chi) and np.isnan(r.fom)

    def test_l4_keeps_it_out_of_chi_final(self):
        from tests.test_chi_first_bin import _run, _synth_l3

        l3, l4 = _synth_l3(n=4)
        K = l3.kcyc[:, 0]
        k_far = 0.7 * 0.9 * 98.0 / l3.pspd_rel[0]
        far = k_far < K
        l3.gradt_spec[0, :, 0] = np.where(far, 3.0, 0.5) * l3.noise_spec[0, :, 0]
        res = _run("epsilon", l3, l4)
        assert np.isnan(res.chi[0, 0])
        assert np.isfinite(res.chi[1, 0])
        assert res.chi_final[0] == pytest.approx(res.chi[1, 0], rel=1e-12)


# --- the option ------------------------------------------------------------------------


class TestOption:
    def test_default_is_signed(self):
        assert C.NOISE_SUBTRACTION == "signed"
        assert C.NOISE_SUBTRACTIONS == ("signed", "clipped")

    @pytest.mark.parametrize("bad", ["Signed", "clip", "", None, True, 1])
    def test_bad_value(self, bad):
        with pytest.raises(ValueError, match="noise_subtraction"):
            C.validate_noise_subtraction(bad)
        K, H2, N, tau = _grid(256, 0.7)
        with pytest.raises(ValueError, match="noise_subtraction"):
            _method1(2 * N, K, 1e-9, N, H2, tau, 0.7, noise_subtraction=bad)
        with pytest.raises(ValueError, match="noise_subtraction"):
            _iterative(2 * N, K, N, H2, tau, 0.7, noise_subtraction=bad)

    @pytest.mark.parametrize("name", ["epsilon", "iterative", "mle"])
    def test_l4_entry_points(self, name):
        from tests.test_chi_first_bin import _run, _synth_l3

        l3, l4 = _synth_l3(n=4)
        new, old = _run(name, l3, l4), _run(name, l3, l4, noise_subtraction="clipped")
        assert new.noise_subtraction == "signed" and old.noise_subtraction == "clipped"
        assert not np.array_equal(new.chi, old.chi, equal_nan=True)
        with pytest.raises(ValueError, match="noise_subtraction"):
            _run(name, l3, l4, noise_subtraction="unclipped")

    def test_rsi_pipeline_refuses_a_bad_value(self, tmp_path):
        from odas_tpw.rsi.pipeline import run_pipeline

        with pytest.raises(ValueError, match="chi_noise_subtraction"):
            run_pipeline([], tmp_path, chi_noise_subtraction="unclipped")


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
        assert cfg.DEFAULTS["chi"]["noise_subtraction"] == C.NOISE_SUBTRACTION
        text = cfg.generate_template(tmp_path / "config.yaml").read_text(encoding="utf-8")
        assert "noise_subtraction:" in text
        assert cfg.load_config(tmp_path / "config.yaml")["chi"]["noise_subtraction"] == "signed"

    def test_hash(self, front_end):
        """"clipped" (the code before the key) leaves the key out of the
        canonical view; the default is hashed."""
        cfg = self._cfg(front_end)
        assert '"noise_subtraction":"signed"' in cfg.canonicalize("chi", {})
        assert "noise_subtraction" not in cfg.canonicalize(
            "chi", {"noise_subtraction": "clipped"}
        )
        h = {ns: cfg.compute_hash("chi", {"noise_subtraction": ns}) for ns in C.NOISE_SUBTRACTIONS}
        assert h["signed"] != h["clipped"]
        assert cfg.compute_hash("chi", {}) == h["signed"]

    @pytest.mark.parametrize("bad", ["unclipped", "true", "1", "Signed"])
    def test_bad_value_fails_at_load(self, front_end, tmp_path, bad):
        cfg = self._cfg(front_end)
        path = tmp_path / "config.yaml"
        path.write_text(f"chi:\n  noise_subtraction: {bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="noise_subtraction"):
            cfg.load_config(path)

    def test_written_config_keeps_clipped(self, front_end, tmp_path):
        """The hash leaves "clipped" out, the written config.yaml must not:
        there its absence would read back as the default."""
        cfg = self._cfg(front_end)
        out = cfg.write_resolved_config(tmp_path, "chi", {"noise_subtraction": "clipped"})
        assert "noise_subtraction: clipped" in out.read_text(encoding="utf-8")
        assert cfg.load_config(out)["chi"]["noise_subtraction"] == "clipped"
        out2 = cfg.write_resolved_config(tmp_path, "chi", {})
        assert cfg.load_config(out2)["chi"]["noise_subtraction"] == "signed"


def test_rsi_pipeline_chi_file_records_it(tmp_path):
    from odas_tpw.rsi.pipeline import _write_l4_chi
    from tests.test_chi_first_bin import _run, _synth_l3

    l3, l4 = _synth_l3(n=3)
    for ns, want in (("signed", "signed"), ("clipped", None)):
        res = _run("epsilon", l3, l4, noise_subtraction=ns)
        path = tmp_path / f"chi_{ns}.nc"
        _write_l4_chi(res, path, "2025-01-01T00:00:00")
        with xr.open_dataset(path) as ds:
            assert ds.attrs.get("noise_subtraction") == want


def test_perturb_chi_stages_are_versioned_by_it():
    from odas_tpw.perturb.config import compute_hash, stage_signature

    def h(stage, ns):
        return compute_hash(*stage_signature(stage, {"chi": {"noise_subtraction": ns}}))

    for stage in ("chi", "chi_binned", "chi_combo"):
        assert h(stage, "signed") != h(stage, "clipped"), stage
    assert h("diss", "signed") == h("diss", "clipped")


def test_product_attr_written_only_when_not_clipped():
    from tests.test_chi_first_bin import P_FILE

    if not P_FILE.exists():
        pytest.skip("SN479 fixture missing")
    from odas_tpw.rsi.chi_io import _compute_chi

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = _compute_chi(P_FILE, fft_length=512)[0]
        old = _compute_chi(P_FILE, fft_length=512, noise_subtraction="clipped")[0]
    assert new.attrs["noise_subtraction"] == "signed"
    assert "noise_subtraction" not in old.attrs
    np.testing.assert_array_equal(new["spec_gradT"].values, old["spec_gradT"].values)
    assert not np.array_equal(new["chi"].values, old["chi"].values, equal_nan=True)
