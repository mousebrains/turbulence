"""Near-bed (BBL) epsilon windows carry their OWN segment count (#284 M3).

Windows laid out with ``bbl_diss_length`` are shorter than the regular ones
and average fewer FFT segments (3 instead of 7 in the SUNRISE bottom-up
layout). ``rsi/dissipation.py`` computed ``num_ffts`` once, from the long
window, so a BBL window's FM was ((7-2)/(3-2))**(7/18) = 1.870x too large and
it carried the long window's dof and length (and so sigma_ln). The chi side
already did this per group.

Also: Goodman with no more FFT segments than vibration signals removes
everything (3 segments, 3 accelerometers: the cleaned spectrum is identically
zero). Such a window has no estimate, and says so.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import numpy as np
import pytest

from odas_tpw.processing.epsilon_combine import mk_epsilon_mean
from odas_tpw.processing.probe_consistency import lueck_ln_sigma, window_diss_length
from odas_tpw.rsi.dissipation import SPEED_MIN, _compute_epsilon
from odas_tpw.rsi.helpers import load_channels
from odas_tpw.scor160.l4 import _estimate_epsilon
from odas_tpw.scor160.spectral import n_segments

SAMPLE = Path(__file__).parent / "data" / "SN479_0006.p"

# The SUNRISE bottom-up layout: 0.5 s FFT, 2 s windows, 1 s windows near the bed.
LAYOUT = dict(
    fft_length=256,
    diss_length=1024,
    anchor="bottom",
    bbl_diss_length=512,
    bbl_overlap=256,
    bbl_extent=1536,
)


@pytest.fixture(scope="module")
def loaded():
    if not SAMPLE.exists():
        pytest.skip("Test data not available")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_channels(SAMPLE)


def _synthetic(loaded, n_accel: int, seed: int = 3) -> dict:
    """The sample cast's pressure and speed, with SYNTHETIC shear and vibration.

    White shear (so no window is special) and *n_accel* independent white
    vibration channels: a section whose every window is statistically alike,
    with a BBL group at its deep end.
    """
    data = copy.deepcopy(loaded)
    rng = np.random.default_rng(seed)
    n = data["shear"][0][1].size
    data["shear"] = [(name, 0.2 * rng.standard_normal(n)) for name, _ in data["shear"]]
    names = ["Ax", "Ay", "Az"][:n_accel]
    data["accel"] = [(name, rng.standard_normal(n)) for name in names]
    return data


def _run(data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (ds,) = _compute_epsilon(SAMPLE, _pre_loaded=data, **{**LAYOUT, **kwargs})
    return ds


def _recomputed_fm(ds, num_ffts_of, n_v: int) -> np.ndarray:
    """FM of every window from its stored spectrum, with the segment count given."""
    out = np.full(ds["FM"].shape, np.nan)
    f_aa = float(ds.attrs["f_AA"])
    for j in range(ds.sizes["time"]):
        K = ds["K"].values[:, j]
        K_AA = f_aa / max(float(ds["speed"].values[j]), SPEED_MIN)
        for ci in range(ds.sizes["probe"]):
            out[ci, j] = _estimate_epsilon(
                K,
                ds["spec_shear"].values[ci, :, j],
                float(ds["nu"].values[j]),
                K_AA,
                int(ds.attrs["fit_order"]),
                num_ffts=int(num_ffts_of(j)),
                n_v=n_v,
            )[8]
    return out


@pytest.mark.parametrize("source", ["real", "synthetic"])
def test_bbl_windows_carry_their_own_segment_count(loaded, source):
    data = copy.deepcopy(loaded) if source == "real" else _synthetic(loaded, n_accel=2)
    ds = _run(data)

    length = ds["diss_length_window"].values
    bbl = length == 512
    assert 3 <= bbl.sum() < 10 and (length[~bbl] == 1024).all()
    # the layout really is two groups: BBL windows step 256 samples, regular 512
    dt = np.diff(np.asarray(ds["t"].values, dtype=float))
    fs = float(ds.attrs["fs_fast"])
    np.testing.assert_allclose(dt[bbl[:-1] & bbl[1:]], 256 / fs, rtol=1e-6)
    np.testing.assert_allclose(dt[~bbl[:-1] & ~bbl[1:]], 512 / fs, rtol=1e-6)

    # segments: 3 near the bed, 7 elsewhere; two vibration signals removed
    segs = np.array([n_segments(int(n), 256) for n in length])
    assert set(segs[bbl]) == {3} and set(segs[~bbl]) == {7}
    np.testing.assert_allclose(ds["dof_spec_window"].values, 1.9 * (segs - 2))

    # the file attributes are the REGULAR window's, and say so
    assert ds.attrs["diss_length"] == 1024
    assert ds.attrs["dof_spec"] == pytest.approx(1.9 * 5)
    assert "regular window" in ds.attrs["window_metadata"]

    # FM of every window equals the value recomputed with ITS segment count ...
    fm = ds["FM"].values
    truth = _recomputed_fm(ds, lambda j: segs[j], n_v=2)
    assert np.isfinite(fm[:, bbl]).all()
    np.testing.assert_allclose(fm, truth, rtol=1e-12, equal_nan=True)
    # ... which for a BBL window is 1/1.870 of what the long window's count gives
    long_count = _recomputed_fm(ds.isel(time=bbl), lambda j: 7, n_v=2)
    np.testing.assert_allclose(
        fm[:, bbl] / long_count, ((7 - 2) / (3 - 2)) ** (-7.0 / 18.0), rtol=1e-12
    )


def test_sigma_ln_uses_the_windows_own_length(loaded):
    """epsilonLnSigma and the probe-consistency sigma take L per window."""
    ds = _run(copy.deepcopy(loaded))
    length = ds["diss_length_window"].values.astype(float)
    bbl = length == 512
    np.testing.assert_array_equal(window_diss_length(ds), length)

    eps = ds["epsilon"].values
    args = (eps, ds["nu"].values, ds["speed"].values)
    fs = float(ds.attrs["fs_fast"])
    per_window = lueck_ln_sigma(*args, length, fs)
    long_only = lueck_ln_sigma(*args, 1024.0, fs)
    np.testing.assert_array_equal(per_window[:, ~bbl], long_only[:, ~bbl])
    # half the length: L_hat halves, so sigma_ln is larger near the bed
    assert (per_window[:, bbl] > 1.2 * long_only[:, bbl]).all()

    # mk_epsilon_mean's sigma for a one-probe product is exactly this model
    one = ds.isel(probe=[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        combined = mk_epsilon_mean(one)
    want = lueck_ln_sigma(
        one["epsilon"].values, one["nu"].values, one["speed"].values, length, fs,
        one["var_resolved"].values,
    )[0]
    np.testing.assert_allclose(combined["epsilonLnSigma"].values, want, rtol=1e-10)

    # a product written before the per-window variable: the file's one length
    legacy = ds.drop_vars(["diss_length_window", "dof_spec_window"])
    assert window_diss_length(legacy) == 1024.0


def test_goodman_with_no_segments_to_spare_is_nan_with_a_warning(loaded):
    """3 FFT segments, 3 accelerometers: the cleaned spectrum is identically zero."""
    data = _synthetic(loaded, n_accel=3)
    with pytest.warns(UserWarning, match="no more than the 3 vibration signals"):
        (ds,) = _compute_epsilon(SAMPLE, _pre_loaded=data, **LAYOUT)
    bbl = ds["diss_length_window"].values == 512
    assert bbl.sum() >= 3
    for name in ("epsilon", "FM", "fom", "K_max", "mad", "K_max_ratio", "var_resolved"):
        assert np.isnan(ds[name].values[:, bbl]).all(), name
    assert (ds["dof_spec_window"].values[bbl] == 0).all()
    # the regular windows (7 segments, 4 left) are untouched by the guard
    eps = ds["epsilon"].values[:, ~bbl]
    assert np.isfinite(eps).mean() > 0.95 and (eps[np.isfinite(eps)] > 0).all()
    np.testing.assert_allclose(ds["dof_spec_window"].values[~bbl], 1.9 * 4)


def test_an_identically_zero_spectrum_is_nan_not_an_epsilon(loaded):
    """Whatever produced it, a spectrum with no positive value is not a measurement."""
    data = _synthetic(loaded, n_accel=2)
    name, arr = data["shear"][1]
    data["shear"][1] = (name, np.zeros_like(arr))
    with pytest.warns(UserWarning, match="no positive value"):
        (ds,) = _compute_epsilon(SAMPLE, _pre_loaded=data, goodman=False, **LAYOUT)
    assert np.isnan(ds["epsilon"].values[1]).all()
    assert np.isnan(ds["FM"].values[1]).all()
    assert np.isfinite(ds["epsilon"].values[0]).mean() > 0.95


# ---------------------------------------------------------------------------
# chi: the same per-window length, used by every sigma_ln (#284 M3 follow-up)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chi_bbl():
    from odas_tpw.rsi.chi_io import _compute_chi

    if not SAMPLE.exists():
        pytest.skip("Test data not available")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (ds,) = _compute_chi(SAMPLE, **LAYOUT)
    return ds


def test_chi_product_carries_each_windows_length(chi_bbl):
    length = chi_bbl["diss_length_window"].values
    bbl = length == 512
    assert chi_bbl["diss_length_window"].dims == ("time",)
    assert 3 <= bbl.sum() < 10 and (length[~bbl] == 1024).all()
    assert chi_bbl.attrs["diss_length"] == 1024  # the regular window's
    assert "bbl_diss_length" in chi_bbl["diss_length_window"].attrs["comment"]
    np.testing.assert_array_equal(window_diss_length(chi_bbl), length.astype(float))
    # without a near-bed group every window has the file's length
    from odas_tpw.rsi.chi_io import _compute_chi

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (plain,) = _compute_chi(SAMPLE, fft_length=256, diss_length=1024)
    assert (plain["diss_length_window"].values == 1024).all()


def test_chi_sigma_ln_uses_the_windows_own_length(chi_bbl):
    """chiLnSigma (mk_chi_mean) takes L per window; regular windows are unchanged."""
    from odas_tpw.processing.chi_combine import mk_chi_mean

    length = chi_bbl["diss_length_window"].values.astype(float)
    bbl = length == 512
    fs = float(chi_bbl.attrs["fs_fast"])
    one = chi_bbl.isel(probe=[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = mk_chi_mean(one.copy(deep=True))
        old = mk_chi_mean(one.drop_vars("diss_length_window"))  # a product from before
    args = (one["epsilon_T"].values, one["nu"].values, one["speed"].values)
    vf = one["var_resolved"].values
    got = new["chiLnSigma"].values
    ok = np.isfinite(got)
    assert ok[bbl].sum() >= 3
    np.testing.assert_allclose(
        got[ok], lueck_ln_sigma(*args, length, fs, vf)[0][ok], rtol=1e-10
    )
    np.testing.assert_array_equal(got[~bbl], old["chiLnSigma"].values[~bbl])
    np.testing.assert_array_equal(new["chiMean"].values, old["chiMean"].values)
    # half the length: sigma_ln is larger near the bed than the file's length gives
    assert (got[bbl & ok] > 1.2 * old["chiLnSigma"].values[bbl & ok]).all()


def test_chi_probe_pair_sigma_takes_the_windows_own_length(chi_bbl, monkeypatch):
    """Both chi pair tests (chi_io's and perturb's) pass the per-window length."""
    from odas_tpw.perturb.pipeline import _annotate_probe_pairs
    from odas_tpw.processing import probe_consistency
    from odas_tpw.processing.chi_combine import mk_chi_mean
    from odas_tpw.rsi.chi_io import _compute_chi

    seen: list = []
    real = probe_consistency.lueck_ln_sigma

    def spy(values, nu, speed, diss_length, fs, var_resolved=None):
        seen.append(np.asarray(diss_length, dtype=float))
        return real(values, nu, speed, diss_length, fs, var_resolved)

    monkeypatch.setattr(probe_consistency, "lueck_ln_sigma", spy)
    length = chi_bbl["diss_length_window"].values.astype(float)
    assert chi_bbl.sizes["probe"] >= 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _compute_chi(SAMPLE, **LAYOUT)  # rsi: the product's own chi_probe_ratio_*
    assert len(seen) == 1
    np.testing.assert_array_equal(seen.pop(), length)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        combined = mk_chi_mean(chi_bbl.copy(deep=True))
    _annotate_probe_pairs(combined, quantity="chi", floor=1e-13, context="test")  # perturb
    assert len(seen) == 1
    np.testing.assert_array_equal(seen.pop(), length)
