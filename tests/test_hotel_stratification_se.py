# Dec-2026, Claude and Pat Welch, pat@mousebrains.com
"""Standard errors of N2 and dT/dz for an interpolated (hotel) reference.

A hotel channel is a slow record interpolated onto the instrument's 64 Hz
grid: its samples are not independent draws, and without knowing which of them
are real the stratification functions report no standard error. The hotel
merge now marks the real ones, and the errors are propagated from them.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path

import gsw
import numpy as np
import pytest
import xarray as xr

from odas_tpw.perturb.hotel import (
    HotelData,
    _interp_one,
    interpolate_hotel,
    merge_hotel_into_pfile,
)
from odas_tpw.processing import mixing as mx

MR_FIXTURE = Path(__file__).parent / "data" / "MR_SL685_climb.p"


# ---------------------------------------------------------------------------
# The mask from the hotel merge
# ---------------------------------------------------------------------------


class _PF:
    """Minimal PFile-like object on caller-chosen slow and fast grids."""

    def __init__(self, t_slow, t_fast=None, channels=None):
        self.fs_fast, self.fs_slow = 512, 64
        self.t_slow = np.asarray(t_slow, dtype=float)
        self.t_fast = self.t_slow if t_fast is None else np.asarray(t_fast, dtype=float)
        self.start_time = datetime.fromtimestamp(0.0, tz=UTC)
        self.channels = dict(channels or {})
        self.channel_info = {}
        self._fast_channels = set()


class TestMeasuredMask:
    T = np.arange(0.0, 10.0, 0.25)  # the target grid

    def _mask(self, src_t, src_v=None, kind="linear", **kw):
        src_t = np.asarray(src_t, dtype=float)
        src_v = np.arange(src_t.size, dtype=float) if src_v is None else np.asarray(src_v)
        stats: dict = {}
        out = _interp_one(src_t, src_v, self.T, kind, stats=stats, **kw)
        return out, stats["measured"]

    def test_marks_the_target_sample_nearest_each_source_sample(self):
        out, mask = self._mask([1.0, 3.1, 5.2, 7.38, 9.0])
        # 3.1 -> 3.0, 5.2 -> 5.25, 7.38 -> 7.5 (nearer than 7.25)
        np.testing.assert_array_equal(self.T[mask], [1.0, 3.0, 5.25, 7.5, 9.0])
        assert np.isfinite(out[mask]).all()
        # The last source sample's nearest target (7.5) lies past the coverage
        # it ends and is NaN: the sample is marked on the finite target on its
        # other side, whose value it sets.
        out, mask = self._mask([1.0, 3.1, 5.2, 7.38])
        assert np.isnan(out[self.T == 7.5]).all()
        np.testing.assert_array_equal(self.T[mask], [1.0, 3.0, 5.25, 7.25])

    def test_a_real_sample_at_a_gap_edge_is_marked_on_its_finite_side(self):
        # Source times just after a target sample: the last one before the gap
        # (3.1) is nearest 3.0 (finite); the first after it (8.1 -> nearest 8.0,
        # blanked) goes to 8.25; the first of the coverage (1.1 -> 1.0, NaN)
        # to 1.25.
        out, mask = self._mask([1.1, 2.1, 3.1, 8.1, 9.1], max_gap=2.0)
        assert np.isnan(out[self.T == 8.0]).all() and np.isnan(out[self.T == 1.0]).all()
        np.testing.assert_array_equal(self.T[mask], [1.25, 2.0, 3.0, 8.25, 9.0])
        assert np.isfinite(out[mask]).all()
        # ... and just before one: 2.9 -> 3.0 is blanked (the gap side), so 2.75.
        out, mask = self._mask([0.9, 1.9, 2.9, 7.9, 8.9], max_gap=2.0)
        np.testing.assert_array_equal(self.T[mask], [1.0, 2.0, 2.75, 8.0, 8.75])

    def test_gap_edge_weights_match_a_brute_force_perturbation(self):
        # The reviewer's case: a window ending at a gap. With the edge sample
        # unmarked, sqrt(sum w^2) was 1.20x the true value.
        fs = 64.0
        t = np.arange(0, 80, 1 / fs)
        z = 50 + 0.2 * t
        tr = np.concatenate([np.arange(0, 30), np.arange(50, 80)]) + 0.6 / fs
        y = 15 - 0.01 * z[::64][: tr.size] + 1e-3 * np.random.default_rng(0).standard_normal(
            tr.size
        )
        idx = np.flatnonzero((t >= 25.5) & (t <= 29.0))

        def slope(v, stats=None):
            x = _interp_one(tr, v, t, "linear", max_gap=10.0, stats=stats)
            return np.polyfit(z[idx], x[idx], 1)[0]

        st: dict = {}
        base = slope(y, st)
        true = np.array([slope(y + 1e-3 * np.eye(y.size)[j]) - base for j in range(y.size)]) / 1e-3
        zc = z[idx] - z[idx].mean()
        w = mx._interp_weights(zc / (zc @ zc), idx, np.flatnonzero(st["measured"]))
        assert np.sqrt(w @ w) == pytest.approx(np.sqrt(true @ true), rel=5e-3)

    @pytest.mark.parametrize("values", [np.full(10, np.nan), [np.nan] * 9 + [4.0]])
    def test_a_column_with_nothing_to_interpolate_has_an_empty_mask(self, values):
        # H1: an all-NaN or single-sample column used to raise KeyError in
        # interpolate_hotel and kill the run.
        hd = HotelData(
            time=np.arange(0.0, 10.0, 1.0),
            channels={"temp": np.linspace(10, 9, 10), "oxy": np.asarray(values, dtype=float)},
            time_is_relative=True,
        )
        pf = _PF(self.T)
        with pytest.warns(UserWarning):
            merge_hotel_into_pfile(hd, pf, {"max_gap": "unlimited", "fast_channels": []})
        assert np.isnan(pf.channels["oxy"]).all()
        assert not pf.hotel_measured["oxy"].any() and pf.hotel_measured["temp"].sum() == 10

    def test_source_samples_outside_the_target_range_are_not_marked(self):
        _, mask = self._mask([-2.0, -0.05, 4.0, 9.8, 12.0])
        # -0.05 and 9.8 are within half a step of an end sample, but outside
        # the grid: only what lies inside the target's range is marked.
        np.testing.assert_array_equal(self.T[mask], [4.0])

    def test_out_of_coverage_targets_are_never_marked(self):
        out, mask = self._mask([2.0, 4.0, 6.0])
        assert np.isnan(out[self.T < 2.0]).all() and np.isnan(out[self.T > 6.0]).all()
        np.testing.assert_array_equal(self.T[mask], [2.0, 4.0, 6.0])
        # Edge-held samples carry a value, but still no measurement.
        out, mask = self._mask([2.0, 4.0, 6.0], extrapolate=True)
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(self.T[mask], [2.0, 4.0, 6.0])

    def test_a_gap_wider_than_max_gap_blanks_between_but_keeps_its_ends(self):
        out, mask = self._mask([1.0, 2.0, 3.0, 8.0, 9.0], max_gap=2.0)
        assert np.isnan(out[(self.T > 3.0) & (self.T < 8.0)]).all()
        np.testing.assert_array_equal(self.T[mask], [1.0, 2.0, 3.0, 8.0, 9.0])
        assert not mask[(self.T > 3.0) & (self.T < 8.0)].any()

    def test_nan_source_samples_are_not_real(self):
        out, mask = self._mask([1.0, 2.0, 3.0, 4.0], [5.0, np.nan, 7.0, 8.0])
        np.testing.assert_array_equal(self.T[mask], [1.0, 3.0, 4.0])
        assert np.isfinite(out[self.T == 2.0]).all()  # interpolated across, not measured

    def test_pchip_and_held_kinds_mark_the_same_samples(self):
        ref = self._mask([1.0, 3.1, 5.2, 7.38])[1]
        for kind in ("pchip", "nearest", "previous"):
            np.testing.assert_array_equal(self._mask([1.0, 3.1, 5.2, 7.38], kind=kind)[1], ref)

    def test_a_source_faster_than_the_target_marks_every_covered_sample(self):
        _, mask = self._mask(np.arange(2.0, 6.0, 0.05))
        np.testing.assert_array_equal(self.T[mask], self.T[(self.T >= 2.0) & (self.T <= 5.95)])

    def test_interpolate_hotel_returns_masks_by_source_name(self):
        hd = HotelData(
            time=np.array([1.0, 3.0, 5.0, 7.0]),
            channels={"a": np.arange(4.0), "b": np.array([1.0, np.nan, 3.0, 4.0])},
            time_is_relative=True,
        )
        measured: dict = {}
        out = interpolate_hotel(
            hd, _PF(self.T), {"max_gap": "unlimited", "fast_channels": []}, measured=measured
        )
        assert set(measured) == set(out) == {"a", "b"}
        np.testing.assert_array_equal(self.T[measured["a"]], [1.0, 3.0, 5.0, 7.0])
        np.testing.assert_array_equal(self.T[measured["b"]], [1.0, 5.0, 7.0])
        # Unasked, the function is what it was.
        again = interpolate_hotel(hd, _PF(self.T), {"max_gap": "unlimited", "fast_channels": []})
        np.testing.assert_array_equal(again["a"], out["a"])

    def test_merge_keys_the_mask_by_output_name_on_the_channels_own_axis(self):
        fast = np.arange(0.0, 10.0, 0.03125)
        hd = HotelData(
            time=np.array([1.0, 3.0, 5.0, 7.0]),
            channels={"temp": np.arange(4.0), "spd": np.arange(4.0), "P": np.arange(4.0)},
            time_is_relative=True,
        )
        pf = _PF(self.T, fast, channels={"P": np.zeros(self.T.size)})
        merge_hotel_into_pfile(hd, pf, {
            "max_gap": "unlimited",
            "fast_channels": ["spd"],
            "channels": {
                "temp": {"name": "sci_T", "scale": 2.0, "offset": 1.0},
                "spd": {},
                "P": {"replace": True, "fast": False},
            },
        })
        assert set(pf.hotel_measured) == {"sci_T", "spd", "P"}  # renamed; replaced
        np.testing.assert_array_equal(self.T[pf.hotel_measured["sci_T"]], [1.0, 3.0, 5.0, 7.0])
        np.testing.assert_array_equal(self.T[pf.hotel_measured["P"]], [1.0, 3.0, 5.0, 7.0])
        # A fast channel's mask is on the fast axis; it is carried and unused.
        assert pf.hotel_measured["spd"].shape == fast.shape
        np.testing.assert_array_equal(fast[pf.hotel_measured["spd"]], [1.0, 3.0, 5.0, 7.0])
        # Arrays stay out of channel_info, which becomes NetCDF attributes.
        assert all(not isinstance(v, np.ndarray)
                   for info in pf.channel_info.values() for v in info.values())


# ---------------------------------------------------------------------------
# processing.mixing
# ---------------------------------------------------------------------------


def _cast(seed=0, grad=0.02, noise=1e-3, step=64, seconds=120, w=0.25, sal_noise=None):
    """A 64 Hz cast whose temperature is a linear interpolation of 1 Hz samples.

    Returns ``(P, T, S, mask, T_real_sensor, T_noise_free)``; *S* is 35 or, with
    *sal_noise*, a salinity interpolated from the same real samples.
    """
    rng = np.random.default_rng(seed)
    n = 64 * seconds
    t = np.arange(n) / 64.0
    P = 50.0 + w * t
    z = -gsw.z_from_p(P, 0.0)
    real = np.arange(step // 2, n, step)
    mask = np.zeros(n, dtype=bool)
    mask[real] = True
    truth = 18.0 - grad * (z - z[0])

    def up(y):
        return np.interp(t, t[real], y, left=np.nan, right=np.nan)

    T = up(truth[real] + noise * rng.standard_normal(real.size))
    mask &= np.isfinite(T)
    S: float | np.ndarray = 35.0
    if sal_noise is not None:
        S = up(34.5 + 2e-3 * (z[real] - z[0]) + sal_noise * rng.standard_normal(real.size))
    return P, T, S, mask, truth + noise * rng.standard_normal(n), truth


class TestProvenance:
    """A mask, not `sample_independence`, says a series is interpolated."""

    def test_a_real_sensor_carries_no_mask_in_perturb(self):
        from odas_tpw.perturb.pipeline import _measured_mask

        pf = _PF(np.arange(8.0), channels={"JAC_T": np.zeros(8)})
        assert _measured_mask(pf, "JAC_T", 8) is None  # no hotel merge at all
        pf.hotel_measured = {"sci_T": np.ones(8, dtype=bool)}
        assert _measured_mask(pf, "JAC_T", 8) is None  # the instrument's own channel
        assert _measured_mask(pf, "sci_T", 8).all()
        assert _measured_mask(pf, "sci_T", 9) is None  # not on this grid

    def test_float32_storage_does_not_make_an_interpolated_series_a_sensor(self):
        # Per-profile files hold float32: the rounding gives an interpolated
        # series sample noise enough to pass the statistic, and an error
        # computed from it as from a sensor is far too small.
        P, T, S, mask, _, _ = _cast(sal_noise=2e-4)
        T32 = T.astype(np.float32).astype(np.float64)
        S32 = np.asarray(S).astype(np.float32).astype(np.float64)
        ok = np.isfinite(T32)
        assert mx.sample_independence(S32[ok]) is None  # the statistic is fooled
        fooled = mx.profile_stratification_full(P, T32, S32, sort="none")
        marked = mx.profile_stratification_full(
            P, T32, S32, sort="none", T_measured=mask, S_measured=mask
        )
        exact = mx.profile_stratification_full(
            P, T, S, sort="none", T_measured=mask, S_measured=mask
        )
        assert marked.se_basis and marked.N2_se_note == "" == marked.dTdz_se_note
        np.testing.assert_allclose(marked.N2_se, exact.N2_se, rtol=0.05)
        np.testing.assert_allclose(marked.dTdz_se, exact.dTdz_se, rtol=0.05)
        assert fooled.N2_se_note.startswith("temperature:")  # T is still refused ...
        Treal = _cast(sal_noise=2e-4)[4]
        # ... but beside a real temperature the fooled salinity gives an N2_se
        # from rounding noise, several times too small.
        fooled = mx.profile_stratification_full(P[ok], Treal[ok], S32[ok], sort="none")
        marked = mx.profile_stratification_full(
            P[ok], Treal[ok], S32[ok], sort="none", S_measured=mask[ok]
        )
        assert fooled.N2_se_note == "" and marked.se_basis.startswith(mx.SALINITY_BASIS)
        assert np.nanmedian(marked.N2_se) > 2 * np.nanmedian(fooled.N2_se)


    def test_salinity_marks_off_the_temperatures_are_not_intersected(self):
        # ct_align shifts a merged conductivity by whole samples: its real
        # samples then coincide with none of the temperature's. Intersecting
        # the masks left N2_se NaN in every window, under a basis that said
        # nothing of it.
        P, T, S, mask, _, _ = _cast(sal_noise=2e-3)
        moved = np.zeros_like(mask)
        moved[11:] = mask[:-11]
        assert not (mask & moved).any()
        same = mx.profile_stratification_full(P, T, S, T_measured=mask, S_measured=mask)
        off = mx.profile_stratification_full(P, T, S, T_measured=mask, S_measured=moved)
        ok = np.isfinite(off.N2)
        assert off.N2_se_note == "" and np.isfinite(off.N2_se[ok]).all()
        np.testing.assert_array_equal(off.dTdz_se, same.dTdz_se)
        t_only = mx.profile_stratification_full(P, T, 35.0, T_measured=mask)
        assert np.all(off.N2_se[ok] >= 0.999 * t_only.N2_se[ok])  # the larger of the two
        np.testing.assert_allclose(off.N2_se[ok], same.N2_se[ok], rtol=0.5)
        # Marks that leave no window with an error say so.
        none = np.zeros_like(mask)
        none[np.flatnonzero(mask)[::9]] = True
        res = mx.profile_stratification_full(P, T, S, T_measured=mask, S_measured=none)
        assert res.N2_se_note.startswith(f"salinity: {mx.MARKED_NOTE}, but no window")
        assert not np.isfinite(res.N2_se).any() and np.isfinite(res.dTdz_se).any()

    def test_a_real_temperature_with_an_interpolated_salinity(self):
        # LOW (a): `salinity: hotel` beside a real JAC_T. dTdz_se is the
        # sensor's own; N2_se comes from the salinity's real samples.
        P, _, S, mask, T, _ = _cast(sal_noise=2e-3)
        ok = np.isfinite(np.asarray(S))
        P, T, S, mask = P[ok], T[ok], np.asarray(S)[ok], mask[ok]
        plain = mx.profile_stratification_full(P, T, S)
        assert plain.N2_se_note.startswith("salinity: no measurable")
        assert not np.isfinite(plain.N2_se).any() and np.isfinite(plain.dTdz_se).any()
        res = mx.profile_stratification_full(P, T, S, S_measured=mask)
        for name in ("N2", "dTdz", "dTdz_se"):  # the real sensor's are untouched
            np.testing.assert_array_equal(getattr(res, name), getattr(plain, name), name)
        assert res.N2_se_note == "" == res.dTdz_se_note
        assert res.se_basis.startswith(mx.SALINITY_BASIS)
        assert np.isfinite(res.N2_se[np.isfinite(res.N2)]).all()
        # 2e-3 of salinity noise at 1 Hz dominates: beta * 2e-3 * g * sqrt(sum w^2) / dz
        t = np.arange(P.size) / 64.0
        win = np.arange(10.0, 100.0, 8.0)
        wres = mx.sorted_stratification(win, 4.0, t, P, T, S, S_measured=mask)
        assert wres.se_basis.startswith(mx.SALINITY_BASIS) and np.isfinite(wres.N2_se).all()
        # A fixed salinity has no samples to mark.
        fixed = mx.profile_stratification_full(P, T, 35.0, S_measured=mask)
        assert fixed.se_basis == "" and np.isfinite(fixed.N2_se).any()


class TestRealSampleErrors:
    def test_without_a_mask_the_errors_stay_void(self):
        P, T, S, _, _, _ = _cast()
        res = mx.profile_stratification_full(P, T, S)
        assert res.dTdz_se_note.startswith("temperature: no measurable")
        assert res.se_basis == ""
        assert not np.isfinite(res.dTdz_se).any() and not np.isfinite(res.N2_se).any()

    @pytest.mark.parametrize("sort,resolution", [
        ("temperature", "sample"), ("none", "noise"), ("density", "noise"),
        # 5 mK between real samples against 1 mK of noise: nothing to average
        ("temperature", "noise"),
    ])
    def test_with_the_mask_the_values_are_unchanged_and_the_errors_stand(self, sort, resolution):
        P, T, S, mask, _, _ = _cast()
        void = mx.profile_stratification_full(P, T, S, sort=sort, resolution=resolution)
        res = mx.profile_stratification_full(
            P, T, S, sort=sort, resolution=resolution, T_measured=mask
        )
        ok_n = int(np.isfinite(res.dTdz).sum())
        for name in ("target_P", "N2", "dTdz", "dTdz_T", "dTdz_rho"):
            np.testing.assert_array_equal(getattr(res, name), getattr(void, name), err_msg=name)
        assert res.N2_se_note == "" and res.dTdz_se_note == ""
        assert res.se_basis.startswith("interpolated reference: standard errors propagated")
        assert f"0 of {ok_n} windows hold fewer than 2 real samples" in res.se_basis
        assert res.se_short == (0, ok_n)
        ok = np.isfinite(res.dTdz)
        assert np.isfinite(res.dTdz_se[ok]).all()
        assert np.isfinite(res.N2_se[np.isfinite(res.N2)]).all()
        assert not np.isfinite(res.dTdz_se[~ok]).any()

    def test_window_function_takes_the_mask_too(self):
        P, T, S, mask, _, _ = _cast()
        t = np.arange(P.size) / 64.0
        win = np.arange(5.0, 110.0, 4.0)
        void = mx.sorted_stratification(win, 2.0, t, P, T, S)
        res = mx.sorted_stratification(win, 2.0, t, P, T, S, T_measured=mask)
        np.testing.assert_array_equal(res.dTdz, void.dTdz)
        np.testing.assert_array_equal(res.N2, void.N2)
        assert void.dTdz_se_note and not np.isfinite(void.dTdz_se).any()
        assert res.dTdz_se_note == "" == res.N2_se_note and res.se_basis
        assert np.isfinite(res.dTdz_se).all() and np.isfinite(res.N2_se).all()

    def test_a_mask_of_the_wrong_length_is_an_error(self):
        P, T, S, mask, _, _ = _cast()
        with pytest.raises(ValueError, match="T_measured has shape"):
            mx.profile_stratification_full(P, T, S, T_measured=mask[:-1])

    def test_too_few_real_samples_keeps_a_void_note_that_says_so(self):
        P, T, S, mask, _, _ = _cast()
        few = np.zeros_like(mask)
        few[np.flatnonzero(mask)[:6]] = True
        res = mx.profile_stratification_full(P, T, S, T_measured=few)
        assert res.se_basis == ""
        assert res.dTdz_se_note.startswith(f"temperature: {mx.MARKED_NOTE}, but its 6 real")
        assert "6 real sample(s) in the cast are too few" in res.dTdz_se_note
        assert res.N2_se_note.endswith("(ten are needed)")
        assert not np.isfinite(res.dTdz_se).any() and not np.isfinite(res.N2_se).any()

    def test_refused_salinity_needs_its_own_mask(self):
        P, T, S, mask, _, _ = _cast(sal_noise=2e-3)
        assert mx.sample_independence(S) is not None
        res = mx.profile_stratification_full(P, T, S, T_measured=mask)
        assert res.dTdz_se_note == "" and res.se_basis
        assert np.isfinite(res.dTdz_se).any()
        assert res.N2_se_note.startswith("salinity: no measurable")
        assert "S_measured" in res.N2_se_note
        assert not np.isfinite(res.N2_se).any()
        both = mx.profile_stratification_full(P, T, S, T_measured=mask, S_measured=mask)
        assert both.N2_se_note == "" and np.isfinite(both.N2_se).any()
        np.testing.assert_array_equal(both.dTdz_se, res.dTdz_se)

    def test_salinity_noise_raises_the_n2_error(self):
        P, T, S, mask, _, _ = _cast(sal_noise=5e-3)
        fixed = mx.profile_stratification_full(P, T, 35.0, T_measured=mask)
        noisy = mx.profile_stratification_full(P, T, S, T_measured=mask, S_measured=mask)
        assert np.nanmedian(noisy.N2_se) > 3 * np.nanmedian(fixed.N2_se)

    def test_a_window_without_two_real_samples_has_no_error(self):
        # Real samples 6 s apart at 0.05 m/s: 0.3 m. A window past the last
        # real sample is held at it (extrapolated): no gradient, no error.
        n = 64 * 200
        t = np.arange(n) / 64.0
        P = 50.0 + 0.05 * t
        real = np.arange(0, n // 2, 64)
        y = 18.0 - 0.02 * (P[real] - 50.0) + 1e-3 * np.random.default_rng(1).standard_normal(
            real.size
        )
        T = np.interp(t, t[real], y)  # edge-held over the second half
        mask = np.zeros(n, dtype=bool)
        mask[real] = True
        res = mx.profile_stratification_full(P, T, 35.0, sort="none", T_measured=mask)
        held = res.target_P > P[real[-1]] + 1.2
        assert held.any() and np.isfinite(res.dTdz[held]).all()
        assert not np.isfinite(res.dTdz_se[held]).any()
        assert np.isfinite(res.dTdz_se[res.target_P < P[real[-1]] - 1.2]).all()


class TestFormula:
    """`_real_sample_errors` against hand-computed and brute-force values."""

    STEP = 100

    def _setup(self, values, n_real=14):
        n = self.STEP * (n_real - 1) + 1
        sample = np.arange(n)
        z = 100.0 + 0.004 * sample  # 0.4 m between real samples
        P = gsw.p_from_z(-z, 0.0)
        real = np.arange(0, n, self.STEP)
        rng = np.random.default_rng(8)
        y = 10.0 - 0.01 * (z[real] - z[0]) + 1e-3 * rng.standard_normal(n_real)
        y[: len(values)] = values
        CT = np.interp(sample, real, y)
        SA = np.full(n, 35.0)
        mask = np.zeros(n, dtype=bool)
        mask[real] = True
        return sample, z, P, SA, CT, mask, real, y

    @pytest.fixture(autouse=True)
    def _no_minimum(self, monkeypatch):
        # The hand-checkable cases have two or three real samples; the guard
        # that refuses such windows is tested on its own below.
        monkeypatch.setattr(mx, "SE_MIN_REAL_SAMPLES", 0)

    def _run(self, idx, values=(), order=None):
        sample, z, P, SA, CT, mask, real, y = self._setup(values)
        order = np.arange(idx.size) if order is None else order  # the measured order
        n2, dt, basis, why, short = mx._real_sample_errors(
            [(0, idx, order)], 1, sample, z, P, SA, CT, 0.0, mask, mask
        )
        assert why == "" and basis and short == (0, 1)
        sigma = mx._noise_sigma(y)
        return float(n2[0]), float(dt[0]), sigma, (sample, z, P, SA, CT, real, y)

    def test_two_real_samples_is_a_two_point_difference(self):
        # A window strictly between real samples 3 and 4: every value in it is
        # on their line, so its slope is (y4 - y3) / D whatever the window.
        idx = np.arange(320, 381)
        n2_se, dtdz_se, sigma, (_, z, P, _, CT, real, _) = self._run(idx)
        D = z[real[4]] - z[real[3]]
        assert dtdz_se == pytest.approx(np.sqrt(2.0) * sigma / D, rel=1e-9)
        # N2: g * s_b * sqrt(2) / D, with s_b = alpha * sigma (fixed salinity).
        pm = float(np.mean(P[idx]))
        alpha = float(gsw.alpha(35.0, float(np.mean(CT[idx])), pm))
        expect = float(gsw.grav(0.0, pm)) * alpha * sigma * np.sqrt(2.0) / D
        assert n2_se == pytest.approx(expect, rel=1e-6)

    def test_three_real_samples_evenly_spaced(self):
        # A window centered on real sample 4, reaching h <= D to either side.
        # The middle sample's tent is symmetric and drops out of the slope; the
        # outer two enter as (y5 - y3) / (2 D) whatever h is (the integral of
        # z * z/D over [0, h], over that of z^2 over [-h, h]):
        # se = s * sqrt(2) / (2 D), the three-point centered difference.
        vals = [10.0, 9.996, 9.992, 9.988, 9.984, 9.980]  # on a line: no misfit
        for idx in (np.arange(300, 501), np.arange(340, 461)):
            _, dtdz_se, sigma, (_, z, _, _, _, real, _) = self._run(idx, vals)
            D = z[real[4]] - z[real[3]]
            assert dtdz_se == pytest.approx(sigma / (np.sqrt(2.0) * D), rel=2e-3)

    def test_a_window_off_center_is_not_a_line_through_its_bracket(self):
        # One and a half intervals, from real sample 3 to midway between 4 and
        # 5: the bracket is samples 3, 4, 5, but sample 5 enters only through
        # half an interval. A line fitted to the three samples would claim
        # s / (sqrt(2) D); the window's own slope is less certain than that.
        vals = [10.0, 9.996, 9.992, 9.988, 9.984, 9.980]
        _, dtdz_se, sigma, (_, z, _, _, _, real, _) = self._run(np.arange(300, 451), vals)
        D = z[real[4]] - z[real[3]]
        assert dtdz_se > 1.25 * sigma / (np.sqrt(2.0) * D)

    def test_misfit_of_the_bracket_raises_the_scatter(self):
        idx = np.arange(300, 501)
        on_line = [10.0, 9.996, 9.992, 9.988, 9.984, 9.980]
        kinked = [10.0, 9.996, 9.992, 9.988, 10.034, 9.980]  # real sample 4 is 50 mK off
        _, a, sigma, _ = self._run(idx, on_line)
        _, b, sigma_b, (_, z, _, _, _, real, y) = self._run(idx, kinked)
        br = real[3:6]
        zc = z[br] - z[br].mean()
        resid = y[3:6] - y[3:6].mean() - (zc @ (y[3:6] - y[3:6].mean())) / (zc @ zc) * zc
        s = np.sqrt(resid @ resid / 1.0)  # three samples, one degree of freedom
        assert s > 10 * sigma_b
        assert b / a == pytest.approx(s / sigma, rel=1e-6)

    def test_weights_match_a_brute_force_perturbation(self):
        # The estimator is linear in the real samples: perturb each, re-interpolate,
        # refit, and the derivatives are the weights.
        idx = np.arange(130, 720)  # ragged ends, six-and-a-bit intervals
        _, dtdz_se, _, (sample, z, _, _, _, real, y) = self._run(idx)
        slope = lambda v: np.polyfit(z[idx], np.interp(sample, real, v)[idx], 1)[0]  # noqa: E731
        w = np.array([slope(y + np.eye(y.size)[j]) - slope(y) for j in range(y.size)])
        used = np.flatnonzero(np.abs(w) > 1e-12)
        np.testing.assert_array_equal(used, np.arange(1, 9))  # the bracket
        zb, yb = z[real[used]], y[used]
        zc = zb - zb.mean()
        resid = yb - yb.mean() - (zc @ (yb - yb.mean())) / (zc @ zc) * zc
        s = max(mx._noise_sigma(y), np.sqrt(resid @ resid / (used.size - 2)))
        assert dtdz_se == pytest.approx(s * np.sqrt(w @ w), rel=1e-6)

    def test_interp_weights_edges(self):
        real = np.array([10, 20, 30])
        at = np.array([5, 10, 15, 30, 35])
        w = mx._interp_weights(np.ones(5), at, real)
        # held before the first and after the last; half and half in between
        np.testing.assert_allclose(w, [2.5, 0.5, 2.0])


class TestMinimumRealSamples:
    """Fewer than SE_MIN_REAL_SAMPLES real samples inside a window: no error."""

    def test_constant(self):
        assert mx.SE_MIN_REAL_SAMPLES == 2

    def _cast(self, step, w=0.25):
        # 2-dbar windows last 2 / w seconds: 8 s at 0.25 m/s.
        return _cast(grad=0.05, step=step, w=w, seconds=600)

    def test_one_inside_is_refused_and_counted(self):
        P, T, S, mask, _, _ = self._cast(64 * 9)  # a real sample every 9 s: 0-1 inside
        res = mx.profile_stratification_full(P, T, S, T_measured=mask)
        n = int(np.isfinite(res.dTdz).sum())
        assert n > 20
        assert not np.isfinite(res.dTdz_se).any() and not np.isfinite(res.N2_se).any()
        assert res.se_basis == "" and res.se_short == (n, n)
        assert res.dTdz_se_note.startswith(f"temperature: {mx.MARKED_NOTE}, but none of its")
        assert f"none of its {n} window(s) holds 2 of its real samples" in res.dTdz_se_note

    def test_two_inside_stands(self):
        P, T, S, mask, _, _ = self._cast(64 * 5)  # every 5 s: 1-2 inside
        res = mx.profile_stratification_full(P, T, S, T_measured=mask)
        ok = np.isfinite(res.dTdz)
        inside = np.array([mask[np.abs(P - p) <= 1.0].sum() for p in res.target_P])
        assert set(inside[ok]) == {1, 2}  # the guard is exercised at its edge
        np.testing.assert_array_equal(np.isfinite(res.dTdz_se), ok & (inside >= 2))
        short = int((ok & (inside < 2)).sum())
        assert res.se_short == (short, int(ok.sum()))
        assert f"{short} of {int(ok.sum())} windows hold fewer than 2 real samples" in res.se_basis

    def test_time_windows_too(self):
        t_win = np.arange(10.0, 580.0, 4.0)
        P, T, S, mask, _, _ = self._cast(64 * 2)  # 0.5 Hz: two or three in 4 s
        t = np.arange(P.size) / 64.0
        half_hz = mx.sorted_stratification(t_win, 2.0, t, P, T, S, T_measured=mask)
        assert np.isfinite(half_hz.dTdz_se).all() and half_hz.se_short == (0, t_win.size)
        P, T, S, mask, _, _ = self._cast(64 * 5)  # 0.2 Hz: none or one in 4 s
        fifth_hz = mx.sorted_stratification(t_win, 2.0, t, P, T, S, T_measured=mask)
        assert not np.isfinite(fifth_hz.dTdz_se).any() and fifth_hz.se_basis == ""
        assert fifth_hz.se_short[0] == fifth_hz.se_short[1] > 0
        ten = mx.sorted_stratification(t_win, 5.0, t, P, T, S, T_measured=mask)  # 10-s windows
        assert np.isfinite(ten.dTdz_se[np.isfinite(ten.dTdz)]).all()


class TestRealSampleSortKey:
    """The noise-resolved sort of an interpolated series, counted in real samples."""

    def _arrays(self, values, step=64):
        n_real = len(values)
        n = step * (n_real - 1) + 1
        sample = np.arange(n)
        real = np.arange(0, n, step)
        P = 100.0 + 0.5 * sample / step  # 0.5 dbar between real samples
        z = -gsw.z_from_p(P, 0.0)
        T = np.interp(sample, real, values)
        return sample, real, P, z, T

    def test_key_is_the_running_mean_of_the_real_samples_interpolated(self):
        vals = np.array([10.0, 9.99, 10.01, 9.97, 9.99, 9.95, 9.97, 9.93, 9.95, 9.91, 9.93])
        sample, real, P, z, T = self._arrays(vals)
        dz = float(z[real[1]] - z[real[0]])
        c1 = -0.016
        # m_raw = (2 sigma / (|c1| dz))^(2/3) = 2.0 -> m = 3 with this sigma
        sigma = 0.5 * abs(c1) * dz * 2.0**1.5
        idx = np.arange(real[2], real[8] + 1)  # seven real samples inside: two lengths fit
        d, key = mx._real_key(-1, c1, sigma, 35.0, T, P, z, sample, idx, real, real[2:9])
        assert d == -1
        ct = gsw.CT_from_t(np.full(vals.size, 35.0), vals, P[real])
        smooth = ct.copy()
        smooth[1:-1] = (ct[:-2] + ct[1:-1] + ct[2:]) / 3.0
        smooth[0], smooth[-1] = (ct[0] + ct[1]) / 2.0, (ct[-2] + ct[-1]) / 2.0
        np.testing.assert_allclose(key, np.interp(sample[idx], real, smooth), rtol=0, atol=1e-12)
        # The zig-zag is gone from the key: it falls all the way down.
        assert np.all(np.diff(key) < 0) and not np.all(np.diff(T[idx]) <= 0)

    def test_when_it_falls_back(self):
        vals = 10.0 - 0.01 * np.arange(11.0)
        sample, real, P, z, T = self._arrays(vals)
        dz = float(z[real[1]] - z[real[0]])
        idx = np.arange(real[2], real[8] + 1)
        args = (35.0, T, P, z, sample, idx, real, real[2:9])
        unit = abs(-0.02) * dz / 2.0  # the sigma at which m_raw is 1
        assert mx._real_key(-1, -0.02, 0.9 * unit, *args) == (-1, None)  # resolved: plain sort
        assert mx._real_key(-1, -0.02, float("nan"), *args) == (-1, None)  # no scatter known
        # m = 5 of seven real samples: fewer than two lengths, keep the measured order
        assert mx._real_key(-1, -0.02, unit * 4.5**1.5, *args) == (0, None)
        assert mx._real_key(-1, -0.02, unit * 20.0**1.5, *args) == (0, None)
        # fewer than two real samples inside
        assert mx._real_key(-1, -0.02, unit, 35.0, T, P, z, sample, idx, real, real[4:5]) == (
            0, None)

    def test_noise_is_no_longer_sorted_into_the_gradient(self):
        # 3e-4 K/m with 0.5 mK at 1 Hz and 0.1 m/s: 0.03 mK between real samples.
        bias = {}
        for label, kw in (("sample", {"resolution": "sample"}), ("noise", {}),
                          ("none", {"sort": "none"})):
            z = []
            for seed in range(8):
                P, T, S, mask, _, truth = _cast(seed=seed, grad=3e-4, noise=5e-4, w=0.1,
                                               seconds=400)
                res = mx.profile_stratification_full(P, T, S, T_measured=mask, **kw)
                ref = mx.profile_stratification_full(P, truth, S, sort="none")
                ok = np.isfinite(res.dTdz_se)
                z.extend((res.dTdz[ok] - ref.dTdz[ok]) / res.dTdz_se[ok])
            bias[label] = float(np.mean(z))
        assert bias["sample"] < -1.0  # sorted noise: |dT/dz| inflated
        assert abs(bias["noise"]) < 0.3 and abs(bias["none"]) < 0.3

    def test_sample_resolution_is_the_plain_sort_bit_for_bit(self):
        P, T, S, mask, _, _ = _cast(grad=3e-4, noise=5e-4, w=0.1, seconds=400, sal_noise=2e-3)
        t = np.arange(P.size) / 64.0
        win = np.arange(20.0, 380.0, 10.0)
        for fn, args in ((mx.profile_stratification_full, (P, T, S)),
                         (mx.sorted_stratification, (win, 10.0, t, P, T, S))):
            old = fn(*args, resolution="sample")
            new = fn(*args, resolution="sample", T_measured=mask, S_measured=mask)
            for name in ("N2", "dTdz", "dTdz_T", "dTdz_rho"):
                np.testing.assert_array_equal(getattr(new, name), getattr(old, name), name)
            # ... and under the default the key changes them, here, where it matters
            key = fn(*args, T_measured=mask, S_measured=mask)
            assert not np.array_equal(key.dTdz, old.dTdz, equal_nan=True)
            # without the mask the default still falls back to the plain sort
            np.testing.assert_array_equal(fn(*args).dTdz, old.dTdz)

    def test_error_follows_the_order_used(self):
        # Reverse a window's order: the slope's weights on the real samples
        # change sign with the positions the parcels are put in.
        f = TestFormula()
        idx = np.arange(130, 720)
        sample, z, P, SA, CT, mask, _, _ = f._setup(())
        run = lambda order: mx._real_sample_errors(  # noqa: E731
            [(0, idx, order)], 1, sample, z, P, SA, CT, 0.0, mask, mask)[1][0]
        asc = np.arange(idx.size)
        assert run(asc[::-1]) == pytest.approx(run(asc), rel=1e-9)  # mirror image
        shuffled = np.random.default_rng(0).permutation(idx.size)
        assert run(shuffled) < 0.2 * run(asc)  # a scrambled window has no slope to err on


class TestHonest:
    """A small Monte Carlo: the error matches the scatter of the estimate."""

    @pytest.mark.parametrize("sort", ["none", "temperature"])
    @pytest.mark.parametrize("step,w", [(64, 0.25), (128, 0.15), (320, 0.1)])
    def test_z_scores_have_unit_spread(self, step, w, sort):
        zs: list[float] = []
        n2z: list[float] = []
        for seed in range(12):
            P, T, S, mask, _, truth = _cast(seed=seed, grad=0.02, step=step, w=w, seconds=240)
            res = mx.profile_stratification_full(P, T, S, sort=sort, T_measured=mask)
            ref = mx.profile_stratification_full(P, truth, S, sort="none")
            ok = np.isfinite(res.dTdz_se)
            zs.extend((res.dTdz[ok] - ref.dTdz[ok]) / res.dTdz_se[ok])
            ok = np.isfinite(res.N2_se)
            n2z.extend((res.N2[ok] - ref.N2[ok]) / res.N2_se[ok])
        sd = float(np.std(zs))
        assert len(zs) > 250
        assert 0.75 < sd < 1.25, sd
        assert abs(float(np.mean(zs))) < 0.3
        assert 0.75 < float(np.std(n2z)) < 1.3, float(np.std(n2z))

    @pytest.mark.parametrize("sort", ["none", "temperature"])
    @pytest.mark.parametrize("step,half", [(64, 2.0), (128, 2.0), (128, 4.0)])
    def test_time_windows(self, step, half, sort):
        # The chi/diss product: 4-s windows on a 1 Hz and a 0.5 Hz reference
        # (four, and two or three, real samples inside), and 8-s windows.
        zs: list[float] = []
        for seed in range(12):
            P, T, S, mask, _, truth = _cast(seed=seed, grad=0.02, step=step, w=0.3, seconds=240)
            t = np.arange(P.size) / 64.0
            win = np.arange(6.0, 232.0, 2.0 * half)
            res = mx.sorted_stratification(win, half, t, P, T, S, sort=sort, T_measured=mask)
            ref = mx.sorted_stratification(win, half, t, P, truth, S, sort="none")
            ok = np.isfinite(res.dTdz_se)
            assert ok.all()
            zs.extend((res.dTdz[ok] - ref.dTdz[ok]) / res.dTdz_se[ok])
        assert len(zs) > 300
        assert 0.7 < float(np.std(zs)) < 1.25, float(np.std(zs))
        assert abs(float(np.mean(zs))) < 0.3


# ---------------------------------------------------------------------------
# perturb
# ---------------------------------------------------------------------------


def _hotel_nc(path, *, mark=("JAC_T",), seconds=60, grad=0.03, hotel_c=False, units=None,
              hotel_t=True, float32=False):
    """A profile whose JAC_T (and JAC_C) is a 1 Hz record interpolated to 64 Hz."""
    from odas_tpw.rsi.profile import HOTEL_MEASURED_ATTR

    rng = np.random.default_rng(11)
    n = 64 * seconds
    t = np.arange(n) / 64.0
    P = 100.0 + 0.3 * t
    z = -gsw.z_from_p(P, 0.0)
    real = np.arange(0, n, 64)
    T0 = 18.0 - grad * (z - z[0])
    S0 = 36.0 - 0.0037 * (z - z[0])

    def hotel(x, noise):
        return np.interp(t, t[real], x[real] + noise * rng.standard_normal(real.size))

    T = hotel(T0, 5e-4) if hotel_t else T0 + 5e-4 * rng.standard_normal(n)
    C0 = gsw.C_from_SP(S0, T0, P)
    C = hotel(C0, 3e-4) if hotel_c else C0 + 5.5e-3 * rng.standard_normal(n)
    ds = xr.Dataset({
        "P": ("time_slow", P),
        "JAC_T": ("time_slow", T),
        "JAC_C": ("time_slow", C),
    }, attrs={"fs_fast": 512.0, "fs_slow": 64.0})
    ds["t_slow"] = xr.DataArray(
        t, dims=["time_slow"], attrs={"units": units} if units else {}
    )
    for name in mark:
        ds[name].attrs[HOTEL_MEASURED_ATTR] = real.astype(np.int32)
    enc = {v: {"dtype": "float32"} for v in ("JAC_T", "JAC_C")} if float32 else None
    ds.to_netcdf(path, encoding=enc)
    return t


class TestWindowProduct:
    WIN = np.arange(4.0, 56.0, 2.0)

    def _run(self, tmp_path, **nc_kw):
        from odas_tpw.perturb.pipeline import (
            _window_se_specs,
            _window_strat_extra,
            _window_stratification_for_profile,
        )

        prof = tmp_path / "p.nc"
        _hotel_nc(prof, **nc_kw)
        diag: dict = {}
        out = _window_stratification_for_profile(
            prof, self.WIN, 2.0, "JAC_T", "JAC_C", "p.nc", diag=diag
        )
        return out, diag, _window_strat_extra(diag, "temperature"), _window_se_specs(
            diag, "temperature"
        )

    def test_unmarked_hotel_temperature_is_still_void(self, tmp_path):
        _, diag, _, specs = self._run(tmp_path, mark=())
        assert diag["dTdz_se_void"].startswith("temperature: no measurable")
        assert diag["N2_se_basis"] == "" == diag["dTdz_se_basis"]
        assert "se_basis" not in specs["dTdz_se"][1] and "se_void" in specs["dTdz_se"][1]
        assert not np.isfinite(diag["dTdz_se"]).any()

    def test_marked_hotel_temperature_gets_errors_and_a_basis(self, tmp_path, caplog):
        from odas_tpw.perturb.pipeline import (
            _stratification_notices,
            _StratNotices,
            _window_strat_notice,
        )

        (_, dTdz, _), diag, (n2x, dx), specs = self._run(tmp_path)
        assert diag["N2_se_void"] == "" == diag["dTdz_se_void"]
        assert np.isfinite(diag["dTdz_se"]).all() and np.isfinite(diag["N2_se"]).all()
        assert "se_void" not in n2x and "se_void" not in dx
        for name in ("N2_se", "dTdz_se"):
            attrs = specs[name][1]
            assert attrs["se_basis"].startswith("interpolated reference"), name
            assert "se_void" not in attrs
        np.testing.assert_allclose(np.median(dTdz), -0.03, rtol=0.05)
        assert np.median(np.abs(dTdz) / diag["dTdz_se"]) > 3
        notices = _StratNotices()
        with caplog.at_level(logging.INFO, logger="odas_tpw.perturb.pipeline"):
            recs = [_window_strat_notice(diag, "f.p", "temperature", notices) for _ in range(4)]
        hits = [r for r in caplog.records if "stratification standard errors" in r.getMessage()]
        assert len(hits) == 1 and hits[0].levelno == logging.INFO
        assert "are NaN" not in caplog.text
        assert all("se_void" not in r and r["se_basis"] for r in recs)
        text = "\n".join(_stratification_notices({"f.p": {"windows": recs}}))
        assert "no standard errors" not in text
        assert "propagated from its real samples" in text and "too small where" in text
        assert "upper bound" not in text  # nothing here may read as "conservative"
        assert "diss/chi windows of a hotel reference" not in text  # none short
        assert all(r["se_short"] == (0, len(dTdz)) for r in recs)
        assert f"0 of {len(dTdz)} windows hold fewer than 2" in hits[0].getMessage()
        short = [{**r, "se_short": (3, 10)} for r in recs[:2]]
        text = "\n".join(_stratification_notices({"f.p": {"windows": short}}))
        assert "6 of 20 diss/chi windows of a hotel reference hold fewer than 2" in text

    def test_derived_salinity_needs_both_masks(self, tmp_path):
        # Conductivity interpolated too, but only the temperature marked.
        _, diag, _, specs = self._run(tmp_path, hotel_c=True)
        assert diag["dTdz_se_void"] == "" and np.isfinite(diag["dTdz_se"]).all()
        # The salinity derived from it is real where the temperature is (the
        # one mask there is): N2_se is propagated, on the temperature's marks.
        assert diag["N2_se_void"] == "" and np.isfinite(diag["N2_se"]).all()
        t_only = diag["N2_se"].copy()
        assert specs["N2_se"][1]["se_basis"].startswith("interpolated reference")
        _, diag, _, specs = self._run(tmp_path, hotel_c=True, mark=("JAC_T", "JAC_C"))
        assert diag["N2_se_void"] == "" and np.isfinite(diag["N2_se"]).all()
        assert specs["N2_se"][1]["se_basis"]
        np.testing.assert_array_equal(diag["N2_se"], t_only)  # the same samples
        # An interpolated conductivity beside a real temperature: its marks alone.
        _, diag, _, specs = self._run(tmp_path, hotel_c=True, hotel_t=False, mark=("JAC_C",))
        assert diag["N2_se_void"] == "" == diag["dTdz_se_void"]
        assert np.isfinite(diag["N2_se"]).all() and np.isfinite(diag["dTdz_se"]).all()
        assert specs["N2_se"][1]["se_basis"].startswith(mx.SALINITY_BASIS)
        assert "se_basis" not in specs["dTdz_se"][1]  # the real sensor's own error

    def test_float32_profile_file_does_not_hide_an_interpolated_salinity(self, tmp_path):
        # M1: stored as float32, the derived SP passes sample_independence;
        # the marks, not the statistic, decide.
        _, diag, _, _ = self._run(tmp_path, hotel_c=True, mark=("JAC_T", "JAC_C"))
        _, diag32, _, specs = self._run(
            tmp_path, hotel_c=True, mark=("JAC_T", "JAC_C"), float32=True
        )
        assert specs["N2_se"][1]["se_basis"].startswith("interpolated reference")
        np.testing.assert_allclose(diag32["N2_se"], diag["N2_se"], rtol=0.1)

    def test_fp07_gradient_keeps_its_own_error_and_no_basis(self, tmp_path):
        from odas_tpw.perturb.pipeline import (
            _window_se_specs,
            _window_stratification_for_profile,
        )

        prof = tmp_path / "p.nc"
        t = _hotel_nc(prof)
        with xr.open_dataset(prof) as ds:
            ds = ds.load()
        rng = np.random.default_rng(2)
        for i, name in enumerate(("T1", "T2")):
            ds[name] = xr.Variable(
                "time_slow",
                ds["JAC_T"].values + 3.0 + i + 1e-4 * rng.standard_normal(t.size),
                attrs={"sensor_type": "therm"},
            )
        ds.to_netcdf(tmp_path / "q.nc")
        diag: dict = {}
        _window_stratification_for_profile(
            tmp_path / "q.nc", self.WIN, 2.0, "JAC_T", "JAC_C", "q.nc", diag=diag,
            dTdz_source="fp07",
        )
        specs = _window_se_specs(diag, "temperature")
        assert diag["dTdz_se_basis"] == "" and "se_basis" not in specs["dTdz_se"][1]
        assert specs["N2_se"][1]["se_basis"]

    def test_k_t_survives_the_default_significance(self, tmp_path):
        from odas_tpw.perturb.pipeline import _add_mixing_quantities

        def run(**nc_kw):
            prof = tmp_path / "p.nc"
            units = "seconds since 2025-01-16T01:57:58"
            _hotel_nc(prof, units=units, **nc_kw)
            chi_ds = xr.Dataset(
                {"chiMean": (["time"], np.full(self.WIN.size, 1e-8))},
                coords={"t": ("time", self.WIN, {"units": units})},
                attrs={"diss_length": 2048, "fs_fast": 512.0},
            )
            diss_ds = xr.Dataset(
                {"epsilonMean": (["time"], np.full(self.WIN.size, 1e-9))},
                coords={"t": ("time", self.WIN, {"units": units})},
            )
            return _add_mixing_quantities(chi_ds, diss_ds, prof, file_label="t")

        void = run(mark=())
        assert not np.isfinite(void["K_T"].values).any()  # the stopgap this replaces
        out = run()
        assert np.isfinite(out["K_T"].values).all()
        np.testing.assert_allclose(out["K_T"].values, 1e-8 / (2 * out["dTdz"].values ** 2))
        assert out["dTdz_se"].attrs["se_basis"] and "se_void" not in out["dTdz_se"].attrs
        # A gradient the real samples cannot tell from zero still fails the gate.
        weak = run(grad=1e-4)
        assert np.isfinite(weak["dTdz_se"].values).all()
        assert np.mean(np.isfinite(weak["K_T"].values)) < 0.2


class TestProfileProduct:
    def _pf(self, hotel_salinity=False):
        from unittest.mock import MagicMock

        rng = np.random.default_rng(5)
        n = 64 * 150
        t = np.arange(n) / 64.0
        P = 150.0 + 0.3 * t
        z = -gsw.z_from_p(P, 0.0)
        real = np.arange(0, n, 64)
        T0 = 18.0 - 0.07 * (z - z[0])
        S0 = 36.0 - 0.0037 * (z - z[0])
        T = np.interp(t, t[real], T0[real] + 5e-4 * rng.standard_normal(real.size))
        mask = np.zeros(n, dtype=bool)
        mask[real] = True
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T}
        pf.hotel_measured = {"JAC_T": mask}
        if hotel_salinity:
            S = np.interp(t, t[real], S0[real] + 1e-3 * rng.standard_normal(real.size))
            S[640:700] = np.nan  # refilled by the pipeline: not real
            pf.channels["salinity"] = S
            pf.hotel_measured["salinity"] = mask & np.isfinite(S)
        pf.channel_info = {}
        pf.is_fast = lambda name: False
        pf.t_slow, pf.fs_slow = t, 64.0
        return pf, n

    def test_marked_reference_gets_errors_and_a_basis(self, caplog):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = self._pf()
        with caplog.at_level(logging.INFO, logger="odas_tpw.perturb.pipeline"):
            out = _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0}, {}, "f.p")
        assert "se_void" not in out and out["se_basis"].startswith("interpolated reference")
        assert "are NaN" not in caplog.text
        assert "f.p: stratification standard errors: interpolated reference" in caplog.text
        for name in ("N2_se", "dTdz_se"):
            assert pf.channel_info[name]["se_basis"] == out["se_basis"], name
            assert "se_void" not in pf.channel_info[name]
            assert np.isfinite(pf.channels[name]).any()
        for name in ("N2", "dTdz"):
            assert "se_void" not in pf.channel_info[name]
            assert "se_basis" not in pf.channel_info[name]
        assert np.nanmedian(np.abs(pf.channels["dTdz"]) / pf.channels["dTdz_se"]) > 3

    def test_without_the_mask_it_is_void_as_before(self):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = self._pf()
        pf.hotel_measured = {}
        out = _inject_slow_stratification(pf, [(0, n - 1)], {"window": 2.0}, {}, "f.p")
        assert out["se_void"].startswith("N2_se and dTdz_se are NaN (temperature: ")
        assert "se_basis" not in out and "se_basis" not in pf.channel_info["dTdz_se"]

    def test_hotel_salinity_uses_its_own_mask(self):
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n = self._pf(hotel_salinity=True)
        cfg = {"window": 2.0, "salinity": "hotel"}
        out = _inject_slow_stratification(pf, [(0, n - 1)], cfg, {}, "f.p")
        assert "se_void" not in out and out["se_basis"]
        assert np.isfinite(pf.channels["N2_se"]).any()
        # Its real samples unknown: N2_se is void, dTdz_se still stands.
        pf, n = self._pf(hotel_salinity=True)
        del pf.hotel_measured["salinity"]
        out = _inject_slow_stratification(pf, [(0, n - 1)], cfg, {}, "f.p")
        assert out["se_void"].startswith("N2_se is NaN (salinity: ")
        assert "se_basis" not in pf.channel_info["N2_se"]
        assert pf.channel_info["dTdz_se"]["se_basis"]
        assert np.isfinite(pf.channels["dTdz_se"]).any()


class TestProfileProductCasts:
    """Several casts in one file: errors per sample, void and basis per file."""

    def _pf(self, real_b, seconds_b=60.0, w_b=0.6):
        from unittest.mock import MagicMock

        rng = np.random.default_rng(5)
        na, nb = 64 * 200, int(64 * seconds_b)
        t = np.arange(na + nb) / 64.0
        P = np.concatenate([20.0 + 0.2 * t[:na], 20.0 + w_b * (t[na:] - t[na])])
        z = -gsw.z_from_p(P, 0.0)
        real = np.concatenate([np.arange(10, na, 64), na + np.asarray(real_b, dtype=int)])
        T = np.interp(
            np.arange(t.size), real, 18.0 - 0.02 * z[real] + 1e-3 * rng.standard_normal(real.size)
        )
        mask = np.zeros(t.size, dtype=bool)
        mask[real] = True
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T}
        pf.hotel_measured = {"JAC_T": mask}
        pf.channel_info = {}
        pf.is_fast = lambda name: False
        pf.t_slow, pf.fs_slow = t, 64.0
        return pf, na, t.size

    def test_interp_se_gives_no_error_a_window_does_not_have(self):
        from odas_tpw.perturb.pipeline import _interp_se

        tp = np.arange(10.0, 20.0)
        val = np.linspace(1.0, 2.0, 10)
        se = np.full(10, 0.1)
        se[[3, 4, 9]] = np.nan
        P = np.arange(9.0, 21.0, 0.25)
        out = _interp_se(P, tp, val, se)
        ok = np.isfinite(out)
        # Held before the first window; none from 12 (exclusive) to 15, nor
        # past 18, where a window without an error is one of the two (or the
        # end window) the value is taken from.
        np.testing.assert_array_equal(ok, (P <= 12.0) | ((P >= 15.0) & (P <= 18.0)))
        np.testing.assert_allclose(out[ok], 0.1)
        val[5] = np.nan  # a window without a value is not interpolated through
        assert np.isfinite(_interp_se(P, tp, val, se)[(P >= 16.0) & (P <= 18.0)]).all()
        assert not np.isfinite(_interp_se(P, tp, val, np.full(10, np.nan))).any()
        assert not np.isfinite(_interp_se(P, tp[:1], val[:1], se[:1])).any()

    def test_samples_of_short_windows_have_no_error(self):
        # H2: the second cast crosses 2 dbar in 1.3 s: one real sample a
        # window at most, so none of its samples has an error.
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, na, n = self._pf(np.arange(20, 64 * 40, 64), seconds_b=40.0, w_b=1.5)
        out = _inject_slow_stratification(pf, [(0, na - 1), (na, n - 1)], {"window": 2.0}, {}, "f")
        for name in ("dTdz_se", "N2_se"):
            se = pf.channels[name]
            assert np.isfinite(se[:na]).mean() > 0.95, name
            assert not np.isfinite(se[na:]).any(), name
        assert np.isfinite(pf.channels["dTdz"][na:]).mean() > 0.95  # the values stand
        assert "se_void" not in out and " in 2 of 2 profiles" in out["se_basis"]

    @pytest.mark.parametrize("first", ["long", "short"])
    def test_one_void_cast_does_not_void_the_file(self, first, caplog):
        # H3: the second cast holds six real samples: too few for a scatter.
        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, na, n = self._pf(np.arange(20, 64 * 60, 640))
        casts = [(0, na - 1), (na, n - 1)]
        if first == "short":
            casts.reverse()
        with caplog.at_level(logging.INFO, logger="odas_tpw.perturb.pipeline"):
            out = _inject_slow_stratification(pf, casts, {"window": 2.0}, {}, "f.p")
        assert "se_void" not in out
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        for name in ("N2_se", "dTdz_se"):
            info = pf.channel_info[name]
            assert "se_void" not in info
            assert " in 1 of 2 profiles" in info["se_basis"]
            assert "1 of 2 profiles have no standard error (temperature: " in info["se_basis"]
            assert "6 real sample(s)" in info["se_basis"]
            assert np.isfinite(pf.channels[name][:na]).mean() > 0.95
            assert not np.isfinite(pf.channels[name][na:]).any()

    def test_every_cast_void_is_a_void_file_and_says_why(self, caplog):
        # M4: the WARNING says the series is marked and too sparse, not that
        # the sort ordered raw samples.
        from odas_tpw.perturb.pipeline import _inject_slow_stratification, _stratification_notices

        pf, na, n = self._pf(np.arange(20, 64 * 60, 640))
        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            out = _inject_slow_stratification(pf, [(na, n - 1)], {"window": 2.0}, {}, "f.p")
        assert mx.MARKED_NOTE in out["se_void"] and "se_basis" not in out
        assert "real samples are too few" in caplog.text
        assert "ordered the raw samples" not in caplog.text
        text = "\n".join(_stratification_notices({"f.p": {"profile": out}}))
        assert "too few real samples" in text
        # ... and an unmarked one still says the sort had nothing to resolve.
        caplog.clear()
        pf.hotel_measured = {}
        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            _inject_slow_stratification(pf, [(na, n - 1)], {"window": 2.0}, {}, "f.p")
        assert "ordered the raw samples" in caplog.text


class TestPooledBasis:
    """`se_basis` / `se_void` of a product that pools profiles (binning, combo)."""

    ONE = (
        "interpolated reference: standard errors propagated from its 60 real samples "
        "(median 6 set each window's values), per-sample scatter {s} mK (sensor noise plus "
        "structure at the real samples' spacing); {k} of {w} windows hold fewer than 2 real "
        "samples and have none"
    )

    def test_one_profile_keeps_its_text(self):
        one = self.ONE.format(s=1.2, k=1, w=20)
        assert mx.pool_se_basis([one], [""]) == (one, "")
        assert mx.pool_se_basis([""], ["temperature: x"]) == ("", "temperature: x")
        assert mx.pool_se_basis([""], [""]) == ("", "")

    def test_counts_are_summed_and_the_scatter_is_a_range(self):
        a, b = self.ONE.format(s=1.2, k=1, w=20), self.ONE.format(s=0.8, k=4, w=30)
        basis, void = mx.pool_se_basis([a, b], ["", ""])
        assert void == ""
        assert " in 2 of 2 profiles, per-sample scatter 0.8 to 1.2 mK" in basis
        assert "; 5 of 50 windows hold fewer than 2 real samples" in basis
        assert "60 real samples" not in basis  # not one profile's counts

    def test_mixed_says_how_many_are_void_and_pools_again(self):
        a = self.ONE.format(s=1.2, k=1, w=20)
        basis, void = mx.pool_se_basis([a, "", a], ["", "temperature: too few", ""])
        assert void == "" and " in 2 of 3 profiles" in basis
        assert basis.endswith("; 1 of 3 profiles have no standard error (temperature: too few)")
        # A combo pools binned files, whose texts are already pooled.
        again, void = mx.pool_se_basis([basis, a, ""], ["", "", "temperature: too few"])
        assert void == "" and " in 3 of 5 profiles" in again
        assert "; 3 of 60 windows hold" in again
        assert again.endswith("; 2 of 5 profiles have no standard error (temperature: too few)")

    def test_void_only_when_every_profile_is(self):
        basis, void = mx.pool_se_basis(["", ""], ["temperature: a", "temperature: b"])
        assert basis == "" and void == "temperature: a (all 2 profiles)"
        basis, void = mx.pool_se_basis(["", ""], [void, "temperature: b"])
        assert void == "temperature: a (all 3 profiles)"
        # Real sensors beside a refused one: the product is not void.
        basis, void = mx.pool_se_basis(["", ""], ["", "temperature: b"])
        assert void == "" and basis.startswith("standard errors stand in 1 of 2 profiles")

    def test_binning_pools_the_attributes(self):
        from odas_tpw.perturb.binning import pool_se_attrs

        a = self.ONE.format(s=1.2, k=1, w=20)
        attrs = {"se_basis": a, "stratification": "x"}
        pool_se_attrs(attrs, [{"se_basis": a}, {"se_void": "temperature: too few"}])
        assert " in 1 of 2 profiles" in attrs["se_basis"] and "se_void" not in attrs
        attrs = {"se_void": "temperature: a"}
        pool_se_attrs(attrs, [{"se_void": "temperature: a"}, {"se_basis": a}, {"se_basis": a}])
        assert "se_void" not in attrs and " in 2 of 3 profiles" in attrs["se_basis"]
        plain = {"stratification": "x"}
        pool_se_attrs(plain, [{}, {}])
        assert plain == {"stratification": "x"}


def test_shift_mask_moves_marks_as_ct_align_moves_data():
    from odas_tpw.perturb.pipeline import _shift_mask
    from odas_tpw.processing.ct_align import shift_edge_hold

    x = np.arange(10.0)
    mask = np.zeros(10, dtype=bool)
    mask[[0, 4, 9]] = True
    for shift, kept in ((0, [0.0, 4.0, 9.0]), (3, [0.0, 4.0]), (-3, [4.0, 9.0]), (12, [])):
        moved = _shift_mask(mask, shift)
        # A marked sample still holds the value it marked; held copies are unmarked.
        if abs(shift) < 10:
            np.testing.assert_array_equal(shift_edge_hold(x, shift)[moved], kept)
        assert moved.sum() == len(kept)
    np.testing.assert_array_equal(np.flatnonzero(_shift_mask(mask, 3)), [3, 7])
    np.testing.assert_array_equal(np.flatnonzero(_shift_mask(mask, -3)), [1, 6])


@pytest.mark.skipif(not MR_FIXTURE.exists(), reason="real-MR fixture not present")
def test_profile_file_holds_profile_local_indices(tmp_path):
    """M5: a profile that does not start at sample 0 (file-global indices would differ)."""
    from odas_tpw.rsi import PFile
    from odas_tpw.rsi.profile import HOTEL_MEASURED_ATTR, extract_profiles

    pf = PFile(MR_FIXTURE)
    tr = np.arange(0.37, pf.t_slow[-1], 1.0)
    hd = HotelData(time=tr, channels={"sci_T": 10.0 - 0.01 * tr}, time_is_relative=True)
    merge_hotel_into_pfile(hd, pf, {"max_gap": "unlimited", "fast_channels": []})
    mask = pf.hotel_measured["sci_T"]
    s, e = 1000, 5000
    assert s % 64 != 0 and mask[:s].any()
    path = extract_profiles(pf, tmp_path, profiles=[(s, e)])[0]
    with xr.open_dataset(path, decode_times=False) as prof:
        idx = np.atleast_1d(prof["sci_T"].attrs[HOTEL_MEASURED_ATTR])
        np.testing.assert_array_equal(idx, np.flatnonzero(mask[s : e + 1]))
        assert idx.max() < prof.sizes["time_slow"]
        # Each marked sample sits within half a slow sample of a source time.
        t_loc = prof["t_slow"].values[idx] - prof["t_slow"].values[0] + pf.t_slow[s]
        assert np.max(np.abs(t_loc[:, None] - tr[None, :]).min(axis=1)) <= 0.5 / 64 + 1e-9


@pytest.mark.skipif(not MR_FIXTURE.exists(), reason="real-MR fixture not present")
def test_perturb_end_to_end_on_a_glider_file(tmp_path):
    """A MicroRider climb with a 1 Hz CTD merged as a hotel file, default significance."""
    import pandas as pd

    from odas_tpw.perturb import pipeline as pl
    from odas_tpw.rsi import PFile
    from odas_tpw.rsi.profile import HOTEL_MEASURED_ATTR

    pf = PFile(MR_FIXTURE)
    t0 = pf.start_time.timestamp()
    P = np.asarray(pf.channels["P"], dtype=float)
    rng = np.random.default_rng(0)
    tr = np.arange(-20.0, pf.t_slow[-1] + 20.0, 1.0) + 0.37
    Pr = np.interp(tr, pf.t_slow, P)
    # Warm above cold: 0.05 K/m, 0.3 mK and 3e-4 mS/cm of sensor noise.
    Tr = 8.0 + 0.05 * (480.0 - Pr)
    Sr = 34.6 - 2e-3 * (480.0 - Pr)
    Cr = gsw.C_from_SP(Sr, Tr, Pr)
    hotel = tmp_path / "hotel.csv"
    pd.DataFrame({
        "time": t0 + tr,
        "ctd_temp": Tr + 3e-4 * rng.standard_normal(tr.size),
        "sci_water_cond": Cr + 3e-4 * rng.standard_normal(tr.size),
    }).to_csv(hotel, index=False)
    raw = tmp_path / "MR"
    raw.mkdir()
    (raw / MR_FIXTURE.name).write_bytes(MR_FIXTURE.read_bytes())
    out = tmp_path / "out"
    result = pl.run_pipeline({
        "files": {"p_file_root": str(tmp_path), "output_root": str(out), "trim": False,
                  "merge": False},
        "hotel": {
            "enable": True, "file": str(hotel), "time_column": "time", "time_format": "epoch",
            "max_gap": 30.0, "fast_channels": [],
            "channels": {
                "ctd_temp": {"name": "sci_water_temp", "units": "degree_Celsius",
                             "fast": False},
                "sci_water_cond": {"units": "mS/cm", "fast": False},
            },
        },
        "speed": {"method": "em"},
        "profiles": {"direction": "up", "P_min": 5.0, "W_min": 0.05, "min_duration": 60.0},
        "fp07": {"calibrate": False},
        # ct.align at its default (true): the conductivity's marks move with it.
        "ct": {"T_name": "sci_water_temp", "C_name": "sci_water_cond"},
        "ctd": {"enable": False}, "bottom": {"enable": False}, "top_trim": {"enable": False},
        "chi": {"enable": True}, "parallel": {"jobs": 1},
    }, p_files=[raw / MR_FIXTURE.name])
    assert result.ok
    text = "\n".join(result.notices)
    assert "no standard errors" not in text
    assert "propagated from its real samples" in text

    prof_path = next((out / "profiles_00").glob("*_prof001.nc"))
    with xr.open_dataset(prof_path, decode_times=False) as prof:
        idx = np.atleast_1d(prof["sci_water_temp"].attrs[HOTEL_MEASURED_ATTR])
        # One real sample a second, at profile-local slow indices.
        assert np.all(np.abs(np.diff(idx) - 64) <= 1)
        idx_c = np.atleast_1d(prof["sci_water_cond"].attrs[HOTEL_MEASURED_ATTR])
        # The aligned conductivity keeps its marks, moved by the applied lag.
        assert np.all(np.abs(np.diff(idx_c) - 64) <= 1) and abs(idx_c.size - idx.size) <= 1
        assert np.all(np.abs(idx_c[:5] - idx[:5] - (idx_c[0] - idx[0])) <= 1)
        assert HOTEL_MEASURED_ATTR not in prof["P"].attrs
        for name in ("N2_se", "dTdz_se"):
            assert prof[name].attrs["se_basis"].startswith("interpolated reference")
            assert "se_void" not in prof[name].attrs
            assert np.isfinite(prof[name].values).any()
    chi_path = next((out / "chi_00").glob("*_prof001.nc"))
    with xr.open_dataset(chi_path, decode_times=False) as chi:
        for name in ("N2_se", "dTdz_se"):
            assert chi[name].attrs["se_basis"].startswith("interpolated reference"), name
            assert "se_void" not in chi[name].attrs
            assert np.isfinite(chi[name].values).all()
        # The window and the profile products agree on what N2_se rests on
        # (the file holds float32, which fooled the statistic into a sensor's
        # error, several times smaller, in the windows only).
        with xr.open_dataset(prof_path, decode_times=False) as prof:
            p_se = np.interp(chi["P_mean"].values, prof["P"].values[::-1],
                             prof["N2_se"].values[::-1])
        ratio = np.nanmedian(chi["N2_se"].values / p_se)
        assert 0.3 < ratio < 3.0, ratio
        dTdz, se = chi["dTdz"].values, chi["dTdz_se"].values
        np.testing.assert_allclose(np.median(dTdz), -0.05, rtol=0.05)
        assert np.all(np.abs(dTdz) > 3 * se)
        # K_T wherever chi itself is usable: the gate no longer removes it.
        usable = np.isfinite(chi["chiMean"].values)
        if "chiQCFallback" in chi:
            usable &= ~chi["chiQCFallback"].values.astype(bool)
        assert usable.sum() > 5
        assert np.isfinite(chi["K_T"].values[usable]).all()
        assert chi["K_T"].attrs["significance"] == 3.0
    with xr.open_dataset(out / "chi_combo_00" / "combo.nc", decode_times=False) as combo:
        assert combo["dTdz_se"].attrs["se_basis"].startswith("interpolated reference")
        assert "se_void" not in combo["dTdz_se"].attrs
