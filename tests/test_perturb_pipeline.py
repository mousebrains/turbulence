# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Tests for perturb.pipeline — orchestration and stage runners."""

import logging
import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from odas_tpw.perturb.pipeline import (
    _hotel_salinity_var,
    _inject_seawater_properties,
    _normalize_config_salinity,
    _normalize_salinity_setting,
    _profile_channel_salinity,
    _profile_practical_salinity,
    _resolve_salinity_cfg,
    _scrub_salinity,
    _setup_output_dirs,
    _upstream_for,
    process_file,
    run_merge,
    run_pipeline,
    run_trim,
)


def _make_p_file(
    path: Path,
    *,
    endian: str = "<",
    n_data_records: int = 5,
    record_size: int = 256,
    file_number: int = 1,
    config_content: str = "default_config",
):
    """Create a synthetic .p file with valid header structure."""
    from odas_tpw.rsi.p_file import _H, HEADER_BYTES, HEADER_WORDS

    endian_flag = 1 if endian == "<" else 2
    config_bytes = config_content.encode("ascii")
    # Pad config to fill first record after header
    config_padded = config_bytes + b"\x00" * (record_size - HEADER_BYTES - len(config_bytes))

    header = [0] * HEADER_WORDS
    header[_H["endian"]] = endian_flag
    header[_H["record_size"]] = record_size
    header[_H["file_number"]] = file_number
    header[_H["n_rows"]] = 8
    header[_H["fast_cols"]] = 8
    header[_H["slow_cols"]] = 2

    fmt = f"{endian}{HEADER_WORDS}H"
    header_bytes = struct.pack(fmt, *header)

    with open(path, "wb") as f:
        # Record 0: header + config
        f.write(header_bytes)
        f.write(config_padded)
        # Data records
        for i in range(n_data_records):
            rec_header = struct.pack(fmt, *header)
            data = b"\x00" * (record_size - HEADER_BYTES)
            f.write(rec_header + data)


class TestProfilePracticalSalinity:
    """chi.salinity='measured' resolves to TEOS-10 salinity from C/T/P."""

    def test_derives_salinity_from_ctp(self, tmp_path):
        import gsw
        import xarray as xr

        P = np.array([1.0, 5.0, 10.0])
        T = np.array([20.0, 19.5, 19.0])
        C = np.array([45.0, 44.8, 44.5])
        path = tmp_path / "prof.nc"
        xr.Dataset(
            {
                "P": ("time_slow", P),
                "JAC_T": ("time_slow", T),
                "JAC_C": ("time_slow", C),
            }
        ).to_netcdf(path)

        sal = _profile_practical_salinity(path, "JAC_T", "JAC_C")
        np.testing.assert_allclose(sal, gsw.SP_from_C(C, T, P))

    def test_returns_none_when_conductivity_missing(self, tmp_path):
        import xarray as xr

        path = tmp_path / "prof_noC.nc"
        xr.Dataset(
            {
                "P": ("time_slow", np.array([1.0, 2.0])),
                "JAC_T": ("time_slow", np.array([20.0, 19.0])),
            }
        ).to_netcdf(path)

        assert _profile_practical_salinity(path, "JAC_T", "JAC_C") is None


class TestHotelSalinityResolution:
    """salinity: 'hotel'[:<var>] reads a hotel-injected salinity channel."""

    @pytest.mark.parametrize(
        "value,expected",
        [
            (None, None),
            (34.5, None),
            ("measured", None),
            ("hotel", "salinity"),
            ("hotel:SP", "SP"),
            ("HOTEL:S ", "S"),
            ("hotel:", "salinity"),  # empty var -> default
            ("bogus", None),
        ],
    )
    def test_hotel_salinity_var_parser(self, value, expected):
        assert _hotel_salinity_var(value) == expected

    def test_profile_channel_salinity_reads_variable(self, tmp_path):
        import xarray as xr

        S = np.array([32.1, 32.3, 32.5])
        path = tmp_path / "prof.nc"
        xr.Dataset({"salinity": ("time_slow", S)}).to_netcdf(path)
        np.testing.assert_allclose(_profile_channel_salinity(path, "salinity"), S)

    def test_profile_channel_salinity_missing_returns_none(self, tmp_path):
        import xarray as xr

        path = tmp_path / "prof.nc"
        xr.Dataset({"P": ("time_slow", np.array([1.0, 2.0]))}).to_netcdf(path)
        assert _profile_channel_salinity(path, "salinity") is None

    def _prof_with(self, tmp_path, **vars_):
        import xarray as xr

        ds = xr.Dataset({k: ("time_slow", np.asarray(v)) for k, v in vars_.items()})
        path = tmp_path / "prof.nc"
        ds.to_netcdf(path)
        return path

    def test_resolve_passthrough_number_and_none(self, tmp_path):
        path = self._prof_with(tmp_path, P=[1.0, 2.0])
        assert _resolve_salinity_cfg(None, path, "JAC_T", "JAC_C", "chi") is None
        assert _resolve_salinity_cfg(34.0, path, "JAC_T", "JAC_C", "chi") == 34.0

    def test_resolve_measured_from_ctp(self, tmp_path):
        import gsw

        P = np.array([1.0, 5.0, 10.0])
        T = np.array([20.0, 19.5, 19.0])
        C = np.array([45.0, 44.8, 44.5])
        path = self._prof_with(tmp_path, P=P, JAC_T=T, JAC_C=C)
        out = _resolve_salinity_cfg("measured", path, "JAC_T", "JAC_C", "chi")
        np.testing.assert_allclose(out, gsw.SP_from_C(C, T, P))

    def test_resolve_hotel_channel(self, tmp_path):
        S = np.array([32.0, 32.2, 32.4])
        path = self._prof_with(tmp_path, salinity=S, SP=S + 1.0)
        np.testing.assert_allclose(
            _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "chi"), S
        )
        # renamed variable via hotel:<var>
        np.testing.assert_allclose(
            _resolve_salinity_cfg("hotel:SP", path, "JAC_T", "JAC_C", "chi"), S + 1.0
        )

    def test_resolve_hotel_missing_warns_and_falls_back(self, tmp_path, caplog):
        path = self._prof_with(tmp_path, P=[1.0, 2.0])
        with caplog.at_level(logging.WARNING):
            out = _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "chi")
        assert out is None
        assert "using fixed 35 PSU" in caplog.text

    def test_resolve_unknown_string_raises(self, tmp_path):
        path = self._prof_with(tmp_path, P=[1.0, 2.0])
        with pytest.raises(ValueError, match="not recognised"):
            _resolve_salinity_cfg("saltiness", path, "JAC_T", "JAC_C", "chi")

    def test_resolve_scrubs_partial_nan_by_interpolation(self, tmp_path, caplog):
        # Non-finite samples (e.g. hotel:<var> pointing at a derived variable
        # with bad-conductivity NaNs) must be interp-filled, not left to NaN
        # out the viscosity for those windows — and never median-filled, which
        # would step the salinity at each fill boundary (spurious N2 on the
        # stratification path, which shares this scrub).
        import xarray as xr

        # Values chosen so interp and the (retired) median differ at EVERY
        # asserted index: median of {32.0, 32.8, 32.2} is 32.2, while interp
        # gives 32.4 and 32.5.
        S = np.array([32.0, np.nan, 32.8, np.nan, 32.2])
        path = tmp_path / "prof.nc"
        ds = xr.Dataset({"t_slow": ("time_slow", np.arange(5.0)), "salinity": ("time_slow", S)})
        ds.to_netcdf(path)
        with caplog.at_level(logging.WARNING):
            out = _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "chi")
        assert np.isfinite(out).all()
        assert out[1] == pytest.approx(0.5 * (32.0 + 32.8))  # interp between neighbors
        assert out[3] == pytest.approx(0.5 * (32.8 + 32.2))
        assert "non-finite" in caplog.text
        assert "interpolation" in caplog.text

    def test_resolve_scrub_holds_nearest_finite_at_edges(self, tmp_path, caplog):
        # Leading/trailing non-finite samples hold the nearest finite value
        # (matching the slow->fast speed regrid), not an extrapolation.
        import xarray as xr

        S = np.array([np.nan, 32.0, 32.4, np.nan])
        path = tmp_path / "prof.nc"
        ds = xr.Dataset({"t_slow": ("time_slow", np.arange(4.0)), "salinity": ("time_slow", S)})
        ds.to_netcdf(path)
        with caplog.at_level(logging.WARNING):
            out = _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "chi")
        assert out[0] == pytest.approx(32.0)
        assert out[3] == pytest.approx(32.4)

    def test_resolve_all_nan_falls_back_to_none(self, tmp_path, caplog):
        import xarray as xr

        S = np.full(4, np.nan)
        path = tmp_path / "prof.nc"
        ds = xr.Dataset({"t_slow": ("time_slow", np.arange(4.0)), "salinity": ("time_slow", S)})
        ds.to_netcdf(path)
        with caplog.at_level(logging.WARNING):
            out = _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "chi")
        assert out is None  # -> fixed 35 PSU downstream
        assert "non-finite" in caplog.text

    def test_resolve_single_finite_sample_falls_back_to_none(self, tmp_path, caplog):
        # A single finite sample would constant-fill the whole profile (and
        # beat a fully valid conductivity channel); treat it like
        # all-non-finite — the hotel merge's _interp_one uses the same
        # <2-finite convention.
        import xarray as xr

        S = np.array([np.nan, 32.0, np.nan, np.nan])
        path = tmp_path / "prof.nc"
        ds = xr.Dataset({"t_slow": ("time_slow", np.arange(4.0)), "salinity": ("time_slow", S)})
        ds.to_netcdf(path)
        with caplog.at_level(logging.WARNING):
            out = _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "chi")
        assert out is None  # -> fixed 35 PSU downstream
        assert "single finite sample" in caplog.text

    def test_profile_channel_salinity_rejects_wrong_length(self, tmp_path, caplog):
        # A variable matching the hotel name but on neither the slow nor fast
        # grid must be ignored (else prepare_profiles raises and drops the file).
        import xarray as xr

        path = tmp_path / "prof.nc"
        xr.Dataset(
            {
                "t_slow": ("time_slow", np.arange(10.0)),
                "t_fast": ("time_fast", np.arange(80.0)),
                "salinity": ("odd", np.arange(3.0)),  # length 3: neither grid
            }
        ).to_netcdf(path)
        with caplog.at_level(logging.WARNING):
            assert _profile_channel_salinity(path, "salinity") is None
        assert "matching neither" in caplog.text

    def test_scrub_salinity_scalar_and_none_passthrough(self):
        assert _scrub_salinity(None, "chi", "x") is None
        assert _scrub_salinity(34.0, "chi", "x") == 34.0  # 0-d passes through

    def test_scrub_salinity_finite_array_returned_unchanged(self):
        # Fully finite input passes through as-is (same object for float64),
        # keeping behavior bit-identical when no scrubbing is needed.
        arr = np.array([32.0, 32.2, 32.4])
        assert _scrub_salinity(arr, "chi", "x") is arr

    @pytest.mark.parametrize(
        "value,expected",
        [
            (None, None),
            (34, 34.0),
            (34.5, 34.5),
            ("34.5", 34.5),  # numeric string parsed
            ("measured", "measured"),
            ("hotel", "hotel"),
            ("hotel:SP", "hotel:SP"),
        ],
    )
    def test_normalize_salinity_setting_accepts(self, value, expected):
        assert _normalize_salinity_setting(value, "epsilon") == expected

    @pytest.mark.parametrize("bad", [True, False, "measued", "saltiness", "hotle"])
    def test_normalize_salinity_setting_rejects(self, bad):
        with pytest.raises(ValueError):
            _normalize_salinity_setting(bad, "epsilon")

    def test_normalize_config_warns_on_viscosity_n2_mismatch(self, caplog):
        # epsilon uses hotel S but stratification is unset -> N2 would use 35 PSU.
        config = {"epsilon": {"salinity": "hotel"}, "chi": {}, "stratification": {}}
        with caplog.at_level(logging.WARNING):
            _normalize_config_salinity(config)
        assert "stratification.salinity is unset" in caplog.text
        # normalized in place
        assert config["epsilon"]["salinity"] == "hotel"

    def test_normalize_config_no_warn_when_consistent(self, caplog):
        config = {"epsilon": {"salinity": "hotel"}, "stratification": {"salinity": "hotel"}}
        with caplog.at_level(logging.WARNING):
            _normalize_config_salinity(config)
        assert "stratification.salinity is unset" not in caplog.text

    def test_normalize_config_rejects_bad_value(self):
        with pytest.raises(ValueError):
            _normalize_config_salinity({"chi": {"salinity": "typo"}})


class TestComputeSlowStratification:
    """Per-cast sorted N2/dTdz on the slow grid, fed to profile + CTD products."""

    def test_aligns_with_slow_grid_and_stable(self):
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P  # stable
        C = np.full(n, 45.0)
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "JAC_C": C}
        pf.is_fast = lambda name: False  # JAC_C is a slow channel

        N2, dTdz, sal_note = _compute_slow_stratification(pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0)
        assert N2.shape == (n,) and dTdz.shape == (n,)
        assert np.isfinite(N2).any() and np.isfinite(dTdz).any()
        assert np.all(N2[np.isfinite(N2)] > 0)  # stable column
        assert "TEOS-10" in sal_note  # conductivity-derived salinity, truthfully noted
        # Outside the (single, full-span) cast nothing is masked here, but a
        # short cast yields all-NaN for that cast rather than raising.
        N2b, _, _ = _compute_slow_stratification(pf, [(0, 2)], "JAC_T", "JAC_C", 2.0)
        assert np.all(np.isnan(N2b[0:3]))

    def test_returns_none_without_pressure(self):
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        pf = MagicMock()
        pf.channels = {"JAC_T": np.zeros(10)}
        pf.is_fast = lambda name: False
        N2, dTdz, sal_note = _compute_slow_stratification(pf, [(0, 9)], "JAC_T", "JAC_C", 2.0)
        assert N2 is None and dTdz is None and sal_note is None

    def test_hotel_salinity_overrides_conductivity(self):
        """sal_source='hotel' uses the injected salinity channel, changing N2."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        C = np.full(n, 45.0)
        # A salinity that increases with depth adds stratification beyond T alone.
        S_hotel = 31.0 + 0.05 * P
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "JAC_C": C, "salinity": S_hotel}
        pf.is_fast = lambda name: False

        N2_cond, _, note_cond = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0
        )
        N2_hotel, _, note_hotel = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, "hotel"
        )
        # Both finite, but the hotel-salinity N2 differs from the C-derived one.
        m = np.isfinite(N2_cond) & np.isfinite(N2_hotel)
        assert m.any()
        assert not np.allclose(N2_cond[m], N2_hotel[m])
        # Fully finite hotel channel: the note claims exactly that, with no
        # fill annotation (case (c): behavior and note unchanged).
        assert note_hotel == "salinity from hotel channel 'salinity'"
        assert "TEOS-10" in note_cond

    def test_fixed_number_salinity_changes_n2(self):
        """A numeric sal_source is applied, not ignored: N2 differs from the
        no-salinity (temperature-only) result and from a different fixed value."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 300
        P = np.linspace(1.0, 40.0, n)
        T = 20.0 - 0.1 * P
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T}  # no conductivity at all
        pf.is_fast = lambda name: False

        N2_30, _, note_30 = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, 30.0
        )
        N2_35, _, _ = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, 35.0
        )
        m = np.isfinite(N2_30)
        assert m.any()
        # Absolute-salinity anomaly shifts density -> a fixed S=30 must move N2
        # off the S=35 result, proving the number branch is actually applied.
        assert not np.allclose(N2_30[m], N2_35[m])
        assert note_30 == "fixed 30 PSU"

    def test_hotel_partial_nan_interp_filled_no_n2_spike(self):
        """Case (a): a gap in the hotel salinity is interp-filled — N2 stays
        finite through the gap, does not spike above the true-profile maximum
        at the fill boundaries (N2 is first-order in dS/dz, so a constant fill
        would step S there), and the note counts the filled samples."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        S_true = 31.0 + 0.05 * P  # linear in P: interp fill reproduces it
        S_gap = S_true.copy()
        S_gap[150:250] = np.nan
        pf_true = MagicMock()
        pf_true.channels = {"P": P, "JAC_T": T, "salinity": S_true}
        pf_true.is_fast = lambda name: False
        pf_gap = MagicMock()
        pf_gap.channels = {"P": P, "JAC_T": T, "salinity": S_gap}
        pf_gap.is_fast = lambda name: False

        N2_true, _, _ = _compute_slow_stratification(
            pf_true, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, "hotel"
        )
        N2_gap, _, note = _compute_slow_stratification(
            pf_gap, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, "hotel"
        )
        finite_true = np.isfinite(N2_true)
        assert finite_true.any()
        # Finite everywhere the true profile is finite (the gap is bridged) ...
        assert np.isfinite(N2_gap[finite_true]).all()
        # ... with no spurious spike above the true-profile maximum.
        assert np.nanmax(N2_gap) <= np.nanmax(N2_true) * 1.05
        np.testing.assert_allclose(
            N2_gap[finite_true], N2_true[finite_true], rtol=1e-6
        )
        assert "salinity from hotel channel 'salinity'" in note
        assert "per-cast scrub: 100/400 non-finite salinity samples interpolated" in note

    def test_two_cast_boundary_gap_scrubbed_per_cast(self):
        """A NaN gap straddling a cast boundary must be filled PER CAST
        (edge-hold within each cast), never by index-space interpolation
        across the inter-cast span — that would blend cast-1's deep salinity
        toward cast-2's shallow salinity, fabricating a wrong-sign within-cast
        dS/dz and collapsing N2 in the cast-1 tail."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n_cast, n_gap = 390, 20
        P1 = np.linspace(1.0, 50.0, n_cast)
        P = np.concatenate([P1, np.linspace(50.0, 1.0, n_gap), P1])
        T = 20.0 - 0.1 * P
        S_true = 31.0 + 0.05 * P
        casts = [(0, n_cast - 1), (n_cast + n_gap, len(P) - 1)]

        # Gap straddling the boundary: cast-1 tail + inter-cast + cast-2 head.
        S_gap = S_true.copy()
        S_gap[300:501] = np.nan

        # What a correct per-cast fill produces: the non-finite samples are all
        # leading/trailing within their own cast, so each cast holds the
        # nearest finite value of ITS OWN cast (no cross-boundary blending).
        S_held = S_true.copy()
        S_held[300:410] = S_true[299]  # cast-1 tail (inter-cast span unused)
        S_held[410:501] = S_true[501]  # cast-2 head

        def run(S):
            pf = MagicMock()
            pf.channels = {"P": P, "JAC_T": T, "salinity": S}
            pf.is_fast = lambda name: False
            return _compute_slow_stratification(pf, casts, "JAC_T", "JAC_C", 2.0, "hotel")

        N2_true, _, _ = run(S_true)
        N2_gap, _, note = run(S_gap)
        N2_held, _, _ = run(S_held)

        # Exactly per-cast semantics: the gap run equals the manually-held run.
        np.testing.assert_allclose(N2_gap, N2_held, equal_nan=True)
        # No wrong-sign dS/dz / N2 collapse in the cast-1 tail: with the held
        # (constant) salinity and cooling-downward T the tail stays stably
        # stratified (N2 > 0), just closer to temperature-only than the truth.
        tail = slice(310, 385)
        m = np.isfinite(N2_true[tail]) & np.isfinite(N2_gap[tail])
        assert m.any()
        assert np.all(N2_gap[tail][m] > 0)
        assert "per-cast scrub" in note
        assert "edge samples held at the nearest finite value" in note
        assert "N2 approaches temperature-only where held" in note

    def test_cast_with_too_few_finite_hotel_samples_falls_back(self):
        """A cast whose hotel salinity slice has <2 finite samples falls back
        to conductivity for THAT cast (recorded in the note) instead of being
        constant-filled from a single sample or silently dropped."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n_cast, n_gap = 390, 20
        P1 = np.linspace(1.0, 50.0, n_cast)
        P = np.concatenate([P1, np.linspace(50.0, 1.0, n_gap), P1])
        T = 20.0 - 0.1 * P
        C = np.full(len(P), 45.0)
        S = 31.0 + 0.05 * P
        S[n_cast + n_gap :] = np.nan  # cast 2 entirely non-finite
        casts = [(0, n_cast - 1), (n_cast + n_gap, len(P) - 1)]
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "JAC_C": C, "salinity": S}
        pf.is_fast = lambda name: False

        N2, _, note = _compute_slow_stratification(pf, casts, "JAC_T", "JAC_C", 2.0, "hotel")
        pf_cond = MagicMock()
        pf_cond.channels = {"P": P, "JAC_T": T, "JAC_C": C}
        pf_cond.is_fast = lambda name: False
        N2_cond, _, _ = _compute_slow_stratification(pf_cond, casts, "JAC_T", "JAC_C", 2.0)

        sl2 = slice(n_cast + n_gap, len(P))
        np.testing.assert_allclose(N2[sl2], N2_cond[sl2], equal_nan=True)
        assert np.isfinite(N2[sl2]).any()  # cast 2 not dropped
        assert "1 cast(s) with <2 finite hotel samples fell back to conductivity/35 PSU" in note

    def test_hotel_all_nan_falls_back_to_conductivity_with_note(self):
        """Case (b): an all-NaN hotel channel (e.g. <2 finite source samples in
        the hotel merge) falls through to conductivity — N2 matches the plain
        C-derived run instead of going all-NaN — and the note says why."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        C = np.full(n, 45.0)
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "JAC_C": C, "salinity": np.full(n, np.nan)}
        pf.is_fast = lambda name: False

        N2_cond, _, _ = _compute_slow_stratification(pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0)
        N2_hotel, _, note = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, "hotel"
        )
        np.testing.assert_allclose(N2_hotel, N2_cond, equal_nan=True)
        assert "TEOS-10" in note
        assert "hotel channel 'salinity' entirely non-finite" in note

    def test_hotel_all_nan_without_conductivity_falls_back_to_35(self):
        """Case (b) without conductivity: all-NaN hotel channel -> 35 PSU with a
        truthful note; N2 still computed from temperature stratification."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "salinity": np.full(n, np.nan)}
        pf.is_fast = lambda name: False

        N2, _, note = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, "hotel"
        )
        assert np.isfinite(N2).any()
        assert "35 PSU" in note
        assert "hotel channel 'salinity' entirely non-finite" in note

    def test_all_nan_conductivity_falls_back_to_35(self):
        """P1: a conductivity channel that is PRESENT but all-NaN must not be
        treated as a successful fallback — SP_from_C yields all-NaN salinity,
        which previously NaNed out N2 for every cast while the note claimed
        C-derived salinity. Gate the derived SP; fall through to 35 PSU."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "JAC_C": np.full(n, np.nan)}
        pf.is_fast = lambda name: False

        N2, _, note = _compute_slow_stratification(pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0)
        assert np.isfinite(N2).any()  # 35 PSU fallback, not all-NaN
        assert "assumed 35 PSU" in note
        assert "JAC_C present but yielded no finite salinity" in note
        assert "temperature stratification only" in note

    def test_all_nan_hotel_and_conductivity_reaches_35(self):
        """Pat's repro: finite P/T + all-NaN hotel salinity + all-NaN JAC_C
        must reach the intended 35 PSU fallback (finite N2) with BOTH reasons
        recorded, not all-NaN N2 under a C/T/P claim."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        pf = MagicMock()
        pf.channels = {
            "P": P,
            "JAC_T": T,
            "JAC_C": np.full(n, np.nan),
            "salinity": np.full(n, np.nan),
        }
        pf.is_fast = lambda name: False

        N2, _, note = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, "hotel"
        )
        assert np.isfinite(N2).any()
        assert "assumed 35 PSU" in note
        assert "hotel channel 'salinity' entirely non-finite" in note
        assert "JAC_C present but yielded no finite salinity" in note

    def test_partially_nan_conductivity_keeps_teos10_masking(self):
        """A derived SP with >=2 finite samples is used as before — non-finite
        samples are masked per window inside profile_stratification, and the
        note still (truthfully) claims C-derived salinity."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        C = np.full(n, 45.0)
        C[150:250] = np.nan  # partial bad conductivity -> partial-NaN SP
        pf = MagicMock()
        pf.channels = {"P": P, "JAC_T": T, "JAC_C": C}
        pf.is_fast = lambda name: False

        N2, _, note = _compute_slow_stratification(pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0)
        assert np.isfinite(N2).any()
        assert note == "practical salinity from JAC_C/JAC_T/P (TEOS-10)"


class TestAttachWindowStratification:
    """N2/dTdz attached to a window-grid (diss) dataset from a profile's CTD."""

    def _make_profile_nc(self, path):
        import xarray as xr

        n = 200
        t_slow = np.linspace(0.0, 100.0, n)
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P  # stable: cooling downward
        C = np.full(n, 45.0)
        xr.Dataset(
            {
                "t_slow": ("time_slow", t_slow),
                "P": ("time_slow", P),
                "JAC_T": ("time_slow", T),
                "JAC_C": ("time_slow", C),
                "lat": ((), 15.0),
                "lon": ((), 145.0),
            }
        ).to_netcdf(path)

    def test_attaches_n2_and_dtdz(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _attach_window_stratification

        prof = tmp_path / "prof.nc"
        self._make_profile_nc(prof)
        ds = xr.Dataset(
            {"epsilonMean": ("time", [1e-9, 1e-9, 1e-9])},
            coords={"t": ("time", np.array([25.0, 50.0, 75.0]))},
        )
        _attach_window_stratification(ds, prof, 5.0, "JAC_T", "JAC_C", "prof.nc", "dissipation")
        assert "N2" in ds and "dTdz" in ds
        assert ds["N2"].dims == ("time",)
        assert np.isfinite(ds["N2"].values).all()
        assert np.all(ds["N2"].values > 0)  # stable column

    def test_no_op_when_profile_unreadable(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _attach_window_stratification

        bad = tmp_path / "empty.nc"
        bad.touch()
        ds = xr.Dataset(coords={"t": ("time", np.array([1.0]))})
        _attach_window_stratification(ds, bad, 5.0, "JAC_T", "JAC_C", "empty.nc", "dissipation")
        assert "N2" not in ds  # unreadable profile -> silently skipped

    def test_hotel_salinity_source_used_and_noted(self, tmp_path):
        """sal_source='hotel' reads the profile's salinity var and records it."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        n = 200
        t_slow = np.linspace(0.0, 100.0, n)
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        S = 31.0 + 0.05 * P  # depth-varying salinity, no conductivity channel
        prof = tmp_path / "prof_hotel.nc"
        xr.Dataset(
            {
                "t_slow": ("time_slow", t_slow),
                "P": ("time_slow", P),
                "JAC_T": ("time_slow", T),
                "salinity": ("time_slow", S),
            }
        ).to_netcdf(prof)

        win_t = np.array([25.0, 50.0, 75.0])
        out = _window_stratification_for_profile(
            prof, win_t, 5.0, "JAC_T", "JAC_C", "prof_hotel.nc", "hotel"
        )
        assert out is not None
        N2, _dTdz, sal_note = out
        # Case (c): fully finite hotel channel -> exact note, no fill annotation.
        assert sal_note == "salinity from hotel channel 'salinity'"
        assert np.isfinite(N2).any()

    def _hotel_profile_nc(self, path, S):
        """Profile nc with a hotel salinity channel (no conductivity)."""
        import xarray as xr

        n = len(S)
        P = np.linspace(1.0, 50.0, n)
        xr.Dataset(
            {
                "t_slow": ("time_slow", np.linspace(0.0, 100.0, n)),
                "P": ("time_slow", P),
                "JAC_T": ("time_slow", 20.0 - 0.1 * P),
                "salinity": ("time_slow", S),
            }
        ).to_netcdf(path)

    def test_hotel_partial_nan_gap_interp_filled_no_n2_spike(self, tmp_path):
        """Case (a) physics regression: a salinity coverage gap is bridged by
        interpolation, so window N2 stays finite through the gap and shows no
        spike above the true-profile maximum near the fill boundaries. (A
        median fill would step S at the boundary: N2_spurious ~ g*beta*dS/dz,
        orders above thermocline values, and Thorpe sorting keeps it.)"""
        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        n = 400
        P = np.linspace(1.0, 50.0, n)
        S_true = 31.0 + 0.05 * P  # linear in P: interp fill reproduces it
        S_gap = S_true.copy()
        S_gap[150:250] = np.nan  # coverage gap spanning t ~ [37.6, 62.4] s
        prof_true = tmp_path / "prof_true.nc"
        prof_gap = tmp_path / "prof_gap.nc"
        self._hotel_profile_nc(prof_true, S_true)
        self._hotel_profile_nc(prof_gap, S_gap)

        # Windows straddling both fill boundaries and inside the gap.
        win_t = np.array([30.0, 37.5, 45.0, 50.0, 55.0, 62.5, 70.0])
        out_true = _window_stratification_for_profile(
            prof_true, win_t, 5.0, "JAC_T", "JAC_C", "prof_true.nc", "hotel"
        )
        out_gap = _window_stratification_for_profile(
            prof_gap, win_t, 5.0, "JAC_T", "JAC_C", "prof_gap.nc", "hotel"
        )
        N2_true, _, note_true = out_true
        N2_gap, _, note_gap = out_gap
        assert np.isfinite(N2_true).all()
        assert np.isfinite(N2_gap).all()  # the gap is bridged, not NaNed out
        assert np.nanmax(N2_gap) <= np.nanmax(N2_true) * 1.05  # no fill-boundary spike
        np.testing.assert_allclose(N2_gap, N2_true, rtol=1e-6)
        assert note_true == "salinity from hotel channel 'salinity'"
        assert "salinity from hotel channel 'salinity'" in note_gap
        assert "100/400 non-finite salinity samples interpolated" in note_gap
        assert "held" not in note_gap  # interior gap: interpolated, nothing edge-held

    def test_hotel_edge_held_zone_noted_as_temperature_only(self, tmp_path):
        """Leading/trailing non-finite salinity is edge-held (constant S -> no
        salinity gradient there), and the note must flag that N2 approaches
        temperature-only in the held zone."""
        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        n = 200
        P = np.linspace(1.0, 50.0, n)
        S = 31.0 + 0.05 * P
        S[:50] = np.nan  # leading zone: held at the first finite value
        prof = tmp_path / "prof_edge.nc"
        self._hotel_profile_nc(prof, S)
        out = _window_stratification_for_profile(
            prof, np.array([10.0, 50.0, 90.0]), 5.0, "JAC_T", "JAC_C", "p.nc", "hotel"
        )
        N2, _, note = out
        assert np.isfinite(N2).any()
        assert "50/200 edge samples held at the nearest finite value" in note
        assert "N2 approaches temperature-only where held" in note

    def test_hotel_all_nan_falls_back_to_conductivity_with_note(self, tmp_path):
        """Case (b): an all-NaN hotel channel must not NaN out every mixing
        product — fall through to conductivity, and never claim hotel salinity
        when no finite hotel sample contributed."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        n = 200
        P = np.linspace(1.0, 50.0, n)
        prof = tmp_path / "prof_allnan.nc"
        xr.Dataset(
            {
                "t_slow": ("time_slow", np.linspace(0.0, 100.0, n)),
                "P": ("time_slow", P),
                "JAC_T": ("time_slow", 20.0 - 0.1 * P),
                "JAC_C": ("time_slow", np.full(n, 45.0)),
                "salinity": ("time_slow", np.full(n, np.nan)),
            }
        ).to_netcdf(prof)

        win_t = np.array([25.0, 50.0, 75.0])
        out_hotel = _window_stratification_for_profile(
            prof, win_t, 5.0, "JAC_T", "JAC_C", "prof_allnan.nc", "hotel"
        )
        out_cond = _window_stratification_for_profile(
            prof, win_t, 5.0, "JAC_T", "JAC_C", "prof_allnan.nc", None
        )
        N2_hotel, _, note = out_hotel
        N2_cond, _, _ = out_cond
        np.testing.assert_allclose(N2_hotel, N2_cond, equal_nan=True)
        assert np.isfinite(N2_hotel).any()
        assert "TEOS-10" in note
        assert "hotel channel 'salinity' entirely non-finite" in note

    def test_hotel_all_nan_without_conductivity_falls_back_to_35(self, tmp_path):
        """Case (b) without conductivity: all-NaN hotel channel -> 35 PSU note
        recording the reason; N2 still computed (temperature stratification)."""
        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        prof = tmp_path / "prof_allnan35.nc"
        self._hotel_profile_nc(prof, np.full(200, np.nan))
        out = _window_stratification_for_profile(
            prof, np.array([25.0, 50.0, 75.0]), 5.0, "JAC_T", "JAC_C", "p.nc", "hotel"
        )
        N2, _, note = out
        assert np.isfinite(N2).any()
        assert "35 PSU" in note
        assert "hotel channel 'salinity' entirely non-finite" in note

    def _profile_nc_with_c(self, path, C, S_hotel=None):
        """Profile nc with a conductivity channel (and optional hotel S)."""
        import xarray as xr

        n = len(C)
        P = np.linspace(1.0, 50.0, n)
        data = {
            "t_slow": ("time_slow", np.linspace(0.0, 100.0, n)),
            "P": ("time_slow", P),
            "JAC_T": ("time_slow", 20.0 - 0.1 * P),
            "JAC_C": ("time_slow", C),
        }
        if S_hotel is not None:
            data["salinity"] = ("time_slow", S_hotel)
        xr.Dataset(data).to_netcdf(path)

    def test_all_nan_conductivity_falls_back_to_35_with_truthful_note(self, tmp_path):
        """P1: a conductivity channel that is PRESENT but all-NaN must not be
        treated as a successful fallback — SP_from_C yields all-NaN salinity,
        which previously NaNed out N2 for every window while the note claimed
        C-derived salinity. Gate the derived SP; fall through to 35 PSU."""
        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        prof = tmp_path / "prof_badC.nc"
        self._profile_nc_with_c(prof, np.full(200, np.nan))
        out = _window_stratification_for_profile(
            prof, np.array([25.0, 50.0, 75.0]), 5.0, "JAC_T", "JAC_C", "p.nc", None
        )
        N2, _, note = out
        assert np.isfinite(N2).any()  # 35 PSU fallback, not all-NaN
        assert "assumed 35 PSU" in note
        assert "JAC_C present but yielded no finite salinity" in note
        assert "temperature stratification only" in note

    def test_all_nan_hotel_and_conductivity_reaches_35(self, tmp_path):
        """Pat's repro: finite P/T + all-NaN hotel salinity + all-NaN JAC_C
        must reach the intended 35 PSU fallback (finite N2) with BOTH reasons
        recorded, not all-NaN N2 under a C/T/P claim."""
        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        prof = tmp_path / "prof_badC_badS.nc"
        self._profile_nc_with_c(prof, np.full(200, np.nan), S_hotel=np.full(200, np.nan))
        out = _window_stratification_for_profile(
            prof, np.array([25.0, 50.0, 75.0]), 5.0, "JAC_T", "JAC_C", "p.nc", "hotel"
        )
        N2, _, note = out
        assert np.isfinite(N2).any()
        assert "assumed 35 PSU" in note
        assert "hotel channel 'salinity' entirely non-finite" in note
        assert "JAC_C present but yielded no finite salinity" in note

    def test_partially_nan_conductivity_keeps_teos10_masking(self, tmp_path):
        """A derived SP with >=2 finite samples is used as before — non-finite
        samples are masked per window inside sorted_stratification, and the
        note still (truthfully) claims C-derived salinity."""
        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        C = np.full(200, 45.0)
        C[80:120] = np.nan  # partial bad conductivity -> partial-NaN SP
        prof = tmp_path / "prof_partC.nc"
        self._profile_nc_with_c(prof, C)
        out = _window_stratification_for_profile(
            prof, np.array([25.0, 75.0]), 5.0, "JAC_T", "JAC_C", "p.nc", None
        )
        N2, _, note = out
        assert np.isfinite(N2).all()  # windows clear of the bad zone
        assert note == "practical salinity from JAC_C/JAC_T/P (TEOS-10)"

    def test_hotel_missing_falls_back_to_35(self, tmp_path):
        """hotel requested but neither the channel nor conductivity present -> 35 PSU note."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _window_stratification_for_profile

        n = 100
        prof = tmp_path / "prof_bare.nc"
        xr.Dataset(
            {
                "t_slow": ("time_slow", np.linspace(0.0, 50.0, n)),
                "P": ("time_slow", np.linspace(1.0, 30.0, n)),
                "JAC_T": ("time_slow", 20.0 - 0.1 * np.linspace(1.0, 30.0, n)),
            }
        ).to_netcdf(prof)
        out = _window_stratification_for_profile(
            prof, np.array([10.0, 25.0]), 5.0, "JAC_T", "JAC_C", "prof_bare.nc", "hotel"
        )
        assert out is not None
        _, _, sal_note = out
        assert "35 PSU" in sal_note and "salinity" in sal_note


class TestSetupOutputDirs:
    def test_creates_profiles_and_diss(self, tmp_path):
        config = {
            "files": {"output_root": str(tmp_path)},
            "profiles": {"P_min": 0.5},
            "epsilon": {"fft_length": 256},
        }
        dirs = _setup_output_dirs(config)
        assert "profiles" in dirs
        assert "diss" in dirs
        assert dirs["profiles"].exists()
        assert dirs["diss"].exists()

    def test_chi_dir_when_enabled(self, tmp_path):
        config = {
            "files": {"output_root": str(tmp_path)},
            "chi": {"enable": True},
        }
        dirs = _setup_output_dirs(config)
        assert "chi" in dirs
        assert dirs["chi"].exists()

    def test_no_chi_dir_when_disabled(self, tmp_path):
        config = {
            "files": {"output_root": str(tmp_path)},
            "chi": {"enable": False},
        }
        dirs = _setup_output_dirs(config)
        assert "chi" not in dirs

    def test_ctd_dir_when_enabled(self, tmp_path):
        config = {
            "files": {"output_root": str(tmp_path)},
            "ctd": {"enable": True},
        }
        dirs = _setup_output_dirs(config)
        assert "ctd" in dirs

    def test_no_ctd_dir_when_disabled(self, tmp_path):
        config = {
            "files": {"output_root": str(tmp_path)},
            "ctd": {"enable": False},
        }
        dirs = _setup_output_dirs(config)
        assert "ctd" not in dirs


class TestEpsilonConfigDefaultsResolved:
    """process_file resolves epsilon/chi via merge_config THEN
    resolve_window_config, so an omitted or null fft setting uses the
    documented duration default (fft_sec 1.0, resolved at the file's
    sampling rate) -- never _compute_epsilon's own 1024-sample default --
    and diss_length is always a concrete integer (no 4*None TypeError;
    M-8/M-9 lineage)."""

    def test_omitted_and_null_fft_settings_resolve_to_default(self):
        from odas_tpw.perturb.config import merge_config, resolve_window_config

        for raw in ({}, {"fft_length": None}, {"fft_sec": None}):
            eps = resolve_window_config(merge_config("epsilon", raw), 512.0)
            assert eps["fft_length"] == 512  # 1 s at 512 Hz
            assert eps["diss_length"] == 2048

    def test_windows_scale_with_sampling_rate(self):
        from odas_tpw.perturb.config import merge_config, resolve_window_config

        # The same (default) config sizes windows per instrument rate.
        for fs, want in ((512.0, 512), (1024.0, 1024), (2048.0, 2048)):
            eps = resolve_window_config(merge_config("epsilon", {}), fs)
            assert (eps["fft_length"], eps["diss_length"]) == (want, 4 * want)


class TestUpstreamFor:
    """The .params_sha256_<hash> signature on each output dir must hash
    the stage's own params plus every ancestor's params, so a change to a
    deep upstream knob (e.g. profiles.P_min) propagates to a new chi/binned
    hash and a fresh output dir.  This locks in the chains."""

    def _config(self):
        return {
            "profiles": {"P_min": 0.5},
            "epsilon": {"fft_length_sec": 0.5},
            "chi": {"enable": True},
            "ctd": {"enable": True},
            "binning": {"width": 1.0},
        }

    def _sections(self, stage):
        return [name for name, _ in _upstream_for(stage, self._config())]

    def test_profiles_includes_preprocessing_sections(self):
        assert set(self._sections("profiles")) == {
            "files",
            "gps",
            "hotel",
            "speed",
            "qc",
            "fp07",
            "ct",
            "bottom",
            "top_trim",
            "stratification",
        }

    def test_diss_includes_profiles_and_instruments(self):
        assert {"profiles", "instruments"}.issubset(set(self._sections("diss")))

    def test_chi_includes_epsilon_and_profiles(self):
        # chi -> diss -> profiles
        assert {"epsilon", "profiles", "instruments"}.issubset(set(self._sections("chi")))

    def test_ctd_includes_file_flow_and_gps(self):
        # No 'stratification': N2/dTdz are profile-only and not on the CTD
        # product, so stratification.* must not version the CTD output.
        assert set(self._sections("ctd")) == {
            "files",
            "gps",
            "hotel",
            "speed",
            "qc",
            "ct",
            "profiles",
        }

    def test_profiles_binned_includes_profiles(self):
        assert "profiles" in self._sections("profiles_binned")

    def test_diss_binned_includes_epsilon_and_profiles(self):
        # was missing profiles before _upstream_for refactor
        assert {"epsilon", "profiles", "instruments"}.issubset(set(self._sections("diss_binned")))

    def test_chi_binned_includes_full_chain(self):
        # was missing epsilon and profiles before _upstream_for refactor
        assert {"chi", "epsilon", "profiles", "instruments"}.issubset(
            set(self._sections("chi_binned"))
        )

    def test_combo_includes_profiles(self):
        assert {"profiles", "netcdf"}.issubset(set(self._sections("combo")))

    def test_diss_combo_includes_epsilon_and_profiles(self):
        assert {"epsilon", "profiles", "instruments", "netcdf"}.issubset(
            set(self._sections("diss_combo"))
        )

    def test_chi_combo_includes_full_chain(self):
        assert {"chi", "epsilon", "profiles", "instruments", "netcdf"}.issubset(
            set(self._sections("chi_combo"))
        )

    def test_ctd_combo_includes_ctd(self):
        assert {"ctd", "gps", "hotel", "speed", "qc", "netcdf"}.issubset(
            set(self._sections("ctd_combo"))
        )

    def test_profiles_hash_changes_when_fp07_changes(self):
        from odas_tpw.perturb.config import compute_hash, merge_config

        cfg_a = self._config()
        cfg_b = self._config()
        cfg_b["fp07"] = {"order": 3}
        h_a = compute_hash(
            "profiles",
            merge_config("profiles", cfg_a.get("profiles")),
            upstream=_upstream_for("profiles", cfg_a),
        )
        h_b = compute_hash(
            "profiles",
            merge_config("profiles", cfg_b.get("profiles")),
            upstream=_upstream_for("profiles", cfg_b),
        )
        assert h_a != h_b

    def test_instrument_probe_exclusion_order_does_not_change_diss_hash(self):
        from odas_tpw.perturb.config import compute_hash, merge_config

        cfg_a = self._config()
        cfg_b = self._config()
        cfg_a["instruments"] = {"SN001": {"exclude_shear_probes": ["sh1", "sh2"]}}
        cfg_b["instruments"] = {"SN001": {"exclude_shear_probes": ["sh2", "sh1"]}}
        h_a = compute_hash(
            "epsilon",
            merge_config("epsilon", cfg_a.get("epsilon")),
            upstream=_upstream_for("diss", cfg_a),
        )
        h_b = compute_hash(
            "epsilon",
            merge_config("epsilon", cfg_b.get("epsilon")),
            upstream=_upstream_for("diss", cfg_b),
        )
        assert h_a == h_b


class TestRunTrim:
    def test_trim_with_no_files(self, tmp_path):
        """run_trim with empty directory returns empty list."""
        config = {
            "files": {
                "p_file_root": str(tmp_path / "empty"),
                "output_root": str(tmp_path / "out"),
            },
        }
        (tmp_path / "empty").mkdir()
        results = run_trim(config)
        assert results == []

    def test_trim_with_valid_files(self, tmp_path):
        """run_trim processes files from discover."""
        p_dir = tmp_path / "vmp"
        p_dir.mkdir()
        _make_p_file(p_dir / "test_001.p", n_data_records=3)

        config = {
            "files": {
                "p_file_root": str(p_dir),
                "p_file_pattern": "*.p",
                "output_root": str(tmp_path / "out"),
            },
        }
        results = run_trim(config)
        assert len(results) == 1
        assert results[0].exists()

    def test_trim_preserves_relative_paths_for_duplicate_basenames(self, tmp_path):
        """Same basename in two instrument folders must not collide.

        Uses incomplete files so they are actually written to the trim tree
        (complete files are referenced in place and never land in trimmed/).
        """
        root = tmp_path / "vmp"
        (root / "SN001").mkdir(parents=True)
        (root / "SN002").mkdir(parents=True)
        for sn in ("SN001", "SN002"):
            p = root / sn / "cast.p"
            _make_p_file(p)
            # Append a partial final record so trimming materializes the file.
            p.write_bytes(p.read_bytes() + b"\xff" * 10)

        config = {
            "files": {
                "p_file_root": str(root),
                "p_file_pattern": "**/*.p",
                "output_root": str(tmp_path / "out"),
            },
        }
        results = sorted(run_trim(config))
        assert results == [
            tmp_path / "out" / "trimmed" / "SN001" / "cast.p",
            tmp_path / "out" / "trimmed" / "SN002" / "cast.p",
        ]

    def test_trim_references_complete_files_in_place(self, tmp_path):
        """Complete files are returned as their originals; trimmed/ is untouched."""
        p_dir = tmp_path / "vmp"
        p_dir.mkdir()
        src = p_dir / "complete.p"
        _make_p_file(src, n_data_records=3)  # multiple of record_size → complete

        config = {
            "files": {
                "p_file_root": str(p_dir),
                "p_file_pattern": "*.p",
                "output_root": str(tmp_path / "out"),
            },
        }
        results = run_trim(config)
        # The original path is returned, not a copy under trimmed/.
        assert results == [src]
        # Nothing was materialized in the trim directory.
        assert not (tmp_path / "out" / "trimmed").exists()

    def test_trim_rejects_duplicate_outputs_without_root(self, tmp_path):
        """Explicit files outside p_file_root fall back to basename and must collide loudly."""
        a = tmp_path / "a" / "cast.p"
        b = tmp_path / "b" / "cast.p"
        a.parent.mkdir()
        b.parent.mkdir()
        _make_p_file(a)
        _make_p_file(b)

        config = {
            "files": {
                "p_file_root": str(tmp_path / "not-the-root"),
                "output_root": str(tmp_path / "out"),
            },
        }
        with pytest.raises(ValueError, match="same output path"):
            run_trim(config, p_files=[a, b])


class TestRunMerge:
    def test_merge_with_no_files(self, tmp_path):
        """run_merge with empty directory returns empty list."""
        config = {
            "files": {
                "p_file_root": str(tmp_path / "empty"),
                "output_root": str(tmp_path / "out"),
            },
        }
        (tmp_path / "empty").mkdir()
        results = run_merge(config)
        assert results == []

    def test_merge_uses_current_inputs_and_keeps_singletons(self, tmp_path):
        """After trim, merge should use trimmed files and keep non-merged files.

        Files are made incomplete so trimming materializes them under
        out/trimmed/ (complete files would be referenced from their original
        location instead).
        """
        root = tmp_path / "vmp"
        (root / "SN001").mkdir(parents=True)
        (root / "SN002").mkdir(parents=True)
        _make_p_file(root / "SN001" / "cast_0001.p", file_number=1)
        _make_p_file(root / "SN001" / "cast_0002.p", file_number=2)
        _make_p_file(root / "SN002" / "solo.p", file_number=10)
        for rel in ("SN001/cast_0001.p", "SN001/cast_0002.p", "SN002/solo.p"):
            p = root / rel
            p.write_bytes(p.read_bytes() + b"\xff" * 10)

        config = {
            "files": {
                "p_file_root": str(root),
                "p_file_pattern": "**/*.p",
                "output_root": str(tmp_path / "out"),
            },
        }
        trimmed = run_trim(config)
        trim_root = tmp_path / "out" / "trimmed"
        merged = sorted(
            run_merge(
                config,
                trimmed,
                include_singletons=True,
                input_root=trim_root,
            )
        )

        assert tmp_path / "out" / "merged" / "SN001" / "cast_0001.p" in merged
        assert tmp_path / "out" / "trimmed" / "SN002" / "solo.p" in merged
        assert root / "SN002" / "solo.p" not in merged


# ---------------------------------------------------------------------------
# process_file tests
# ---------------------------------------------------------------------------


def _speed_stage_not_under_test(*args, **kwargs):
    """Stand-in for the speed stage in tests of OTHER stages on a mock glider.

    The default speed method on a glider is refused
    (PressureSpeedOnGliderError), which would abort the file before the stage
    under test. This returns what the real stage returned on these MagicMock
    files before the refusal existed, so nothing else changes for them.
    """
    return np.zeros(0), np.zeros(100), "pressure"


class TestProcessFile:
    """Tests for process_file using mocked heavy dependencies."""

    def _base_config(self, tmp_path):
        return {
            "files": {"output_root": str(tmp_path)},
            "profiles": {"P_min": 0.5},
            "epsilon": {},
            "fp07": {"calibrate": True},
            "ct": {"align": True},
            "ctd": {"enable": False},
            "chi": {"enable": False},
        }

    @patch("odas_tpw.rsi.p_file.PFile", side_effect=Exception("corrupt file"))
    def test_load_error(self, mock_pfile, tmp_path):
        """PFile load failure returns result with empty lists."""
        config = self._base_config(tmp_path)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        result = process_file(tmp_path / "bad.p", config, None, output_dirs)
        assert result["profiles"] == []
        assert result["diss"] == []
        assert result["chi"] == []

    @patch("odas_tpw.rsi.p_file.PFile")
    def test_no_pressure(self, mock_pfile_cls, tmp_path):
        """No 'P' channel in pf.channels returns early with empty profiles."""
        mock_pf = MagicMock()
        mock_pf.channels = {"T1": np.zeros(100)}
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        result = process_file(tmp_path / "test.p", config, None, output_dirs)
        assert result["profiles"] == []
        assert result["diss"] == []

    @patch("odas_tpw.rsi.p_file.PFile")
    def test_fast_length_pressure_skips_profile_detection(
        self, mock_pfile_cls, tmp_path, caplog
    ):
        """A 'P' channel whose length != the slow grid (e.g. a hotel-injected
        fast-rate P clobbering native slow P) must not drive profile detection:
        dP/dt would be wrong and the file would be silently dropped. Guard B
        (U5-1) skips detection loudly instead of trusting the mismatched P."""
        mock_pf = MagicMock()
        # Fast-length P (200) with a slow grid of 100 -> mismatch.
        mock_pf.channels = {"P": np.linspace(0, 50, 200), "T1": np.zeros(200)}
        mock_pf.t_slow = np.linspace(0.0, 3.125, 100)
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            result = process_file(tmp_path / "test.p", config, None, output_dirs)

        assert result["profiles"] == []
        assert result["diss"] == []
        assert "slow-grid length" in caplog.text
        assert "cannot drive" in caplog.text

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_no_profiles(self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path):
        """No profiles detected returns early with empty result."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        result = process_file(tmp_path / "test.p", config, None, output_dirs)
        assert result["profiles"] == []

    @patch("odas_tpw.perturb.speed.compute_speed_for_pfile", new=_speed_stage_not_under_test)
    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_direction_auto_resolves_via_vehicle(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """profiles.direction='auto' must hit resolve_direction so a Slocum
        glider gets ``glide`` (up + down). Without the resolver, ``get_profiles``
        falls through to its default ``down`` branch and silently drops every
        ascending profile -- which on a MR-on-during-climb deployment is *all*
        the real flight data.
        """
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pf.config = {"instrument_info": {"vehicle": "slocum_glider"}}
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = []  # we just want the kwargs

        config = self._base_config(tmp_path)
        config["profiles"]["direction"] = "auto"
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)
        mock_get_prof.assert_called()
        kwargs = mock_get_prof.call_args.kwargs
        assert kwargs["direction"] == "glide", (
            f"slocum_glider 'auto' should resolve to 'glide', got {kwargs['direction']!r}"
        )

    @patch("odas_tpw.perturb.speed.compute_speed_for_pfile", new=_speed_stage_not_under_test)
    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_direction_explicit_passes_through(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """Explicit direction values bypass the resolver."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pf.config = {"instrument_info": {"vehicle": "slocum_glider"}}
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = []

        config = self._base_config(tmp_path)
        config["profiles"]["direction"] = "down"
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)
        kwargs = mock_get_prof.call_args.kwargs
        assert kwargs["direction"] == "down"

    @patch("odas_tpw.perturb.speed.compute_speed_for_pfile", new=_speed_stage_not_under_test)
    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_w_min_auto_resolves_glide_floor(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """profiles.W_min unset (DEFAULT null) resolves per direction: a
        Slocum glider (direction auto -> glide) gets the 0.05 dbar/s floor —
        the VMP-tuned 0.3 rejected every glider cast (#131 M3). The defaults
        also come through merge_config, so direction 'auto' need not be set
        in the user config at all."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)
        mock_pf.fs_slow = 64.0
        mock_pf.config = {"instrument_info": {"vehicle": "slocum_glider"}}
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = []

        config = self._base_config(tmp_path)  # no direction/W_min keys at all
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)
        kwargs = mock_get_prof.call_args.kwargs
        assert kwargs["direction"] == "glide"
        assert kwargs["W_min"] == 0.05

    @patch("odas_tpw.perturb.speed.compute_speed_for_pfile", new=_speed_stage_not_under_test)
    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_w_min_explicit_passes_through(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """An explicit numeric W_min keeps exact current behavior."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)
        mock_pf.fs_slow = 64.0
        mock_pf.config = {"instrument_info": {"vehicle": "slocum_glider"}}
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = []

        config = self._base_config(tmp_path)
        config["profiles"]["W_min"] = 0.3
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)
        assert mock_get_prof.call_args.kwargs["W_min"] == 0.3

    @patch("odas_tpw.rsi.dissipation._compute_epsilon", return_value=[])
    @patch(
        "odas_tpw.rsi.profile.extract_profiles",
        return_value=([Path("/fake/prof.nc")], [{}]),
    )
    @patch("odas_tpw.perturb.speed.compute_speed_for_pfile", new=_speed_stage_not_under_test)
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[(0, 99)])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_epsilon_salinity_reaches_compute_epsilon(
        self,
        mock_pfile_cls,
        mock_smooth,
        mock_get_prof,
        mock_fp07_cal,
        mock_extract,
        mock_compute_eps,
        tmp_path,
    ):
        """Regression guard: the resolved epsilon.salinity must actually be passed
        to _compute_epsilon. Deleting `salinity=eps_sal` at the call site would
        silently revert epsilon to 35 PSU, and only this test would catch it."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)
        mock_pf.fs_slow = 64.0
        mock_pf.fs_fast = 512.0
        mock_pf.config = {"instrument_info": {"vehicle": "slocum_glider"}}
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        config["epsilon"] = {"salinity": 30.0}  # a distinctive, non-default value
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)

        mock_compute_eps.assert_called()
        assert mock_compute_eps.call_args.kwargs.get("salinity") == 30.0

    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(400))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_stratification_salinity_note_reaches_n2_channel_comment(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """The slow-path sal_note must land in channel_info['N2']['comment'] so
        per-profile NetCDFs record the salinity actually used. The old static
        comment claimed N2 came 'from the profile's own C/T/P' — false for
        hotel/number salinity."""
        n = 400
        P = np.linspace(1.0, 50.0, n)
        S = 31.0 + 0.05 * P
        S[150:250] = np.nan  # partial hotel coverage -> interp-filled, noted
        mock_pf = MagicMock()
        mock_pf.channels = {"P": P, "JAC_T": 20.0 - 0.1 * P, "salinity": S}
        mock_pf.channel_info = {}
        mock_pf.t_slow = np.linspace(0.0, 100.0, n)
        mock_pf.fs_slow = 64.0
        mock_pf.config = {"instrument_info": {}}
        mock_pf.is_fast = lambda name: False
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [(0, n - 1)]

        config = self._base_config(tmp_path)
        config["fp07"]["calibrate"] = False
        config["stratification"] = {"salinity": "hotel"}
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)

        assert "N2" in mock_pf.channel_info
        comment = mock_pf.channel_info["N2"]["comment"]
        assert "salinity from hotel channel 'salinity'" in comment
        assert "per-cast scrub: 100/400 non-finite salinity samples interpolated" in comment
        assert "profile's own C/T/P" not in comment

    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate")
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_fp07_cal_disabled(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """fp07.calibrate=False skips FP07 calibration."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [{"start": 0, "end": 50}]

        config = self._base_config(tmp_path)
        config["fp07"]["calibrate"] = False
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)
        mock_fp07_cal.assert_not_called()

    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.processing.ct_align.ct_align")
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate", return_value={"channels": {}})
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_ct_align_disabled(
        self,
        mock_pfile_cls,
        mock_smooth,
        mock_get_prof,
        mock_fp07_cal,
        mock_ct_align,
        mock_extract,
        tmp_path,
    ):
        """ct.align=False skips CT alignment."""
        mock_pf = MagicMock()
        mock_pf.channels = {
            "P": np.linspace(0, 50, 100),
            "T1": np.zeros(100),
            "JAC_T": np.zeros(100),
            "JAC_C": np.zeros(100),
        }
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [{"start": 0, "end": 50}]

        config = self._base_config(tmp_path)
        config["ct"]["align"] = False
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)

        process_file(tmp_path / "test.p", config, None, output_dirs)
        mock_ct_align.assert_not_called()

    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_ctd_disabled(self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path):
        """ctd.enable=False skips CTD binning (ctd_bin_file not called)."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = []

        config = self._base_config(tmp_path)
        config["ctd"]["enable"] = False
        output_dirs = {
            "profiles": tmp_path / "profiles",
            "diss": tmp_path / "diss",
            "ctd": tmp_path / "ctd",
        }

        with patch("odas_tpw.perturb.ctd.ctd_bin_file") as mock_ctd_bin:
            process_file(tmp_path / "test.p", config, None, output_dirs)
            mock_ctd_bin.assert_not_called()

    @patch("odas_tpw.perturb.hotel.interpolate_hotel", return_value={"hotel_T": np.zeros(100)})
    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_hotel_data_injection(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_hotel, tmp_path
    ):
        """Hotel data should be injected into pf.channels when provided."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        hotel_data = MagicMock()

        process_file(
            tmp_path / "test.p", config, None, output_dirs,
            hotel_data=hotel_data, hotel_cfg={"max_gap": 30.0},
        )
        mock_hotel.assert_called_once()
        # The merge records the resolved gap limit on channel_info so the
        # per-profile writer can carry it downstream as an attr.
        infos = {
            c.args[0]: c.args[1]
            for c in mock_pf.channel_info.__setitem__.call_args_list
        }
        assert infos["hotel_T"]["hotel_max_gap"] == 30.0

    @patch("odas_tpw.perturb.ctd.ctd_bin_file")
    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_ctd_enabled(self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_ctd_bin, tmp_path):
        """ctd.enable=True and 'ctd' in output_dirs calls ctd_bin_file."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        config["ctd"]["enable"] = True
        ctd_dir = tmp_path / "ctd"
        ctd_dir.mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss", "ctd": ctd_dir}

        process_file(tmp_path / "test.p", config, None, output_dirs)
        mock_ctd_bin.assert_called_once()

    @patch("odas_tpw.perturb.ctd.ctd_bin_file")
    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_ctd_receives_output_stem(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_ctd_bin, tmp_path
    ):
        """CTD outputs use the pipeline's unique per-file stem."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf

        config = self._base_config(tmp_path)
        config["ctd"]["enable"] = True
        output_dirs = {
            "profiles": tmp_path / "profiles",
            "diss": tmp_path / "diss",
            "ctd": tmp_path / "ctd",
        }
        output_dirs["ctd"].mkdir(parents=True, exist_ok=True)

        process_file(
            tmp_path / "test.p",
            config,
            None,
            output_dirs,
            output_stem="SN001__cast",
        )
        assert mock_ctd_bin.call_args.kwargs["output_stem"] == "SN001__cast"

    @patch("odas_tpw.rsi.profile.extract_profiles", return_value=([Path("/fake/prof.nc")], [{}]))
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate", return_value={"channels": {}})
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_profile_extract_receives_output_stem(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_fp07_cal, mock_extract, tmp_path
    ):
        """Profile outputs use the pipeline's unique per-file stem."""
        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [{"start": 0, "end": 50}]

        config = self._base_config(tmp_path)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}
        for d in output_dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        process_file(
            tmp_path / "test.p",
            config,
            None,
            output_dirs,
            output_stem="SN001__cast",
        )
        assert mock_extract.call_args.kwargs["output_stem"] == "SN001__cast"

    @patch("odas_tpw.rsi.chi_io._load_therm_channels", return_value={})
    @patch("odas_tpw.rsi.chi_io._compute_chi", return_value=[MagicMock()])
    @patch("odas_tpw.rsi.dissipation._compute_epsilon")
    @patch("odas_tpw.rsi.profile.extract_profiles")
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate", return_value={"channels": {}})
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_chi_enabled(
        self,
        mock_pfile_cls,
        mock_smooth,
        mock_get_prof,
        mock_fp07_cal,
        mock_extract,
        mock_eps,
        mock_chi,
        mock_load_therm,
        tmp_path,
    ):
        """chi.enable=True with profiles and diss results calls _compute_chi."""
        import xarray as xr

        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [{"start": 0, "end": 50}]

        # Set up profile + diss output paths
        prof_dir = tmp_path / "profiles"
        prof_dir.mkdir(parents=True, exist_ok=True)
        diss_dir = tmp_path / "diss"
        diss_dir.mkdir(parents=True, exist_ok=True)
        chi_dir = tmp_path / "chi"
        chi_dir.mkdir(parents=True, exist_ok=True)

        prof_nc = prof_dir / "prof.nc"
        prof_nc.touch()
        mock_extract.return_value = ([prof_nc], [{}])

        # Create a minimal diss netcdf
        diss_nc = diss_dir / "prof.nc"
        ds = xr.Dataset({"epsilon": (("time",), [1e-8])})
        ds.to_netcdf(diss_nc)
        mock_eps.return_value = [ds]

        config = self._base_config(tmp_path)
        config["chi"]["enable"] = True
        output_dirs = {"profiles": prof_dir, "diss": diss_dir, "chi": chi_dir}

        process_file(tmp_path / "test.p", config, None, output_dirs)
        mock_chi.assert_called_once()
        # Default use_epsilon=True → diss_ds is passed in (Method 1).
        kwargs = mock_chi.call_args.kwargs
        assert kwargs["epsilon_ds"] is not None, (
            "use_epsilon=True (default) should pass the diss dataset"
        )

    @patch("odas_tpw.rsi.chi_io._load_therm_channels", return_value={})
    @patch("odas_tpw.rsi.chi_io._compute_chi", return_value=[MagicMock()])
    @patch("odas_tpw.rsi.dissipation._compute_epsilon")
    @patch("odas_tpw.rsi.profile.extract_profiles")
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate", return_value={"channels": {}})
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_chi_use_epsilon_false_passes_none(
        self,
        mock_pfile_cls,
        mock_smooth,
        mock_get_prof,
        mock_fp07_cal,
        mock_extract,
        mock_eps,
        mock_chi,
        mock_load_therm,
        tmp_path,
    ):
        """chi.use_epsilon=False routes to Method 2 (epsilon_ds=None)."""
        import xarray as xr

        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [{"start": 0, "end": 50}]

        prof_dir = tmp_path / "profiles"
        prof_dir.mkdir(parents=True, exist_ok=True)
        diss_dir = tmp_path / "diss"
        diss_dir.mkdir(parents=True, exist_ok=True)
        chi_dir = tmp_path / "chi"
        chi_dir.mkdir(parents=True, exist_ok=True)

        prof_nc = prof_dir / "prof.nc"
        prof_nc.touch()
        mock_extract.return_value = ([prof_nc], [{}])

        diss_nc = diss_dir / "prof.nc"
        xr.Dataset({"epsilon": (("time",), [1e-8])}).to_netcdf(diss_nc)
        mock_eps.return_value = [xr.Dataset({"epsilon": (("time",), [1e-8])})]

        config = self._base_config(tmp_path)
        config["chi"]["enable"] = True
        config["chi"]["use_epsilon"] = False
        output_dirs = {"profiles": prof_dir, "diss": diss_dir, "chi": chi_dir}

        process_file(tmp_path / "test.p", config, None, output_dirs)
        mock_chi.assert_called_once()
        kwargs = mock_chi.call_args.kwargs
        assert kwargs["epsilon_ds"] is None, (
            "use_epsilon=False should call _compute_chi with epsilon_ds=None"
        )
        assert "use_epsilon" not in kwargs, (
            "use_epsilon must be popped, not forwarded to _compute_chi"
        )

    @patch("odas_tpw.rsi.chi_io._load_therm_channels", return_value={})
    @patch("odas_tpw.rsi.chi_io._compute_chi")
    @patch("odas_tpw.rsi.dissipation._compute_epsilon")
    @patch("odas_tpw.rsi.profile.extract_profiles")
    @patch("odas_tpw.perturb.fp07_cal.fp07_calibrate", return_value={"channels": {}})
    @patch("odas_tpw.rsi.profile.get_profiles")
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(100))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_chi_skips_profile_when_matching_diss_failed(
        self,
        mock_pfile_cls,
        mock_smooth,
        mock_get_prof,
        mock_fp07_cal,
        mock_extract,
        mock_eps,
        mock_chi,
        mock_load_therm,
        tmp_path,
    ):
        """A diss failure in the middle must not shift later epsilon files left."""
        import xarray as xr

        mock_pf = MagicMock()
        mock_pf.channels = {"P": np.linspace(0, 50, 100), "T1": np.zeros(100)}
        mock_pf.t_slow = np.linspace(0, 50, 100)  # native slow P: len == slow grid
        mock_pf.fs_slow = 64.0
        mock_pfile_cls.return_value = mock_pf
        mock_get_prof.return_value = [{"start": 0, "end": 50}]

        prof_dir = tmp_path / "profiles"
        diss_dir = tmp_path / "diss"
        chi_dir = tmp_path / "chi"
        for d in (prof_dir, diss_dir, chi_dir):
            d.mkdir(parents=True, exist_ok=True)
        profs = [prof_dir / f"prof{i}.nc" for i in range(1, 4)]
        for prof in profs:
            prof.touch()
        mock_extract.return_value = (profs, [{}, {}, {}])

        def eps_side_effect(prof_path, **kwargs):
            if Path(prof_path).name == "prof2.nc":
                raise RuntimeError("middle profile failed")
            value = 1e-8 if Path(prof_path).name == "prof1.nc" else 3e-8
            return [xr.Dataset({"epsilon": (("time",), [value])})]

        mock_eps.side_effect = eps_side_effect

        def chi_side_effect(prof_path, **kwargs):
            return [xr.Dataset({"chi": (("time",), [1e-9])})]

        mock_chi.side_effect = chi_side_effect

        config = self._base_config(tmp_path)
        config["chi"]["enable"] = True
        output_dirs = {"profiles": prof_dir, "diss": diss_dir, "chi": chi_dir}

        result = process_file(tmp_path / "test.p", config, None, output_dirs)

        called_profiles = [Path(call.args[0]).name for call in mock_chi.call_args_list]
        assert called_profiles == ["prof1.nc", "prof3.nc"]
        assert result["diss"] == [str(diss_dir / "prof1.nc"), str(diss_dir / "prof3.nc")]
        assert result["chi"] == [str(chi_dir / "prof1.nc"), str(chi_dir / "prof3.nc")]


# ---------------------------------------------------------------------------
# Hotel speed method + no-silent-overwrite at the injection site (#131 M10)
# ---------------------------------------------------------------------------


class _SpeedStubPFile:
    """Real-array PFile stand-in for the speed-injection stage: enough for
    compute_speed_for_pfile (real grids/rates) plus the channel_info /
    _fast_channels registration the hotel-overwrite warning inspects."""

    def __init__(self):
        self.fs_slow, self.fs_fast = 64.0, 512.0
        dur = 10.0
        n_slow, n_fast = int(dur * self.fs_slow), int(dur * self.fs_fast)
        self.t_slow = np.arange(n_slow) / self.fs_slow
        self.t_fast = np.arange(n_fast) / self.fs_fast
        # 0.5 dbar/s descent so the pressure method recovers 0.5 m/s.
        self.channels: dict = {"P": 10.0 + 0.5 * self.t_slow}
        self.channel_info: dict = {}
        self._fast_channels: set = set()
        self.config: dict = {"instrument_info": {}}

    def is_fast(self, name):
        return name in self._fast_channels

    def inject_hotel(self, name, values, *, fast):
        """Mimic merge_hotel_into_pfile's channel registration."""
        self.channels[name] = np.asarray(values, dtype=np.float64)
        self.channel_info[name] = {"units": "m s-1", "type": "hotel", "name": name}
        if fast:
            self._fast_channels.add(name)


class TestHotelSpeedInjection:
    """speed.method='hotel' at the perturb injection site, and the
    no-silent-overwrite warning for hotel-injected speed_fast/W_slow."""

    def _config(self, tmp_path, **speed):
        return {
            "files": {"output_root": str(tmp_path)},
            "profiles": {"P_min": 0.5},
            "epsilon": {},
            "fp07": {"calibrate": False},
            "ct": {"align": False},
            "ctd": {"enable": False},
            "chi": {"enable": False},
            "stratification": {"enable": False},
            "top_trim": {"enable": False},
            "bottom": {"enable": False},
            "speed": dict(speed),
        }

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_warns_when_pressure_overwrites_hotel_speed_fast(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """A hotel-injected channel literally named speed_fast is recomputed
        by the default pressure method: warn naming the remedy, but keep the
        overwrite behavior itself unchanged (M10)."""
        pf = _SpeedStubPFile()
        pf.inject_hotel("speed_fast", np.full(len(pf.t_fast), 0.35), fast=True)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(tmp_path / "test.p", self._config(tmp_path), None, output_dirs)

        assert "hotel merge injected channel 'speed_fast'" in caplog.text
        assert "speed.method: 'hotel'" in caplog.text
        assert "speed.hotel_var" in caplog.text
        # Overwrite unchanged: speed_fast is the recomputed |dP/dt| (0.5),
        # not the hotel 0.35.
        np.testing.assert_allclose(
            np.median(pf.channels["speed_fast"][1000:-1000]), 0.5, atol=0.02
        )

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_warns_when_recompute_overwrites_hotel_w_slow(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        pf = _SpeedStubPFile()
        pf.inject_hotel("W_slow", np.full(len(pf.t_slow), 0.4), fast=False)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(tmp_path / "test.p", self._config(tmp_path), None, output_dirs)

        assert "hotel merge injected channel 'W_slow'" in caplog.text
        assert "always recomputes it as smoothed |dP/dt|" in caplog.text

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_w_slow_warns_even_when_method_hotel(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """W_slow is recomputed as smoothed |dP/dt| regardless of method —
        method='hotel' does not rescue a hotel-injected W_slow, so the
        warning must fire unconditionally."""
        pf = _SpeedStubPFile()
        pf.inject_hotel("speed", np.full(len(pf.t_fast), 0.35), fast=True)
        pf.inject_hotel("W_slow", np.full(len(pf.t_slow), 0.4), fast=False)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="hotel"),
                None,
                output_dirs,
            )

        assert "hotel merge injected channel 'W_slow'" in caplog.text
        # The hotel W_slow (0.4) really was replaced by |dP/dt| (0.5).
        np.testing.assert_allclose(
            np.median(np.abs(pf.channels["W_slow"][100:-100])), 0.5, atol=0.02
        )

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_no_warning_when_method_hotel(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """method='hotel' consuming its channel, with no hotel-injected
        speed_fast/W_slow literals — nothing is discarded, no warning."""
        pf = _SpeedStubPFile()
        pf.inject_hotel("speed", np.full(len(pf.t_fast), 0.35), fast=True)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="hotel"),
                None,
                output_dirs,
            )

        assert "hotel merge injected channel" not in caplog.text
        np.testing.assert_allclose(
            np.median(pf.channels["speed_fast"][1000:-1000]), 0.35, atol=1e-3
        )

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_speed_fast_discarded_warns_when_hotel_var_differs(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """method='hotel' consuming 'speed' (default hotel_var) still
        clobbers a hotel-injected literal speed_fast — warn, naming the
        speed.hotel_var: 'speed_fast' remedy."""
        pf = _SpeedStubPFile()
        pf.inject_hotel("speed", np.full(len(pf.t_fast), 0.35), fast=True)
        pf.inject_hotel("speed_fast", np.full(len(pf.t_fast), 0.99), fast=True)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="hotel"),
                None,
                output_dirs,
            )

        assert "hotel merge injected channel 'speed_fast'" in caplog.text
        assert "speed.hotel_var: 'speed_fast'" in caplog.text
        # It consumed 'speed' (0.35), discarding the injected 0.99.
        np.testing.assert_allclose(
            np.median(pf.channels["speed_fast"][1000:-1000]), 0.35, atol=1e-3
        )

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_no_warning_when_hotel_var_consumes_speed_fast(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """hotel_var='speed_fast' actually consumes the injected channel —
        nothing is discarded, so no warning."""
        pf = _SpeedStubPFile()
        pf.inject_hotel("speed_fast", np.full(len(pf.t_fast), 0.35), fast=True)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="hotel", hotel_var="speed_fast"),
                None,
                output_dirs,
            )

        assert "hotel merge injected channel" not in caplog.text
        np.testing.assert_allclose(
            np.median(pf.channels["speed_fast"][1000:-1000]), 0.35, atol=1e-3
        )

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_hotel_speed_failure_aborts_file(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """An unusable hotel speed (all-NaN channel) must abort the file
        with a recorded error — NOT fall through to downstream diss/chi,
        which would silently recompute pressure |dP/dt| (the U^4 silent
        substitution M10 exists to prevent). Batch containment lives in the
        run loop's per-file isolation, mirroring the PFile-load failure."""
        pf = _SpeedStubPFile()
        pf.inject_hotel("speed", np.full(len(pf.t_fast), np.nan), fast=True)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}

        with caplog.at_level(logging.ERROR, logger="odas_tpw.perturb.pipeline"):
            result = process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="hotel"),
                None,
                output_dirs,
            )

        assert any(e.startswith("speed:") for e in result.get("errors", [])), result
        assert result["profiles"] == []
        assert result["diss"] == []
        assert "speed_fast" not in pf.channels  # nothing injected
        assert "speed channel computation failed" in caplog.text
        # Profile detection must not have run — the file was aborted early.
        mock_get_prof.assert_not_called()

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_em_all_nan_aborts_file(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """PR #139 P1: an all-NaN U_EM used to sail through _slow_to_fast's
        cutout fill as a finite 0.05 m/s array with provenance 'em', so the
        explicit-method abort never fired. It must now error and abort."""
        pf = _SpeedStubPFile()
        pf.channels["U_EM"] = np.full(len(pf.t_slow), np.nan)
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        (tmp_path / "diss").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles", "diss": tmp_path / "diss"}

        with caplog.at_level(logging.ERROR, logger="odas_tpw.perturb.pipeline"):
            result = process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="em"),
                None,
                output_dirs,
            )

        assert any(e.startswith("speed:") for e in result.get("errors", [])), result
        assert result["profiles"] == []
        assert result["diss"] == []
        assert "speed_fast" not in pf.channels
        assert "no finite samples" in caplog.text
        mock_get_prof.assert_not_called()

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_constant_nan_value_aborts_file(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        """PR #139 P1: a non-finite speed.value must abort the file instead
        of publishing a floored NaN as 'constant:nan'."""
        pf = _SpeedStubPFile()
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.ERROR, logger="odas_tpw.perturb.pipeline"):
            result = process_file(
                tmp_path / "test.p",
                self._config(tmp_path, method="constant", value=float("nan")),
                None,
                output_dirs,
            )

        assert any(e.startswith("speed:") for e in result.get("errors", [])), result
        assert result["profiles"] == []
        assert "speed_fast" not in pf.channels
        assert "is not finite" in caplog.text
        mock_get_prof.assert_not_called()

    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_no_warning_without_hotel_channels(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, tmp_path, caplog
    ):
        pf = _SpeedStubPFile()
        mock_pfile_cls.return_value = pf
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        with caplog.at_level(logging.WARNING, logger="odas_tpw.perturb.pipeline"):
            process_file(tmp_path / "test.p", self._config(tmp_path), None, output_dirs)

        assert "hotel merge injected channel" not in caplog.text

    @patch(
        "odas_tpw.rsi.profile.extract_profiles",
        return_value=([Path("/fake/prof.nc")], [{}]),
    )
    @patch("odas_tpw.rsi.profile.get_profiles", return_value=[(0, 639)])
    @patch("odas_tpw.rsi.profile._smooth_fall_rate", return_value=np.zeros(640))
    @patch("odas_tpw.rsi.p_file.PFile")
    def test_hotel_speed_end_to_end_provenance(
        self, mock_pfile_cls, mock_smooth, mock_get_prof, mock_extract, tmp_path
    ):
        """Hotel file -> real merge (the module docstring's m_speed: 'speed'
        example) -> speed.method='hotel' -> per-profile NetCDF attrs carry
        speed_method='hotel' / speed_source='hotel:speed' via extract_profiles
        extra_attrs (the W1b provenance mechanism)."""
        from odas_tpw.perturb.hotel import HotelData

        pf = _SpeedStubPFile()
        mock_pfile_cls.return_value = pf
        hotel = HotelData(
            time=np.linspace(0.0, 10.0, 50),
            channels={"m_speed": np.full(50, 0.35)},
            time_is_relative=True,
        )
        # max_gap is required; "unlimited" keeps this test on the pre-gating
        # semantics it was written against (it is about speed provenance, not
        # about gaps).
        hotel_cfg = {"channels": {"m_speed": "speed"}, "max_gap": "unlimited"}
        (tmp_path / "profiles").mkdir(parents=True, exist_ok=True)
        output_dirs = {"profiles": tmp_path / "profiles"}

        process_file(
            tmp_path / "test.p",
            self._config(tmp_path, method="hotel"),
            None,
            output_dirs,
            hotel_data=hotel,
            hotel_cfg=hotel_cfg,
        )

        # The merge registered the hotel channel on the fast grid (default
        # hotel.fast_channels)...
        assert pf.channel_info["speed"]["type"] == "hotel"
        assert pf.is_fast("speed")
        # ...the speed stage consumed it...
        np.testing.assert_allclose(
            np.median(pf.channels["speed_fast"][1000:-1000]), 0.35, atol=1e-3
        )
        # ...and stamped the full provenance into the per-profile NetCDFs.
        kwargs = mock_extract.call_args.kwargs
        assert kwargs["extra_attrs"] == {
            "speed_method": "hotel",
            "speed_source": "hotel:speed",
        }


# ---------------------------------------------------------------------------
# run_pipeline tests
# ---------------------------------------------------------------------------


class TestRunPipeline:
    """Tests for run_pipeline using mocked stage runners."""

    def _base_config(self, tmp_path):
        return {
            "files": {
                "output_root": str(tmp_path),
                "p_file_root": str(tmp_path),
                "trim": True,
                "merge": False,
            },
            "profiles": {},
            "epsilon": {},
            "chi": {"enable": False},
            "ctd": {"enable": False},
            "gps": {},
            "parallel": {"jobs": 1},
            "binning": {},
        }

    def test_no_files(self, tmp_path, caplog):
        """run_pipeline with empty file list logs 'No .p files found'."""
        config = self._base_config(tmp_path)
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            run_pipeline(config, p_files=[])
        assert "No .p files found" in caplog.text

    @patch(
        "odas_tpw.perturb.pipeline.process_file",
        return_value={
            "source": "test.p",
            "profiles": [],
            "diss": [],
            "chi": [],
        },
    )
    @patch("odas_tpw.perturb.pipeline._setup_output_dirs", return_value={})
    @patch("odas_tpw.perturb.gps.create_gps", return_value=None)
    @patch("odas_tpw.perturb.pipeline.run_trim")
    def test_trim_disabled(self, mock_run_trim, mock_gps, mock_dirs, mock_proc, tmp_path):
        """files.trim=False skips run_trim call."""
        config = self._base_config(tmp_path)
        config["files"]["trim"] = False
        run_pipeline(config, p_files=[Path("dummy.p")])
        mock_run_trim.assert_not_called()

    @patch(
        "odas_tpw.perturb.pipeline.process_file",
        return_value={"source": "test.p", "profiles": [], "diss": [], "chi": []},
    )
    @patch("odas_tpw.perturb.pipeline._setup_output_dirs", return_value={})
    @patch("odas_tpw.perturb.gps.create_gps", return_value=None)
    def test_duplicate_basenames_get_distinct_output_stems(
        self, mock_gps, mock_dirs, mock_proc, tmp_path
    ):
        """Same basename in different folders must not collide after trim/merge."""
        root = tmp_path / "vmp"
        p1 = root / "SN001" / "cast.p"
        p2 = root / "SN002" / "cast.p"
        p1.parent.mkdir(parents=True)
        p2.parent.mkdir(parents=True)
        p1.touch()
        p2.touch()

        config = self._base_config(tmp_path)
        config["files"]["p_file_root"] = str(root)
        config["files"]["trim"] = False

        run_pipeline(config, p_files=[p1, p2])

        stems = [call.kwargs["output_stem"] for call in mock_proc.call_args_list]
        assert stems == ["SN001__cast", "SN002__cast"]

    @patch(
        "odas_tpw.perturb.pipeline.process_file",
        return_value={"source": "test.p", "profiles": [], "diss": [], "chi": []},
    )
    @patch("odas_tpw.perturb.pipeline._setup_output_dirs", return_value={})
    @patch("odas_tpw.perturb.gps.create_gps", return_value=None)
    def test_trim_merge_preserves_distinct_output_stems_and_instruments(
        self, mock_gps, mock_dirs, mock_proc, tmp_path
    ):
        """Merged chains and singleton files keep distinct stems and instrument keys."""
        root = tmp_path / "vmp"
        (root / "SN001").mkdir(parents=True)
        (root / "SN002").mkdir(parents=True)
        _make_p_file(root / "SN001" / "cast_0001.p", file_number=1)
        _make_p_file(root / "SN001" / "cast_0002.p", file_number=2)
        _make_p_file(root / "SN002" / "cast.p", file_number=10)

        config = self._base_config(tmp_path)
        config["files"]["p_file_root"] = str(root)
        config["files"]["merge"] = True

        run_pipeline(config, p_files=sorted(root.glob("**/*.p")))

        calls = mock_proc.call_args_list
        stems = [call.kwargs["output_stem"] for call in calls]
        instrument_keys = [call.kwargs["instrument_key"] for call in calls]
        assert stems == ["SN001__cast_0001", "SN002__cast"]
        assert instrument_keys == ["SN001", "SN002"]


class TestNanExcludedProbes:
    """Tests for the per-instrument shear-probe exclusion helper."""

    def _make_diss_ds(self):
        import xarray as xr

        # 2 probes x 5 windows of plausible epsilon values
        epsilon = np.array(
            [[1e-7, 2e-7, 3e-7, 4e-7, 5e-7], [1e-9, 2e-9, 3e-9, 4e-9, 5e-9]],
            dtype=np.float64,
        )
        return xr.Dataset(
            {"epsilon": (["probe", "time"], epsilon)},
            coords={"probe": ["sh1", "sh2"], "time": np.arange(5, dtype=float)},
        )

    def test_excludes_named_probe(self):
        from odas_tpw.perturb.pipeline import _nan_excluded_probes

        ds = self._make_diss_ds()
        _nan_excluded_probes(ds, ["sh2"], "test.p")
        eps = ds["epsilon"].values
        assert np.all(np.isfinite(eps[0]))
        assert np.all(np.isnan(eps[1]))

    def test_unknown_probe_warns_but_does_not_raise(self, caplog):
        from odas_tpw.perturb.pipeline import _nan_excluded_probes

        ds = self._make_diss_ds()
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _nan_excluded_probes(ds, ["sh3"], "test.p")
        assert "not present" in caplog.text
        # Original data preserved
        assert np.all(np.isfinite(ds["epsilon"].values))

    def test_also_masks_e_n_companion_variables(self):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _nan_excluded_probes

        ds = self._make_diss_ds()
        # Add e_1/e_2 companions like mk_epsilon_mean would create
        ds["e_1"] = xr.DataArray(ds["epsilon"].isel(probe=0).values, dims=["time"])
        ds["e_2"] = xr.DataArray(ds["epsilon"].isel(probe=1).values, dims=["time"])

        _nan_excluded_probes(ds, ["sh1"], "test.p")
        assert np.all(np.isnan(ds["e_1"].values))
        assert np.all(np.isfinite(ds["e_2"].values))

    def test_no_op_when_no_epsilon_in_dataset(self):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _nan_excluded_probes

        ds = xr.Dataset()
        # Should silently return without error
        _nan_excluded_probes(ds, ["sh1"], "test.p")


class TestApplyFomCut:
    """Tests for ``_apply_fom_cut`` per-probe per-segment FOM mask."""

    def _make_diss_ds(self):
        import xarray as xr

        # 2 probes x 5 segments. probe 0 fom=[0.5, 1, 5, 10, 0.8],
        # probe 1 fom=[0.5, 0.5, 0.5, 50, 0.5]. With fom_max=2.0:
        #   probe 0 bad at segs 2, 3.
        #   probe 1 bad at seg 3.
        fom = np.array(
            [[0.5, 1.0, 5.0, 10.0, 0.8], [0.5, 0.5, 0.5, 50.0, 0.5]],
            dtype=np.float64,
        )
        epsilon = np.full_like(fom, 1e-9)
        return xr.Dataset(
            {
                "epsilon": (["probe", "time"], epsilon),
                "fom": (["probe", "time"], fom),
                "e_1": (["time"], epsilon[0].copy()),
                "e_2": (["time"], epsilon[1].copy()),
            },
            coords={"probe": ["sh1", "sh2"], "time": np.arange(5, dtype=float)},
        )

    def test_per_probe_per_segment_mask(self):
        from odas_tpw.perturb.pipeline import _apply_fom_cut

        ds = self._make_diss_ds()
        n = _apply_fom_cut(ds, fom_max=2.0, file_label="test.p")
        # 2 cells from probe 0 + 1 cell from probe 1 = 3
        assert n == 3
        eps = ds["epsilon"].values
        assert np.isnan(eps[0, 2]) and np.isnan(eps[0, 3])
        assert np.isfinite(eps[0, 0]) and np.isfinite(eps[0, 1]) and np.isfinite(eps[0, 4])
        assert np.isnan(eps[1, 3])
        assert np.isfinite(eps[1, [0, 1, 2, 4]]).all()

    def test_companions_mirror_per_probe_mask(self):
        from odas_tpw.perturb.pipeline import _apply_fom_cut

        ds = self._make_diss_ds()
        _apply_fom_cut(ds, fom_max=2.0, file_label="test.p")
        e1 = ds["e_1"].values
        e2 = ds["e_2"].values
        # e_1 follows probe 0's mask (bad at 2, 3); e_2 follows probe 1's (bad at 3)
        assert np.isnan(e1[2]) and np.isnan(e1[3])
        assert np.isfinite(e1[[0, 1, 4]]).all()
        assert np.isnan(e2[3]) and np.isfinite(e2[[0, 1, 2, 4]]).all()

    def test_fom_var_left_untouched(self):
        from odas_tpw.perturb.pipeline import _apply_fom_cut

        ds = self._make_diss_ds()
        original = ds["fom"].values.copy()
        _apply_fom_cut(ds, fom_max=2.0, file_label="test.p")
        # fom is left intact -- it's diagnostic, used by other tools
        np.testing.assert_array_equal(ds["fom"].values, original)

    def test_no_op_when_fom_absent(self):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _apply_fom_cut

        ds = xr.Dataset({"epsilon": (("time",), np.ones(3))})
        assert _apply_fom_cut(ds, fom_max=2.0, file_label="test.p") == 0

    def test_chi_dataset_path(self):
        """Same helper applies to chi datasets (chi + chi_N companions)."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _apply_fom_cut

        fom = np.array(
            [[0.5, 50.0], [0.5, 0.5]],
            dtype=np.float64,
        )
        chi = np.full_like(fom, 1e-9)
        ds = xr.Dataset(
            {
                "chi": (["probe", "time"], chi),
                "fom": (["probe", "time"], fom),
                "chi_1": (["time"], chi[0].copy()),
                "chi_2": (["time"], chi[1].copy()),
            },
            coords={"probe": ["t1", "t2"], "time": np.arange(2, dtype=float)},
        )
        assert _apply_fom_cut(ds, fom_max=2.0, file_label="test.p") == 1
        assert np.isnan(ds["chi"].values[0, 1])
        assert np.isnan(ds["chi_1"].values[1])
        assert np.isfinite(ds["chi"].values[1, :]).all()


class TestCopyProfileScalars:
    """Tests for the per-profile scalar copy helper."""

    def test_copies_present_scalars(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _copy_profile_scalars

        prof_path = tmp_path / "src.nc"
        src = xr.Dataset(
            {
                "lat": ((), 7.0),
                "lon": ((), 134.0),
                "stime": ((), 1767225600.0),
                "etime": ((), 1767225700.0),
                "ignored_array": (["t"], np.zeros(3)),
            }
        )
        src.to_netcdf(prof_path)

        target = xr.Dataset({"epsilon": (["t"], np.zeros(3))})
        _copy_profile_scalars(prof_path, target)
        for sname in ("lat", "lon", "stime", "etime"):
            assert sname in target.data_vars
            assert target[sname].ndim == 0
        # 1-D arrays must not be picked up as scalars.
        assert "ignored_array" not in target.data_vars

    def test_silently_swallows_missing_file(self, tmp_path):
        """Older runs / external NCs without scalars must not raise."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _copy_profile_scalars

        target = xr.Dataset()
        _copy_profile_scalars(tmp_path / "does_not_exist.nc", target)
        assert len(target.data_vars) == 0

    def test_skips_non_scalar_named_vars(self, tmp_path):
        """A 1-D ``lat`` (e.g. fast-rate channel snapshot) must not be
        treated as the per-profile scalar."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _copy_profile_scalars

        prof_path = tmp_path / "src.nc"
        xr.Dataset({"lat": (["t"], np.array([1.0, 2.0, 3.0]))}).to_netcdf(prof_path)

        target = xr.Dataset()
        _copy_profile_scalars(prof_path, target)
        assert "lat" not in target.data_vars


class TestAdjustProfileBounds:
    """Tests for top_trim/bottom hooks that push profile bounds inward."""

    def _make_pf(self, n_slow=2000, fs_slow=64.0, fs_fast=512.0, max_depth=200.0):
        ratio = int(fs_fast / fs_slow)
        n_fast = n_slow * ratio
        # Triangle profile: 0 -> max_depth -> 0
        half = n_slow // 2
        P = np.concatenate(
            [
                np.linspace(0.0, max_depth, half),
                np.linspace(max_depth, 0.0, n_slow - half),
            ]
        )
        t_slow = np.arange(n_slow) / fs_slow
        t_fast = np.arange(n_fast) / fs_fast

        # Quiet baseline noise; high variance only in top 8 m of descending
        # limb. top_trim is driven by the accelerometers, so the prop-wash
        # signal lives on Ax/Ay (instrument motion), not the shear probes.
        rng = np.random.default_rng(42)
        depth_fast = np.repeat(P, ratio)
        top_mask = (depth_fast < 8.0) & (np.arange(n_fast) < half * ratio)
        ax = rng.standard_normal(n_fast) * 0.01
        ax = np.where(top_mask, rng.standard_normal(n_fast) * 5.0, ax)
        ay = rng.standard_normal(n_fast) * 0.01
        ay = np.where(top_mask, rng.standard_normal(n_fast) * 5.0, ay)

        pf = MagicMock()
        pf.fs_slow = fs_slow
        pf.fs_fast = fs_fast
        pf.t_slow = t_slow
        pf.t_fast = t_fast
        pf.channels = {
            "P": P,
            "sh1": rng.standard_normal(n_fast) * 0.01,
            "sh2": rng.standard_normal(n_fast) * 0.01,
            "Ax": ax,
            "Ay": ay,
        }
        pf.is_fast = lambda ch: ch in {"sh1", "sh2", "Ax", "Ay"}
        return pf, half

    def test_disabled_returns_unchanged(self):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, half = self._make_pf()
        profiles = [(10, half - 1)]
        out = _adjust_profile_bounds(profiles, pf, {"enable": False}, {"enable": False}, "x.p")
        assert out == profiles

    def test_top_trim_pushes_start_forward(self):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, half = self._make_pf()
        profiles = [(10, half - 1)]
        top_cfg = {"enable": True, "dz": 0.5, "min_depth": 1.0, "max_depth": 30.0, "quantile": 0.6}
        out = _adjust_profile_bounds(profiles, pf, top_cfg, {"enable": False}, "x.p")
        assert out[0][0] > profiles[0][0]
        assert out[0][1] == profiles[0][1]

    def test_top_trim_clipped_to_profile(self):
        """If top_trim depth lies past profile end, leave start unchanged."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, _half = self._make_pf()
        # Tiny profile spanning samples 10..20 — entirely inside the top 8 m
        # noise band. compute_trim_depth would push past the end, which the
        # adjuster must reject (candidate < e_slow).
        profiles = [(10, 20)]
        top_cfg = {"enable": True, "dz": 0.5, "min_depth": 1.0, "max_depth": 30.0, "quantile": 0.6}
        out = _adjust_profile_bounds(profiles, pf, top_cfg, {"enable": False}, "x.p")
        # Bounds must remain valid (start < end)
        assert out[0][0] <= out[0][1]

    def test_no_pressure_returns_unchanged(self):
        """Missing 'P' channel short-circuits the adjuster."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.channels = {}  # no P
        profiles = [(0, 100)]
        out = _adjust_profile_bounds(profiles, pf, {"enable": True}, {"enable": True}, "x.p")
        assert out == profiles

    def test_p_fast_length_mismatch_repeated(self):
        """P_fast longer than t_fast is truncated; shorter is padded."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        # Build a pf where P_fast (via repeat) overshoots t_fast
        rng = np.random.default_rng(7)
        n_slow = 200
        ratio = 8
        # t_fast intentionally shorter than n_slow * ratio so the repeat path
        # has to truncate to len(t_fast).
        t_slow = np.arange(n_slow) / 64.0
        t_fast = np.arange(n_slow * ratio - 5) / 512.0
        n_fast = len(t_fast)
        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = t_slow
        pf.t_fast = t_fast
        pf.channels = {
            "P": np.linspace(0.0, 50.0, n_slow),
            "sh1": rng.standard_normal(n_fast) * 0.01,
        }
        pf.is_fast = lambda ch: ch == "sh1"

        # Don't care about top_trim succeeding — just that the length-mismatch
        # branch executes without raising.
        out = _adjust_profile_bounds(
            [(10, 100)],
            pf,
            {"enable": True, "dz": 0.5, "min_depth": 1.0, "max_depth": 30.0, "quantile": 0.6},
            {"enable": False},
            "x.p",
        )
        assert len(out) == 1

    def test_p_fast_shorter_than_t_fast_padded(self):
        """P_fast shorter than t_fast hits the concatenate-pad branch."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        n_slow = 100
        ratio = 8
        t_fast = np.arange(n_slow * ratio + 7) / 512.0
        n_fast = len(t_fast)
        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = np.arange(n_slow) / 64.0
        pf.t_fast = t_fast
        pf.channels = {
            "P": np.linspace(0.0, 50.0, n_slow),
            "sh1": np.zeros(n_fast),
        }
        pf.is_fast = lambda ch: ch == "sh1"
        out = _adjust_profile_bounds(
            [(0, n_slow - 1)],
            pf,
            {"enable": True},
            {"enable": False},
            "x.p",
        )
        assert len(out) == 1

    def _make_short_cast_pf(self, span_m):
        """A single descent of `span_m` dbar at ~1 dbar/s, SUNRISE-like."""
        n_slow = 1400
        ratio = 8
        rng = np.random.default_rng(3)
        P = np.linspace(0.2, span_m, n_slow)
        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = np.arange(n_slow) / 64.0
        pf.t_fast = np.arange(n_slow * ratio) / 512.0
        pf.channels = {
            "P": P,
            "Ax": rng.standard_normal(n_slow * ratio),
            "Ay": rng.standard_normal(n_slow * ratio),
        }
        pf.is_fast = lambda ch: ch in ("Ax", "Ay")
        return pf, n_slow

    def test_residual_window_too_long_for_cast_warns(self, caplog):
        """A residual window that is a large fraction of the cast is flagged.

        It says what is known and no more: the evidence for "the window
        absorbs the wash" (SUNRISE: "peak residual ratio from 6.1x to 2.3x")
        was measured with the zero-padded moving mean and mostly carries that
        artifact (#284 M18), so the warning names no mechanism and gives no
        advice to shorten the window.
        """
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_short_cast_pf(span_m=20.0)
        cfg = {
            "enable": True,
            "use_fall_rate_residual": True,
            "residual_smooth_m": 6.0,  # 30% of a 20 m cast
            "max_depth": 18.0,
        }
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "short.p")
        (record,) = [r for r in caplog.records if "residual_smooth_m" in r.getMessage()]
        text = record.getMessage()
        assert "residual_smooth_m=6.0 m is 3" in text and "(more than 30%)" in text
        assert "has not been re-measured" in text
        for claim in ("absorbs", "under-trim", "Shorten", "shorten"):
            assert claim not in text, claim

    def test_residual_window_ok_for_long_cast_silent(self, caplog):
        """The same 6 m window on an ASTRAL-length cast must NOT warn."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_short_cast_pf(span_m=200.0)
        cfg = {
            "enable": True,
            "use_fall_rate_residual": True,
            "residual_smooth_m": 6.0,  # 3% of a 200 m cast
            "max_depth": 80.0,
        }
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "long.p")
        assert "residual_smooth_m" not in caplog.text

    def test_residual_window_warning_emitted_once_per_file(self, caplog):
        """Many profiles in one file produce one warning, not one each."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_short_cast_pf(span_m=20.0)
        cfg = {
            "enable": True,
            "use_fall_rate_residual": True,
            "residual_smooth_m": 6.0,
            "max_depth": 18.0,
        }
        third = n_slow // 3
        profiles = [(0, third - 1), (third, 2 * third - 1), (2 * third, n_slow - 1)]
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds(profiles, pf, cfg, {"enable": False}, "short.p")
        assert caplog.text.count("residual_smooth_m") == 1

    # -- #284 M18: the residual voter's moving mean must not be zero-padded --

    @staticmethod
    def _make_synthetic_cast_pf(seed, wash_amp=0.0, wash_efold_m=3.0, span_m=35.0):
        """A descent at a steady 0.9 dbar/s from its FIRST sample (0.5 dbar).

        Fall-rate noise is white, 0.007 dbar/s (the SUNRISE interior value),
        times ``1 + wash_amp * exp(-z / wash_efold_m)``: no launch transient,
        and no wash at all unless *wash_amp* > 0.
        """
        fs_slow, ratio, w0, sb = 64.0, 8, 0.9, 0.007
        rng = np.random.default_rng(seed)
        n_slow = int(span_m / w0 * fs_slow)
        z_nominal = 0.5 + np.arange(n_slow) * w0 / fs_slow
        sigma = sb * (1.0 + wash_amp * np.exp(-z_nominal / wash_efold_m))
        P = 0.5 + np.cumsum(w0 + sigma * rng.standard_normal(n_slow)) / fs_slow
        pf = MagicMock()
        pf.fs_slow = fs_slow
        pf.fs_fast = fs_slow * ratio
        pf.t_slow = np.arange(n_slow) / fs_slow
        pf.t_fast = np.arange(n_slow * ratio) / pf.fs_fast
        pf.channels = {"P": P}  # no vibration channels: the residual votes alone
        pf.is_fast = lambda ch: False
        return pf, n_slow

    def _residual_trim_depths(self, n_casts, **cast_kwargs):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        cfg = {"enable": True, "use_fall_rate_residual": True, "residual_smooth_m": 6.0}
        out = []
        for seed in range(n_casts):
            pf, n_slow = self._make_synthetic_cast_pf(seed, **cast_kwargs)
            ((s, _e),) = _adjust_profile_bounds(
                [(0, n_slow - 1)], pf, cfg, {"enable": False}, "synthetic.p"
            )
            out.append(float(pf.channels["P"][s]))
        return np.array(out)

    def test_steady_cast_has_no_manufactured_wash(self):
        """A wash-free cast must not be trimmed by the residual voter.

        The zero-padded moving mean ramped the baseline from ~w/2 at the first
        sample, a residual whose bin std is w*dz/(window*sqrt(12)) = 3x the
        background at the 6 m default: every such cast was trimmed to 4.0
        dbar (cast start + window/2 + a bin). The truth is "no wash", which
        compute_trim_depth reports as min_depth (1.0 dbar).
        """
        depths = self._residual_trim_depths(40)
        assert np.median(depths) <= 1.01
        assert np.percentile(depths, 90) <= 1.5

    def test_real_decaying_wash_is_still_found(self):
        """The corrected mean must not hide a wash that is really there.

        Fall-rate fluctuations 10x the background at the surface, e-folding in
        3 m, fall to the detector's 2x threshold at 3 ln 9 = 6.6 m.
        """
        depths = self._residual_trim_depths(40, wash_amp=9.0)
        assert 5.5 <= np.median(depths) <= 7.5
        assert np.percentile(depths, 10) >= 4.5

    def _make_towyo_pf(self, vertical_at=4.0, span_m=22.0, start_deg=20.0):
        """A tow-yo VMP cast: launched near-horizontal, pitching down."""
        n_slow = 1400
        ratio = 8
        rng = np.random.default_rng(5)
        P = np.linspace(0.1, span_m, n_slow)
        frac = np.clip(P / vertical_at, 0.0, 1.0)
        incl = start_deg + (85.0 - start_deg) * frac
        incl[vertical_at < P] = 88.0
        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = np.arange(n_slow) / 64.0
        pf.t_fast = np.arange(n_slow * ratio) / 512.0
        pf.channels = {
            "P": P,
            "Incl_Y": incl,
            "Ax": rng.standard_normal(n_slow * ratio),
            "Ay": rng.standard_normal(n_slow * ratio),
        }
        pf.is_fast = lambda ch: ch in ("Ax", "Ay")
        return pf, n_slow

    def test_inclinometer_voter_deepens_the_trim(self):
        """A tow-yo cast is trimmed to the vertical depth plus the margin."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf(vertical_at=4.0)
        P = pf.channels["P"]
        base = {"enable": True, "use_fall_rate_residual": False, "max_depth": 18.0}
        off = _adjust_profile_bounds([(0, n_slow - 1)], pf, base, {"enable": False}, "t.p")
        on_cfg = dict(base, use_inclinometer=True, incl_margin_m=2.0)
        on = _adjust_profile_bounds([(0, n_slow - 1)], pf, on_cfg, {"enable": False}, "t.p")
        assert float(P[on[0][0]]) > float(P[off[0][0]])
        assert float(P[on[0][0]]) == pytest.approx(6.0, abs=0.3)

    def test_inclinometer_voter_tracks_the_cast(self):
        """The per-cast answer follows the cast — the reason a flat floor
        cannot do this job (SUNRISE spread was 2.7-5.7 m)."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        cfg = {"enable": True, "use_fall_rate_residual": False, "max_depth": 18.0,
               "use_inclinometer": True, "incl_margin_m": 2.0}
        got = []
        for vz in (2.7, 5.7):
            pf, n_slow = self._make_towyo_pf(vertical_at=vz)
            out = _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "t.p")
            got.append(float(pf.channels["P"][out[0][0]]))
        assert got[1] - got[0] == pytest.approx(3.0, abs=0.5)

    def test_inclinometer_voter_off_by_default(self):
        """Default config must not change existing campaigns."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf(vertical_at=4.0)
        cfg = {"enable": True, "use_fall_rate_residual": False, "max_depth": 18.0}
        out = _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "t.p")
        assert float(pf.channels["P"][out[0][0]]) < 5.0

    def test_inclinometer_missing_channel_warns_and_continues(self, caplog):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf()
        del pf.channels["Incl_Y"]
        cfg = {"enable": True, "use_fall_rate_residual": False, "use_inclinometer": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            out = _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "t.p")
        assert "Incl_Y" in caplog.text and "absent" in caplog.text
        assert len(out) == 1

    def test_inclinometer_rate_mismatch_warns_and_deactivates(self, caplog):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf()
        pf.channels["Incl_Y"] = pf.channels["Incl_Y"][:100]
        cfg = {"enable": True, "use_fall_rate_residual": False, "use_inclinometer": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "t.p")
        assert "same rate" in caplog.text

    def test_frozen_inclinometer_is_reported_not_silent(self, caplog):
        """VMP SN 412 froze Incl_Y within each cast in SUNRISE 2021/2022.
        Frozen ABOVE the threshold is the dangerous case: it mimics 'already
        vertical', so the voter abstains and the cast keeps its worthless
        first metres. That must be reported."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf()
        pf.channels["Incl_Y"] = np.full(n_slow, 89.0)
        cfg = {"enable": True, "use_fall_rate_residual": False, "use_inclinometer": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "sn412.p")
        assert "frozen" in caplog.text
        assert "did not come vertical" not in caplog.text   # not misfiled

    def test_frozen_low_reported_as_frozen_not_never_vertical(self, caplog):
        """A frozen channel must be diagnosed as frozen even when its value
        is below threshold, so the operator looks at the sensor rather than
        at the deployment."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf()
        pf.channels["Incl_Y"] = np.full(n_slow, 20.0)
        cfg = {"enable": True, "use_fall_rate_residual": False, "use_inclinometer": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "sn412.p")
        assert "frozen" in caplog.text
        assert "did not come vertical" not in caplog.text

    def test_never_vertical_profiles_are_reported(self, caplog):
        """A cast that never comes vertical has no usable shear epsilon; it
        must be named, not silently kept."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, n_slow = self._make_towyo_pf()
        pf.channels["Incl_Y"] = np.linspace(10.0, 40.0, n_slow)
        cfg = {"enable": True, "use_fall_rate_residual": False, "use_inclinometer": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            _adjust_profile_bounds([(0, n_slow - 1)], pf, cfg, {"enable": False}, "t.p")
        assert "did not come vertical" in caplog.text

    def test_top_trim_exception_logged_and_swallowed(self, caplog):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        pf, _half = self._make_pf()
        # Pass an invalid kwarg into top_trim_cfg; compute_trim_depth raises
        # TypeError, which the adjuster catches and logs.
        bad_cfg = {"enable": True, "this_is_not_a_real_param": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            out = _adjust_profile_bounds([(10, 100)], pf, bad_cfg, {"enable": False}, "x.p")
        assert out[0] == (10, 100)
        assert "top_trim failed" in caplog.text

    def test_bottom_pushes_end_backward(self):
        """Synthetic crash spike near the bottom pulls e_slow back."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        rng = np.random.default_rng(0)
        n_slow = 2000
        ratio = 8
        n_fast = n_slow * ratio
        # Monotonic-down profile so the slow-index→pressure mapping is simple
        P = np.linspace(0.0, 200.0, n_slow)
        t_slow = np.arange(n_slow) / 64.0
        t_fast = np.arange(n_fast) / 512.0

        # Quiet accel everywhere except a 50-sample spike at ~95% depth
        Ax = rng.standard_normal(n_fast) * 0.01
        Ay = rng.standard_normal(n_fast) * 0.01
        crash_idx = int(0.95 * n_fast)
        Ax[crash_idx - 50 : crash_idx + 50] = 10.0
        Ay[crash_idx - 50 : crash_idx + 50] = 10.0

        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = t_slow
        pf.t_fast = t_fast
        pf.channels = {"P": P, "Ax": Ax, "Ay": Ay}
        pf.is_fast = lambda ch: ch in {"Ax", "Ay"}

        bottom_cfg = {"enable": True, "vibration_factor": 3.0, "depth_minimum": 10.0}
        profiles = [(0, n_slow - 1)]
        out = _adjust_profile_bounds(profiles, pf, {"enable": False}, bottom_cfg, "x.p")
        assert out[0][0] == 0
        assert out[0][1] < n_slow - 1

    def test_bottom_no_op_when_accel_not_fast(self):
        """If Ax/Ay aren't fast channels, bottom path is skipped silently."""
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        n_slow = 200
        ratio = 8
        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = np.arange(n_slow) / 64.0
        pf.t_fast = np.arange(n_slow * ratio) / 512.0
        pf.channels = {
            "P": np.linspace(0.0, 50.0, n_slow),
            # Ax/Ay present but flagged as slow
            "Ax": np.zeros(n_slow),
            "Ay": np.zeros(n_slow),
        }
        pf.is_fast = lambda ch: False
        out = _adjust_profile_bounds(
            [(0, n_slow - 1)], pf, {"enable": False}, {"enable": True}, "x.p"
        )
        assert out == [(0, n_slow - 1)]

    def test_bottom_exception_logged_and_swallowed(self, caplog):
        from odas_tpw.perturb.pipeline import _adjust_profile_bounds

        n_slow = 200
        ratio = 8
        n_fast = n_slow * ratio
        pf = MagicMock()
        pf.fs_slow = 64.0
        pf.fs_fast = 512.0
        pf.t_slow = np.arange(n_slow) / 64.0
        pf.t_fast = np.arange(n_fast) / 512.0
        pf.channels = {
            "P": np.linspace(0.0, 50.0, n_slow),
            "Ax": np.zeros(n_fast),
            "Ay": np.zeros(n_fast),
        }
        pf.is_fast = lambda ch: ch in {"Ax", "Ay"}
        bad_cfg = {"enable": True, "this_is_not_a_real_param": True}
        with caplog.at_level("WARNING", logger="odas_tpw.perturb.pipeline"):
            out = _adjust_profile_bounds([(0, n_slow - 1)], pf, {"enable": False}, bad_cfg, "x.p")
        assert out == [(0, n_slow - 1)]
        assert "bottom failed" in caplog.text


class TestRunCombo:
    """Tests for the combo assembly hook in run_pipeline."""

    def test_writes_combo_when_binned_dirs_present(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        prof_dir = tmp_path / "profiles_binned_00"
        prof_dir.mkdir()
        ds = xr.Dataset(
            {"T": (["bin", "profile"], np.ones((3, 1)))},
            coords={"bin": np.arange(3.0), "profile": np.arange(1)},
        )
        ds.to_netcdf(prof_dir / "binned.nc")

        _run_combo(tmp_path, prof_dir, None, None, None, {"title": "smoke"})
        out = tmp_path / "combo" / "combo.nc"
        assert out.exists()
        combo = xr.open_dataset(out)
        assert combo.attrs["title"] == "smoke"
        combo.close()

    def test_silently_skips_missing_dirs(self, tmp_path):
        from odas_tpw.perturb.pipeline import _run_combo

        # All Nones — should not raise, should not create anything
        _run_combo(tmp_path, None, None, None, None, {})
        assert not (tmp_path / "combo").exists()

    def test_ctd_combo_written(self, tmp_path):
        """ctd_dir populated => ctd_combo/combo.nc is produced."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        ctd_dir = tmp_path / "ctd_00"
        ctd_dir.mkdir()
        ds = xr.Dataset(
            {"T": (["time"], np.arange(5.0))},
            coords={"time": np.arange(5.0)},
        )
        ds.to_netcdf(ctd_dir / "file.nc")

        _run_combo(tmp_path, None, None, None, ctd_dir, {})
        assert (tmp_path / "ctd_combo" / "combo.nc").exists()

    def test_combo_exception_logged_and_reported(self, tmp_path, caplog):
        """A make_combo failure is logged, does not propagate (the other combos
        are independent products and must still be written), and is RETURNED so
        the caller can fail the run.  Before, it was logged into the stage's own
        combo.log and nothing else ever saw it -- the run exited 0 with no
        combo.nc."""
        from odas_tpw.perturb.pipeline import _run_combo

        prof_dir = tmp_path / "profiles_binned_00"
        prof_dir.mkdir()
        # Put a non-NetCDF file in there to make xr.open_dataset raise.
        (prof_dir / "broken.nc").write_bytes(b"this is not a netcdf file")
        with caplog.at_level("ERROR", logger="odas_tpw.perturb.pipeline"):
            errors = _run_combo(tmp_path, prof_dir, None, None, None, {})
        assert "combo combo" in caplog.text or "combo" in caplog.text
        assert len(errors) == 1
        assert errors[0].startswith("combo:")

    def test_ctd_combo_exception_logged_and_reported(self, tmp_path, caplog):
        """A make_ctd_combo failure is logged, swallowed, and returned."""
        from odas_tpw.perturb.pipeline import _run_combo

        ctd_dir = tmp_path / "ctd_00"
        ctd_dir.mkdir()
        (ctd_dir / "broken.nc").write_bytes(b"this is not a netcdf file")
        with caplog.at_level("ERROR", logger="odas_tpw.perturb.pipeline"):
            errors = _run_combo(tmp_path, None, None, None, ctd_dir, {})
        assert "ctd combo" in caplog.text
        assert len(errors) == 1
        assert errors[0].startswith("ctd_combo:")

    def test_combo_success_reports_no_errors(self, tmp_path):
        """The happy path must return an EMPTY list -- otherwise every clean run
        would exit non-zero and the status would be noise.  (No *config* here,
        so the combo lands in the legacy unversioned ``combo/``, not
        ``combo_00/`` -- see ``_resolve_dst``.)"""
        import numpy as np
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        prof_dir = tmp_path / "profiles_binned_00"
        prof_dir.mkdir()
        xr.Dataset(
            {"T1": (("bin", "profile"), np.ones((3, 2)))},
            coords={"bin": np.arange(3.0), "profile": np.arange(2)},
        ).to_netcdf(prof_dir / "binned.nc")
        assert _run_combo(tmp_path, prof_dir, None, None, None, {}) == []
        assert (tmp_path / "combo" / "combo.nc").exists()

    def test_combo_writes_signature_when_config_passed(self, tmp_path):
        """When _run_combo is given *config*, each produced combo dir gets a
        ``.params_sha256_<hash>`` file capturing its full upstream chain."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        prof_dir = tmp_path / "profiles_binned_00"
        prof_dir.mkdir()
        ds = xr.Dataset(
            {"T": (["bin", "profile"], np.ones((3, 1)))},
            coords={"bin": np.arange(3.0), "profile": np.arange(1)},
        )
        ds.to_netcdf(prof_dir / "binned.nc")

        _run_combo(tmp_path, prof_dir, None, None, None, {}, config={"profiles": {"P_min": 0.5}})
        combo_dirs = sorted(tmp_path.glob("combo_[0-9][0-9]"))
        assert len(combo_dirs) == 1, "exactly one versioned combo dir expected"
        sigs = list(combo_dirs[0].glob(".params_sha256_*"))
        assert len(sigs) == 1, "combo dir should carry one signature file"

    def test_combo_signature_changes_with_upstream(self, tmp_path):
        """Two configs that differ only in *profiles* must produce different
        signatures on the combo dir — proves the upstream chain is hashed."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        def _build(out_root):
            prof_dir = out_root / "profiles_binned_00"
            prof_dir.mkdir()
            ds = xr.Dataset(
                {"T": (["bin", "profile"], np.ones((3, 1)))},
                coords={"bin": np.arange(3.0), "profile": np.arange(1)},
            )
            ds.to_netcdf(prof_dir / "binned.nc")
            return prof_dir

        a = tmp_path / "a"
        b = tmp_path / "b"
        a.mkdir()
        b.mkdir()
        prof_a = _build(a)
        prof_b = _build(b)

        _run_combo(a, prof_a, None, None, None, {}, config={"profiles": {"P_min": 0.5}})
        _run_combo(b, prof_b, None, None, None, {}, config={"profiles": {"P_min": 1.5}})

        hash_a = next(next(a.glob("combo_[0-9][0-9]")).glob(".params_sha256_*")).name
        hash_b = next(next(b.glob("combo_[0-9][0-9]")).glob(".params_sha256_*")).name
        assert hash_a != hash_b

    def test_ctd_combo_writes_signature_when_config_passed(self, tmp_path):
        """The ctd_combo branch of _run_combo writes a signature when
        *config* is supplied — covers the second write_signature call."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        ctd_dir = tmp_path / "ctd_00"
        ctd_dir.mkdir()
        ds = xr.Dataset(
            {"T": (["time"], np.arange(5.0))},
            coords={"time": np.arange(5.0)},
        )
        ds.to_netcdf(ctd_dir / "file.nc")

        _run_combo(tmp_path, None, None, None, ctd_dir, {}, config={"ctd": {"bin_width": 0.5}})
        ctd_combo_dirs = sorted(tmp_path.glob("ctd_combo_[0-9][0-9]"))
        assert len(ctd_combo_dirs) == 1, "exactly one versioned ctd_combo dir expected"
        sigs = list(ctd_combo_dirs[0].glob(".params_sha256_*"))
        assert len(sigs) == 1, "ctd_combo dir should carry one signature file"

    def test_time_binned_combo_uses_lengthwise_glue(self, tmp_path):
        """When *bin_method* is ``time``, the diss/chi/profile combos must
        concatenate lengthwise (along the time dimension) — the layout used
        for moored or horizontally-flying instruments where every per-file
        binned NC is a time-series, not a (bin x profile) grid.
        """
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        prof_dir = tmp_path / "profiles_binned_00"
        prof_dir.mkdir()
        # Two per-file time-binned NetCDFs whose time vectors must concat.
        for i, t0 in enumerate([0.0, 10.0]):
            ds = xr.Dataset(
                {"T": (["time"], np.arange(5.0) + i)},
                coords={"time": t0 + np.arange(5.0)},
            )
            ds.to_netcdf(prof_dir / f"f{i}.nc")

        _run_combo(tmp_path, prof_dir, None, None, None, {}, bin_method="time")
        out = tmp_path / "combo" / "combo.nc"
        assert out.exists()
        combo = xr.open_dataset(out)
        # 10 time bins (5 per file, two files), monotonic, with the
        # CF trajectory featureType selected by make_combo.
        assert combo.sizes["time"] == 10
        assert combo.attrs["featureType"] == "trajectory"
        combo.close()

    def test_time_binned_combo_unions_sensor_sets(self, tmp_path):
        """For the moored / scalar case, two files with different sensor
        sets must merge into a wider combo — DO from file 1, Chl from
        file 2, both NaN-filled where they didn't exist."""
        import xarray as xr

        from odas_tpw.perturb.pipeline import _run_combo

        prof_dir = tmp_path / "profiles_binned_00"
        prof_dir.mkdir()
        ds1 = xr.Dataset(
            {"T": (["time"], np.array([1.0, 2.0])), "DO": (["time"], np.array([5.0, 6.0]))},
            coords={"time": np.array([0.0, 1.0])},
        )
        ds2 = xr.Dataset(
            {"T": (["time"], np.array([3.0, 4.0])), "Chl": (["time"], np.array([7.0, 8.0]))},
            coords={"time": np.array([2.0, 3.0])},
        )
        ds1.to_netcdf(prof_dir / "a.nc")
        ds2.to_netcdf(prof_dir / "b.nc")

        _run_combo(tmp_path, prof_dir, None, None, None, {}, bin_method="time")
        combo = xr.open_dataset(tmp_path / "combo" / "combo.nc")
        # Outer join: union of T, DO, Chl across files; missing-by-file
        # samples come back NaN.
        for v in ("T", "DO", "Chl"):
            assert v in combo.data_vars
        assert np.isnan(combo["DO"].values[2:]).all()
        assert np.isnan(combo["Chl"].values[:2]).all()
        combo.close()


class TestAddMixingQuantities:
    """Mixing-quantity integration on per-profile chi datasets."""

    def _make_inputs(self, tmp_path):
        import gsw
        import xarray as xr

        fs_slow = 64.0
        n = 4000
        t = np.arange(n) / fs_slow  # file-relative seconds
        P = 10.0 + 0.7 * t
        depth = -gsw.z_from_p(P, 0.0)
        # A sensor has sample noise: a noise-free curve cannot be told from an
        # interpolated record, and gets no standard error (so no K_T at the
        # default significance).
        rng = np.random.default_rng(0)
        T = 20.0 - 0.05 * depth + 1e-4 * rng.standard_normal(n)
        C = gsw.C_from_SP(np.full(n, 35.0), T, P) + 1e-4 * rng.standard_normal(n)

        units = "seconds since 2025-01-16T01:57:58"
        prof = xr.Dataset(
            {
                "P": (["time_slow"], P),
                "JAC_T": (["time_slow"], T),
                "JAC_C": (["time_slow"], C),
            },
        )
        prof["t_slow"] = xr.DataArray(t, dims=["time_slow"], attrs={"units": units})
        prof_path = tmp_path / "prof.nc"
        prof.to_netcdf(prof_path)

        win_t = np.arange(8.0, 50.0, 8.0)
        chi_ds = xr.Dataset(
            {"chiMean": (["time"], np.full(len(win_t), 1e-8))},
            coords={"t": ("time", win_t, {"units": units})},
            attrs={"diss_length": 2048, "fs_fast": 512.0},
        )
        # Distinct per-window epsilon on a slightly offset grid, so a wrong
        # pairing (off-by-one, reversed, verbatim copy) is detectable.
        eps_vals = 1e-9 * (1.0 + np.arange(len(win_t)))
        diss_ds = xr.Dataset(
            {"epsilonMean": (["time"], eps_vals)},
            coords={"t": ("time", win_t + 0.25, {"units": units})},
        )
        return chi_ds, diss_ds, prof_path

    def test_variables_added_with_real_salinity(self, tmp_path):
        from odas_tpw.perturb.pipeline import _add_mixing_quantities

        chi_ds, diss_ds, prof_path = self._make_inputs(tmp_path)
        out = _add_mixing_quantities(chi_ds, diss_ds, prof_path, file_label="t")
        for v in ("N2", "dTdz", "K_T", "Gamma", "K_rho", "epsilon_paired"):
            assert v in out
            assert np.all(np.isfinite(out[v].values))
        # epsilon_paired is the exact epsilon that entered Gamma: each chi
        # window pairs with its nearest (0.25-s offset) diss window, whose
        # values are distinct per window — a wrong pairing cannot pass.
        np.testing.assert_array_equal(out["epsilon_paired"].values, diss_ds["epsilonMean"].values)
        assert out["epsilon_paired"].attrs["units"] == "W/kg"
        np.testing.assert_allclose(out["dTdz"].values, -0.05, rtol=1e-2)
        assert "practical salinity from JAC_C" in out["N2"].attrs["comment"]
        assert np.all(out["N2"].values > 0)

    def test_no_conductivity_falls_back(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _add_mixing_quantities

        chi_ds, diss_ds, prof_path = self._make_inputs(tmp_path)
        prof = xr.open_dataset(prof_path, decode_times=False)
        prof = prof.drop_vars("JAC_C")
        prof_path2 = prof_path.parent / "prof_noc.nc"
        prof.to_netcdf(prof_path2)
        prof.close()
        out = _add_mixing_quantities(chi_ds, diss_ds, prof_path2, file_label="t")
        assert "assumed 35 PSU" in out["N2"].attrs["comment"]
        assert np.all(np.isfinite(out["N2"].values))

    def test_missing_epsilon_is_noop(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _add_mixing_quantities

        chi_ds, _, prof_path = self._make_inputs(tmp_path)
        empty = xr.Dataset()
        out = _add_mixing_quantities(chi_ds, empty, prof_path, file_label="t")
        assert "Gamma" not in out
        assert "epsilon_paired" not in out

    def test_chi_qc_drop_nans_chi_derived_mixing(self, tmp_path):
        """Audit r1-4: a QC-dropped chi segment must NaN the chi-derived mixing
        quantities (K_T, Gamma) — the pipeline applies chi QC BEFORE deriving
        them. K_rho is epsilon-derived and stays finite (gated by epsilon QC)."""
        from odas_tpw.perturb.pipeline import _add_mixing_quantities
        from odas_tpw.perturb.qc_gate import apply_qc_to_dataset

        class _StubPF:
            def __init__(self, t_slow, channels):
                self.t_slow = np.asarray(t_slow, dtype=np.float64)
                self.channels = channels
                self.channel_info = {}

        chi_ds, diss_ds, prof_path = self._make_inputs(tmp_path)
        win_t = chi_ds["t"].values  # [8, 16, 24, 32, 40, 48]
        flagged = 2  # segment centered at t=24 s
        t_slow = np.arange(4000) / 64.0
        q = (np.abs(t_slow - win_t[flagged]) <= 1.0).astype(np.uint8)
        pf = _StubPF(t_slow, {"q_drop_chi": q})

        # Pipeline order: QC the chi vars, THEN derive mixing quantities.
        apply_qc_to_dataset(
            chi_ds,
            pf,
            ["q_drop_chi"],
            2.0,
            flag_var_name="qc_drop_chi",
            value_vars=["chiMean"],
        )
        assert np.isnan(chi_ds["chiMean"].values[flagged])
        out = _add_mixing_quantities(chi_ds, diss_ds, prof_path, file_label="t")

        # chi-derived quantities dropped at the flagged segment...
        assert np.isnan(out["K_T"].values[flagged])
        assert np.isnan(out["Gamma"].values[flagged])
        # ...but epsilon-derived K_rho is not gated by the chi QC (eps is good).
        assert np.isfinite(out["K_rho"].values[flagged])
        # Unflagged segments keep finite chi-derived mixing quantities.
        keep = [i for i in range(len(win_t)) if i != flagged]
        assert np.all(np.isfinite(out["K_T"].values[keep]))
        assert np.all(np.isfinite(out["Gamma"].values[keep]))


class TestTimeEpochSeconds:
    def test_cf_units_converted(self):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _time_epoch_seconds

        da = xr.DataArray(
            np.array([0.0, 10.0]),
            attrs={"units": "seconds since 1970-01-01T00:01:00"},
        )
        np.testing.assert_allclose(_time_epoch_seconds(da), [60.0, 70.0])

    def test_datetime64_converted(self):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _time_epoch_seconds

        da = xr.DataArray(np.array(["1970-01-01T00:02:00"], dtype="datetime64[ns]"))
        np.testing.assert_allclose(_time_epoch_seconds(da), [120.0])

    def test_tz_suffix_stripped(self):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _time_epoch_seconds

        da = xr.DataArray(
            np.array([5.0]),
            attrs={"units": "seconds since 1970-01-01T00:00:00+00:00"},
        )
        np.testing.assert_allclose(_time_epoch_seconds(da), [5.0])


class _FakePF:
    """Minimal PFile stand-in for the seawater-injection helper."""

    def __init__(self, n: int = 120, drop: tuple[str, ...] = ()):
        import datetime

        self.t_slow = np.arange(n, dtype=float)
        self.start_time = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)
        self.channels = {
            "JAC_T": np.full(n, 15.0),  # in-situ temperature [°C]
            "JAC_C": np.full(n, 42.0),  # conductivity [mS/cm] ~ oceanic
            "P": np.linspace(0.0, 50.0, n),  # pressure [dbar]
        }
        for name in drop:
            del self.channels[name]
        self.channel_info: dict[str, dict] = {}


class _FakeGPS:
    def lat(self, t):
        return np.full(np.asarray(t, dtype=float).shape, 15.0)

    def lon(self, t):
        return np.full(np.asarray(t, dtype=float).shape, 145.0)


class TestInjectSeawaterProperties:
    def test_injects_full_suite_on_slow_grid(self):
        pf, gps = _FakePF(), _FakeGPS()
        names = _inject_seawater_properties(pf, gps, "JAC_T", "JAC_C")
        assert names == ("SP", "SA", "CT", "sigma0", "rho")
        for name in names:
            assert name in pf.channels
            assert len(pf.channels[name]) == len(pf.t_slow)  # slow-length
            assert np.all(np.isfinite(pf.channels[name]))
            assert pf.channel_info[name]["type"] == "derived"
        # C~42 mS/cm at 15 °C, near-surface -> plausibly oceanic salinity.
        assert 20.0 < float(np.nanmean(pf.channels["SP"])) < 40.0
        assert pf.channel_info["SP"]["units"] == "1"  # CF dimensionless
        assert pf.channel_info["CT"]["units"] == "degree_Celsius"

    def test_noop_when_conductivity_missing(self):
        pf, gps = _FakePF(drop=("JAC_C",)), _FakeGPS()
        assert _inject_seawater_properties(pf, gps, "JAC_T", "JAC_C") == ()
        assert "SP" not in pf.channels

    def test_noop_on_length_mismatch(self):
        pf, gps = _FakePF(), _FakeGPS()
        pf.channels["JAC_C"] = np.full(len(pf.t_slow) // 2, 42.0)  # e.g. a fast C
        assert _inject_seawater_properties(pf, gps, "JAC_T", "JAC_C") == ()
        assert "SP" not in pf.channels


class TestPipelineExitStatus:
    """`perturb run` must not report success when it failed to write a product.

    A run that lost a combo used to log the exception into that stage's own
    combo.log, print nothing (there is no console handler without --stdout),
    log "Pipeline complete.", and exit 0 -- so a missing combo.nc looked
    exactly like a clean run until something downstream tried to read it.
    """

    def test_result_separates_stage_from_file_failures(self):
        from odas_tpw.perturb.pipeline import PipelineResult

        clean = PipelineResult()
        assert clean.ok and "no errors" in clean.summary()

        # A per-file failure is ABSORBED by design: one startup fragment among
        # 200 casts is a normal, successful run.  Failing on those would train
        # the operator to ignore the exit status.
        tolerated = PipelineResult(file_errors=["x_0001.p: load: no data records"])
        assert tolerated.ok
        assert "1 file error(s)" in tolerated.summary()
        assert "x_0001.p" in tolerated.summary()

        # A missing product is NOT absorbed.
        failed = PipelineResult(stage_errors=["chi_combo_00: bad magic"])
        assert not failed.ok
        assert "STAGE FAILED" in failed.summary()
        assert "chi_combo_00" in failed.summary()

    def test_summary_is_scannable_and_ascii_safe(self):
        """The summary is printed to stderr on the failure path, so it must not
        scroll (a run where every input failed) and must not itself raise: under
        a C/POSIX locale (cron, systemd) stderr encodes as ASCII, and a non-ASCII
        ellipsis would UnicodeEncodeError while reporting an error."""
        from odas_tpw.perturb.pipeline import PipelineResult

        many = PipelineResult(file_errors=[f"f{i}.p: boom" for i in range(25)])
        text = many.summary()
        assert "25 file error(s)" in text          # the true count is in the head
        assert "and 15 more" in text               # 25 - 10 shown
        assert len(text.splitlines()) == 1 + 10 + 1

        # A multi-line library exception collapses to ONE clipped line.
        long = PipelineResult(stage_errors=["chi_combo_00: " + "x " * 400])
        (_, line) = long.summary().splitlines()
        assert len(line) < 220 and "\n" not in line

        text.encode("ascii")                        # both must survive ASCII
        long.summary().encode("ascii")

    def test_file_errors_extracted_from_worker_result(self):
        """process_file already records every absorbed exception in its result;
        running in a spawned worker, that return value is the ONLY channel back
        to the parent (worker log handlers are the worker's own)."""
        from odas_tpw.perturb.pipeline import _file_errors

        assert _file_errors("a.p", {"errors": ["load: boom", "chi p3: nope"]}) == [
            "a.p: load: boom", "a.p: chi p3: nope",
        ]
        assert _file_errors("a.p", {"profiles": [1, 2]}) == []   # clean run
        assert _file_errors("a.p", None) == []                   # worker died

    def test_cli_exits_nonzero_only_on_stage_failure(self, tmp_path, capsys):
        """The exit status is the contract: 1 when a product is missing, 0 when
        only inputs were absorbed.  And the summary reaches stderr WITHOUT
        --stdout -- an exit status the operator cannot see is barely better
        than none."""
        import argparse

        import pytest

        from odas_tpw.perturb.cli import _finish_pipeline
        from odas_tpw.perturb.pipeline import PipelineResult

        args = argparse.Namespace(stdout=False)
        log_path = tmp_path / "logs" / "run.log"

        with pytest.raises(SystemExit) as exc:
            _finish_pipeline(args, PipelineResult(stage_errors=["chi_combo_00: x"]), log_path)
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert "STAGE FAILED" in err and "chi_combo_00" in err
        assert str(log_path) in err

        # File-only errors: still a success, but never silent.
        _finish_pipeline(args, PipelineResult(file_errors=["a.p: load: boom"]), log_path)
        err = capsys.readouterr().err
        assert "1 file error(s)" in err and "a.p" in err

        # Clean run: summary still printed, no exit.
        _finish_pipeline(args, PipelineResult(), log_path)
        assert "no errors" in capsys.readouterr().err

    def test_cli_does_not_double_print_under_stdout(self, tmp_path, capsys):
        """--stdout installs a console handler that already emitted the summary
        via the root logger; printing it again would duplicate every line."""
        import argparse

        import pytest

        from odas_tpw.perturb.cli import _finish_pipeline
        from odas_tpw.perturb.pipeline import PipelineResult

        args = argparse.Namespace(stdout=True)
        with pytest.raises(SystemExit) as exc:
            _finish_pipeline(args, PipelineResult(stage_errors=["chi_combo_00: x"]),
                             tmp_path / "run.log")
        assert exc.value.code == 1
        assert capsys.readouterr().err == ""   # the logger owns the console here

    def test_run_pipeline_returns_result_on_empty_input(self, tmp_path):
        """Every exit path returns a result -- an early `return` that yielded
        None would crash the CLI's `.ok` check instead of reporting."""
        from odas_tpw.perturb.pipeline import PipelineResult, run_pipeline

        config = {"files": {"output_root": str(tmp_path)}}
        out = run_pipeline(config, p_files=[])
        assert isinstance(out, PipelineResult)
        assert out.ok


class TestGapAwareRefill:
    """The interp-refill must not re-fabricate a hole hotel.max_gap NaN-ed.

    _fill_nonfinite_by_interp works in index space; given the sample times and
    the merged channel's resolved max_gap it now leaves NaN any sample whose
    bracketing finite neighbors are farther apart in time than the gate (and
    edge samples farther than the gate from the nearest finite one).
    """

    def test_fill_ungated_is_unchanged(self):
        from odas_tpw.perturb.pipeline import _fill_nonfinite_by_interp

        arr = np.array([1.0, np.nan, 3.0, np.nan, np.nan])
        out, n_interp, n_held = _fill_nonfinite_by_interp(arr)
        np.testing.assert_allclose(out, [1.0, 2.0, 3.0, 3.0, 3.0])
        assert (n_interp, n_held) == (1, 2)

    def test_fill_preserves_wide_gap(self):
        from odas_tpw.perturb.pipeline import _fill_nonfinite_by_interp

        # Samples at 1 Hz except a 100 s hole between index 2 and 3.
        t = np.array([0.0, 1.0, 2.0, 102.0, 103.0, 104.0])
        arr = np.array([1.0, np.nan, 3.0, np.nan, 5.0, 6.0])
        out, n_interp, n_held = _fill_nonfinite_by_interp(arr, t=t, max_gap=30.0)
        assert np.isfinite(out[1])       # 1 s gap: filled
        assert np.isnan(out[3])          # 100 s gap: stays NaN
        assert (n_interp, n_held) == (1, 0)

    def test_fill_preserves_far_edges(self):
        from odas_tpw.perturb.pipeline import _fill_nonfinite_by_interp

        t = np.array([0.0, 100.0, 101.0, 102.0, 202.0])
        arr = np.array([np.nan, 2.0, np.nan, 4.0, np.nan])
        out, n_interp, n_held = _fill_nonfinite_by_interp(arr, t=t, max_gap=30.0)
        assert np.isnan(out[0]) and np.isnan(out[4])  # 100 s from nearest finite
        assert np.isfinite(out[2])
        assert (n_interp, n_held) == (1, 0)

    def test_fill_near_edges_still_held(self):
        from odas_tpw.perturb.pipeline import _fill_nonfinite_by_interp

        t = np.array([0.0, 1.0, 2.0, 3.0])
        arr = np.array([np.nan, 2.0, 3.0, np.nan])
        out, n_interp, n_held = _fill_nonfinite_by_interp(arr, t=t, max_gap=30.0)
        np.testing.assert_allclose(out, [2.0, 2.0, 3.0, 3.0])
        assert (n_interp, n_held) == (0, 2)

    def test_scrub_salinity_gated_gap_becomes_35(self, caplog):
        t = np.arange(10.0)
        t[5:] += 200.0  # 200 s hole between index 4 and 5
        sal = np.linspace(32.0, 33.0, 10)
        sal[4:7] = np.nan
        with caplog.at_level(logging.WARNING):
            out = _scrub_salinity(sal, "epsilon", "x", t=t, max_gap=30.0)
        # Samples 4 and 6 are within 30 s of a finite neighbor pair? No:
        # 4 brackets (3, 7) spanning >200 s; 5 and 6 likewise. All three
        # fall back to the documented 35-PSU constant instead of a ramp.
        np.testing.assert_allclose(out[4:7], 35.0)
        assert np.isfinite(out).all()
        assert "hotel gap wider than max_gap" in caplog.text

    def test_profile_hotel_gap_reads_attr(self, tmp_path):
        import xarray as xr

        from odas_tpw.perturb.pipeline import _profile_hotel_gap

        t = np.arange(5.0)
        ds = xr.Dataset({
            "t_slow": ("time_slow", t),
            "salinity": ("time_slow", np.linspace(32, 33, 5)),
        })
        ds["salinity"].attrs["hotel_max_gap"] = 30.0
        path = tmp_path / "prof.nc"
        ds.to_netcdf(path)
        got_t, got_gap = _profile_hotel_gap(path, "salinity")
        np.testing.assert_allclose(got_t, t)
        assert got_gap == 30.0
        # Absent attr (max_gap: "unlimited") -> ungated
        ds2 = xr.Dataset({
            "t_slow": ("time_slow", t),
            "salinity": ("time_slow", np.linspace(32, 33, 5)),
        })
        path2 = tmp_path / "prof2.nc"
        ds2.to_netcdf(path2)
        _, gap2 = _profile_hotel_gap(path2, "salinity")
        assert gap2 is None
        assert _profile_hotel_gap(path2, "nope") == (None, None)

    def test_resolve_salinity_hotel_honours_gate_end_to_end(self, tmp_path, caplog):
        """salinity:'hotel' + a gated hole -> 35 PSU there, not a ramp."""
        import xarray as xr

        t = np.arange(10.0)
        t[5:] += 200.0
        sal = np.linspace(32.0, 33.0, 10)
        sal[4:7] = np.nan
        ds = xr.Dataset({
            "t_slow": ("time_slow", t),
            "salinity": ("time_slow", sal),
        })
        ds["salinity"].attrs["hotel_max_gap"] = 30.0
        path = tmp_path / "prof.nc"
        ds.to_netcdf(path)
        with caplog.at_level(logging.WARNING):
            out = _resolve_salinity_cfg("hotel", path, "JAC_T", "JAC_C", "epsilon")
        np.testing.assert_allclose(out[4:7], 35.0)
        np.testing.assert_allclose(out[:4], sal[:4])
        np.testing.assert_allclose(out[7:], sal[7:])

    def test_slow_stratification_does_not_refabricate_gated_gap(self):
        """The per-cast refill honours channel_info['hotel_max_gap']."""
        from odas_tpw.perturb.pipeline import _compute_slow_stratification

        n = 400
        P = np.linspace(1.0, 50.0, n)
        T = 20.0 - 0.1 * P
        S = np.linspace(32.0, 34.0, n)
        S[150:250] = np.nan  # the merge NaN-ed a wide hole
        t_slow = np.arange(n) / 64.0
        t_slow[200:] += 500.0  # the hole spans a 500 s dropout

        class _StubPF:
            pass

        pf = _StubPF()
        pf.channels = {"P": P, "JAC_T": T, "salinity": S}
        pf.is_fast = lambda name: False
        pf.t_slow = t_slow
        pf.channel_info = {"salinity": {"hotel_max_gap": 30.0}}

        N2, _dTdz, _sal_note = _compute_slow_stratification(
            pf, [(0, n - 1)], "JAC_T", "JAC_C", 2.0, sal_source="hotel"
        )
        assert N2 is not None
        # Without the gate the refill ruled a ramp across 150:250 and the
        # windows there produced salinity-contaminated N2. Now those samples
        # stay NaN going in; the products around the hole still exist.
        assert np.isfinite(N2).any()
