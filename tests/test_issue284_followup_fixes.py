"""Defects found while covering the #284 fixes, each pinned by the behavior it broke.

1. ``pool_se_basis``: pooling pooled texts (binned -> combo) must equal the
   flat pool of the same profiles. A real-sensor pooled sentence was read as an
   interpolated reference's, and a product with no text that stands for N
   profiles was counted as one.
2. The clipped iterative chi fit returned its 1e-14 model-shaping sentinel as
   chi when an earlier pass had found signal and the later bands held none.
3. ``isr_log_bias``: the fallback for a negligible in-band mass returned the
   overall expectation, far outside the band its conditional mean lies in.
4. ``_trend_direction`` was dead code, still cited by comments.
5. ``rsi-tpw``: a config-file value its validator refuses was a traceback.
"""

from __future__ import annotations

import functools
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from odas_tpw.processing import mixing as mx

# --- 1. pooling pooled standard-error texts ----------------------------------------------

ONE = (
    "interpolated reference: standard errors propagated from its 60 real samples "
    "(median 6 set each window's values), per-sample scatter {s} mK (sensor noise plus "
    "structure at the real samples' spacing); {k} of {w} windows hold fewer than 2 real "
    "samples and have none"
)
SAL = (
    f"{mx.SALINITY_BASIS}: N2_se propagated from its 50 real samples (median 6 set each "
    "window's value); {k} of {w} windows hold fewer than 2 real samples and have none"
)
R1 = "temperature: no measurable sample-to-sample noise (lag-1 correlation -0.00)"
R2 = "salinity: interpolated onto this grid with its real samples marked, but too few"


def _profile(kind: str, rng: np.random.Generator) -> tuple[str, str]:
    """One profile's (se_basis, se_void)."""
    if kind == "clean":
        return "", ""
    if kind == "void1":
        return "", R1
    if kind == "void2":
        return "", R2
    k, w = int(rng.integers(0, 4)), int(rng.integers(4, 30))
    if kind == "sal":
        return SAL.format(k=k, w=w), ""
    return ONE.format(s=f"{rng.uniform(0.5, 3):.3g}", k=k, w=w), ""


def _nested(profiles: list[tuple[str, str]], cuts: list[int]) -> tuple[str, str]:
    groups = [profiles[a:b] for a, b in zip([0, *cuts], [*cuts, len(profiles)], strict=True)]
    pooled = [mx.pool_se_basis([b for b, _ in g], [v for _, v in g]) for g in groups]
    return mx.pool_se_basis(
        [b for b, _ in pooled], [v for _, v in pooled], counts=[len(g) for g in groups]
    )


class TestRepoolingIsTheFlatPool:
    def test_the_reported_case(self):
        a = mx.pool_se_basis(["", "", ""], ["", "", "R"])
        b = mx.pool_se_basis(["", ""], ["", ""])
        assert a == ("standard errors stand in 2 of 3 profiles; 1 of 3 profiles have no "
                     "standard error (R)", "")
        assert b == ("", "")
        flat = mx.pool_se_basis([""] * 5, ["", "", "R", "", ""])
        assert flat == ("standard errors stand in 4 of 5 profiles; 1 of 5 profiles have no "
                        "standard error (R)", "")
        assert mx.pool_se_basis([a[0], b[0]], [a[1], b[1]], counts=[3, 2]) == flat

    def test_a_real_sensor_pool_is_not_an_interpolated_one(self):
        # No count needed to see it: the real-sensor sentence beside one
        # interpolated profile was read as two more interpolated profiles.
        a = mx.pool_se_basis(["", "", ""], ["", "", "R"])[0]
        one = ONE.format(s=1.2, k=1, w=20)
        flat = mx.pool_se_basis(["", "", "", one], ["", "", "R", ""])
        assert " in 1 of 4 profiles" in flat[0]
        assert mx.pool_se_basis([a, one], ["", ""]) == flat

    def test_a_count_for_every_entry(self):
        with pytest.raises(ValueError, match="2 bases, 2 voids, 1 counts"):
            mx.pool_se_basis(["", ""], ["", "R"], counts=[3])
        assert mx.pool_se_basis(["", ""], ["", "R"], counts=[3, 1]) == (
            "standard errors stand in 3 of 4 profiles; 1 of 4 profiles have no standard "
            "error (R)", "")

    def test_a_void_reason_is_never_read_as_a_basis(self):
        # The salinity text states no scatter; its pool's void reason does. The
        # reason is not that profile's scatter (review L2).
        reason = "temperature: per-sample scatter 9 mK, and no independent samples"
        sal = SAL.format(k=1, w=10)
        one = ONE.format(s="1.2", k=0, w=5)
        pooled, _ = mx.pool_se_basis([sal, ""], ["", reason])
        assert pooled.endswith(f"; 1 of 2 profiles have no standard error ({reason})")
        basis, void = mx.pool_se_basis([pooled, one], ["", ""])
        assert ", per-sample scatter 1.2 to 1.2 mK " in basis and void == ""
        assert (basis, void) == mx.pool_se_basis([sal, "", one], ["", reason, ""])

    @pytest.mark.parametrize("seed", range(60))
    def test_random_partitions(self, seed):
        rng = np.random.default_rng(seed)
        kinds = ("clean", "void1", "void2", "ref", "sal")
        p = rng.dirichlet(np.ones(len(kinds)))
        n = int(rng.integers(2, 13))
        profiles = [_profile(str(rng.choice(kinds, p=p)), rng) for _ in range(n)]
        n_cuts = int(rng.integers(1, n))
        cuts = sorted(int(c) for c in rng.choice(np.arange(1, n), n_cuts, replace=False))
        flat = mx.pool_se_basis([b for b, _ in profiles], [v for _, v in profiles])
        assert _nested(profiles, cuts) == flat


def _profile_file(path: Path, idx: int, basis: str, void: str, se: str = "value") -> Path:
    """One profile; *se* "nan" leaves N2_se without a value, "absent" without N2_se."""
    n = 40
    depth = np.linspace(1.0, 20.0, n)
    values = np.full(n, np.nan) if void or se == "nan" else np.full(n, 1e-6 * (idx + 1))
    ds = xr.Dataset(
        {
            "depth": ("time", depth),
            "N2_se": ("time", values),
            "N2": ("time", np.full(n, 1e-4)),
        },
        coords={"time": np.arange(n, dtype=float) + 100.0 * idx},
    )
    if basis:
        ds["N2_se"].attrs["se_basis"] = basis
    if void:
        ds["N2_se"].attrs["se_void"] = void
    if se == "absent":
        ds = ds.drop_vars("N2_se")
    ds.to_netcdf(path)
    return path


@pytest.mark.parametrize("method", ["depth", "time"])
class TestBinnedThenCombo:
    """perturb's binned -> combo chain against binning every profile at once,
    depth-binned (combo widthwise) and time-binned (combo lengthwise)."""

    GROUPS = (
        ("clean", "clean", "void1"),  # real sensors, one refused
        ("ref", "ref"),  # an interpolated reference
        ("void2", "void2"),  # a void file
        ("clean",),
        ("clean", "clean"),  # says nothing: its count is its profiles'
        ("sal", "clean"),
    )

    def _flat_and_combo(self, tmp_path, groups, method):
        from odas_tpw.perturb.binning import bin_by_depth, bin_by_time
        from odas_tpw.perturb.combo import make_combo
        from odas_tpw.perturb.netcdf_schema import COMBO_SCHEMA

        def binned(files):
            if method == "time":
                return bin_by_time(files, bin_width=5.0)
            return bin_by_depth(files, bin_width=2.0)

        rng = np.random.default_rng(7)
        prof_dir, binned_dir = tmp_path / "profiles", tmp_path / "binned"
        prof_dir.mkdir()
        binned_dir.mkdir()
        files: list[list[Path]] = []
        i = 0
        for g in groups:
            files.append([])
            for kind in g:
                se = {"nan_clean": "nan", "no_se": "absent"}.get(kind, "value")
                b, v = _profile("clean" if se != "value" else kind, rng)
                files[-1].append(_profile_file(prof_dir / f"p{i:03d}.nc", i, b, v, se))
                i += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flat = binned([f for g in files for f in g])
            for j, g in enumerate(files):
                binned(g).to_netcdf(binned_dir / f"b{j}.nc")
            out = make_combo(binned_dir, tmp_path / "combo", COMBO_SCHEMA, method=method)
        assert out is not None
        with xr.open_dataset(out) as combo:
            return dict(flat["N2_se"].attrs), dict(combo["N2_se"].attrs)

    @staticmethod
    def _se(attrs):
        return {k: attrs[k] for k in ("se_basis", "se_void", "se_profiles") if k in attrs}

    def test_mixed_inputs(self, tmp_path, method):
        flat, combo = self._flat_and_combo(tmp_path, self.GROUPS, method)
        assert flat["se_basis"].startswith("interpolated reference: ")
        assert " in 3 of 12 profiles" in flat["se_basis"]
        assert flat["se_basis"].endswith(f"; 3 of 12 profiles have no standard error ({R1})")
        assert self._se(combo) == self._se(flat)

    def test_real_sensors_only(self, tmp_path, method):
        flat, combo = self._flat_and_combo(
            tmp_path, [["clean", "clean", "void1"], ["clean", "clean"], ["clean"]], method
        )
        assert flat["se_basis"] == (
            f"standard errors stand in 5 of 6 profiles; 1 of 6 profiles have no standard "
            f"error ({R1})"
        )
        assert self._se(combo) == self._se(flat)

    def test_clean_real_sensors_carry_no_text(self, tmp_path, method):
        flat, combo = self._flat_and_combo(tmp_path, [["clean", "clean"], ["clean"]], method)
        # A time-binned product has no profile dimension: it states the count.
        want = {"se_profiles": 3} if method == "time" else {}
        assert self._se(flat) == want and self._se(combo) == want

    def test_every_profile_void(self, tmp_path, method):
        flat, combo = self._flat_and_combo(tmp_path, [["void1", "void2"], ["void2"]], method)
        assert flat["se_void"] == f"{R1} (all 3 profiles)" and "se_basis" not in flat
        assert self._se(combo) == self._se(flat)

    def test_a_profile_without_the_variable_is_not_counted(self, tmp_path, method):
        # Review M1: the combo counted a binned file's whole profile dimension.
        flat, combo = self._flat_and_combo(
            tmp_path, [["ref", "ref"], ["clean", "no_se", "clean"]], method
        )
        assert " in 2 of 4 profiles" in flat["se_basis"]
        assert self._se(combo) == self._se(flat)

    def test_a_text_after_a_file_without_one(self, tmp_path, method):
        # The combo starts from the first file's attributes: its count is not
        # left beside the pooled text.
        flat, combo = self._flat_and_combo(tmp_path, [["clean"], ["ref"]], method)
        assert "se_profiles" not in flat and " in 1 of 2 profiles" in flat["se_basis"]
        assert self._se(combo) == self._se(flat)

    def test_a_profile_without_a_value_is_not_counted(self, tmp_path, method):
        flat, combo = self._flat_and_combo(tmp_path, [["ref"], ["clean", "nan_clean"]], method)
        assert " in 1 of 2 profiles" in flat["se_basis"]
        assert self._se(combo) == self._se(flat)


# --- 2. the clipped iterative fit's sentinel ---------------------------------------------


class TestClippedSentinelIsNotChi:
    """Pass 0's band holds signal; pass 1 (k_l = 103 cpm) and the converged final
    band (kB +0.5%) lie above every bin with Phi_obs > Phi_noise. The chi of the
    last refinement is the 1e-14 sentinel, so the window has no chi (the comments
    at "band_has_signal" and "Final values" in ``_iterative_fit``)."""

    NU, KAP = 1.2e-6, 1.44e-7
    K = np.arange(200, dtype=float)

    def _run(self, monkeypatch, kBs, noise_subtraction="clipped"):
        from odas_tpw.chi import chi as C
        from odas_tpw.chi.fp07 import fp07_transfer

        N = np.ones_like(self.K)
        obs = 0.5 * N
        obs[100:103] = 3.0
        seq = iter(kBs)
        orig = C._mle_find_kB

        def fake(spec_obs, K, chi_obs, *a, **kw):
            _kB, mask, K_fit = orig(spec_obs, K, chi_obs, *a, **kw)
            return next(seq), mask, K_fit

        monkeypatch.setattr(C, "_mle_find_kB", fake)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return C._iterative_fit(
                obs, self.K, self.NU, N, np.ones_like(N), 0.01, fp07_transfer, 150.0, 1.0,
                "kraichnan", self.KAP, 0.0, noise_subtraction=noise_subtraction,
            )

    def _kB_at(self, k_l):
        return k_l / (3 * 0.04 * np.sqrt(self.KAP / self.NU))

    def test_chi_is_nan_not_the_sentinel(self, monkeypatch):
        from odas_tpw.chi import chi as C
        from odas_tpw.chi.batchelor import kraichnan_grad

        kB_final = self._kB_at(103) * 1.005
        res = self._run(monkeypatch, [self._kB_at(50), self._kB_at(103), kB_final])
        assert np.isnan(res.chi)
        # As every window without chi in this fit: the fitted kB and its epsilon
        # stand, nothing that describes a chi does.
        assert res.kB == kB_final
        assert res.epsilon == pytest.approx((2 * np.pi * kB_final) ** 4 * self.NU * self.KAP**2)
        assert np.isnan(res.fom) and np.isnan(res.mad_shape)
        assert np.isnan(res.var_resolved_sensor)
        # var_resolved is the final band's property at the fitted kB (not blanked).
        gf = functools.partial(kraichnan_grad, kappa_T=self.KAP)
        k_l = 3 * 0.04 * kB_final * np.sqrt(self.KAP / self.NU)
        assert res.var_resolved == pytest.approx(
            C._batchelor_resolved_fraction(kB_final, 150.0, gf, K_min=k_l)
        )
        assert res.K_max_ratio == pytest.approx(150.0 / kB_final)

    def test_an_earlier_kBs_chi_is_not_returned(self, monkeypatch):
        # The last refinement (k_l = 101.9 cpm) holds bin 102's signal; the band
        # at the returned kB (k_l = 102.4) holds none. Its chi was that of the
        # last refinement's kB, with a fom of 1.40 (review H1).
        res = self._run(
            monkeypatch, [self._kB_at(50), self._kB_at(101.9), self._kB_at(101.9) * 1.005]
        )
        assert res.kB == self._kB_at(101.9) * 1.005
        assert np.isnan(res.chi)
        for v in (res.fom, res.mad_shape, res.var_resolved_sensor):
            assert np.isnan(v)

    def test_signal_in_the_last_refinement_still_gives_chi(self, monkeypatch):
        # Control: the same window when the last refinement's band holds the
        # signal bins (k_l = 50 throughout, converged) keeps a finite chi.
        res = self._run(monkeypatch, [self._kB_at(50), self._kB_at(50) * 1.005])
        assert np.isfinite(res.chi) and res.chi > 1e-14


# --- 3. isr_log_bias at a negligible in-band mass ------------------------------------------


class TestIsrLogBiasNegligibleMass:
    @pytest.mark.parametrize("dof", [1e-13, 1e-200])
    def test_kept_stays_in_the_band(self, dof):
        from scipy.special import digamma

        from odas_tpw.scor160.l4 import ISR_FLYER_THRESHOLD, isr_log_bias

        overall, kept = isr_log_bias(dof)
        assert overall == pytest.approx((digamma(dof / 2) - np.log(dof / 2)) / np.log(10))
        assert abs(kept) <= ISR_FLYER_THRESHOLD
        assert kept == 0.0  # the dof -> 0 limit: a flat density across the band

    def test_continuous_with_the_computed_conditional_mean(self):
        from odas_tpw.scor160.l4 import isr_log_bias

        assert abs(isr_log_bias(1e-13)[1] - isr_log_bias(1e-11)[1]) < 1e-12

    @pytest.mark.parametrize("dof", [1e9, 1e13])
    def test_a_peak_too_narrow_to_integrate_is_the_overall_mean(self, dof):
        # The other way to a zero computed mass: quad misses a peak 1/sqrt(k)
        # wide, and the band holds all of the distribution.
        from odas_tpw.scor160.l4 import isr_log_bias

        overall, kept = isr_log_bias(dof)
        assert kept == overall
        assert overall == pytest.approx(-1 / (dof * np.log(10)), rel=1e-3)


# --- 4. no dead direction helper, no comment citing it -------------------------------------


def test_trend_direction_is_gone_and_uncited():
    src = Path(mx.__file__).read_text(encoding="utf-8")
    assert not hasattr(mx, "_trend_direction")
    assert "_trend_direction" not in src


# --- 5. rsi-tpw: a refused config-file value is an Error, not a traceback ------------------


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("chi:\n  spectral_qc_criterion: bogus\n", "[chi] spectral_qc_criterion: expected one of"),
        ("chi:\n  bogus_key: 1\n", "Unknown key(s) in [chi]: ['bogus_key']"),
        # Review M4: these escaped as tracebacks with status 1.
        (None, "No such file or directory"),  # -c names no file
        ("chi:\n  fft_length: [1\n", "while parsing a flow sequence"),  # YAML syntax
        ("chi: {a: 1\nepsilon: 2\n", "while parsing a flow mapping"),
    ],
)
def test_rsi_config_error_is_reported(tmp_path, monkeypatch, capsys, body, message):
    from odas_tpw.rsi.cli import main

    cfg = tmp_path / "rsi.yaml"
    if body is not None:
        cfg.write_text(body, encoding="utf-8")
    (tmp_path / "x.p").write_bytes(b"")
    monkeypatch.setattr(
        sys, "argv", ["rsi-tpw", "-c", str(cfg), "pipeline", str(tmp_path / "x.p"), "-o",
                      str(tmp_path / "o")],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith(f"Error: {cfg}: ")
    assert message in err


# --- 6. a multi-cast file's profile files describe their own cast -------------------------

MR_FIXTURE = Path(__file__).parent / "data" / "MR_SL685_climb.p"


@pytest.mark.skipif(not MR_FIXTURE.exists(), reason="real-MR fixture not present")
class TestMultiCastProfileTexts:
    """The MicroRider climb cut into four casts, a 1 Hz CTD merged as a hotel file,
    too sparse over the third cast for any standard error there. Each profile file
    once carried the FILE's pooled text ("in 3 of 4 profiles"), so binning its four
    profiles said "in 12 of 16"."""

    N_CASTS, VOID = 4, 2
    DROP = 0  # leading profiles the bound adjustment drops (review M2)

    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        import gsw
        import pandas as pd

        from odas_tpw.perturb import pipeline as pl
        from odas_tpw.rsi import PFile

        tmp = tmp_path_factory.mktemp("multicast")
        pf = PFile(MR_FIXTURE)
        t0, t = pf.start_time.timestamp(), np.asarray(pf.t_slow, dtype=float)
        n = t.size
        edges = np.linspace(64 * 5, n - 64 * 5, self.N_CASTS + 1).astype(int)
        casts = [(int(a), int(b) - 1) for a, b in itertools.pairwise(edges)]
        rng = np.random.default_rng(0)
        tr = np.arange(-20.0, t[-1] + 20.0, 1.0) + 0.37
        s_v, e_v = casts[self.VOID]
        inside = (tr >= t[s_v]) & (tr <= t[e_v])
        keep = ~inside | (np.cumsum(inside) % 20 == 1)  # one sample in 20 s there
        tr = tr[keep]
        Pr = np.interp(tr, t, np.asarray(pf.channels["P"], dtype=float))
        Tr = 8.0 + 0.05 * (480.0 - Pr)
        Cr = gsw.C_from_SP(34.6 - 2e-3 * (480.0 - Pr), Tr, Pr)
        hotel = tmp / "hotel.csv"
        pd.DataFrame({
            "time": t0 + tr,
            "ctd_temp": Tr + 3e-4 * rng.standard_normal(tr.size),
            "sci_water_cond": Cr + 3e-4 * rng.standard_normal(tr.size),
        }).to_csv(hotel, index=False)
        raw = tmp / "MR"
        raw.mkdir()
        (raw / MR_FIXTURE.name).write_bytes(MR_FIXTURE.read_bytes())
        out = tmp / "out"
        adjust = pl._adjust_profile_bounds
        drop = self.DROP

        def shortened(profiles, *a, **k):  # drops the first DROP, shortens the rest
            kept = adjust(profiles, *a, **k)[drop:]
            return [(s + 64, e - 64) for s, e in kept] if drop else kept

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("odas_tpw.rsi.profile.get_profiles", lambda *a, **k: list(casts))
            mp.setattr(pl, "_adjust_profile_bounds", shortened)
            result = pl.run_pipeline({
                "files": {"p_file_root": str(tmp), "output_root": str(out), "trim": False,
                          "merge": False},
                "hotel": {
                    "enable": True, "file": str(hotel), "time_column": "time",
                    "time_format": "epoch", "max_gap": 30.0, "fast_channels": [],
                    "channels": {
                        "ctd_temp": {"name": "sci_water_temp", "units": "degree_Celsius",
                                     "fast": False},
                        "sci_water_cond": {"units": "mS/cm", "fast": False},
                    },
                },
                "speed": {"method": "em"},
                "fp07": {"calibrate": False},
                "ct": {"T_name": "sci_water_temp", "C_name": "sci_water_cond"},
                "ctd": {"enable": False}, "bottom": {"enable": False},
                "top_trim": {"enable": False}, "parallel": {"jobs": 1},
            }, p_files=[raw / MR_FIXTURE.name])
        assert result.ok
        profiles = sorted((out / "profiles_00").glob("*_prof*.nc"))
        assert len(profiles) == self.N_CASTS - self.DROP
        texts = []
        for path in profiles:
            with xr.open_dataset(path, decode_times=False) as ds:
                texts.append({v: dict(ds[v].attrs) for v in ("N2", "dTdz", "N2_se", "dTdz_se")})
        with xr.open_dataset(out / "profiles_binned_00" / "binned.nc") as ds:
            binned = {v: dict(ds[v].attrs) for v in ("N2_se", "dTdz_se")}
        with xr.open_dataset(out / "combo_00" / "combo.nc") as ds:
            combo = {v: dict(ds[v].attrs) for v in ("N2_se", "dTdz_se")}
        return texts, binned, combo

    def test_each_profile_file_describes_its_own_cast(self, run):
        texts, _, _ = run
        for i, prof in enumerate(texts):
            for name in ("N2_se", "dTdz_se"):
                attrs = prof[name]
                if i + self.DROP == self.VOID:
                    assert mx.MARKED_NOTE in attrs["se_void"], (i, name)
                    assert "se_basis" not in attrs
                    assert prof[name[:-3]]["se_void"] == attrs["se_void"]
                else:
                    assert "se_void" not in attrs and "se_void" not in prof[name[:-3]]
                    basis = attrs["se_basis"]
                    assert basis.startswith("interpolated reference: standard errors "
                                            "propagated from its "), (i, name)
                    assert "profiles" not in basis, (i, name)  # one cast's own text

    @pytest.mark.parametrize("product", ["binned", "combo"])
    def test_binned_and_combo_count_the_casts(self, run, product):
        texts, binned, combo = run
        attrs = {"binned": binned, "combo": combo}[product]
        n = self.N_CASTS - self.DROP
        for name in ("N2_se", "dTdz_se"):
            basis = attrs[name]["se_basis"]
            assert f" in {n - 1} of {n} profiles" in basis, (name, basis)
            void = texts[self.VOID - self.DROP][name]["se_void"]
            assert basis.endswith(f"; 1 of {n} profiles have no standard error ({void})")
            assert "se_void" not in attrs[name]
            flat = mx.pool_se_basis(
                [t[name].get("se_basis", "") for t in texts],
                [t[name].get("se_void", "") for t in texts],
            )
            assert (attrs[name]["se_basis"], "") == flat


class TestMultiCastProfileTextsAfterADrop(TestMultiCastProfileTexts):
    """The same with the first cast's profile dropped and the others shortened:
    each profile still gets its own cast's text (it was the file's, "20 of 20"
    on five casts, when the two lists differed in length)."""

    DROP = 1


class TestFp07DtdzPerCast:
    """dTdz_source: fp07 on two casts, the first with a 64 Hz FP07 of real noise,
    the second with a held 1 Hz one: only the second has no dTdz_se (review M3).
    Every profile file carried the file's note, and the file said "dTdz_se is
    NaN" at WARNING."""

    def _pf(self):
        from types import SimpleNamespace

        n1 = 64 * 60
        rng = np.random.default_rng(0)
        cast_P = 10.0 + 0.5 * np.arange(n1) / 64.0
        truth = 18.0 - 0.05 * (cast_P - 10.0)
        real = np.arange(0, n1, 64)
        held = np.repeat(truth[real] + 1e-3 * rng.standard_normal(real.size), 64)
        channels = {
            "P": np.concatenate([cast_P, cast_P]),
            "JAC_T": np.concatenate([truth + 2e-3 * rng.standard_normal(n1)] * 2),
            "T1": np.concatenate([truth + 1e-3 * rng.standard_normal(n1), held]),
        }
        pf = SimpleNamespace(
            channels=channels, channel_info={"T1": {"type": "therm"}}, fs_fast=512.0,
            fs_slow=64.0, t_slow=np.arange(2 * n1) / 64.0, t_fast=None, filepath="f.p",
            is_fast=lambda name: False,
        )
        return pf, n1, mx.sample_independence(held)

    def test_each_cast_says_what_its_own_error_rests_on(self, caplog):
        import logging

        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n1, why = self._pf()
        assert why
        cast_attrs: list = []
        with warnings.catch_warnings(), caplog.at_level(logging.INFO):
            warnings.simplefilter("ignore")
            out = _inject_slow_stratification(
                pf, [(0, n1 - 1), (n1, 2 * n1 - 1)], {"dTdz_source": "fp07", "window": 2.0},
                {"T_name": "JAC_T", "C_name": "JAC_C"}, "f.p", cast_attrs=cast_attrs,
            )
        se = pf.channels["dTdz_se"]
        assert np.isfinite(se[:n1]).all() and not np.isfinite(se[n1:]).any()
        assert cast_attrs[0]["dTdz_se"] == {"se_void": "", "se_basis": ""}
        assert cast_attrs[1]["dTdz_se"] == {"se_void": f"T1: {why}", "se_basis": ""}
        assert cast_attrs[1]["dTdz"] == {"se_void": f"T1: {why}"}
        tail = f"; 1 of 2 profiles have no standard error (T1: {why})"
        basis = pf.channel_info["dTdz_se"]["se_basis"]
        assert basis == "standard errors stand in 1 of 2 profiles" + tail
        assert "se_void" not in pf.channel_info["dTdz_se"]
        assert "se_void" not in pf.channel_info["dTdz"]
        # A partial void goes on the basis line, named, not out as a void.
        assert "se_void" not in out
        assert out["se_basis"] == f"FP07 dTdz_se: {pf.channel_info['dTdz_se']['se_basis']}"
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(out["se_basis"] in r.getMessage() for r in caplog.records)

    def test_a_cast_without_a_gradient_is_not_counted(self):
        # A third cast with no FP07 at all: no dT/dz, so no error to have or lack.
        from types import SimpleNamespace

        from odas_tpw.perturb.pipeline import _slow_fp07_gradient

        pf, n1, why = self._pf()
        ch = {k: np.concatenate([v, v[:n1]]) for k, v in pf.channels.items()}
        ch["T1"][2 * n1 :] = np.nan
        pf3 = SimpleNamespace(**{**vars(pf), "channels": ch, "t_slow": np.arange(3 * n1) / 64.0})
        casts = [(0, n1 - 1), (n1, 2 * n1 - 1), (2 * n1, 3 * n1 - 1)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dTdz, info = _slow_fp07_gradient(pf3, casts, 2.0, "temperature", None, "f.p", None)
        assert not np.isfinite(dTdz[2 * n1 :]).any()
        assert info["cast_se_void"] == ["", f"T1: {why}", ""]
        assert info["se_basis"] == (
            f"standard errors stand in 1 of 2 profiles; 1 of 2 profiles have no standard "
            f"error (T1: {why})"
        )
        assert info["se_void"] == ""

    def test_a_cast_whose_other_probe_has_an_error_is_not_void(self):
        # T1 held in the second cast, T2 a real sensor throughout: the mean's
        # error stands on T2 there, so no cast is void.
        from odas_tpw.perturb.pipeline import _slow_fp07_gradient

        pf, n1, _ = self._pf()
        rng = np.random.default_rng(5)
        pf.channels["T2"] = pf.channels["JAC_T"] + 1e-3 * rng.standard_normal(2 * n1)
        pf.channel_info["T2"] = {"type": "therm"}
        casts = [(0, n1 - 1), (n1, 2 * n1 - 1)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = _slow_fp07_gradient(pf, casts, 2.0, "temperature", None, "f.p", None)
        assert [n for n, _ in info["probes"]] == ["T1", "T2"]
        assert np.isfinite(info["se"][n1:]).any()
        assert info["cast_se_void"] == ["", ""]
        assert info["se_basis"] == "" and info["se_void"] == ""

    def test_every_cast_void_still_warns_with_the_count(self, caplog):
        import logging

        from odas_tpw.perturb.pipeline import _inject_slow_stratification

        pf, n1, why = self._pf()
        pf.channels["T1"] = np.concatenate([pf.channels["T1"][n1:]] * 2)  # both held
        cast_attrs: list = []
        with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
            warnings.simplefilter("ignore")
            out = _inject_slow_stratification(
                pf, [(0, n1 - 1), (n1, 2 * n1 - 1)], {"dTdz_source": "fp07", "window": 2.0},
                {"T_name": "JAC_T", "C_name": "JAC_C"}, "f.p", cast_attrs=cast_attrs,
            )
        assert [c["dTdz_se"]["se_void"] for c in cast_attrs] == [f"T1: {why}"] * 2
        assert pf.channel_info["dTdz_se"]["se_void"] == f"T1: {why} (all 2 profiles)"
        assert out["se_void"] == f"dTdz_se is NaN (T1: {why} (all 2 profiles))"
        assert "se_basis" not in out
        assert [r.getMessage() for r in caplog.records if "dTdz_se is NaN" in r.getMessage()]


class TestProfileCastAttrs:
    def test_each_profile_takes_the_cast_it_lies_in(self):
        from odas_tpw.perturb.pipeline import _profile_cast_attrs

        casts = [(0, 99), (100, 199), (200, 299)]
        attrs = [{"N2": {"se_void": c}} for c in "abc"]
        assert _profile_cast_attrs([(110, 190), (200, 250)], casts, attrs) == attrs[1:]
        assert _profile_cast_attrs([(110, 190)], casts, []) is None

    @pytest.mark.parametrize("profile", [(90, 110), (300, 320)])
    def test_a_profile_in_no_cast_or_two_is_refused(self, profile):
        from odas_tpw.perturb.pipeline import _profile_cast_attrs

        casts = [(0, 99), (100, 199)]
        with pytest.raises(RuntimeError, match="detected casts, not one"):
            _profile_cast_attrs([profile], casts, [{}, {}])
        with pytest.raises(RuntimeError, match="3 per-cast"):
            _profile_cast_attrs([profile], casts, [{}, {}, {}])

    def test_a_void_cast_carries_no_basis(self):
        from odas_tpw.perturb.pipeline import _cast_se_attrs

        got = _cast_se_attrs({"N2": ("B", "V"), "dTdz": ("B", "")}, ("N2", "dTdz"))
        assert got == {
            "N2_se": {"se_void": "V", "se_basis": ""}, "N2": {"se_void": "V"},
            "dTdz_se": {"se_void": "", "se_basis": "B"}, "dTdz": {"se_void": ""},
        }

    def test_a_profile_in_two_casts_is_refused(self):
        from odas_tpw.perturb.pipeline import _profile_cast_attrs

        with pytest.raises(RuntimeError, match="lies in 2 detected casts"):
            _profile_cast_attrs([(110, 190)], [(0, 199), (100, 199)], [{}, {}])


class TestProfileChannelAttrs:
    BENCH = Path(__file__).parent / "data" / "VMP142_bench.p"

    def _pf(self):
        from odas_tpw.rsi.p_file import PFile

        pf = PFile(self.BENCH)
        pf.channel_info["JAC_T"] = {**pf.channel_info["JAC_T"], "se_void": "FILE"}
        return pf

    def test_each_profile_gets_its_own_and_follows_a_dropped_profile(self, tmp_path):
        from odas_tpw.rsi.profile import extract_profiles

        pf = self._pf()
        P = np.array(pf.channels["P"], dtype=float)
        P[500:700] = np.nan  # a long gap: the profile across it is dropped
        pf.channels["P"] = P
        own = [
            {"JAC_T": {"se_void": ""}},  # removes the file's
            {"JAC_T": {"se_void": "CAST1"}},
            {"JAC_T": {"se_void": "CAST2", "se_basis": "B2"}},
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            paths = extract_profiles(
                pf, tmp_path, profiles=[(100, 400), (450, 800), (900, 1200)],
                profile_channel_attrs=own,
            )
        assert len(paths) == 2
        with xr.open_dataset(paths[0]) as a, xr.open_dataset(paths[1]) as b:
            assert "se_void" not in a["JAC_T"].attrs
            assert b["JAC_T"].attrs["se_void"] == "CAST2"
            assert b["JAC_T"].attrs["se_basis"] == "B2"
            assert a["JAC_C"].attrs == b["JAC_C"].attrs  # not named: the source's
        assert pf.channel_info["JAC_T"]["se_void"] == "FILE"  # the source is untouched

    @pytest.mark.parametrize("depths", [[10.0, 11.0, 12.0], [10.0, 11.0]])
    def test_a_dropped_profile_takes_its_bottom_depth_with_it(self, tmp_path, depths):
        # Review L1: the profile after the dropped one got the dropped one's.
        # A list shorter than the profiles leaves the later ones without one.
        from odas_tpw.rsi.profile import extract_profiles

        pf = self._pf()
        P = np.array(pf.channels["P"], dtype=float)
        P[500:700] = np.nan
        pf.channels["P"] = P
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            paths = extract_profiles(
                pf, tmp_path, profiles=[(100, 400), (450, 800), (900, 1200)],
                bottom_depths=depths,
            )
        assert len(paths) == 2
        got = []
        for path in paths:
            with xr.open_dataset(path) as ds:
                got.append(float(ds["bottom_depth"]) if "bottom_depth" in ds else None)
        assert got == [10.0, depths[2] if len(depths) == 3 else None]

    def test_one_entry_per_profile(self, tmp_path):
        from odas_tpw.rsi.profile import extract_profiles

        with pytest.raises(ValueError, match="1 entries for 2 profiles"):
            extract_profiles(self._pf(), tmp_path, profiles=[(100, 400), (900, 1200)],
                             profile_channel_attrs=[{}])
