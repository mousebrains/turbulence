# Aug-2026, Claude and Pat Welch, pat@mousebrains.com
"""Tests for clock synchronization.

The load-bearing test is :func:`test_sign_and_accuracy`: it injects a known
shift and asserts the recovered value, sign included.  A sign error here is
invisible in every summary statistic and would corrupt every downstream
result, so it is pinned rather than reasoned about.
"""

from __future__ import annotations

import numpy as np
import pytest

from odas_tpw.clocksync.fit import fit_file
from odas_tpw.clocksync.lag import bandpass, estimate_lag, shift
from odas_tpw.clocksync.qc import check_continuity, summarize
from odas_tpw.clocksync.reference import to_epoch
from odas_tpw.clocksync.series import PressureSeries, epoch_from_datenum

FS = 16.0


def synthetic_sea(n: int, seed: int = 0, f0: float = 0.12, width: float = 0.035,
                  amp: float = 0.16) -> np.ndarray:
    """A random sea with a realistic peak: amplitude in dbar, like the bank."""
    f = np.fft.rfftfreq(n, 1.0 / FS)
    S = np.exp(-(((f - f0) / width) ** 2))
    ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, f.size)
    x = np.fft.irfft(np.sqrt(S) * np.exp(1j * ph), n)
    return amp * x / x.std()


def tide(n: int, amp: float = 0.9) -> np.ndarray:
    t = np.arange(n) / FS
    return amp * np.sin(2 * np.pi * t / 44700.0)


@pytest.mark.parametrize("true_lag", [0.0, 0.0625, 0.31, -1.7, 5.0, -12.3])
def test_sign_and_accuracy(true_lag):
    """Recovered lag equals the injected shift, sign included."""
    n = int(FS * 900)
    rng = np.random.default_rng(4)
    wave = synthetic_sea(n, seed=1)
    ref = wave + tide(n) + 0.002 * rng.standard_normal(n)
    # The target's clock is SLOW by true_lag, so its record appears shifted
    # earlier; adding true_lag to its timestamps is the correction.
    tgt = shift(wave, FS, -true_lag) + tide(n) + 0.002 * rng.standard_normal(n)
    r = estimate_lag(ref, tgt, FS, band=(0.05, 0.35), max_lag=60.0)
    assert r.ok, r.why
    assert r.lag == pytest.approx(true_lag, abs=0.01)
    assert r.sigma < 0.01


def test_sigma_is_honest():
    """The quoted sigma brackets the real error as noise is added."""
    n = int(FS * 900)
    wave = synthetic_sea(n, seed=2)
    errs, sigs = [], []
    for i, noise in enumerate([0.005, 0.02, 0.05]):
        rng = np.random.default_rng(100 + i)
        ref = wave + noise * rng.standard_normal(n)
        tgt = shift(wave, FS, -0.75) + noise * rng.standard_normal(n)
        r = estimate_lag(ref, tgt, FS, max_lag=60.0)
        assert r.ok, r.why
        errs.append(abs(r.lag - 0.75))
        sigs.append(r.sigma)
    assert sigs[0] < sigs[-1], "sigma must grow with noise"
    assert all(e < 6 * s for e, s in zip(errs, sigs, strict=True))


def test_tide_alone_is_rejected():
    """A window holding only tide has no wave, and must not yield a lag.

    Without the amplitude gate the band-pass leaves numerical ringing that is
    identical in both records: coherence 1.00, a sharp peak, and a confident
    lag derived from filter transients.
    """
    n = int(FS * 900)
    t = np.arange(n) / FS
    a = np.sin(2 * np.pi * t / 44700.0)
    b = np.sin(2 * np.pi * (t - 3.0) / 44700.0)
    r = estimate_lag(a, b, FS, max_lag=60.0)
    assert not r.ok
    assert "wave energy" in r.why


def test_uncorrelated_is_rejected():
    rng = np.random.default_rng(5)
    n = int(FS * 900)
    r = estimate_lag(rng.standard_normal(n), rng.standard_normal(n), FS, max_lag=60.0)
    assert not r.ok


def test_bandpass_is_zero_phase():
    """A causal filter would inject its own group delay into the answer."""
    n = int(FS * 600)
    x = synthetic_sea(n, seed=3)
    y = bandpass(x, FS, 0.05, 0.35)
    r = estimate_lag(x, y, FS, max_lag=30.0)
    assert r.ok, r.why
    assert abs(r.lag) < 0.01


def test_shift_roundtrip():
    n = 4096
    x = synthetic_sea(n, seed=6)
    back = shift(shift(x, FS, 0.37), FS, -0.37)
    assert np.allclose(x[100:-100], back[100:-100], atol=1e-6)


def test_fit_file_recovers_offset_and_rate():
    """A file whose clock is offset AND drifting is recovered in both terms."""
    n = int(FS * 3600 * 3)
    t0 = 1.7e9
    wave = synthetic_sea(n, seed=7) + tide(n)
    ref = PressureSeries(t0 + np.arange(n) / FS, wave, "ref", fs=FS)
    offset, rate = -4.25, 3.0e-5          # 2.6 s/day
    # Build the target by sampling the same field on a clock that is wrong.
    tt = t0 + np.arange(n) / FS
    true_t = tt + offset + rate * (tt - t0)
    tgt = PressureSeries(tt, np.interp(true_t, ref.t, ref.p), "tgt", fs=FS)
    f = fit_file(ref, tgt, FS, window=900.0, band=(0.05, 0.35), max_lag=60.0)
    assert f.ok, f.why
    assert f.n_used >= 6
    assert f.offset == pytest.approx(offset, abs=0.05)
    assert f.rate == pytest.approx(rate, rel=0.3)
    assert f.correction(np.array([t0]))[0] == pytest.approx(offset, abs=0.05)


def test_continuity_names_a_cycle_slip():
    from odas_tpw.clocksync.fit import FileFit

    fits = []
    for i in range(21):
        fits.append(FileFit(name=f"f{i:02d}", t0=1.7e9 + i * 10840.0,
                            offset=1.0 + 0.001 * i, offset_sigma=0.01,
                            rate=0.0, ok=True, n_used=8, coherence=0.9))
    fits[10].offset += 8.3                                   # exactly one period
    check_continuity(fits, n_sigma=5.0, window=9, wave_period=8.3)
    assert any("CYCLE SLIP" in m for m in fits[10].flags)
    assert not fits[9].flags and not fits[11].flags
    s = summarize(fits)
    assert s["n_solved"] == 21 and s["n_flagged"] == 1


def test_datenum_and_units():
    dn = 739013.1666666782                     # 2023-05-07 04:00 UTC
    assert epoch_from_datenum(np.array([dn]))[0] == pytest.approx(1683432000.0, abs=1.0)
    _, kind = to_epoch(np.array([dn]))
    assert kind == "datenum"
    _, kind = to_epoch(np.array([1.7e9]))
    assert kind == "epoch"
    with pytest.raises(ValueError):
        to_epoch(np.array([12.0]))


def test_uniform_blanks_gaps_not_bridges_them():
    t = np.concatenate([np.arange(0, 100, 0.5), np.arange(400, 500, 0.5)]) + 1.7e9
    s = PressureSeries(t, np.sin(t), "s", fs=2.0)
    u = s.uniform(2.0, max_gap=1.0)
    mid = (u.t > 1.7e9 + 150) & (u.t < 1.7e9 + 350)
    assert np.isnan(u.p[mid]).all(), "the hole must stay a hole"
    assert np.isfinite(u.p[u.t < 1.7e9 + 99]).all()


def test_time_stays_float64():
    """float32 epoch seconds resolve to ~128 s and destroy every dt."""
    t = 1.7e9 + np.arange(1000) / 16.0
    s = PressureSeries(t.astype(np.float32), np.zeros(1000), "s")
    assert s.t.dtype == np.float64
    # The guard is the dtype; a float32 round-trip loses the sample spacing.
    assert np.median(np.diff(t.astype(np.float32).astype(np.float64))) != pytest.approx(
        1 / 16.0, rel=0.1
    )


def test_cache_roundtrip_and_reuse(tmp_path):
    """The cache entry lands at the path we asked for, and is reused.

    np.savez_compressed appends ".npz" to any path not already ending in it,
    which once made the atomic rename fail on a file that had been written
    correctly.  Both halves are pinned here.
    """
    import numpy as np

    from odas_tpw.clocksync.extract import CACHE_VERSION, cache_path, load_cached

    src = tmp_path / "fake_0001.p"
    src.write_bytes(b"not a real p file")
    out = cache_path(tmp_path / "cache", src)
    (tmp_path / "cache").mkdir()
    n, fs, t0 = 512, 16.0, 1.7e9
    p = synthetic_sea(n, seed=11)
    with open(out.with_suffix(".tmp.npz"), "wb") as fh:
        np.savez_compressed(fh, version=CACHE_VERSION, t0=t0, fs=fs,
                            p=p.astype(np.float32), mtime=0.0, source=str(src))
    out.with_suffix(".tmp.npz").replace(out)
    assert out.exists() and not out.with_suffix(".tmp.npz.npz").exists()
    s = load_cached(out)
    assert s.p.size == n
    assert s.t.dtype == np.float64
    assert s.t[0] == pytest.approx(t0)
    assert np.median(np.diff(s.t)) == pytest.approx(1 / fs)


# ---------------------------------------------------------------------------
# #284 M21: one definition of a .p file's start time, and what offset_s means
# ---------------------------------------------------------------------------

_SAMPLE_P = __import__("pathlib").Path(__file__).parent / "data" / "SN479_0006.p"


def _patched_p(src, dst, *, timezone_min: int | None = None, recsize: str | None = None):
    """Copy *src* with record 0's timezone word and/or ``[root] recsize`` set."""
    import struct

    from odas_tpw.rsi.p_file import _H, HEADER_BYTES, HEADER_WORDS, _detect_endian

    raw = src.read_bytes()
    endian = _detect_endian(raw[:HEADER_BYTES])
    words = list(struct.unpack(f"{endian}{HEADER_WORDS}H", raw[:HEADER_BYTES]))
    config = raw[HEADER_BYTES : HEADER_BYTES + words[_H["config_size"]]]
    rest = raw[HEADER_BYTES + words[_H["config_size"]] :]
    if timezone_min is not None:
        words[_H["timezone_min"]] = timezone_min % 2**16
    if recsize is not None:
        # the section header at the start of a line, not a mention in a comment
        assert config.count(b"\n[root]") == 1
        config = config.replace(
            b"\n[root]", b"\n[root]\nrecsize = " + recsize.encode("ascii"), 1
        )
        words[_H["config_size"]] = len(config)
    dst.write_bytes(struct.pack(f"{endian}{HEADER_WORDS}H", *words) + config + rest)
    return dst


@pytest.mark.parametrize(
    "timezone_min, recsize, want_recsize",
    [(None, None, 1.0), (-300, None, 1.0), (60, "2.5", 2.5), (None, "0.5", 0.5)],
)
def test_clocksync_start_is_pfile_start_time(tmp_path, timezone_min, recsize, want_recsize):
    """A file's clocksync start IS ``PFile.start_time``, exactly (#284 M21).

    clocksync read the raw header stamp itself: one record (``recsize``) later
    than PFile, the time base perturb uses, and blind to the timezone word.
    """
    import warnings

    from odas_tpw.clocksync.extract import (
        extract_file,
        load_cached,
        pfile_start,
        read_pfile_pressure,
    )
    from odas_tpw.rsi.p_file import PFile

    if not _SAMPLE_P.exists():
        pytest.skip("Test data not available")
    path = _SAMPLE_P
    if timezone_min is not None or recsize is not None:
        path = _patched_p(_SAMPLE_P, tmp_path / "patched.p",
                          timezone_min=timezone_min, recsize=recsize)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pf = PFile(str(path))
    # the synthetic header really exercises what it claims to
    assert pf.recsize == want_recsize
    if timezone_min is not None:
        assert pf.start_time.utcoffset().total_seconds() == 60 * timezone_min
    want = pf.start_time.timestamp() + float(pf.t_slow[0])

    assert pfile_start(path) == pf.start_time.timestamp()
    for rate in (0.0, 16.0):
        assert read_pfile_pressure(path, rate=rate).t[0] == want
    assert load_cached(extract_file(path, tmp_path / "cache", 16.0)).t[0] == want
    # and against the unpatched file, the shift is the one the header asks for
    if path is not _SAMPLE_P:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = PFile(str(_SAMPLE_P))
        assert want - base.start_time.timestamp() == pytest.approx(
            -60.0 * (timezone_min or 0) - (want_recsize - 1.0), abs=1e-6
        )


def test_cache_is_reused_when_the_requested_rate_matches(tmp_path):
    """A second ``extract`` must not rewrite the entry (#284 M21).

    Reuse compared the STORED rate, fs_slow / q (15.998 Hz here), with the
    requested 16.0 by float equality: never equal, so "resumable" was false.
    """
    import os

    from odas_tpw.clocksync.extract import extract_file

    if not _SAMPLE_P.exists():
        pytest.skip("Test data not available")
    out = extract_file(_SAMPLE_P, tmp_path, 16.0)
    with np.load(out) as z:
        assert float(z["fs"]) != 16.0  # the premise: decimated rate != requested
    # A marker a rewrite would erase. One whole second: NTFS keeps 100 ns, so
    # a 1 ns stamp reads back as 0 on Windows.
    marker = 10**9
    os.utime(out, ns=(marker, marker))
    assert extract_file(_SAMPLE_P, tmp_path, 16.0) == out
    assert out.stat().st_mtime_ns == marker
    # ...and a different request, or channel, does rebuild it
    extract_file(_SAMPLE_P, tmp_path, 8.0)
    assert out.stat().st_mtime_ns != marker


def test_version_1_cache_entry_is_rebuilt(tmp_path):
    """An entry on the old (raw header stamp) time base must not be reused."""
    from odas_tpw.clocksync.extract import (
        CACHE_VERSION,
        cache_path,
        extract_file,
        load_cached,
        pfile_start,
    )

    if not _SAMPLE_P.exists():
        pytest.skip("Test data not available")
    assert CACHE_VERSION >= 2
    out = cache_path(tmp_path, _SAMPLE_P)
    with open(out, "wb") as fh:
        np.savez_compressed(fh, version=1, t0=pfile_start(_SAMPLE_P) + 1.0, fs=16.0,
                            p=np.zeros(8, np.float32), mtime=2e9, source=str(_SAMPLE_P))
    assert load_cached(extract_file(_SAMPLE_P, tmp_path, 16.0)).t[0] == pfile_start(_SAMPLE_P)


def test_offset_sign_for_perturb_hotel_time_offset():
    """``hotel.time_offset = -offset_s``, through perturb's own merge (#284 M21).

    A target (.p) clock that is SLOW by 7.25 s: clocksync's offset_s is +7.25
    ("seconds to ADD to the target's timestamps"). The hotel file is on the
    reference clock. Merged with ``time_offset = -offset_s`` the hotel channel
    lands on the samples it was measured with; with ``+offset_s`` it is 14.5 s
    out. The form in the report and the runbook is pinned here.
    """
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from odas_tpw.clocksync.report import CONVENTION
    from odas_tpw.perturb.hotel import HotelData, interpolate_hotel

    offset_s = 7.25  # target slow: true (reference) time = target time + 7.25
    start = datetime(2025, 1, 14, 12, 0, 0, tzinfo=UTC)
    t_slow = np.arange(0.0, 600.0, 1.0 / 16.0)
    # The truth, as a function of TRUE time; the instrument samples it at
    # (its own time + offset_s).
    def truth(t_true_epoch):
        return np.sin(2 * np.pi * (t_true_epoch - start.timestamp()) / 97.0)

    pf = SimpleNamespace(start_time=start, t_slow=t_slow, t_fast=t_slow)
    own = truth(start.timestamp() + t_slow + offset_s)  # what the instrument saw
    t_ref = start.timestamp() + np.arange(-60.0, 700.0, 0.5)  # hotel, reference clock
    hd = HotelData(time=t_ref, channels={"x": truth(t_ref)})
    cfg = {"max_gap": "unlimited", "interpolation": "linear", "fast_channels": []}

    good = interpolate_hotel(hd, pf, {**cfg, "time_offset": -offset_s})["x"]
    bad = interpolate_hotel(hd, pf, {**cfg, "time_offset": +offset_s})["x"]
    assert np.nanmax(np.abs(good - own)) < 2e-3  # linear-interpolation error only
    assert np.nanmax(np.abs(bad - own)) > 0.5
    assert "hotel.time_offset = -offset_s" in CONVENTION


def test_csv_and_report_state_the_time_base(tmp_path):
    import csv

    from odas_tpw.clocksync.fit import FileFit
    from odas_tpw.clocksync.report import TIME_BASE, text_report, write_csv

    fit = FileFit(name="a", source="a.p", t0=1.7e9, t1=1.7e9 + 60, offset=-3.0,
                  offset_sigma=0.02, rate=0.0, ok=True)
    path = write_csv(tmp_path / "clock_offsets.csv", {"MR": [fit]})
    with open(path, newline="", encoding="utf-8") as fh:
        (row,) = list(csv.DictReader(fh))  # still a plain CSV: no comment lines
    assert row["time_base"] == TIME_BASE == "PFile.start_time"
    assert float(row["offset_s"]) == -3.0
    text = text_report({"MR": [fit]}, {"MR": summarize([fit])})
    assert "PFile.start_time" in text and "hotel.time_offset = -offset_s" in text
    assert "ONE number per run" in text


@pytest.mark.parametrize(
    "body, message",
    [
        ("analysis:\n  max_lagg: 900\n", r"Unknown key\(s\) in \[analysis\]: \['max_lagg'\]"),
        ("gates:\n  min_amp: 0.01\n", r"Unknown key\(s\) in \[gates\]"),
        ("analysys:\n  max_lag: 900\n", "Unknown config section"),
        ("targets:\n  - {name: MR, glob: 'a/*.p', chanel: P}\n", r"targets\[0\]"),
    ],
)
def test_config_refuses_unknown_keys(tmp_path, body, message):
    """A typo'd setting is an error, not a silently kept default (#284 M21)."""
    from odas_tpw.clocksync.config import load_config

    base = "reference:\n  file: ref.mat\n"
    if not body.startswith("targets"):
        base += "targets:\n  - {name: MR, glob: 'a/*.p'}\n"
    path = tmp_path / "c.yaml"
    path.write_text(base + body, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_template_config_is_valid(tmp_path):
    from odas_tpw.clocksync.config import load_config, write_template

    cfg = load_config(write_template(tmp_path / "clocksync.yaml"))
    assert cfg["analysis"]["max_lag"] == 900.0


def test_solve_refuses_a_stale_cache_entry(tmp_path, capsys):
    """`solve` reads whatever `*.npz` is in the cache; it must not mix time bases.

    A version-1 entry starts on the raw header stamp, one record later than
    ``PFile.start_time``, while the CSV's ``time_base`` column says
    ``PFile.start_time``.  Only ``extract`` rebuilds entries, so ``solve``
    refuses, names the files, and writes nothing.
    """
    from odas_tpw.clocksync.cli import main
    from odas_tpw.clocksync.extract import CACHE_VERSION, StaleCacheError, load_cached

    cache = tmp_path / "cache" / "MR"
    cache.mkdir(parents=True)
    p = synthetic_sea(4096, seed=3).astype(np.float32)
    for stem, version in (("new_0001", CACHE_VERSION), ("old_0002", 1), ("old_0003", None)):
        fields = dict(t0=1.7e9, fs=16.0, rate=16.0, channel="P", p=p, mtime=0.0,
                      source=f"{stem}.p")
        if version is not None:
            fields["version"] = version
        with open(cache / f"{stem}.npz", "wb") as fh:
            np.savez_compressed(fh, **fields)
    assert load_cached(cache / "new_0001.npz").p.size == p.size
    for stem in ("old_0002", "old_0003"):  # version 1, and a layout with no version
        with pytest.raises(StaleCacheError, match="extract"):
            load_cached(cache / f"{stem}.npz")

    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "reference:\n  file: ref.mat\n"
        "targets:\n  - {name: MR, glob: 'a/*.p'}\n"
        "cache: cache\noutput: out\n",
        encoding="utf-8",
    )
    assert main(["solve", "-c", str(cfg)]) != 0
    err = capsys.readouterr().err
    assert "old_0002.npz" in err and "old_0003.npz" in err
    assert "new_0001.npz" not in err
    assert "mr-clocksync extract" in err
    assert not (tmp_path / "out" / "clock_offsets.csv").exists()
