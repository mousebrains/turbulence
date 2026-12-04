# Aug-2026, Claude and Pat Welch, pat@mousebrains.com
"""``.p`` tree -> one small cached pressure file per source file.

Why a cache exists.  The Bank Seaspider trees are 67 GB across 431 files, and
solving a clock means visiting them repeatedly as windows, bands and gates are
tuned.  A ``PFile`` costs ~1.7 s for a 200 MB file, so a full pass is ~12
minutes --- tolerable once, wasteful every time.  Each source file reduces to a
~700 kB ``.npz`` and the whole deployment then loads in seconds.

The cache is **per source file and resumable**.  A run that dies halfway leaves
every finished file usable and picks up where it stopped, which is the rule for
anything longer than about ten minutes.  A cache entry is reused only when it
is newer than its source and was made for the same requested rate and channel,
so changing ``rate`` in the config invalidates exactly what it should.

Decimation is an anti-aliased FIR resample, not a stride.  Plain subsampling of
a 128 Hz record to 16 Hz would fold everything from 8 to 64 Hz back into the
band, and some of that lands on top of the swell.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.signal import decimate

from odas_tpw.clocksync.series import PressureSeries

# 2: the time base is PFile.start_time (#284 M21). Version-1 entries put a
# file's first sample one record (``recsize``, 1.0 s) later, on the raw header
# stamp, and are rebuilt.
CACHE_VERSION = 2


def _start_epoch(pf) -> float:
    """Epoch seconds of an open ``PFile``'s first sample: ``PFile.start_time``.

    The ONE definition of when a ``.p`` file starts, shared with perturb
    (``perturb/hotel.py`` puts the hotel on ``pf.start_time``) and every other
    reader: the header stamp, with the header's timezone word applied, MINUS
    the record duration ``recsize`` (the stamp marks the END of record 0; see
    ``PFile``).  Nothing here repeats that arithmetic.  Until #284 M21 this
    module read the raw stamp itself, so a clocksync time was ``recsize``
    (1.0000 s on every file checked) later than ``PFile``'s for the same
    sample, and blind to a non-zero timezone word.

    The stamp's sub-second term is the header's 10th word (TN-051's 1-based
    numbering, as in ``docs/rsi-tpw/odas_file_format.md``; index 9 in
    ``p_file._H``), integer milliseconds 0-999 --- *not* ODAS MATLAB's
    ``Milli``, which ``odas_p2mat.m`` writes as fractional seconds
    (``d.Milli = y(6) - d.Second``) despite the name.  Reading one as the other
    is a factor-of-1000 error in the very sub-second term this package exists
    to measure.
    """
    return float(pf.start_time.timestamp())


def pfile_start(path: str | Path) -> float:
    """Epoch seconds of a ``.p`` file's first sample (``PFile.start_time``).

    Opens the file with ``PFile``; see :func:`_start_epoch`.
    """
    from odas_tpw.rsi.p_file import PFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _start_epoch(PFile(str(path)))


def read_pfile_pressure(
    path: str | Path, rate: float = 0.0, name: str = "", channel: str = "P"
) -> PressureSeries:
    """Pressure from one ``.p`` file, optionally decimated to *rate*."""
    from odas_tpw.rsi.p_file import PFile

    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pf = PFile(str(path))
    if channel not in pf.channels:
        raise KeyError(f"{path.name}: no '{channel}' channel")
    p = np.asarray(pf.channels[channel], dtype=np.float64)
    fs = float(pf.fs_slow) if p.size == pf.t_slow.size else float(pf.fs_fast)
    t0 = _start_epoch(pf)
    if rate and rate < fs:
        q = round(fs / rate)
        if q > 1:
            # ftype='fir' with zero_phase keeps the group delay out of the
            # result; an IIR decimate would shift the record by its own phase.
            p = decimate(p, q, ftype="fir", zero_phase=True)
            fs = fs / q
    t = t0 + np.arange(p.size, dtype=np.float64) / fs
    return PressureSeries(t, p, name or path.stem, str(path), fs)


def cache_path(cache_dir: Path, src: Path) -> Path:
    return cache_dir / (src.stem + ".npz")


def extract_file(src: Path, cache_dir: Path, rate: float, channel: str = "P",
                 force: bool = False) -> Path:
    """Reduce one ``.p`` file to its cache entry; reuse a valid one."""
    out = cache_path(cache_dir, src)
    if out.exists() and not force:
        try:
            with np.load(out) as z:
                if (
                    int(z["version"]) == CACHE_VERSION
                    # The rate REQUESTED, not the one that resulted: the stored
                    # fs is fs_slow / q (15.998294 Hz on a 63.99 Hz VMP), which
                    # never equals 16.0, so every entry used to be rewritten
                    # on every run.
                    and float(z["rate"]) == float(rate)
                    and str(z["channel"]) == channel
                    and float(z["mtime"]) >= src.stat().st_mtime
                ):
                    return out
        except Exception:
            pass  # unreadable or from an older layout: rebuild it
    s = read_pfile_pressure(src, rate=rate, channel=channel)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    # Write through an open handle, NOT a path: np.savez_compressed silently
    # appends ".npz" to any path that does not already end in it, so a temp
    # name like "x.npz.tmp" lands on disk as "x.npz.tmp.npz" and the rename
    # below then fails on a file that was written perfectly well.
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            version=CACHE_VERSION,
            t0=s.t[0] if s.t.size else np.nan,
            fs=s.fs,
            rate=float(rate),
            channel=channel,
            # float32 for pressure only: 0.001 dbar in 20 needs 15 bits, so this
            # is lossless at the instrument's resolution.  The time base is NOT
            # stored per sample -- it is regenerated from t0 and fs in float64,
            # because a float32 epoch second resolves only to ~128 s.
            p=s.p.astype(np.float32),
            mtime=src.stat().st_mtime,
            source=str(src),
        )
    tmp.replace(out)  # atomic: a killed run never leaves a half-written entry
    return out


class StaleCacheError(ValueError):
    """A cache entry from another cache layout (its ``version`` is not ours)."""


def cache_version(path: Path) -> int | None:
    """The ``version`` a cache entry was written with; None if it has none."""
    with np.load(path, allow_pickle=False) as z:
        return int(z["version"]) if "version" in z else None


def load_cached(path: Path, name: str = "") -> PressureSeries:
    """One cache entry as a series; a stale entry is refused, never read.

    Only ``extract`` rebuilds an entry.  ``solve`` loads whatever ``*.npz`` is
    in the directory, so without this check a version-1 cache (first sample on
    the raw header stamp, ``recsize`` later) gave offsets on the old time base
    under a CSV column saying ``PFile.start_time``.
    """
    with np.load(path, allow_pickle=False) as z:
        version = int(z["version"]) if "version" in z else None
        if version != CACHE_VERSION:
            raise StaleCacheError(
                f"{Path(path).name}: cache version {version}, this code reads "
                f"{CACHE_VERSION}; rerun 'mr-clocksync extract' to rebuild it"
            )
        t0, fs, p = float(z["t0"]), float(z["fs"]), np.asarray(z["p"], dtype=np.float64)
        src = str(z["source"]) if "source" in z else ""
    t = t0 + np.arange(p.size, dtype=np.float64) / fs
    return PressureSeries(t, p, name or Path(path).stem, src, fs)


def extract_tree(
    sources: list[Path], cache_dir: Path, rate: float, channel: str = "P",
    force: bool = False, log=print,
) -> list[Path]:
    """Cache a whole tree, reporting progress; safe to interrupt and rerun."""
    cache_dir = Path(cache_dir)
    out: list[Path] = []
    n = len(sources)
    for i, src in enumerate(sorted(sources), 1):
        try:
            out.append(extract_file(src, cache_dir, rate, channel, force))
        except Exception as exc:  # one bad file must not lose the other 430
            log(f"  [{i}/{n}] {src.name}: SKIPPED -- {exc}")
            continue
        if i % 25 == 0 or i == n:
            log(f"  [{i}/{n}] cached through {src.name}")
    return out
