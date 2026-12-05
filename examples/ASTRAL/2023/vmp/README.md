# ASTRAL 2023 — VMP-250IR-DL3 SN 92, Arabian Sea

**183 profiles from 13 deployments (D2–D14), no errors.** 2023-06-17 15:08 →
06-24 13:55, 11.77–12.26 N / 66.58–67.80 E, casts to 263 m. **Rebuilt
2026-12-04 on main 98108a0** (`microstructure-tpw 0.4.0 (git
v0.4.0-82-g98108a073a4f)`, stamped in every product); before that on 92938ae
(2026-11-08), 8748b90 (2026-11-05) and 98b4206 (2026-10-17); rebuilt and
reorganized 2026-09-20, when the earlier `Processed/` had been deleted.

**This is not our deployment** — everything below was measured from the files,
not taken from a cruise document.

```
ASTRAL/2023/
  vmp/raw/                 13 astral_VMP_D*.p   (they used to sit in the analysis dir)
  vmp/analysis/            perturb.yaml, calibration/, sections.yaml, this README
    VMP_results/           profiles / diss / chi / ctd (+ _binned, _combo), generation _00 (2026-12-04)
  gps/                     gps.mat (v7.3 HDF5 table), gps.nc, make_gps.py
  FOREIGN_RR2202_met/      NOT ASTRAL -- see below
  REORG_MANIFEST.csv       every move of the 2026-09-20 reorganization
```

## Results (1-m bins, 183 profiles)

Median, MAD of log10 (×1.4826, dex), and n over finite positive bins:

| | median | MAD | n |
|---|---|---|---|
| ε | 2.20e-9 W/kg | 0.34 | 23,443 |
| χ | 5.95e-9 K²/s | 0.93 | 23,442 |
| N² (> 0) | 1.23e-4 s⁻² | 0.42 | 22,289 |
| Γ | 0.050 | 0.60 | 20,096 |
| K_ρ | 3.87e-6 m²/s | 0.55 | 22,281 |
| K_T | 7.5e-7 m²/s | 0.78 | 20,806 |

N² ≤ 0 in 4.9% of bins: stratification is temperature-sorted (#219) and no
longer forced positive; salinity scrambles the density order in 6 of 13 files
(run notice). Γ and K_ρ are masked where N² < N2_min. The shallowest data sit
at a median 12.5 m: the 2026-09-20 trim (fall-rate residual voter,
`max_depth: 80`, no floor) is described in `perturb.yaml`.

### What changed from the 92938ae set (2026-12-04)

Rebuilt for #284 and its follow-ups (#286–#296), with the same config. Every
product changes, by design. ε: the shear spectra are now divided by the
power response of the L2 high-pass, which is almost all of the change. χ is
Method 1, so it follows ε through k_B. N² and dT/dz: the temperature sort no
longer orders sensor noise. K_T, Γ and K_ρ need a gradient of at least 3
standard errors, and Method 1 χ now passes QC on its resolved-variance
fraction, not `K_max_ratio`. The top-trim mean is no longer zero-padded, so 7
of the 183 profiles are on a new window grid and are left out below. Paired
per window, the 92938ae tree against the rebuild:
- **ε ×1.085** (`epsilonMean`, 22,863 windows; 5–95% 1.01–1.14), **χ ×1.013**
  (`chiMean`; 0.91–1.03), **N² and dT/dz ×1.000** (0.88–1.00, 0.95–1.00).
- **K_T ×1.016, Γ ×0.927, K_ρ ×1.095** where present in both. Lost / gained:
  269 (1.3%) / 1,318, 621 (3.2%) / 895 and 1,384 (6.4%) / 0 windows.
- **Combined medians:** ε ×1.090 (2.204e-9 → 2.403e-9 W/kg), `chiMean` ×1.014
  (5.948e-9 → 6.031e-9 K²/s), K_T ×1.138, Γ ×0.965 (0.05027 → 0.04852), K_ρ
  ×0.998. The table above is still the 92938ae set's.

With every new default switched back and the old top-trim mean, the new
engine reproduced the 92938ae products bit for bit on seven test sets
(ARCTERX-2025 Wake VMP, SUNRISE 2022 Point Sur top-down and bottom-up,
osu685, RIOT sl685, CASPER-West doug, Tanaka unit095), apart from two
documented details (#290, #295). These differences are the intended changes.

### What changed from the 8748b90 set (2026-11-08)

Rebuilt for #278 (PR #279): the per-profile files now store the fast FP07
channels as float64. float32 rounding noise, differentiated, rose as f² and
lifted χ spectra above ~160 Hz; the χ band ends at 98 Hz. Paired per window,
the 8748b90 tree against the rebuild, every window of the 183 profiles:
- **ε, N², dT/dz and K_ρ: identical** (23,444 windows).
- **χ:** `chiMean` 5–95% 0.9995–1.0003; 0.76% of windows move by more than
  1%, 0.30% by more than 5%. The extremes, ×0.40 and ×1.61, lie outside either
  probe's own range (×0.49–×1.29): QC selection flips, where `chiMean` changed
  which probes it combines. The combined `chiMean` median is ×0.999, and the
  table's medians are unchanged at the digits shown.

### What changed from the 98b4206 set (2026-11-05)

The same 183 profiles and windows:
- **ε, N² and dT/dz: bit-identical** (23,444 windows).
- **χ ×0.90** (paired per-window median of `chiMean`, 5–95% 0.57–1.00; T1
  ×0.89, T2 ×0.91); the combined `chiMean` median ×0.86, Γ 0.060 → 0.050,
  K_T with χ. It is #263: χ no longer uses FFT bin 1 (`chi.first_bin: 2`).
  A rerun on 8748b90 with `chi.first_bin: 1` restores the old χ to within
  ±1.3%.

### What changed from the 2026-09-20 set

The old set held six generations, `_00`-`_05`, from the 09-20 trim tests; this
README described `_00` (the accelerometer-only trim, median 3.0 dbar), but the
config's trim is `_05`'s. Against `_05`, the same 183 profiles:
- **ε and χ: bit-identical** (23,443 bins). The configs carry `beta_1`, and
  χ is Method 1, so #215 does not touch them.
- **Stratification** (#219, temperature sort), paired ratios new/old: N² 0.95,
  |dT/dz| 1.05, Γ 0.86 (median 0.081 → 0.060), K_ρ 1.05, K_T 0.90. N² ≤ 0 in
  4.9% of bins (0% before).
- The table above previously gave `_00`'s numbers (ε 2.31e-9, χ 7.50e-9, Γ
  0.080, with the MAD unscaled); the difference from `_05` is the trim.

Fall rate 0.792 m/s (0.615–0.851 over all 183 profiles).

## The probe-vs-channel experiment

**The channels never changed and the probes changed six times in eight days.**
That is the experiment ARCTERX could not run, and it separates a *probe*
sensitivity error from a *channel* gain error.

| dep | sh1 | sh2 | ε₁/ε₂ | MAD |
|---|---|---|---|---|
| D2–D4 | M1021 | M1516 | 1.214 / 1.207 / 1.165 | 0.01 |
| D5 | M1021 | **M1264** | 1.627 | 0.03 |
| D6–D7 | **M1038** | M1264 | 0.882 / 0.904 | 0.04 |
| D8 | M1038 | **M1848** | 1.203 | 0.06 |
| D9 | **M1268** | M1848 | 1.512 | 0.03 |
| D10 | **M1196** | M1848 | **0.179** | **0.21** |
| D11–D14 | **M1252** | M1848 | 1.371 / 1.360 / 1.295 / 1.417 | 0.02 |

**The ratio is stable inside a combination and jumps at every change** —
8.4× at D9→D10 and 7.7× back at D10→D11. Fitting
`ln(ε₁/ε₂) = 2(ln f_i − ln f_j)` over all 13 deployments, with f = true /
configured sensitivity, closes to **2.1 % RMS in ε**. Per-probe sensitivity
explains essentially all of the pair disagreement; the channels are innocent.

| | f (normalised within its channel group) |
|---|---|
| sh1 | M1021 1.485 · M1268 1.233 · M1252 1.170 · M1038 1.100 · **M1196 0.424** |
| sh2 | M1516 1.165 · M1264 0.998 · M1848 0.860 |

**Two things this cannot tell you.** No probe was ever on both channels, so a
global shift of all f is unconstrained: the sh1 and sh2 groups are **not
comparable to each other**, and the *absolute* level of each group is
arbitrary. Only ratios **within** a group are determined. (This reproduces the
2026-09-07 fit exactly where it is determined — M1021/M1038 = 1.350 here
against 1.354 then, M1516/M1848 = 1.355 against 1.344 — and differs only by
that normalisation.)

### ⚠️ D10 / M1196 is damaged — do not use its sh1 ε

M1196 sits **2.6–3.5× below every other sh1 probe** (0.424 against 1.100–1.485),
and that comparison is *within* its group, so it does not depend on the
normalisation. Its D10 pair ratio is also the only one with disorderly scatter
(MAD 0.21 dex against 0.01–0.06 everywhere else). It lasted a single
deployment, as did M1268. **Treat D10's ε₁ as invalid**; `epsilonMean` for D10
is a geometric mean of one good probe and one bad one and is ~2.4× low.
`exclude_shear_probes` is per-INSTRUMENT, not per-file, so removing it needs a
separate run or a post-hoc mask on D10.

**Sheets for all 8 probes arrived 2026-10-12** (`microstructure_sensors/`):
every configured sensitivity equals its probe's **2019-03** sheet exactly, so
the configs are faithful, but those calibrations were **50–51 months old** at
the cruise. So the absolute ε scale rests on 4-year-old sensitivities that the
data show to be wrong by 10–49 % (and 2.4× for M1196). M1196's 2019 sheet
(0.0584) is in line with its own 2014–2018 history, which supports damage
rather than a config error.

## FP07 tau — both beads converge

`fit_tau_method12.py` (Method-1/2 consistency; k_B,fit/k_B,ε crosses 1 at the
correct tau). 2,392 windows, U 0.77 m/s, Lueck nominal 11.4 ms; model control
0.0203 dex.

| bead | crossing | tau |
|---|---|---|
| T1 | **s = 1.70** | 19.3 ms |
| T2 | **s = 1.50** | 17.1 ms |

The two agree to 13 % — the tightest pair measured so far — and land in the
middle of the fleet (s = 1.3–2.9 over 10 beads on 4 instruments; see
`CASPER/2017_West/gliders/doug/README.md`). Note the products here were
computed at s = 1, so **χ is biased low by roughly 1.4×** (χ ∝ s^0.76). That
is a correction worth applying before quoting χ or Γ absolutely.

## D14 is NOT anomalous — the earlier flag was a statistic artifact

A previous note recorded D14's median in-water dP/dt as **negative** (−0.32
dbar/s) and unexplained. It is explained, and it is nothing:

- The in-water record contains **both** the fall and the winch-up recovery, so
  a median over all in-water samples just reflects which occupied more time.
  D14 is 47 % descending / 52 % ascending → −0.317. **D13 is the same**
  (47/53 → −0.310), and was never flagged.
- **Within detected profiles**, D14's fall rate is **0.783 m/s**, dead center
  of the 0.770–0.824 range across all 13 deployments.

The right diagnostic is the fall rate inside the detected profiles, not over
the whole record.

## Other facts worth keeping

- **`FOREIGN_RR2202_met/` is a different cruise.** 13 `.MET` files headed
  `CRUISE:RR2202`, 2022-03-20 → 04-01 — R/V *Revelle*, ARCTERX-2022 Interior.
  All 13 are **md5-identical** to `ARCTERX/2022/Interior/cruise/data/met/data`,
  so this is a misfiled duplicate and is safe to delete. `hotel.enable` is
  false accordingly.
- **`fp07.order: 2`, and measured** — per-cast JAC_T span is 9–15 K with 100 %
  of casts ≥ 8 K (ARCTERX: 3.4–7.5 K). The per-cast *span* decides the order,
  not the cruise. Note the perturb fit is pooled per `.p` FILE, so the
  per-cast span is a proxy for the fitted range.
- A DL3 is **CF2-based**; do not infer hardware from matrix size or `fs_fast`,
  which are `[matrix]` config choices (`fs_fast = f_clock / n_cols`).
  Header v6.1, **little-endian** (ARCTERX units are big-endian).
- `gps.mat` is a MATLAB **v7.3 (HDF5) table** read with netCDF4 (`h5py` is not
  installed). The top-level `gps` is an HDF5 object reference; the columns live
  in `#refs#` under one-letter names (t=c, lat=f, lon=g), and `t` is epoch
  **milliseconds**. lat/lon cannot be told apart by range here (lon 66–72 is
  inside ±90), so `make_gps.py` takes table order and validates against the
  working area. The pre-existing `mat2nc.py` is unfinished (prints, writes
  nothing) and was left alone.
- `trim: true` — 12 of 13 files end in a partial record.
