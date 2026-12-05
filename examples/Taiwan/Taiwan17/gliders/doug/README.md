# MicroRider SN 134 on glider doug — Taiwan 2017 (SK-II)

Microstructure from the MicroRider carried by Slocum glider `doug` during
R/V Roger Revelle cruise RR1704 (project SK-II), Luzon Strait. **530 profiles
from 72 of 80 files**, 2017-02-19 – 02-28, rebuilt 2026-12-04 on `main`
98108a0 (`git v0.4.0-82-g98108a073a4f`, stamped in every product). It
replaces the 2026-11-08 set made on 92938ae, which replaced the 2026-11-05
set made on 8748b90, which replaced the 2026-10-16 set made on 98b4206, which
replaced the 2026-09-15 set; see
[What changed](#what-changed-from-the-92938ae-set-2026-12-04).

| | |
|---|---|
| `microrider/` | The 80 original `CAS_###.P` files (uppercase). Untouched. |
| `perturb.yaml` | Processing config — read its header first. |
| `Processed/` | `profiles/diss/chi/ctd` (+ `_binned`, `_combo`), generation `_00`. |
| `flight/` | **Through-water speed** (Merckelbach flight model), the MR-vs-glider clock, and the drift-corrected track. **Read `flight/README.md`.** |
| `logs/`, `ma_DOUGfiles/`, `NH_*.mat` | At-sea Iridium logs, mission files and a decimated glider record. |
| `../20170216_doug_Taiwan/` | The Slocum Dinkum binaries (added to SeaChest 2026-09-15). |

## What was done

- **Speed**: no EM on this MR, so U comes from a Merckelbach dynamic flight
  model calibrated per day against the glider's depth rate (`flight/`). Median
  0.28 m/s (5–95%: 0.21–0.41). **No speed was measured on doug, so the absolute
  scale is unvalidated, and ε ∝ U⁻⁴.** The nearest check is indirect and four
  years earlier: an Aquadopp HR on Taiwan 2013's glider jane finds this model's
  angle of attack ~1.6° too small on dives — U ~5–6% high, dive ε ~20–25% low;
  climbs agree to 0.3%. **Not applied here, by decision (Pat, 2026-09-15).**
  doug's own model α is −2.90° diving and +2.89° climbing. Details:
  `flight/README.md` and `docs/aquadopp_flight_model_validation.html` in
  microstructure-tpw.
- **Clock: the MicroRider ran 9 min 21 s fast** (−561.2 s, drifting
  −0.444 s/day). Both the hotel file and the GPS track are written on the MR
  clock, so `time_offset: 0`. Uncorrected, every merged CTD sample would have
  landed tens of meters from where the MR was.
- **FP07**: fitted in situ per file against the glider CTD (the config's
  coefficients are stale — see below), **both beads in all 72 files**. That CTD
  reaches perturb through the hotel file, a reference perturb refuses by
  default since #214, so this config sets `fp07.allow_hotel_reference: true`.
- **chi by spectral fit** (Method 2), because glider shear is
  vibration-contaminated and makes a poor seed for k_B.
- **8 files produced nothing, correctly**: CAS_001–004, 030, 031, 079, 080 are
  deck/startup records at 0.3–1.3 dbar. perturb refused them rather than
  publish the 0.05 m/s speed floor as a speed.

## Results (1-m bins, 530 profiles)

| | median | spread (MAD) | n |
|---|---|---|---|
| ε (paired) | 2.3e-9 W/kg | 1.31 dex | 88,806 |
| χ | 3.1e-9 K²/s | 1.23 dex | 87,843 |
| N² (> 0 only) | 8.7e-5 s⁻² | 0.55 dex | 75,929 |
| Γ | 0.093 | 0.57 dex | 77,061 |
| K_ρ | 5.6e-6 m²/s | 1.48 dex | 79,224 |
| K_T | 3.4e-6 m²/s | 1.73 dex | 86,913 |

Median and MAD (×1.4826) of log10 over the bins of `chi_combo_00/combo.nc`
holding a finite, positive value. **14.5% of bins have N² ≤ 0** under the
temperature sort, and the N² row leaves them out. Γ and K_ρ are masked per
window where N² < N2_min and only then binned.

## What changed from the 92938ae set (2026-12-04)

Rebuilt for #284 and its follow-ups (#286–#296), with the same config. Every
product changes, by design. The same 530 profiles and 8 refused files.
Paired per window, the 92938ae tree against the rebuild, every window:
- **ε ×1.090** (`epsilonMean`, 155,616 windows; 5–95% 1.02–1.25): the shear
  spectra are now divided by the power response of the L2 high-pass. That
  response is weakest at the lowest frequencies, so the correction grows as
  the speed and ε fall; alone, it gives ×1.23 on the osu685 glider and ×1.05
  on a VMP.
- **χ ×0.972** (`chiMean`, 152,271 windows; 5–95% 0.16–1.02; 3,282 windows
  gain a χ, none lose one); T1 ×0.971, T2 ×0.989. The combined median is
  ×0.923 (3.13e-9 → 2.89e-9 K²/s). χ is Method 2, and its noise is now
  subtracted with its sign, so it no longer reads high near the noise floor.
  On three gliders carrying one MicroRider, at the same old χ the drop is
  larger on the slower glider: consistent with a lower S/N at lower speed,
  not proven.
- **N² and dT/dz ×1.000** (5–95% 1.00–1.00).
- **K_T, Γ and K_ρ lose 63.6%, 74.5% and 73.7%** of the windows that had them
  (765, 380 and 6 gain one); ×0.975, ×0.858 and ×1.110 where present in
  both. They now need a gradient of at least 3 standard errors, taken from
  the hotel CTD's real samples. On CASPER-West doug, the same recipe, the
  losses are that gate, and 17.6–17.9 points of them are windows with no
  standard error (fewer than 2 CTD samples); not split here. Combined
  medians: K_T ×0.122, Γ 0.09279 → 0.06571, K_ρ ×0.222.
- The results table above is still the 92938ae set's.

With every new default switched back and the old top-trim mean, the new
engine reproduced the 92938ae products bit for bit on seven test sets
(ARCTERX-2025 Wake VMP, SUNRISE 2022 Point Sur top-down and bottom-up,
osu685, RIOT sl685, CASPER-West doug, Tanaka unit095), apart from two
documented details (#290, #295). These differences are the intended changes.

## What changed from the 8748b90 set (2026-11-08)

Rebuilt for #278 (PR #279): the per-profile files now store the fast FP07
channels as float64. float32 rounding noise, differentiated, rose as f² and
lifted χ spectra above ~160 Hz; the χ band ends at 98 Hz. The same 530
profiles. Paired per window, the 8748b90 tree against the rebuild, every
window:
- **ε, N², dT/dz and K_ρ: identical** (155,616 windows).
- **χ:** `chiMean` 5–95% 0.992–1.007; 6.9% of windows move by more than 1%,
  1.5% by more than 5%. A single probe moves ×0.04–×8.4 at the extremes;
  `chiMean`'s ×0.012 and ×9.8 lie outside that, so they are QC selection flips
  (`chiMean` changed which probes it combines). The combined `chiMean` median
  is ×0.999, and the table's medians are unchanged at the digits shown.

## What changed from the 98b4206 set (2026-11-05)

The same 530 profiles and windows:
- **ε, N² and dT/dz: bit-identical** (155,616 windows).
- **χ ×1.00** (paired per-window median of `chiMean`, 5–95% 0.67–1.32; T1
  ×1.00, T2 ×1.00); the combined `chiMean` median ×0.98, Γ 0.096 → 0.093.
  Two changes that nearly cancel, not separated: #263 (χ no longer uses FFT
  bin 1) and #245 (the χ noise model now takes the in-situ fitted FP07
  coefficients, which raises its floor ×1.04–1.10 here). #257 also refitted
  two files' FP07 curves at order 1 (CAS_006, CAS_078; 2 of 72 fitted).
- The new floor fits the data: over 60–100 Hz in each probe's quietest usable
  windows, the observed floor is 1.13 (T1) and 0.97 (T2) of the model.
  Healthy deployments read 1.00–1.21. Compare
  `../../../Taiwan13/gliders/20130526_husker/MR046/`, where #245 put the
  floor ~2× too low and the 98b4206 set stays the product of record.

## What changed from the 2026-09-15 set

- **ε: bit-identical.**
- **χ +1.8% per bin (median), concentrated near the noise floor — #215.** The
  raw config writes the legacy key `beta = 3143.55` (no `beta_1`); before
  #215 chi's FP07 noise model ignored it and used 3000. New/old runs from
  +13.5% in the weakest χ decile to +0.2% in the strongest, the same
  signature as Taiwan 2013's MR046, where #215 was bisected.
- **FP07 — #214.** CAS_006 and CAS_078 now have both beads fitted rather
  than factory coefficients.
- **N², Γ, K_ρ, K_T — #219, the temperature sort by default.** Wherever
  temperature and density order agree the bin is unchanged (per-bin medians
  1.000); the 14.5% of bins where salinity reorders density now carry
  N² ≤ 0, and the run notice names 10 files where it scrambles the order.

**The thermistors agree**: pooled χ(T1)/χ(T2) = **0.987** over 147,617 windows
(0.982 in the 2026-09-15 set),
so both beads are healthy — unlike Taiwan 2013's MR046, whose T1 died mid-deployment.

## ⚠️ The shear probes disagree by ~3×

Over 155,616 windows the pooled ratio is **sh1/sh2 = 2.94**, and **2.24** where
the signal is strong (sh2 > 1e-8). sh1's noise floor is ~4× higher (1st
percentile 3.3e-11 vs 7.4e-12 W/kg). Unlike Taiwan 2013's MR, here **sh2** is
the channel that fails the spectral-shape test more often (FM > 1.15 in 18.8%
of its windows against 14.0% for sh1).

**An independent check, the ship's VMP SN 142** (`../../vmp/Processed/`), which
profiled the same days, 20–150 dbar:

| day | separation | VMP ε | MR sh1 | MR sh2 | MR geometric mean |
|---|---|---|---|---|---|
| 2017-02-23 | ~24 km | 2.64e-9 | 3.89e-9 | 5.21e-10 | 1.30e-9 |
| 2017-02-25 | ~28 km | 3.20e-9 | 4.43e-9 | 1.14e-9 | 2.12e-9 |
| 2017-02-26 | ~59 km | 5.36e-9 | 6.50e-9 | 1.55e-9 | 2.83e-9 |

Here **sh1 is the channel that tracks the VMP** (within 1.2–1.5×), while sh2
reads 3–5× low and the shipped `epsilonMean` ~2× low. (The VMP column is
from the 2026-09-15 VMP set; on the reprocessed VMP the same day medians move
by ≤ 4%, from its regridded windows.) **This is a bound on
gross error, not a validation**: the platforms are 24–59 km apart in different
water and ε varies by decades spatially.

**Taken with Taiwan 2013, which probe to trust is unresolved.** Both
MicroRiders show sh1 above sh2 (6.3× on MR046, 2.9× here), but MR046's spectral
evidence indicts sh1 while doug's indicts sh2, and the VMP comparison favors
the *mean* on MR046 and *sh1* here. Both channels are shipped; decide per use,
and do not treat `epsilonMean` as calibrated.

## Other caveats

- **The probe identities carry no weight.** The config names sh1 M1344 (0.0655)
  and sh2 M1371 (0.0855) and FP07s T865/T866, but **it was never edited between
  2015-10 and 2017-10** — 509 files across CASPER-East, Taiwan 2017 and
  CASPER-West carry the same text, and CASPER-West's patched copies name
  different probes. So the sensitivities are whatever was last set, and
  absolute ε is unverified. Sheets received 2026-10-12 sharpen this: 0.0655 /
  0.0855 are M1344's and M1371's **2015** values, and Rockland recalibrated
  both on **2016-04-11 to 0.0615 / 0.0729**. If those two probes really flew
  here, ε is low by 1.13× (sh1) and 1.38× (sh2). See `/Volumes/SeaChest/MICROSTRUCTURE_INVENTORY.md`.
- **ε at this speed cannot resolve the spectral peak at low ε**: 2 s FFT ×
  0.28 m/s = 0.56 m, so the lowest resolved wavenumber is ~1.8 cpm. A platform
  limit, not a setting.
- Positions are the glider's dead-reckoned track with the closing GPS error
  redistributed linearly in time (`flight/make_gps.py`), on the MR clock.

## Reprocess

```bash
cd /Volumes/SeaChest/Taiwan/Taiwan17/gliders/doug
perturb run -c perturb.yaml -j 8        # ~8 min; these files were made on main 98108a0
```
