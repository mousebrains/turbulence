# Taiwan 2017 (SK-II, RR1704) — VMP-250 SN 142

OSU's Rockland **VMP-250 SN 142** on R/V Roger Revelle cruise **RR1704**
(project SK-II), Luzon Strait / northeastern South China Sea, **22–26 Feb
2017**. 18 raw `.P` files; **12 are profiling casts → 100 profiles**,
rebuilt with `microstructure-tpw` main `98108a0` on 2026-12-04
(`git v0.4.0-82-g98108a073a4f`, stamped in every product). It replaces the
2026-11-08 set made on `92938ae`, which replaced the 2026-11-05 set made on
`8748b90`, which replaced the 2026-10-16 set made on `98b4206`, which
replaced the 2026-09-15 set made on `7736082`; see
[What changed](#what-changed-from-the-92938ae-set-2026-12-04).

Reorganized 2026-09-15 — see `../README.md`, `../REORG_MANIFEST.csv` and
`/Volumes/SeaChest/REORG_PLAN_Taiwan17.md` for the evidence behind every
statement here.

## Directories

| | what it is |
|---|---|
| `raw/` | **The 18 originals, bytes untouched**, sorted by what the instrument was doing (below). `SETUP.CFG` is byte-identical to the config embedded in every file. |
| `raw/casts/SN142/` | 12 profiling-cast files ← **perturb reads only this** |
| `raw/bottom_crasher/SN142/` | DAT_155–157 — shear contaminated, **not processed** |
| `raw/bench/SN142/` | DAT_158, DAT_161 — deck/bench runs, **not processed** |
| `raw/ctd_rosette/SN142/` | DAT_166 — on the ship's CTD rosette, **not processed** |
| `rosette_crosscheck/` | DAT_166 against the ship's SBE 911plus: thermistor and JAC CT accuracy. Its own scratch `Processed/`; **not a product.** |
| `Processed/` | Current pipeline products: `profiles/diss/chi/ctd` (+ `_binned`, `_combo`, `combo`), generation `_00`. |
| `GPS/` | `gps.nc` — ship track, one-minute medians, from the met stream's unix-epoch clock (`make_gps.py` explains why not its datenum). |
| `legacy_2017/` | The at-sea MATLAB processing: `profiles/` (118 `.p` record cuts + `.p.mat`), `mat/` (ODAS `.mat` of the raw files, 4.9 GB), `gridded/`, `mfiles/`, `odas/` (the ODAS v4.01 library used), `VMPsumm.mat`, `TS_eps.jpg`. **Not an input to anything current.** |
| `process_kipp.m` | **The at-sea cast log.** Comments only; it is what says which file is which. |
| `perturb.yaml` | Processing config (`<CONFIG_DIR>`-relative). |
| `sections.yaml` | 3 plotting sections: two station clusters and the R2N line. |

## What each raw file is

The cast log's claims were each checked against the data.

| file(s) | cast log | measured |
|---|---|---|
| **DAT_155–157** (22 Feb) | *"all the data above here is garbage, because we had the bottom crasher on"* | **Confirmed for shear.** Deep ε floor (p10 below 30 dbar) 1.6–2.9e-8 W/kg in all 17 profiles vs 4–9e-10 in every later file; Lueck FM median 1.7–2.1 (sh1) and 4.6–4.8 (sh2) vs 0.59–0.66 later (ATOMIX rejects > 1.15); accelerometer std ~1.7× higher. The 2017 summary also blanked these casts. JAC T/S are presumably fine; FP07 is untested. |
| **DAT_158, DAT_161** | *"bench test"* | Pressure pinned at 0.0 dbar for 12 and 11 min. |
| **DAT_166** (26 Feb 03:35Z) | *"calibration test on ship's CTD"* | **Strapped to the rosette for ship CTD cast `RR1704_10`** (starts 03:38:27Z; the uCTD calibration cast starts 03:36:44Z — all three in `../uctd/calibration_casts/`). One slow cast to 250 dbar, accelerometer std 15–25× normal. Useless for turbulence. **Compared against the SBE 911plus on 2026-09-17** (`rosette_crosscheck/`): JAC_T +2.1 mK and in-situ-calibrated FP07 +1 mK in uniform water, no gain error distinguishable from zero (calibration moves χ by ≲1%); JAC salinity +0.014 PSU high. |
| **DAT_159, 160, 162–165, 167–172** | casts | 100 profiles, 2017-02-23 00:54Z – 02-26 20:27Z, 21.13–22.21 N, 119.02–119.81 E. |

## Instrument and configuration facts

- **Identity:** `vmp-250`, SN 142, 8×8 matrix (6 fast + 2 slow), 512.03 Hz,
  big-endian. The differential gains — sh1 0.96, sh2 0.97, T1_dT1 0.93,
  T2_dT2 0.95, P_dP 20.08 — match SN 142 in SUNRISE-2019 exactly. They are 2-dp
  **nominal** values; SN 142 received measured 3-dp values only in 2021
  (0.953/0.957 on shear, i.e. ~1% in ε).
- **Probes:** sh1 **M1000** 0.0716, sh2 **M1001** 0.0705, FP07 **T1000**/**T1001**
  with Rockland's generic nominal coefficients (β₁ 3143.55). **No calibration
  sheet exists for any of them**, and Rockland has **no record of M1000 or
  M1001** (2026-10); the identity question is in
  `~/tpw/turbulence/microstructure_sensors/sheet_requests.md` (note 4). The
  absolute ε scale therefore rests on unverified sensitivities.
- **FP07 in-situ calibration is per `.p` FILE**, pooled over that file's
  profiles (median lag, one regression) — so changing which profiles a file
  yields changes every profile's calibration in that file, slightly.
- **`fp07.order: 2`**, measured: per-cast JAC_T span median 8.2 K; order 1
  leaves a systematic 23 mK curvature; order 2 cuts residual MAD 11.6 → 8.8 mK.
  χ differs by only 0.2% between the two.
- **`profiles.min_duration: 30`** removes three 7.5–10.9 s surface soaks that
  also fed the per-file FP07 fit; the shortest real cast is 135 s.

## Results (Processed/, 1-m bins)

| | median | spread (MAD) | n |
|---|---|---|---|
| ε (paired) | 4.3e-9 W/kg | 0.92 dex | 18,271 |
| χ | 1.3e-8 K²/s | 1.08 dex | 18,271 |
| N² (> 0 only) | 8.5e-5 s⁻² | 0.48 dex | 16,883 |
| Γ | 0.154 | 0.44 dex | 14,540 |
| K_ρ | 9.1e-6 m²/s | 0.98 dex | 16,956 |
| K_T | 5.8e-6 m²/s | 1.21 dex | 15,109 |

Median and MAD (×1.4826) of log10 over the bins of `chi_combo_00/combo.nc`
holding a finite, positive value. **7.6% of bins have N² ≤ 0** under the
temperature sort, and the N² row leaves them out. perturb's run notice flags
**all 12 cast files**: salinity scrambles the density order (sort_kappa down
to −0.92), so dT/dz (temperature-sorted) is sound, but N² carries the JAC's
salinity, and Γ and K_ρ with it.

Water depth under the casts (ship multibeam, `../ship_data/met/met.mat` field
`MB`) is **1,500–3,000 m**, shoaling toward the NE end of the line; casts reach
~120–220 m, so **every cast ends ≥ 1,150 m above the seafloor** — no bottom
boundary layer and no bottom strikes. `bottom.enable` stays false.

## What changed from the 92938ae set (2026-12-04)

Rebuilt for #284 and its follow-ups (#286–#296), with the same config. Every
product changes, by design. ε: the shear spectra are now divided by the
power response of the L2 high-pass, which is almost all of the change. χ is
Method 1, so it follows ε through k_B. N² and dT/dz: the temperature sort no
longer orders sensor noise. K_T, Γ and K_ρ need a gradient of at least 3
standard errors, and Method 1 χ now passes QC on its resolved-variance
fraction, not `K_max_ratio`. The top-trim mean is no longer zero-padded, so
14 of the 100 profiles are on a new window grid and are left out below.
Paired per window, the 92938ae tree against the rebuild:
- **ε ×1.121** (`epsilonMean`, 19,168 windows; 5–95% 1.03–1.27), **χ ×1.019**
  (`chiMean`; 0.96–1.04), **N² ×0.998** (0.62–1.01), **dT/dz ×0.997**
  (0.87–1.00).
- **K_T ×1.031, Γ ×0.889, K_ρ ×1.161** where present in both. Lost / gained:
  449 (2.8%) / 1,474, 2,443 (15.8%) / 939 and 3,505 (19.7%) / 1 windows.
- **Combined medians:** ε ×1.121 (4.313e-9 → 4.836e-9 W/kg), `chiMean` ×1.021
  (1.295e-8 → 1.322e-8 K²/s), K_T ×1.387, Γ ×0.925 (0.1535 → 0.1419), K_ρ
  ×0.700. The results table above is still the 92938ae set's.

With every new default switched back and the old top-trim mean, the new
engine reproduced the 92938ae products bit for bit on seven test sets
(ARCTERX-2025 Wake VMP, SUNRISE 2022 Point Sur top-down and bottom-up,
osu685, RIOT sl685, CASPER-West doug, Tanaka unit095), apart from two
documented details (#290, #295). These differences are the intended changes.

## What changed from the 8748b90 set (2026-11-08)

Rebuilt for #278 (PR #279): the per-profile files now store the fast FP07
channels as float64. float32 rounding noise, differentiated, rose as f² and
lifted χ spectra above ~160 Hz; the χ band ends at 98 Hz. Paired per window,
the 8748b90 tree against the rebuild, every window of the 100 profiles:
- **ε, N², dT/dz and K_ρ: identical** (22,356 windows).
- **χ:** `chiMean` 5–95% 0.9995–1.0004; 0.47% of windows move by more than
  1%, 0.15% by more than 5%, ×0.52–×1.63 at the extremes (a single probe
  ×0.75–×1.35). The combined `chiMean` median is ×1.000, and the table's
  medians are unchanged at the digits shown.

## What changed from the 98b4206 set (2026-11-05)

The same 100 profiles and windows:
- **ε, N² and dT/dz: bit-identical** (22,356 windows).
- **χ ×0.98** (paired per-window median of `chiMean`, 5–95% 0.65–1.04; T1
  ×0.98, T2 ×0.99); the combined `chiMean` median ×0.93, Γ 0.163 → 0.154.
  The signature of #263 (χ no longer uses FFT bin 1, `chi.first_bin: 2`): on
  Taiwan13's VMP, rerun on 8748b90 with `chi.first_bin: 1`, χ is
  bit-identical to 98b4206's. Not rerun that way here.

## What changed from the 2026-09-15 set

Two causes, separated by a third run: current code with the 2026-09-15 trim.

- **The trim, on purpose (2026-09-20).** Ax/Ay are vibration sensors and do
  not see prop wash; the fall-rate residual does, so `top_trim` now votes
  with it (`combine: "max"`, `max_depth: 80`). The Revelle's wash reaches
  ~25 m. The shallowest finite bin moved from **2.5 to 10.0 m** (median over
  profiles), which removed the wash-inflated top and is why the ε and χ
  medians fell 10% and 7%. Below the new top nothing changed systematically: per-bin
  new/old median is 1.000 for every quantity. Individual bins scatter
  ±0.14 dex (10th–90th percentile) only because the window grid now starts
  1.37 windows later, so each bin averages different 1-s windows.
  Probe-pair flags dropped from 72 profiles to 65.
- **The code: #219, the temperature sort by default.** With the old trim on
  current code, ε, χ₁ and χ₂ are **bit-identical** (this config gives
  `beta_1`, so #215 does not apply). The mixing quantities are not: per-bin
  N² ×0.77, |dT/dz| ×1.18, **Γ ×0.55**, K_ρ ×1.33, K_T ×0.64. The density
  sort had ordered the JAC's salinity noise into a stable profile, which
  props up N² and flattens dT/dz; this is the JAC-fleet bias #219 measured.
- **The 2026-09-20 run is not in this history.** The edit that changed the
  trim also deleted everything after `top_trim:` in `perturb.yaml`, so that
  run (`*_01`) had no chi and ran on default epsilon, speed, QC and netcdf
  settings. `perturb.yaml` was restored on 2026-10-16 from the 2026-09-17
  copy in `rosette_crosscheck/`; see its History block.

## Known issues

1. **Shear-probe pair inconsistency, ~24% in ε.** e₁/e₂ plateaus at **~0.76**
   wherever the signal is resolved (0.76/0.74/0.77 from 1e-8.1 to 1e-6 W/kg;
   0.71–0.81 in 11 of 12 files) and approaches 1 only near the shared noise
   floor, so pooled/paired medians (0.82) understate it. That flat plateau is a
   multiplicative gain error of ~13% in sens × diff_gain. **Which probe is
   wrong cannot be determined from these data**; nominal diff_gain explains ~1%.
   `epsilonMean` (a geometric mean) carries ~half of it, sign unknown.
   **It also trends with depth:** within one ε decade the ratio falls 0.81
   (0–40 dbar) → 0.69 (160–250 dbar), opposite to what a floor would do.
   Pressure and temperature cannot be separated here.
   perturb flags 65 profiles for this (`Processed/diss_00/*.log`, not the run log).
2. **Single-cast excursions:** DAT_160 profile 1 (e₁/e₂ 1.80), DAT_165 profiles
   1–2 (1.46, 0.36), DAT_169 profile 6 (1.53), each measured below 30 dbar.
   Cause not established (debris on a probe is one possibility, unverified);
   not masked.
3. **FP07 pair:** χ₁/χ₂ pooled 0.92, moving toward 1 as K_max/k_B increases
   (0.85 → 0.96 by quartile) — a bead **response** asymmetry, not a gain error.
   **No `fp07_tau_scale` is applied, on purpose**: an inter-probe tau fit is
   degenerate in absolute tau, and the absolute χ level is unanchored.
4. **Elevated ε and χ below ~190 dbar at the NE end of the R2N line**
   (DAT_171–172, +0.4 to +1.0 dex over the 10–40 m above). Not a bottom effect
   (see above) and not a generic cast-end artifact (absent in DAT_163–168); it
   is present at 190–210 dbar in casts that continued ≥ 8 m deeper, so it looks
   like a real layer — but on only 45 windows. Not masked.
5. **Concurrent `perturb run`s on SeaChest fail** opening `GPS/gps.nc` (HDF5
   file lock over SMB). Run one at a time, or copy `gps.nc` locally.

## Reprocessing

```bash
cd /Volumes/SeaChest/Taiwan/Taiwan17/vmp
perturb run -c perturb.yaml -j 8        # ~70 s; writes Processed/{stage}_NN
perturb-plot overview --config perturb.yaml --sections sections.yaml --out-dir figs/
```

Generation numbers move whenever any `.py` under `src/odas_tpw/` changes (the
engine fingerprint), so never edit the package while a run is in flight.
