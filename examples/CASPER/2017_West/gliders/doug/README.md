# MicroRider SN 134 on glider doug — CASPER-West 2017

Microstructure from the Rockland MicroRider carried by Slocum glider `doug`
during the CASPER-West field program (R/V *Sally Ride* **SR1715**), off Point
Mugu / Santa Cruz Island, California. **1,416 profiles from 181 of 188 files**,
2017-09-29 18:34 → 2017-10-23 15:43, 2.5–192.5 m. **Rebuilt 2026-12-04 on
main 98108a0** (`microstructure-tpw 0.4.0 (git v0.4.0-82-g98108a073a4f)`,
stamped in every product); before that on 92938ae (2026-11-08), 8748b90
(2026-11-05) and 98b4206 (2026-10-17); first processed 2026-09-20.

Recipe copied from `Taiwan17/gliders/doug/` — the **same glider and the same
MicroRider**, eight months earlier.

| | |
|---|---|
| `../post-recovery/microrider/corrected_headers/` | the 188 `CPW_*.P`. **Not** `uncorrected_headers/` — see below. |
| `dinkum-flight.yaml` → `flight_inputs.nc` | glider flight + CTD on the flight clock, from 402 dbd + 402 ebd |
| `mr_clock.py` → `mr_clock_model.json`, `mr_clock_offsets.csv` | the MR-vs-glider clock |
| `make_flight_speed.py` → `calibration.json`, **`doug_flight_hotel.nc`** | Merckelbach flight-model speed, already on the MR clock |
| `make_gps.py` → `gps.nc` | drift-corrected dead-reckoned track, MR clock |
| `thermistor_health.py` → `thermistor_health.csv` | per-file FP07 health |
| `perturb.yaml` → `Processed/` | profiles / diss / chi / ctd (+ `_binned`, `_combo`), generation `_00` |

## Results (1-m bins, 1,416 profiles)

Median, MAD of log10 (×1.4826, dex), and n over finite positive bins:

| | median | MAD | n |
|---|---|---|---|
| ε (paired) | 1.65e-9 W/kg | 1.34 | 246,946 |
| χ (`chiMean`) | 4.5e-10 K²/s | 0.85 | 237,806 |
| N² (> 0) | 7.6e-5 s⁻² | 0.56 | 214,083 |
| Γ | **0.021** | 1.00 | 195,557 |
| K_ρ | 4.4e-6 m²/s | 1.37 | 221,620 |
| K_T | 5.0e-7 m²/s | 1.27 | 223,124 |

N² ≤ 0 in 13.3% of bins: stratification is temperature-sorted (#219) and no
longer forced positive. Γ and K_ρ are masked there.

Through-water speed 0.305 m/s (5–95%: 0.202–0.398). `qc_drop_epsilon` is
0.0000 — nothing was dropped by the QC gate, which as at the VMP is a
statement about the gate, not a clean bill of health.

**Γ = 0.021 is low** — four times below Taiwan17 doug's 0.093 and well under
the canonical 0.2. Read it against the known χ-scale problem on FP07s
(`fp07_tau_scale` was measured at 1.66× on ARCTERX), and against the
thermistor disagreement below. It is not evidence about mixing efficiency
until the χ scale is settled.

## ⚠️ T1 failed, and it was already wrong before it failed

`thermistor_health.csv` has the per-file evidence.

- **T1 rails at 58.458 °C from `CPW_037`, 2017-10-03 10:04, to the end of the
  deployment — 140 of 188 files.** T2 is healthy throughout (σ 3.0–4.7 °C,
  max 21.4–25.4 °C). After the rail T1 contributes **no** usable χ window.
- In the three days when both worked, the paired ratio is
  **χ(T1)/χ(T2) = 1.965** over 34,493 windows in 188 profiles, with a MAD of
  only **0.03 dex**. A 2× offset that stable and that depth-independent is a
  relative *bead response* difference, not turbulence — the same signature as
  this cruise's VMP.

**Use χ from T2.** `chiMean` is the geometric mean of the two and is therefore
pulled high wherever T1 contributed at all (the first three days); `chi_2` is
the product. T1 was degrading before it railed, so even the early T1 windows
should not be trusted.

## The shear probes agree

**sh1/sh2 = 0.939 paired, MAD 0.02 dex over 190 profiles** — 6%, and stable.
That is a sharp contrast with the same MicroRider elsewhere: 6.3× on Taiwan
2013's MR046 and 2.94× on Taiwan 2017's doug. Whatever was wrong there is not
wrong here.

**This constrains RELATIVE sensitivity only.** A common error cancels exactly,
and the probe serials come from a config patched retrospectively in 2018
(§ below), so the absolute ε scale is still unverified.

## Why `corrected_headers/`

The 188 casts exist twice. The uncorrected copies carry the **2015 CASPER-East
config** — the logger's `SETUP.CFG` was never updated for this cruise — naming
sh1 M1344 @ 0.0655 and sh2 M1371 @ 0.0855. Since ε ∝ sens⁻², reading those
would put sh1 **47 % high** and sh2 **11 % low**. Verified across all 188 files
of both sets, not sampled.

The corrected copies were patched 2018-02-18 to **sh1 M1194 @ 0.0793, sh2
M1493 @ 0.0805, T1057/T179**, plus a pressure `coef2 = 7.119e-8`. But this
MR's config was untouched from 2015-10-23 to 2017-10-23 (509 files across
three deployments), so the patch is a **retrospective paper record** and
cannot show the set held for all 188 files.

**M1194 @ 0.0793 matches a sheet, but probably the wrong probe's** (sheets
received 2026-10-12; `microstructure_sensors/README.md`, *Known bad sheets*).
Two probes were probably printed as M1194. The 0.0793 sheet (2016-04-07) was
in VMP SN 194's build package, and sits between M1194 sheets reading 0.0549
(2016-03-14) and 0.0551 (2016-04-18), a +44% jump and back in 11 days. That
other M1194 was recalibrated by Rockland to **0.0591 on 2017-08-24**, two days
before this MR's first 2017 file. If that probe flew, sh1 ε is
**1.80× low**. Against it: sh1/sh2 = 0.939 as configured (above), which a
sh1-only error of that size would break unless M1493 had drifted the same way.
Unresolved.

## The clock: 58.5 minutes fast, and it stepped

`glider_time = MR_time + L`.

| block | files | L at t_ref | drift | residual RMS |
|---|---|---|---|---|
| 09-29 → 10-14 | 111 | −3512.08 s | −0.305 s/day | **0.292 s** |
| 10-15 → 10-23 | 64 | −3528.21 s | −0.316 s/day | **0.321 s** |

A **−12.50 s step** between `CPW_120` (10-14 23:30) and `CPW_121` (10-15
05:31), across a 6 h gap in the MR record. Fitting one line through it gives a
spurious −1.02 s/day drift and 3.34 s RMS; the two blocks' drifts agree to 3 %
although fitted from disjoint data.

**Confirmed independently.** Cross-correlating the MR's *healthy* thermistor
(T2) against the glider CTD — a different sensor pair, nothing to do with the
pressure regression the model was fitted on — gives r = 1.000 on all 7 test
files and a lag matching the model to a consistent **+3.50 s** (spread 1.0 s),
on both sides of the block boundary. CASPER-East gives +3.1 s by the same
test. (The same check against the accelerometer is *uninformative*, |r| ≤ 0.07:
glider pitch is nearly a square wave. It is not evidence either way.)

**That +3.5 s is not corrected and is not a clock error** — it is the glider
CTD's own print lag. At these fall rates it displaces merged T and S by about
**0.45 m vertically**, comparable to the 1 m bin width. Left as measured.

`doug_flight_hotel.nc` and `gps.nc` are both written **on the MR clock**, so
`hotel.time_offset: 0`.

## Speed

No EM flowmeter, so U comes from a Merckelbach dynamic flight model
(`gliderflight` 1.2.1) calibrated against the glider's depth rate.
**Cd₀ = 0.1873** (24 days, 5.3 % spread), Vg stable to 0.04 %,
hull compressibility **8.219e-10 Pa⁻¹**.

Checks the fit did not have to pass:
- **w_water medians to −0.0003 m/s (dive) and −0.0005 (climb)** — the vertical
  water velocity should average to zero, and does.
- **α = −2.84° diving, +3.16° climbing**, against Taiwan17 doug's −2.90° /
  +2.89°: the same glider, eight months and an ocean apart.
- Cd₀ 0.1873 against Taiwan17's 0.1753.

**There is still no independent speed reference, and ε ∝ U⁻⁴.** The nearest
check remains Taiwan 2013's Aquadopp on glider *jane*, which found this model's
angle of attack ~1.6° too small on dives. Not applied, by decision
(Pat, 2026-09-15).

## The seven files that produced nothing

`CPW_001`–`CPW_005` (2017-08-26 → 09-29, before the glider record starts),
`CPW_022` (an 85 kB record with both thermistors frozen) and `CPW_188`
(post-recovery). perturb refused them rather than publish the 0.05 m/s
`speed_cutout` floor as a through-water speed. That is the correct outcome.

## The VMP intercomparison — done 2026-09-20

VMP-250IR SN 194 was rebuilt (`../../../vmp/analysis/VMP_results/`, 2,097
profiles from 247 files, 2 errors — the two known empty files). **The ship's
stations were deliberately set up to overlap the MicroRider's virtual
mooring** (Pat), and the geometry confirms it: the ship came within 0.58–2.4 km
of the mooring on **five separate days**.

The two platforms were otherwise **not** co-located — the MR held a
4.7 × 7.9 km box offshore for 24 days while the VMP worked a station grid at a
median 26 km away — so this is a close-approach comparison, restricted to
pairs within a stated distance and time, not a bulk one.

Tool: `colocate_vmp.py` (paired statistic: median over depth bins of
log₁₀(VMP/MR) within a pair, then over pairs).

### ε — consistent, and it bounds gross error

≤ 5 km, ≤ 3 h, by depth band:

| band | n pairs | VMP ε | MR ε | VMP/MR | MAD |
|---|---|---|---|---|---|
| 2.5–35 m | 2,416 | 1.94e-8 | 6.76e-8 | 0.42 | 0.48 dex |
| 35–65 m | 2,370 | 2.96e-9 | 3.98e-9 | 0.88 | 0.47 dex |
| **65–130 m** | **2,353** | **1.19e-9** | **8.26e-10** | **1.75** | **0.37 dex** |

65–130 m is the band to read: it is below the VMP's sh2 fault window and the
VMP's own probes agree there. The ratio is **stable against both thresholds** —
1.19/1.38/1.29 at ±1/3/6 h, and 1.46/1.38/1.14/1.17 at 2/5/10/20 km — so it is
not set by temporal or spatial aliasing.

**But there is no stable offset.** Day by day in that band the ratio runs
**0.26 to 4.10** across 16 days, with tight *within*-day scatter (MAD
0.22–0.45 dex). A real instrumental offset would repeat; this does not. So the
comparison says:

- **No gross error.** A factor-10 scale error — what a wrong `diff_gain` rung
  would give — is excluded. Given that ε rests here on a shear sensitivity
  patched retrospectively in 2018, that is worth having.
- **It cannot resolve a factor of ~2.** Real ε patchiness between a moored
  sampling and a snapshot cast, even 1 km apart, is larger than the question.

### χ — a 9.7× gap that is NOT yet attributable to the instruments

Same pairs, 65–130 m, VMP `chiMean` vs MR `chi_2` (T1 railed, excluded),
excluding 10-24/25 where the VMP probes fail outright:

**VMP/MR = 9.72, and all 16 days lie between 3.30 and 18.54** — same sign
every day, within-day MAD 0.12–0.32 dex. That is the signature of a systematic
offset, not ocean variability, and unlike ε it does not straddle 1. It is also
the right order to explain Γ: 0.165 (VMP) vs 0.030 (MR), a factor 5.5 (0.117
vs 0.025, a factor 4.8, on the 2026-10-17 rerun).

**On the rerun (expected, not recomputed):** the VMP's χ at 65–130 m is
unchanged (a current-code run with the old trim matches the old products to
0.0007 dex, and the new trim only removes near-surface bins), while the MR's
χ rises ×1.02–1.07 per profile from #215, so the gap is ~9.5×.

**Resolved 2026-09-20: the FP07 beads were degraded. It is not the processing.**

Every processing explanation was tested and eliminated. Runs live beside the
shipped `chi_00` as generations `chi_01`..`chi_05` of the 2026-09-20 set
(changing `chi.*` re-versions only the chi stage, so each reuses
`profiles_00`/`diss_00`). They were not rerun on 98b4206; the
`perturb_M1*.yaml` recipes regenerate them.

| candidate | test | result |
|---|---|---|
| chi method 1 vs 2 | `chi_01`, `use_epsilon: true` | closes **1.26×** (9.72 → 7.69) |
| window 2 s → 1 s | `chi_04`, `fft_sec: 1.0` | **0.78× — makes it worse** |
| FP07 tau | `chi_03`, `fp07_tau_scale: 2` | d(log χ)/d(log s) = **0.76**; closing the gap needs **s = 14.7, tau = 266 ms**. A bead is 10–20 ms. **Falsified.** |
| mean dT/dz | co-located 65–130 m | ratio **1.00** (MAD 0.07); T_mean agrees to 0.06 °C. **Falsified.** |
| gradient diff_gain | config audit | MR 0.95/0.95 vs VMP 0.96/0.93. **Falsified.** |
| Batchelor fit + noise model | band-integrated `spec_gradT − spec_noise` | see below. **Falsified.** |
| Goodman | `chi_05`, `goodman: false` | χ ×**0.992**, variance ×1.016. **Falsified.** |

Matching method *and* window together returns to 9.8× — the two nearly cancel.

**The gap is in the measured signal.** Integrating the observed,
noise-subtracted gradient spectrum over the identical **2–100 cpm** band,
co-located in 65–130 m: VMP **1.03e-3** vs MR **1.11e-4** K²/m², a ratio of
**9.28** against a fitted χ ratio of 9.8. The raw integral reproduces the whole
gap, so nothing in the fitting is responsible. The MicroRider's thermistor
records ~**3×** less gradient amplitude (√9.28) in the same water.

**And the same MicroRider was healthy eight months earlier**, at essentially
identical stratification:

| | χ | Γ | N² |
|---|---|---|---|
| Taiwan17 doug, Feb 2017 | 3.07e-9 | **0.12** | 6.98e-5 |
| **CASPER-West doug, Oct 2017** | **4.21e-10** | **0.030** | 7.00e-5 |
| CASPER-West VMP 194, Oct 2017 | 1.38e-8 | 0.165 | 1.14e-4 |

(2026-09-20 products. On the 98b4206 rerun, with N² over N² > 0 bins: Taiwan17
doug χ 3.2e-9, Γ 0.096, N² 8.7e-5; CASPER-West doug 4.3e-10, 0.025, 7.6e-5;
VMP 194 1.06e-8, 0.117, 1.12e-4. The VMP's χ median falls with its deeper
trim, not with the code. On the 8748b90 rerun: Taiwan17 doug χ 3.1e-9, Γ
0.093; CASPER-West doug 4.5e-10, 0.021; VMP 194 9.1e-9, 0.102; N² unchanged.
The ordering and the conclusion are unchanged.)

**Reading (hypothesis, consistent with every measurement above):** the FP07
beads on this deployment were **attenuating**, not merely slow. A fouled or
cracked bead loses microscale amplitude at a roughly frequency-independent
factor while still reporting the mean temperature correctly. That explains,
together, why the slow T channel agrees (T_mean 0.06 °C, dT/dz 1.00) while the
microscale variance is 9.3× low; why a tau correction cannot reach it (tau
changes the rolloff *shape*, not a flat gain); why the Method-1/2 tau fit on
this instrument never converges (k_B,fit/k_B,ε sits at 0.50–0.84 across
tau 5–50 ms and never crosses 1, while the VMP's crosses cleanly at
s = 1.40/2.10); and why **T1 on the same instrument railed outright** on
2017-10-03 — the same failure, further along.

**Consequence: CASPER-West MicroRider χ, Γ, K_T and K_ρ are LOW by roughly an
order of magnitude and must not be used as absolute values.** ε is unaffected
(shear probes, agreeing to 6%, and the co-located ε test is consistent).
Relative structure in χ — vertical and temporal patterns — is probably still
informative, since the attenuation looks multiplicative, but that is untested.

## What changed from the 92938ae set (2026-12-04)

Rebuilt for #284 and its follow-ups (#286–#296), with the same config. Every
product changes, by design. The same 1,416 profiles and 7 file errors.
Paired per window, the 92938ae tree against the rebuild, every window:
- **ε ×1.103** (`epsilonMean`, 423,015 windows; 5–95% 1.01–1.26): the shear
  spectra are now divided by the power response of the L2 high-pass. That
  response is weakest at the lowest frequencies, so the correction grows as
  the speed and ε fall; alone, it gives ×1.23 on the osu685 glider and ×1.05
  on a VMP.
- **χ ×0.891** (`chiMean`, 398,567 windows; 5–95% 0.06–1.02); T2, the product
  here, ×0.893 (0.06–1.02; 16,944 windows gain a χ). The combined `chiMean`
  median is ×0.703 (4.467e-10 → 3.139e-10 K²/s). χ is Method 2, and its noise
  is now subtracted with its sign, so it no longer reads high near the noise
  floor. On three gliders carrying one MicroRider, at the same old χ the drop
  is larger on the slower glider: consistent with a lower S/N at lower speed,
  not proven.
- **N² and dT/dz ×1.000** (5–95% 1.00–1.00).
- **K_T, Γ and K_ρ lose 65.4%, 78.0% and 75.8%** of the windows that had them
  (8,607, 4,734 and 163 gain one); ×0.940, ×0.814 and ×1.112 where present in
  both. They now need a gradient of at least 3 standard errors, taken from
  the hotel CTD's real samples. `mixing_flag` puts the losses on that gate;
  17.8, 17.9 and 17.6 points of them are windows with no standard error at
  all (fewer than 2 hotel CTD samples in the window). Combined medians: K_T
  ×0.106, Γ 0.02088 → 0.008445, K_ρ ×0.271.
- The results table and Γ = 0.021 above are still the 92938ae set's.

With every new default switched back and the old top-trim mean, the new
engine reproduced the 92938ae products bit for bit on seven test sets, 37
profiles of this deployment among them (the others: ARCTERX-2025 Wake VMP,
SUNRISE 2022 Point Sur top-down and bottom-up, osu685, RIOT sl685, Tanaka
unit095), apart from two documented details (#290, #295). These differences
are the intended changes.

## What changed from the 8748b90 set (2026-11-08)

Rebuilt for #278 (PR #279): the per-profile files now store the fast FP07
channels as float64. float32 rounding noise, differentiated, rose as f² and
lifted χ spectra above ~160 Hz; the χ band ends at 98 Hz. The same 1,416
profiles and 7 file errors. Paired per window, the 8748b90 tree against the
rebuild, every window:
- **ε, N², dT/dz and K_ρ: identical** (423,015 windows).
- **χ:** `chiMean` 5–95% 0.996–1.003; 5.2% of windows move by more than 1%,
  1.6% by more than 5%. A single probe moves ×0.04–×64 at the extremes (T2;
  T1 ×0.31–×4.5); `chiMean`'s extremes, below ×0.001 and ×9,089, lie outside
  that, so they are QC selection flips (`chiMean` changed which probes it
  combines). The combined `chiMean` median is ×1.000, and the table's medians
  are unchanged at the digits shown.

## What changed from the 98b4206 set (2026-11-05)

The same 1,416 profiles and windows:
- **ε, N² and dT/dz: bit-identical** (423,015 windows).
- **χ ×1.01** (paired per-window median of `chiMean`, 5–95% 0.66–2.03; T1
  ×1.00, T2 ×1.01); the combined `chiMean` median ×1.04. Two changes, not
  separated: #263 (χ no longer uses FFT bin 1) and #245 (the noise model now
  takes the in-situ fitted FP07 coefficients, which raises its floor
  ×1.01–1.08 here). The observed 60–100 Hz floor in the quietest usable
  windows is 0.98 (T1) and 0.92 (T2) of the new model.
- **Γ's combined median falls 0.025 → 0.021** although the paired per-window
  Γ is ×1.00 (5–95% 0.62–1.62). The binned set holds 2.8% more Γ bins
  (190,203 → 195,557). Not investigated.

## What changed from the 2026-09-20 set

The same 1,416 profiles from the same 181 files; the same 7 refusals. ~20 min.
- **ε: bit-identical** (246,946 bins).
- **χ: ×1.023** (paired median, `chiMean`; T2 ×1.024). A one-file bisect on
  CPW_034 (8 profiles) over the main commits since the old run that touch
  the code (c66d366, fb5af5c, 5d1edee, 0f65101, b1270b5, 53787f0, cc5107d):
  c66d366 reproduces the old products bit-for-bit, and nothing moves until #214
  (53787f0), whose refit of T2 changes χ by ×0.994–0.996. #215 (cc5107d) then
  moves it ×1.02–1.07 per profile, and 0–20% of windows by more than 0.1 dex:
  before #215 the FP07 noise model ignored this config's legacy `beta` and
  used 3000. #219 and #220 leave χ alone. The T2 calibration itself barely
  moved (gradient gain new/old 0.998–1.001 on a 24-profile sample).
- **N², Γ, K_ρ, K_T** (#219, temperature sort): where N² is positive in both
  sets it is unchanged (paired ratio 1.000), but 13.3% of bins now have
  N² ≤ 0 (0% before), and Γ and K_ρ are masked there. Medians: Γ 0.030 →
  0.025, K_ρ 5.5e-6 → 4.4e-6, K_T 5.6e-7 → 4.6e-7.
- T1 is still fitted in 29 of 181 files (it rails from CPW_037), T2 in all.

## Still open

- **Confirm the bead-attenuation reading** on an instrument where the beads
  are known-good, and check whether the attenuation is really flat in
  wavenumber (fit a constant gain alongside tau, which the single-pole model
  cannot currently express).
- Cross-deployment FP07 tau as a **bead-health diagnostic** (Pat's suggestion):
  tau should not move until the glass fails. 12 beads recur with different
  shear probes; **T1592** is the best (5 shear pairs, 2019–2026) but its legs
  are unprocessed. Start with the control — **ARCTERX-2022 Interior vs Wake**,
  same beads T1592/T2005, same shear M2244/M2245, three weeks apart, both
  already processed. Note χ moves only as s^0.76, so tau is now a health
  check, not a scale correction.
- The 2015 Aquadopp on glider `bob` — a speed-scale check for this fleet.
- The +3.5 s glider-CTD print lag, measured and left uncorrected.
