# MicroRider SN 134 on glider doug — CASPER-East 2015

Microstructure from the Rockland MicroRider carried by Slocum glider `doug`
during CASPER-East (R/V *Atlantic Explorer*), on the 50 m shelf off Duck,
North Carolina. **4,653 profiles from 137 of 173 files**, 2015-10-12 13:13 →
2015-11-05 18:22, 2.5–45.5 m. **Rebuilt 2026-12-04 on main 98108a0**
(`microstructure-tpw 0.4.0 (git v0.4.0-82-g98108a073a4f)`, stamped in every
product) for #284; before that 2026-11-08 on 92938ae for #278, 2026-11-03 on
2aa9caf for #257 (that set is kept on SeaChest as `Processed_prev_2aa9caf/`)
and 2026-10-17 on 98b4206 (that set, `Processed_prev_20261017/`, was deleted
2026-11-03); first processed 2026-09-20.

Twin of `../../../../2017_West/gliders/20170929_doug_CASPER/analysis/` — same
glider, same MicroRider, same recipe. Read that README too; this one records
what is different, and **χ is the product here, not ε.**

## Verdict up front

| | status |
|---|---|
| **χ (thermal)** | **usable.** Both thermistors healthy, T1/T2 = 0.843 |
| **ε (shear)** | **NOT VALIDATED — do not use.** See below |
| CTD / hotel | verified bit-identical to the 2018 conversion |
| clock | solved, 3 blocks, 0.29–0.30 s RMS, independently confirmed |
| speed | flight model, α consistent with two other deployments |

## Results (1-m bins, 4,653 profiles)

Median, MAD of log10 (×1.4826, dex), and n over finite positive bins:

| | median | MAD | n |
|---|---|---|---|
| χ (`chiMean`) | 9.8e-9 K²/s | 1.09 | 135,905 |
| χ(T1) | 8.9e-9 | 1.11 | 132,396 |
| χ(T2) | 1.1e-8 | 1.07 | 131,241 |
| N² (> 0) | 9.2e-5 s⁻² | 0.86 | 117,440 |
| speed | 0.313 m/s | | 141,437 |
| ~~ε (paired)~~ | ~~5.8e-8 W/kg~~ | 1.13 | 141,437 |
| ~~Γ~~, ~~K_ρ~~, ~~K_T~~ | *derived from ε — inherit its problem* | | |

N² ≤ 0 in 17.0% of bins: stratification is temperature-sorted (#219) and no
longer forced positive, and salinity scrambles the density order in 51 files
(run notice).

This shelf is **~35× more energetic than CASPER-West** on the ε median, which
is expected for 50 m of tidally and wind-mixed water off the Outer Banks — but
see the ε caveat before quoting that number.

**The thermistors agree: χ(T1)/χ(T2) = 0.843, MAD 0.17 dex over 4,557
profiles** (2026-10-17 products; about 1% lower after the 2026-11-03 rerun, see
below). Both are healthy for the whole deployment by the relative test in
`thermistor_health.csv` (T1_sd/T2_sd median 0.968, 5–95 %: 0.963–1.067; 138
files ok, 33 bench/frozen, 2 briefly railed). That is the opposite of
CASPER-West, where T1 died. χ here comes from a Method-2 spectral fit, which
does **not** use the shear probes, so it is unaffected by the problem below.

## ⚠️ ε is not trustworthy — the shear probes flip-flop by ±3 decades

The per-file median of log₁₀(e₁/e₂), over 132 files and 665 profiles, spans
**−3.46 to +3.57** and is **bimodal**:

| | share of files |
|---|---|
| sh1 more than 3× above sh2 | **33 %** |
| the two within a factor of 3 | 14 % |
| sh2 more than 3× above sh1 | **54 %** |

Things this is **not**:

- **Not a sensitivity or gain error.** A wrong `sens` or `diff_gain` is a fixed
  multiplier; it cannot change sign from file to file. The config values
  predict e₁/e₂ = 0.61 (era 1) and 1.70 (era 3); neither resembles what is
  seen, in either direction.
- **Not a dead channel.** The raw shear signals are comparable throughout —
  per-file σ ratios 0.62–2.13 in both ADC counts and converted units, in all
  eras and in 2017. The 2–4 decade differences appear only in ε, i.e. in the
  *resolved spectral variance*, not in the data.
- **Not fixed by QC.** Gating on the Lueck FM statistic makes the pooled
  disagreement **worse**, not better (era 3: 0.634 all windows → 0.020 at
  FM < 1.15 → 0.004 at FM < 0.8). A real common signal would converge.
- **Not a probe property.** It survives a probe change on *both* channels
  (M1247→M1344, M1249→M1371).

What it looks like, stated as a hypothesis and **not** established: in 50 m of
water the glider is never far from a boundary, and each yo turns every few
minutes, so one probe or the other is frequently sitting on its noise floor
while the other sees signal — whichever is momentarily clean wins. Consistent
with it: in `CAS_100_prof005` sh2 sits at ~2e-10 W/kg with FM 1.3–2.0 (a
rejected spectral shape) while sh1 reads 1e-7–1e-6 with FM 0.5–1.2; median FM
is 0.99 (sh1) and 1.02 (sh2), both at the acceptance boundary, with 23 % and
38 % of files failing it.

**Before ε from this deployment is used it needs a per-window noise-floor
model and a decision rule for which probe to believe** — not a pooled average.
`epsilonMean` is a geometric mean of the two and is therefore meaningless
wherever they disagree, which is 86 % of files.

Note this is **specific to CASPER-East**. The same MicroRider at CASPER-West,
in 195 m of water, gave sh1/sh2 = 0.939 with 0.02 dex of scatter.

## Three probe eras, and the config tracks them

Unique among SN 134 deployments: the config was edited on the day of each
change, so `sens` is right per file and one perturb run is correct across all
three. Do **not** override the sensitivity globally.

| files | dates | sh1 | sh2 | T1 | T2 |
|---|---|---|---|---|---|
| `CAS_021`–`056` | 10-11 → 10-14 | M1247 0.0960 | M1249 0.0748 | T987 | T988 |
| `CAS_057`–`060` | 10-14 → 10-22 | M1253 0.0622 | M1249 0.0748 | T990 | T991 |
| `CAS_061`–`169` | 10-23 → 11-05 | M1344 0.0655 | M1371 0.0855 | T865 | T866 |

The "config never edited 2015-10-23 → 2017-10-23" window that makes Taiwan 2017
and CASPER-West probe identities unverifiable begins with the **last** of these
edits, so CASPER-East is on the good side of it.

## The clock jumped twice

`glider_time = MR_time + L`.

| block | files | L at t_ref | drift | residual RMS |
|---|---|---|---|---|
| 10-12 → 10-14 | 26 | −63.99 s | −0.192 s/day | 0.289 s |
| 10-23 → 10-28 | 35 | +8.20 s | −0.520 s/day | 0.297 s |
| 10-28 → 11-05 | 65 | −7.60 s | −0.498 s/day | 0.305 s |

**+73.50 s** across the 234 h probe-change gap, **−12.75 s** on 10-28. One line
through all three gives 16.5 s RMS and a fictitious +2.6 s/day drift.
Confirmed independently by MR thermistor vs glider CTD (r = 0.917–0.999,
consistent **+3.1 s**, the CTD's own print lag — uncorrected, ~0.45 m).

`MIN_YO_DBAR` is **20** dbar here. The inherited 40 dbar gate is right for
Taiwan's 200 m yos and discards 115 of the 126 good files on this shelf, where
every long file has a 25.6–43.6 dbar yo.

## Speed, and the compressibility that could not be fitted

Cd₀ = 0.1829 global; per-day 0.1673–0.1919, **13.9 %** spread (CASPER-West:
5.3 %). U 0.313 m/s. α = **−2.86° diving, +2.91° climbing**, against
CASPER-West's −2.84°/+3.16° and Taiwan17's −2.90°/+2.89° — three deployments,
two oceans, the same glider. `w_water` medians to +0.0002 / +0.0000 m/s.

**Hull compressibility is imported, not fitted.** In 50 m of water the usable
glide window is 5–30 m — a 2.5 bar lever arm — and fitting ε returns
**−5.38e-9 Pa⁻¹**, a hull that expands under pressure, dragging Cd₀ to a 74 %
day-to-day spread. Held at doug's own CASPER-West value (**+8.219e-10 Pa⁻¹**,
measured over 0–195 m), the spread falls to 14 %. The rejected fit is kept as
`calibration.fitted-epsilon-REJECTED.json`.

This is well conditioned: over 0–30 m, ε contributes only ~12 cc of the ±233 cc
pump range, so it barely affects the speed — which is exactly why it is not
identifiable here, and why fitting it merely let it absorb noise.

## The 36 files that produced nothing

`CAS_001`–`023` (pre-cruise on R/V *Elakha*, plus the first two minutes of the
glider record), `CAS_055`–`062` (the probe-change window, where the glider
record itself has 37 h / 17 h / 14 h gaps, so no speed exists), `CAS_066` (the
glider sat on the surface — 0.43 dbar for a 49-minute record, against 33–39
dbar either side), `CAS_170` (header dated 2016-08-08) and `DAT_001`–`003`
(bench). All correct refusals.

## What changed from the 92938ae set (rebuild 2026-12-04)

Rebuilt for #284 and its follow-ups (#286–#296), with the same config. Every
product changes, by design. The same 4,653 profiles and 35 file errors.
Paired per window, the 92938ae tree against the rebuild, every window:
- **ε ×1.090** (`epsilonMean`, 229,336 windows; 5–95% 1.00–1.31): the shear
  spectra are now divided by the power response of the L2 high-pass. That
  response is weakest at the lowest frequencies, so the correction grows as
  the speed and ε fall; alone, it gives ×1.23 on the osu685 glider and ×1.05
  on a VMP.
- **χ ×0.991** (`chiMean`; 5–95% 0.34–1.03; 8,011 windows gain a χ, 15 lose
  one), the combined median ×0.922 (9.829e-9 → 9.063e-9 K²/s). χ is Method 2
  here, and its noise is now subtracted with its sign, so it no longer reads
  high near the noise floor. On three gliders carrying one MicroRider, at the
  same old χ the drop is larger on the slower glider: consistent with a lower
  S/N at lower speed, not proven.
- **N² and dT/dz ×1.000** (5–95% 1.00–1.00 and 0.99–1.00).
- **K_T, Γ and K_ρ lose 82.4%, 87.0% and 72.9%** of the windows that had them
  (816, 560 and 301 gain one); ×1.001, ×0.888 and ×1.104 where present in
  both. They now need a gradient of at least 3 standard errors, taken from
  the hotel CTD's real samples. On CASPER-West doug, the same recipe, the
  losses are that gate, and 17.6–17.9 points of them are windows with no
  standard error (fewer than 2 CTD samples); not split here. Combined
  medians: K_T ×0.025, Γ ×0.152, K_ρ ×0.354.
- The results table above is still the 92938ae set's.

With every new default switched back and the old top-trim mean, the new
engine reproduced the 92938ae products bit for bit on seven test sets
(ARCTERX-2025 Wake VMP, SUNRISE 2022 Point Sur top-down and bottom-up,
osu685, RIOT sl685, CASPER-West doug, Tanaka unit095), apart from two
documented details (#290, #295). These differences are the intended changes.

## What changed from the 2aa9caf set (rebuild 2026-11-08)

Rebuilt for #278 (PR #279): the per-profile files now store the fast FP07
channels as float64. float32 rounding noise, differentiated, rose as f² and
lifted χ spectra above ~160 Hz; the χ band ends at 98 Hz. The same 4,653
profiles and 35 file errors. Paired per window, the 2aa9caf tree against the
rebuild, every window:
- **ε, N², dT/dz and K_ρ: identical** (229,336 windows).
- **χ:** `chiMean` 5–95% 0.992–1.007; 6.5% of windows move by more than 1%,
  0.85% by more than 5%. A single probe moves ×0.23–×4.7 at the extremes;
  `chiMean`'s ×0.09 and ×10 lie outside that, so they are QC selection flips
  (`chiMean` changed which probes it combines). The combined `chiMean`, T1 and
  T2 medians are ×1.000, and the table's medians are unchanged at the digits
  shown.

## What changed from the 2026-10-17 set (rerun 2026-11-03)

Rerun for #257: perturb's per-file FP07 fit now refuses a curve no FP07 has.
The same 4,653 profiles come from the same 137 files, and the 35 file errors
are the same speed refusals.
- **ε, N², dT/dz: bit-identical.**
- **FP07 fits:** the configured order 2 failed the curvature bound ("curvature
  no bead has") and was refitted at order 1 in 126 of 135 fitted T1 files and
  128 of 137 T2 files (run notices). T1 in CAS_053/054 stays on factory
  coefficients, as before.
- **χ:** paired per window, T1 ×1.008 (5–95 %: 0.78–1.38), T2 ×1.009
  (0.80–1.34), with no window identical. The spread is wider in the files refitted at
  order 1 than in the rest, which kept order 2 or factory coefficients
  (T1 0.78–1.39 against 0.88–1.15).
  The table above is updated.
  - #263 (χ no longer uses FFT bin 1) gives ×1.014, 5–95 % 0.97–1.12; it is
    small at `fft_sec: 2.0`.
  - #257's refits and #245 (the noise model on the fitted coefficients)
    together give ×0.99, 0.92–1.10. That split comes from 6 files
    (185 profiles) rerun with `chi.first_bin: 1`; #257 and #245 were not
    separated from each other.
  - χ(T1)/χ(T2) falls about 1%: 0.854 → 0.845 by the median over profiles
    of each profile's median ratio. That statistic gives 0.854 rather than
    0.843 on the 2026-10-17 set, so only the relative change is quoted.
- **K_T, Γ:** where finite in both sets they are unchanged (paired cell median
  1.001). But windows that pass the hard χ QC rose 6.4% (fallback windows
  13,903 → 7,210 in half the files), and K_T and Γ are not computed on
  fallback windows. So 4.5% more cells are finite (K_T 122,501 → 128,076),
  mostly low ones, and the all-cell median falls (K_T 1.0e-4 → 8.5e-5,
  Γ 0.036 → 0.035). #263's own validation on this glider (Taiwan 2017)
  raised QC passes 5.6%. Both still inherit the ε problem.
- Run log: `perturb_20261103.log`.

## What changed from the 2026-09-20 set

The same 4,653 profiles from the same 137 files; the 36 refusals are the same.
- **ε: bit-identical** (141,405 bins).
- **χ: ×1.022** (paired median, `chiMean`, 136,524 bins; T1 ×1.021, T2 ×1.022).
  Not bisected here. On the 2017 twin (same MicroRider, same config key
  `beta = 3143.55`) a one-file bisect puts it on #215, which put the FP07 noise
  model on beta = 3000 before (+2–7%), with #214's refit at ×0.995.
  χ(T1)/χ(T2) is unchanged (0.847 → 0.848, median over profiles of each
  profile's median log ratio).
- **N², Γ, K_ρ, K_T** (#219, temperature sort): where N² is positive in both
  sets it is unchanged (paired ratio 1.000), but 17.0% of bins now have
  N² ≤ 0 (0% before), and Γ and K_ρ are masked there.
- The old combo held 4,652 profiles against 4,653 profile files: that run died
  in binning and its combo was made by a separate `perturb combo` run. Not
  investigated; the new combo has all 4,653.

## A note on running this again

The 2026-10-17 rerun completed cleanly at `-j 8` (~41 min). The earlier
setting, and why:

`parallel.jobs` is **2**, not 8. At 8 the binning stage died with
`NetCDF: HDF error` on a profile file — which was **not** corrupt: the same
bytes copied off the share opened fine locally. It is an SMB read failure
under concurrency. `perturb bin -c perturb.yaml` re-runs just that stage.
