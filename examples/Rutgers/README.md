# Rutgers RU33 — MicroRider MR410, deployment 20211001T1841

Everything here is the **same instrument**: Rockland MicroRider **MR1000EM
SN 410**, EM flowmeter **SN 042**, on Rutgers Slocum glider **RU33**. There is
no VMP data in this tree — `dat_0377/VMP_results/` is named that way only
because `VMP_results` is perturb's default output directory name.

RU33 is the useful contrast to the OSU gliders: it flies **near-zero roll**
(≈ −1°, against 9–13°) and records **both legs** of the yo, which is what makes
the dive/climb geometry checks possible.

## Layout

```
Glider/            CTD source: Rutgers delayed-mode QC'd trajectory subset
                   (2021-10-01 → 10-20, 346 518 samples, CTD only — no attitude)
dinkum-hotel.yaml  Glider/*.nc  ->  hotel.nc      (sanitise + unit conversion)
hotel.nc           the shared CTD reference: T [degC], C [mS/cm], P [dbar]

MR/                THE MR TREE — 7 pressure-patched files, 2021-10-11 18:20 →
                   2021-10-12 09:54 UTC, 14.8 h recorded across 15.6 h wall
                   clock (six 5–11 min gaps between files).
  original/        the unpatched originals + Rockland's edits.yaml
fp07-cal.yaml      in-situ FP07 calibration for MR/
perturb.yaml       epsilon / chi processing for MR/

dat_0377/          an EARLIER, self-contained single-file run: dat_0377.p,
                   2021-10-17 15:20, 209 s. Same instrument, same deployment,
                   six days later. Its own patch.yaml / perturb.yaml / CSV
                   hotel feed / products. Left intact; all its paths are
                   <CONFIG_DIR>-relative so it still runs as-is.
```

## The patch these files carry

`coef2` on the pressure channel was `1.5879e8` where it should be `1.5879e-8`,
which put depth into the trillions of dbar. Both `MR/*.p` and `dat_0377.p`
carry the corrected value plus `vehicle = slocum_glider`. The unpatched
originals are kept beside them.

Note a separate, **uncorrected** issue: the MR pressure reads **−6 dbar at the
surface** where the glider CTD reads +0.11. That ~6 dbar zero offset does not
affect `dP/dt` (and so does not affect the speed or the profile detection), but
it does mean MR pressure is not absolute depth. True depth ≈ `P + 6`.

## Why the calibration lever arm is short

The MR window spans only **16.2–21.0 °C** (4.77 K), against 24 K on osu685 and
21 K on osu684. So `fit.order: auto` will pick order 1, `beta_1` (a slope) is
weakly constrained while `t_0` (an offset) is well constrained, and the
coefficients must not be extrapolated outside 16–21 °C. RU33's full 18-day
record spans 10.8 K — these coefficients describe less than half of it.

Folding `dat_0377` into the calibration does not help: its 209 s sit at
20.1–20.2 °C, entirely inside the existing range (77 CTD samples against
13 605).

---

## What was run, and what came out

```
dinkum-hotel build -c Rutgers/dinkum-hotel.yaml     # Glider/*.nc -> hotel.nc
fp07-cal fit   -c Rutgers/fp07-cal.yaml             # -> fp07cal/
fp07-cal patch -c Rutgers/fp07-cal.yaml             # -> fp07cal/patched/
rsi-tpw patch-config Rutgers/fp07cal/patched/*.p \
    --edits Rutgers/patch-pressure.yaml --out Rutgers/MR_final --batch-cal
perturb run -c Rutgers/perturb.yaml                 # -> MR_results/
perturb run -c Rutgers/perturb-flight.yaml          # -> MR_results_flight/
```

### FP07 calibration

The lag gate **initially refused** the fit — "NOT TRUSTWORTHY (flat peak)" on
both probes — and it was right to. In a well-mixed autumn shelf the top 25 dbar
is isothermal to ~0.1 K, so a 15–30 s high-pass keeps noise and discards the
signal. The lag itself was stable at 6.74–7.00 s across every window tried
(0.26 s spread); only the sharpness changed. `lag.detrend_s: 60` admits the
band the signal is actually in and the gate passes. See the config for the
full table.

| | factory | in-situ (order 1) | factory error over 16.3–21.0 °C |
|---|---|---|---|
| T1 | t₀ 289.301, β₁ 3143.55 | t₀ 285.270, β₁ 3092.89 | **+4.09 K** |
| T2 | t₀ 289.301, β₁ 3143.55 | t₀ 285.678, β₁ 3077.59 | **+3.63 K** |

In-sample rms 14.1 / 14.5 mK; **held-out 83.7 / 84.4 mK**. That 6× ratio is the
narrow-lever-arm signature — do not extrapolate outside 16–21 °C.

Clock offset (MR vs glider CTD): **+1.45 s**, much smaller than osu684's
+5.06 s. Applied as `hotel.time_offset: -1.45`.

### Products (199 profiles, 0.5 m bins, 2.2–42.2 dbar)

| | `em` arm | `flight` arm (α = 6.2°) |
|---|---|---|
| speed | 0.295 m/s | 0.299 m/s |
| ε | 2.15 × 10⁻⁷ W/kg | 2.34 × 10⁻⁷ |
| χ | 1.21 × 10⁻⁶ K²/s | 1.24 × 10⁻⁶ |
| K_ρ | 4.45 × 10⁻⁴ m²/s | 5.28 × 10⁻⁴ |
| Γ | 0.563 | 0.546 |

(medians; N² 7.93 × 10⁻⁵ s⁻² both arms; 64% of bins carry finite ε)

**The two arms agree**: speed ratio 0.997, ε ratio 0.912 (IQR 0.66–1.24,
MAD 0.138 dex). Contrast osu684-pre, where the identical comparison gave a
**1.76×** ε ratio. That is the difference between a deployment whose EM reading
is consistent with a physical angle of attack and one whose is not.

α = 6.2° was fitted *from* U_EM, so the two agree by construction in the mean;
the remaining per-sample scatter (~37% in ε) is real, and is what the
within-leg settling drift (~1°/100 s) looks like downstream.

Γ ≈ 0.56 here and ≈ 0.60 on osu684 — both well above the canonical 0.2, on
unrelated platforms. Worth a look. **Most of it was the density sort** (below):
reprocessed, Γ here is 0.24.

## Rebuilt 2026-12-04 on main 98108a0

All three product sets were rebuilt with `microstructure-tpw 0.4.0 (git
v0.4.0-82-g98108a073a4f)`, stamped in every product, with the same configs,
for #284 and its follow-ups (#286–#296). Every product changes, by design.
Paired per window against the 92938ae sets, every window, the same 199
profiles (`em` arm; `flight` the same at the digits shown unless given):

- **ε ×1.019** (`epsilonMean`, 10,327 windows; 5–95% 1.01–1.06): the shear
  spectra are now divided by the power response of the L2 high-pass. That is
  less than on the other gliders (×1.077–×1.270), consistent with this
  record's higher ε, where the correction is smaller (on osu685 it falls from
  ×1.292 at 1e-12 W/kg to ×1.095 at 1e-8); not tested here.
- **χ ×1.012** (`chiMean`; 5–95% 0.79–1.03): Method 2, its noise now
  subtracted with its sign. Combined median ×0.990 (`em`) and ×0.996
  (`flight`).
- **N² and dT/dz ×1.000.**
- **K_T, Γ and K_ρ lose 73.6%, 96.3% and 96.2%** of the windows that had them
  (`flight`: 73.5%, 96.3%, 96.2%): they now need |dT/dz| or N² of at least 3
  standard errors, which in water this well mixed few windows have (not split
  by cause). 105 windows keep a Γ in each arm. Combined Γ 0.2406 → 0.2019
  (`em`) and 0.2177 → 0.1708 (`flight`); K_T ×0.152 and ×0.154; K_ρ ×0.116
  and ×0.092.
- `dat_0377`: ε ×1.022 and χ ×0.969 over its 49 and 40 windows; combined
  `chiMean` ×0.662.

With every new default switched back and the old top-trim mean, the new
engine reproduced the 92938ae products bit for bit on seven test sets
(ARCTERX-2025 Wake VMP, SUNRISE 2022 Point Sur top-down and bottom-up,
osu685, RIOT sl685, CASPER-West doug, Tanaka unit095), apart from two
documented details (#290, #295). These differences are the intended changes.

## Rebuilt 2026-11-08 on main 92938ae

All three product sets were rebuilt with `microstructure-tpw 0.4.0 (git
v0.4.0-66-g92938ae9b492)`, stamped in every product, for #278 (PR #279): the
per-profile files now store the fast FP07 channels as float64. float32
rounding noise, differentiated, rose as f² and lifted χ spectra above
~160 Hz; the χ band ends at 98 Hz. Paired per window against the 8748b90
sets, every window:

- **ε, N², dT/dz and K_ρ: identical** (10,327 windows in each arm).
- **χ:** `chiMean` 5–95% 0.9987–1.0005 (`em`) and 0.9985–1.0006 (`flight`);
  3.4% and 3.6% of windows move by more than 1%, 0.2% by more than 5%. The
  largest moves, ×1.93 (`em`) and ×0.51 and ×1.88 (`flight`), lie outside
  either probe's own range (×0.72–×1.17): QC selection flips, where
  `chiMean` changed which probes it combines. The combined `chiMean` median
  is ×0.998 (`em`) and ×1.001 (`flight`); Γ stays 0.241 and 0.218.
- `dat_0377`: χ 5–95% 0.991–1.001 over its 40 windows, ×0.988–×1.010 at
  most; ε unchanged.

## Reprocessed 2026-11-05 on main 8748b90

All three product sets were rebuilt with `microstructure-tpw 0.4.0 (git
v0.4.0-62-g8748b90253db)`, stamped in every product. Same 199 profiles (and
dat_0377's 2), same windows.

- **ε, N² and dT/dz: bit-identical** (10,327 windows in each arm).
- **χ: ×1.00** (paired per-window median of `chiMean`, 5–95% 0.99–1.05 in
  both arms; 49% of windows bit-identical). The combined `chiMean` median is
  ×1.01 (`em`) and ×1.00 (`flight`); Γ 0.241 and 0.218, unchanged. #245 is a
  no-op here, because the FP07s carry no in-situ fit (noise model ×1.00). The
  small change is most likely #263 (χ no longer uses FFT bin 1).
- `dat_0377`: χ ×1.03 over its 40 windows, ε unchanged.
- The observed 60–100 Hz floor in the quietest usable windows is 1.11 (T1)
  and 1.15 (T2) of the model (healthy deployments 1.00–1.21).

## Reprocessed 2026-10-17 on main 98b4206

All three product sets were rebuilt with `microstructure-tpw 0.4.0 (git
v0.4.0-29-g98b42062069c)`, stamped in every product. Same 199 profiles (and
dat_0377's 2), same bins.

| | `em` arm | `flight` arm |
|---|---|---|
| ε | 2.15 × 10⁻⁷ W/kg, **unchanged** | 2.34 × 10⁻⁷, unchanged |
| χ | 1.21 × 10⁻⁶ K²/s, paired ratio 1.000 | 1.24 × 10⁻⁶, 1.000 |
| N² (> 0 bins) | 5.1 × 10⁻⁵ s⁻² | 5.1 × 10⁻⁵ |
| K_ρ | 7.1 × 10⁻⁴ m²/s | 8.1 × 10⁻⁴ |
| Γ | **0.241** | **0.218** |

(medians over 0.5 m bins.) Only the temperature sort (#219) moves anything.
In this nearly isothermal shelf the density sort was steering dT/dz: the
temperature-sorted |dT/dz| is ×1.40 the old one, so K_T halves (×0.51) and Γ
with it (paired ×0.52). The price is that N² is no longer forced positive:
**N² ≤ 0 in 40% of bins** (0% before), where Γ and K_ρ are masked. In water
this well mixed N² is mostly sign noise, so treat Γ and K_ρ here as poorly
constrained either way.

`dat_0377` gained `hotel.max_gap: 30` (the key lost its default; see its
config). Its χ moved +5% and ε +0.1% over its two profiles; the hotel merge
now blanks pump-off gaps instead of drawing a line across them, which is the
likeliest cause (not bisected).
