## Scope and method

Adversarial review of `main` at `27aeaa1` (2026-12-03), following `docs/adversarial_review_playbook.md`: "could a referee falsify a number in a paper built on this code?"

- **Round 1**: eight units (chi core, epsilon core, `.p` I/O, FP07 calibration, FP07 response, processing/binning, pipeline/hotel/clocks, docs).
- **Round 2**: five units on what round 1 did not cover (skip-cache run end to end; framing repair, config patching, `diff_gain`, record-locked removal, v1 translation; top trim, bottom detection, QC gates, time binning, sections; ERDDAP run offline plus `fp07-cal` stability and real records; remaining docs and bibliography), and two independent verifiers.
- **Verification**: the verifiers were told to refute each round-1 finding with their own reproduction, not the original scripts, and to re-score severity. 30 findings reproduced in mechanism, 0 refuted, 9 rescoped (sizes below are the rescoped ones). Round-2 findings were not put through a second verifier; each is marked.
- Read-only on the repository and on the data volume. No outside network requests except DOI lookups (DOI only).
- Not re-reported: #179, #191, #250, #255, #256, #261, #268, #269, #270, #273, #277.

Evidence tags: **[V]** reproduced independently by a verifier or the lead reviewer; **[C]** confirmed by reading the code path and checking the arithmetic; **[R]** reproduced by the finding's own reviewer only.

Severity: HIGH = wrong results in used or plausible configurations; MEDIUM = latent trap, limited exposure, or misleading metadata; LOW = hygiene. Nothing was rated CRITICAL.

No error was found in the Batchelor/Kraichnan forms, the Nasmyth spectrum, the spectral estimator, the `.p` conversions, or the product arithmetic. What follows are biases in specific regimes: low epsilon, low chi, the ISR regime, weak stratification, and near-bed products.

---

## HIGH

### H1. chi is biased high near the noise floor [V]

- **Where**: `chi/chi.py`: `np.maximum(spec - noise, 0)` in `_chi_from_epsilon`, `_mle_fit_kB`, `_iterative_fit` (four sites), together with the band chosen from bins above 2x noise.
- **Reproduction**: model-consistent Kraichnan x FP07 response + the package's own noise model. (a) chi-squared spectral bins, n = 1000-2000 per cell; (b) time-domain series through the real `process_l3_chi` with Goodman on, n = 600 per cell.
- **Size** (mean estimated/true chi over QC-passing windows):

| true chi | glider, Method 2, 0.4 m/s, fft 512 | VMP, Method 1, 0.7 m/s, fft 256 | VMP at 1.05 m/s |
|---|---|---|---|
| 3e-10 | 1.05-1.10 | 1.01-1.03 | |
| 1e-10 | 1.15-1.5 | 1.05-1.12 | 1.02-1.08 |
| 3e-11 | 1.8-2.7 | 1.16-1.46 | |
| 1e-11 | 4-6 | 1.4-2.5 | |

- **Attribution** (eps 1e-9, chi 1e-11, glider geometry): shipped 4.72 -> 1.47 with a signed subtraction over the same data-selected band -> 1.00 with a signed subtraction over a band fixed without reference to the data (bin 2 to min(K_AA, kB)). The fixed-band signed estimator has mean 0.00 at chi = 0. The clip is about half; the data-selected band and, for Method 2, a high-biased kB are the rest.
- **Real data**: osu685 ARCTERX-2025, 10 chi files, 17,617 probe-windows: stored chi over a signed, unclipped recomputation from the stored spectra is 1.09 at 1e-10 to 3e-10 and 1.20 at 3e-11 to 1e-10.
- **Exposure**: osu685 binned chiMean (n = 463,090): 18.5% below 1e-10, 40% below 3e-10. ARCTERX-2025 Interior VMP (n = 48,680): 6.7% below 1e-10. The fom and K_max_ratio gates pass these windows (57-99%).
- **Documentation**: only a test docstring ("near-detection-floor overshoot ... not an estimator defect").
- **Fix**: signed noise subtraction over a band that does not depend on the realization; report non-detections as upper limits rather than dropping them.

### H2. The default chi QC removes K_T and Gamma from energetic water [V on one profile, R on two products]

- **Where**: `processing/chi_combine.py:160-185` with `mixing_use_qc_fallback: false`; `K_max_ratio >= 0.5` (`chi/l4_chi.py`).
- **Mechanism**: under Method 1 kB comes from shear epsilon while K_max is capped by the anti-alias band, so K_max/kB < 0.5 on every probe once epsilon passes a few 1e-8 W/kg.
- **Reproduction** (ARCTERX-2025 SN142, one profile, 150 windows, lead reviewer): fraction of windows with a K_T: 0.97 below 1e-9, 0.95 at 1e-9..1e-8, 0.72 at 1e-8..3e-8, **0.00 above 3e-8** (9 of 9). Largest epsilon carrying a Gamma: 2.7e-8.
- **Reviewer's measurement on two default products**: 39% of 896 windows excluded (ARCTERX-2025 SN142) and 25% of 1340 (SUNRISE 2022); excluded windows have median epsilon 45x / 11x and median chi 10-14x the retained ones.
- **Consequence**: Gamma and K_T statistics are conditioned on low epsilon. K_rho is not gated, so K_T and K_rho in one bin are different samples. Not documented.
- **Fix**: at minimum state it in the product attributes and docs and write the retained fraction per bin; consider gating K_rho identically or reporting both populations.

### H3. Window N2 and dT/dz are inflated by sorting JAC_T sensor noise; the validity floors sit below the estimator noise [V]

- **Where**: `processing/mixing.py` default temperature sort (`_stable_window`, `_trend_direction`); `DEFAULT_DTDZ_MIN = 1e-4`, `DEFAULT_N2_MIN = 1e-9`.
- **Measured noise**: JAC_T 2.0-2.2 mK at 64 Hz (four instruments); the FP07 about 0.1 mK in the same water. Production window: 2 s, 128 samples, about 2.1 m.
- **Synthetic** (linear profile, 2 mK noise, 2 s windows, n = 564 per row): sorted dT/dz 1.10x at 1e-2 K/m (K_T 0.83x), 1.78x at 3e-3 K/m (K_T 0.32x). `sort: none` is unbiased.
- **Real casts** (849 windows, six ARCTERX-2025 casts): a 13 cm running mean before the sort removes the inflation (worst class N2 1.53 -> 1.08); sorting on the FP07 inflates dT/dz 0.2% where JAC_T gives 13%. Median N2 factor is cast-dependent (1.18-1.35). By class: K_rho 0.71-0.78x for N2 1e-5..3e-5 (23% of windows); K_T 0.8x for gradients 3e-3..1e-2 K/m (27%). Gamma looks unbiased only because the two inflations cancel.
- **Floors**: fitted-slope noise is 2.9e-4 K/m against the 1e-4 floor; window N2 noise 5.9e-6 s^-2 against 1e-9. A perfectly mixed synthetic layer gets a finite K_T in 71% of windows. On 11 real casts, the 6% of K_T windows within 3 sigma of zero gradient carry 79% of summed K_T.
- **Fix**: sort a low-noise or smoothed key (FP07, or JAC_T averaged to its noise-limited resolution); make the floors a significance test on the slope's standard error and store that error.

### H4. Altitude binning subtracts depth in meters from `bottom_depth` in dbar [V]

- **Where**: `perturb/binning.py:545`; `bottom_depth` written in dbar (`rsi/profile.py:366-376`, `perturb/pipeline.py:1016`); depth converted to meters at `binning.py:402`.
- **Size**: height above bottom high by about 0.7% of water depth. On a shipped SUNRISE 2021 near-bed product: +0.146 to +0.160 m, 18 of 24 windows in the wrong 0.25 m bin.
- **Fix**: convert the datum with the same `gsw.z_from_p` call; fix the `bottom_depth` units/standard name.

### H5. The inertial-subrange fit reads 11-15% low [V]

- **Where**: `scor160/l4.py:733` (`np.mean(np.log10(ratio))`), same as `odas/get_diss_odas.m:781`.
- **Mechanism**: E[ln chi2_d/d] = psi(d/2) - ln(d/2) < 0 is not removed; epsilon scales as the 3/2 power.
- **Reproduction**: exact Nasmyth x chi-squared noise through `_inertial_subrange`, n = 500 per case: median 0.87-0.88 of truth at d = 9.5 (predicted 0.85), 0.89-0.91 at d = 13.3 (0.89), 0.73-0.76 at d = 3.8 (0.65). The variance method on the same spectra returns about 1.0, so there is a step at the method switch.
- **Exposure**: every estimate above the switch (about 2.4e-5 W/kg). Inherited from ODAS, so the ATOMIX references share it and the benchmark cannot see it. The same bias was already removed from chi Method 1 (#104 U3-C1).
- **Fix**: add the digamma term with the window's own DOF; document the departure from ODAS.

### H6. `rsi-tpw pipeline` / `nc` / L1 adapter take an un-deconvolved `P_dP` as pressure [V]

- **Where**: `rsi/p_file.py:1885` skips deconvolution for a channel with no `diff_gain` (every v1-translated file); `rsi/pipeline.py:386`, `rsi/adapter.py:94`, `rsi/convert.py:99,593` prefer `P_dP`.
- **Size** (two real Taiwan 2013 VMP files, end to end): `P_dP` holds P + G dP/dt with G about 21.8 s; depth +16.5 dbar; per-window epsilon median 1.00, 5-95% 0.62-1.42 (n = 248); the top of the cast is split or truncated.
- **Exposure**: `rsi-tpw pipeline` (run), `rsi-tpw nc` and the adapter (code reading). Not `rsi-tpw eps`/`chi`, not perturb. No perturb product is affected.
- **Fix**: prefer `P`; supply the v1 `P_dP` gain or refuse.

### H7. Standalone `perturb bin` / `perturb combo` mix stage directories [C, R]

- **Where**: `perturb/cli.py:307,333,355,433,441` glob every `{stage}_NN` directory under the output root into the one directory the current config resolves to; the highest NN wins.
- **Reproduction**: after config A -> B -> A on three real files, A's binned/combo files held B's numbers (median epsilonMean 0.81x, 586 vs 299 bins, Gamma up to 3x per bin), with no message. A later `perturb run` repairs it.
- **Exposure**: the standalone subcommands only. The bin half is acknowledged in `docs/stratification_noisy_salinity_PLAN.md`; the combo half is not.
- **Fix**: resolve the upstream directory from the config signature, as `perturb run` does.

---

## MEDIUM

### Epsilon

- **M1. No correction for the shear high-pass (Lueck et al. 2024, Sec. 3.3.3, eq. 15) [V]**. `scor160/l3.py` never reads `HP_cut`; shear is high-passed at half the lowest FFT bin, forward-backward. Our spectra over the ATOMIX reference at bins 1-5: 0.64, 0.886, 0.947, 0.97, 0.981 = 1/eq. 15 to three digits ((4/5)^2, (16/17)^2, ...). ODAS does not apply it either. Synthetic Nasmyth at the perturb default (fft 1 s, diss 4 s, 0.7 m/s; n = 1194): 7 / 15 / 28% low at 1e-8 / 1e-9 / 1e-10 W/kg, of which eq. 15 restores 4 / 8 / 14%; the rest is per-segment detrend and resolution loss. At 0.5 s FFTs (SUNRISE recipes) the synthetic gives 21 / 39 / 60% [R], HIGH below about 1e-8. On real SN479 data at about 1 m/s eq. 15 alone is worth 1.7 / 4.4 / 6.3% in those decades (n = 8140). The 1e-10 column rests on 5-6 bins of a noise-free synthetic and is not a product bias.
- **M2. The variance/ISR switch uses a viscosity-independent constant [V]**. `LUECK_A = 1.0774e9` (`scor160/nasmyth.py:15`, as `get_diss_odas.m:433`) is the nu ~ 1e-6 value of Lueck et al. 2024 eq. 19, `a = 1.25e-9 nu^-3`, which also has an `exp(-b e_10) - 1` term. Code e_1 / truth is about (nu/1e-6)^1.5: 0.78 at 28 C, 2.4 at 0 C. On the six ATOMIX files (n = 1416) eq. 19 with margin 1.0 gives 100% method agreement on the five ODAS-processed records and log10 RMSD 0.012 -> 0.003 (Faroe Bank), 0.008 -> 0.003 (MSS). So `ISR_MARGIN = 1.6` is a fit to the missing nu^-3; the documented "2-4% e_1 difference" explanation is wrong. Final epsilon effect is percent-level; the method flag moves with temperature.
- **M3. Near-bed (BBL) 3-segment windows carry the long window's metadata [V]**. `rsi/dissipation.py:388` computes `num_ffts` once: FM is 1.870x too large, `dof_spec` 9.5 and `diss_length` 1024 on BBL windows. Median epsilon reads 0.81x the 7-segment window over the same samples, but that is the larger log-scatter: the arithmetic mean is 1.004 +- 0.021 (n = 312), and 0.93 +- 0.02 in the product's own combination (n = 156). Three segments with three accelerometers give an identically zero cleaned spectrum.
- **M4. Fall rate is dbar/s used as m/s [V]** (`scor160/profile.py`, ODAS convention). Epsilon low 2.4% at the surface, 4.3% at 1000 dbar, 11% at 5000 dbar (gsw, 20 N); chi about half. The `speed.py` docstring says "<1%".
- **M5. `auto` reference temperature prefers an FP07 over JAC_T [V]** (`rsi/helpers.py:158-199`). Epsilon 2.1-3.0% per kelvin; +1.9% on SN479 (n = 5348). Exposed: `rsi-tpw`, perturb with `fp07.calibrate: false` on unpatched files, and files whose per-file fit was refused. Not exposed: perturb with `fp07.calibrate: true` (viscosity takes the calibrated T1, within 2-4 mK of JAC_T on a real product).
- **M6. `rsi-tpw nc` normalizes L1 shear and gradient by |dP/dt| silently [V]**. On a glider file shear is 2.2-2.3x the U_EM value (variance about 5x); no speed is stored.
- **M7. Entry-point-dependent end-of-profile speed [V, rescoped to LOW-MEDIUM]**. First window 0.72-1.46 (median 0.97) between `rsi-tpw` entry points (46 profiles); interior identical; perturb unaffected.

### Chi and FP07

- **M8. `fp07-pair tau` depends on the partner if the true responses are double poles [V]**. The same bead reads 10.6 / 9.7 / 6.5 / 4.9 ms against four partners, each "identified" with about +-1% intervals. The runbook's advice to compare beads and deployments with it is unsupported across partners. No chi number moves.
- **M9. SN194 keeps a 28% pair disagreement in ARCTERX-2022 Interior production [V]**. Because `fp07_slow_response` excludes `fp07_response`, median ln(chi_T2/chi_T1) = -0.33 (6,095-7,478 windows), trending with K_max_ratio; SN428 in the same product is flat. Not stated in any document.
- **M10. The S/N weighting of the pair correction under-corrects at S/N 2-10 [V]**. Synthetic residual pair ratio 4% at S/N ~400, 7-12% at 40-120. Real SN428 is flat within 0.02. "Exact whatever the spectral shape" is too strong; gliders untested.
- **M11. `fp07-cal` `order: auto` picks order 1 for an order-2 bead when a real sensor offset exists [V]**. 10 of 10 runs at 0.17 m offset, 0 of 10 at zero; 21 mK in-range error, chi +-1.2%. Cause not isolated (scoring the held-out half with the geometry terms does not fix it). Synthetic only.
- **M12. perturb's per-file lag has no boundary refusal [V]** (`perturb/fp07_cal.py:261-270`). A lag pinned at +-10 s passes |r| >= 0.5; chi -5.6% to +8% (synthetic). Reachable only with `fp07.allow_hotel_reference: true`.
- **M13. perturb's per-file fit over about 0.1 K of range exports a low-biased slope [V]**. Chi factor 5th percentile 0.92, worst 0.81-0.84; within 2-6% from 0.2 K up.
- **M14. The slow-path guard has limited power [R]**. A half-faded path (15% chi over-correction) passes 70-99% of the time.

### I/O and framing

- **M15. Mis-framing in the last record positions is not detected [C, R]** (`p_file.py:1381-1396`: a bad final record needs only a good predecessor to count as an "isolated damaged header"). 1-1.5 s of mis-assembled samples pass unflagged under `repair` and `refuse`; the whole-file deconvolution regression then moves P by 0.15-1.3 dbar and T1 by 10-50 mK file-wide, epsilon up to 12% (one source file, six damage variants). No real file with end-of-file damage is known.
- **M16. `diff_gain.py` is a fleet-median audit and is not rate-aware [C, R]**. Correct 1024 Hz units (0.095) are flagged; a gain wrong by up to 2x passes.

### Binning, trim, bottom

- **M17. `binning.method: time` yields no diss or chi product, silently [C, R]**. `perturb/binning.py:817` looks for `t_slow`/`t_fast`/`time`; the diss and chi files carry `t`. The unit test uses a `t_slow` fixture.
- **M18. The fall-rate-residual smoother is zero-padded [C, R]** (`perturb/pipeline.py:926`, `np.convolve(..., mode="same")`). A wash-free synthetic cast shows a 4-15x surface "wash" and trims at 4.0 dbar instead of 1.0. Real trim depth unchanged on 48 casts of one file. The documented window sensitivity carries this 1/window signature.
- **M19. `detect_bottom_fallrate` gives a seabed datum to casts hauled back mid-water [R]**. In the SUNRISE Point Sur altitude combo 71 of 7570 casts sit more than 2 m above their neighbors' datum; bin means move 1.3% or less, those casts' height axis is wrong by 2-19 m.
- **M20. The Thorpe "resolved overturn" gate passes noise [V]**. 3-12% of pure-noise windows count as resolved. Plot tool only; the temperature route sorts the FP07.

### Clocks, hotel, cache

- **M21. `mr-clocksync` and `PFile` disagree on a file's start time by `recsize` [V]**. `clocksync/extract.py:pfile_start` uses the raw header stamp; `PFile.start_time` subtracts `recsize` and applies the timezone word. Exactly 1.0000 s on three instrument generations. Cancels for a `.p` reference with the same `recsize`; does not for a MATLAB/NetCDF reference. Nothing in the repo consumes `clock_offsets.csv`, and `hotel.time_offset` is one scalar per run, so no shipped product carries it.
- **M22. Clocksync sigma is understated [V]**: 1.55-1.7x at 16 Hz, 2.0x at 8 Hz, 10-13x at 4 Hz; offsets unbiased. Not a segment-count effect.
- **M23. `speed.method: hotel` refills the NaNs `hotel.max_gap` created [V]** (`rsi/speed.py:583-684`). Function level: 42% NaN in, 0% out, epsilon factor 0.3-5 inside a 300 s hole, provenance still `hotel:speed`. Real Taiwan 2013/2017 glider products: 0.01% of samples.
- **M24. The `dinkum-hotel init` template ships range bounds in output units; the check runs in source units [V]**. 30 and 69 S/m and 1500 bar pass. Two shipped example configs carry these bounds; the hotel file built from one has no out-of-range sample (n = 312,510).
- **M25. The skip test is existence only [R]**. A zero-length, truncated or altered product is "up to date" and the run ends "no errors". Deleted files are rebuilt.
- **M26. ERDDAP: a truncated NetCDF-3 body is cached as complete, missing rows reading 0.0; `verify` reports "Unchanged" when values change under an identical `.das` [R]** (127.0.0.1 mocks). Whether real servers always change the `.das` is unverified.

### Documentation

- **M27. The chi "systematic of order 1.5x"** (`validation_and_limitations.md`, README) has no derivation and is smaller than components the docs quantify themselves (q 0.76-1.45x, bin-1 drop 1.35x, tau about 1.4x); the file does not mention #256, #261 or #273. [V on spot checks]
- **M28. The validation file does not say `X_ISR` and `ISR_MARGIN` were tuned on the benchmark** (un-tuned: VMP250 RMSD 0.025 -> 0.057 [R, table not re-run]); see M2.
- **M29. Default-on `chi.spectral_qc`** has no row in the config reference and no key in the `perturb init` template; `chi_mathematics.md` says the chi QC is "not yet enforced". See H2. [V]
- **M30. osu685 stability doc, sheet entries T2811/T2813 and the record on disk are three different fits** (95 / 60 / ~100 files); the docs say order 3 is "four times worse" while the sheet ships order 3 for T2813. Product effect nil (1.0 mK, 0.023% in dT/dL). [R]
- **M31. main is 70 commits past v0.4.0, still versioned 0.4.0**, with chi changed by up to ln 0.30. [V]

---

## LOW (one line each)

- "K_max_ratio < 0.5 = most variance extrapolated" (both math docs, CLAUDE.md): 77% is resolved at 0.5; half at 0.30. [V]
- Iterative Method 2 is attributed to Peterson & Fer 2014, whose text has no iteration, a 1.5x threshold and >= 5 points. [R]
- Lueck et al. 2024 has 10 authors, not "27"; Fer et al. 2024 has five datasets; FM is in Lueck 2022 Part 2; `LUECK_A`/`X_95` are not in Lueck 2022; Sommer 2013 missing from the bibliography; Osborn & Cox issue is 3(4). [V]
- "3609 tests" vs 5278 collected; "four orders of magnitude" is 7.3 decades; CASPER-West window counts disagree; `chi_comparison.md` describes the replaced log-LS Method 1. [V/R]
- `gps.time_col` documented `"t"`, code `null`; `top_trim.use_fall_rate_residual` / `residual_smooth_m` and the bbl/anchor/bottom keys undocumented. [R]
- The comment in `chi/l4_chi.py` that `_CHI_FOM_LIMIT` is outside the cache signature is stale: a source edit re-versions all stages through the engine fingerprint. [R]
- Product metadata: `P_dP` long_name "pressure offset" though it equals P; per-profile `sh1`/`sh2` labeled s-1 before /speed^2; `ctd_NN` variables without units; `bottom_depth` in dbar under a depth name; combos carry no `cell_methods`; `aggregation: median` changes meaning silently; `chiQCFallback` averaged as a float. [R]
- "Header word 9 is integer milliseconds" is 0-indexed where every other doc and ODAS count from 1. [R]
- `fp07pair/runbook.md` says an unmatched `instruments:` key is silently ignored (it warns now); `DATA_FLOW.md` says `cutp` leaves the header time unchanged (it advances it). [R]
- `l4._sigma_ln_epsilon` lacks V_f^0.75; no zero-spectrum guard in `dissipation.py`. [R]
- Clocksync: extract cache rewritten every run (stored fs 15.998 != 16); offset epoch carries rate x offset (about 42 ms on Bank Seaspider); config has no unknown-key check. [R]
- `speed.max_gap_s` is named in error text but refused by the config. [R]
- Framing: a missing record in a well-framed file only warns (later samples 1 s early); a duplicated record raises nothing. [R]
- `fp07-cal` report opens with a raw r (0.999 on all five real reports) behind a 0.7 gate that cannot fail; stability se 1.15-1.55x small; a 10 mK step is reported as drift. [R]
- Same size + same 2 s mtime input edit is not seen by the cache (documented residual; binned e_1 up to 5.97x stale after an in-place sens edit). [R]
- The 2%/K beta-curvature gate is about 25x a real bead's. [R]

---

## Attacked and sound

- **Chi core**: Batchelor and Kraichnan normalization to chi/(6 kappa) and the 1-D transform, re-derived by hand; Method 1 within 1% (median ln) at moderate and high S/N (n = 200 per cell); first-difference and bilinear corrections; one ARCTERX-2025 VMP profile recomputed independently from stored spectra: chi median ln -0.0006, range -0.0038..+0.0003 over 300 probe-windows; K_T, Gamma, K_rho identities exact.
- **Epsilon core**: Welch CSD equals scipy to 1e-15; Goodman bias factor 0.993-1.008 (n = 3000); Nasmyth constants and 2/15 integral; f -> k conversion and Macoun-Lueck; sigma_ln and FM formulas; visc35/visc; despike on layers >= 0.35 m; `shear_noise.py`.
- **I/O**: PFile vs ODAS MATLAB output (2 files, <= 1e-11); an independent byte-level reader + converter port, max |d| = 0 on 6 files of 5 instrument generations; `config_number`; `convert_therm` forms; deconvolution vs an analytic case; #259 marker interpolation; profile detection.
- **Framing and patching**: 150 manufactured mis-framed cases at start/early/middle, zero unflagged mismatches; the real ARCTERX-2022 Wake file, pressure continuous across the rebuilt slot; config patch round trips exact, data records byte-identical, idempotent, original recoverable; `record_locked.py` bit-identical on 180 clean profiles; v1 translation reproduces 2013 products (shear ratio 1.000000).
- **FP07 calibration**: patch round trip 0 mK; local beta 2995-3104 K over 23 calibrations; glider-path gain within 0.05% across reference rates 0.25-2 Hz, no errors-in-variables attenuation; lag sign, boundary refusal; robust clipping, 5% rule, t_0-only fit; per-file dT/dL agrees across 28 real files to 0.007-0.031%.
- **FP07 response**: `|H_slow|^2` to 2e-16, applied in Hz, inclusive UTC spans; slow-path chi rise 1.29-1.30x under both methods; S and N divided consistently in gates, fit, fom, mad_shape; pair ratio driven to ln G with geometric mean preserved to about 0.02.
- **Processing**: N2 and dCT/dz vs gsw and by hand to 4000 dbar; depth combos re-derived exactly as arithmetic means; `mk_epsilon_mean` / `mk_chi_mean` NaN, one-probe and outlier paths; `ct_align` sign; top-trim voters do not respond to epsilon (slope -0.013 +- 0.019, n = 1163); fall-rate datum 0.12 dbar on 68 real landings; `keep_both` unbiased in ln; exclusion bounds and time zones; section distances.
- **Pipeline**: 135 of 138 one-at-a-time config/input changes rerun equal to from-scratch (the 3 are the documented mtime residual); jobs 1/2/4 exactly equal in every variable; 5 SIGKILL points recover; clocksync sign, no whole-period cycle slips, boundary and 5 mm refusals; hotel merge gap/edge/`time_offset` sign; flight model on dives and climbs; `em_scale` applied once; config typo rejection.
- **Docs**: every CLI line and flag in scope; file-format header words and clock arithmetic; runbook constants; Python API examples; 47 journal DOIs resolve and match.

## Not covered

- `fp07_response` / `fp07_slow_response` through the cache (hash level only); `files.merge`; concurrent runs; SMB filesystems.
- VMP `fp07-cal` sheet entries against source records (none found on disk).
- `docs/perturb/` plotting, logging, parallel, modules pages; `docs/scor160/` other than its CLI page; the remaining `docs/chi/` pages.
- q and k* values attributed to papers with no PDF on hand.
- `pyturb` (excluded).
- Round-2 findings tagged [R] have had no independent verification pass.

## Recommendations, in order

1. H4 (unit fix) and H7 (directory resolution): small, contained, wrong today.
2. H2 and M29: document and expose the K_max_ratio conditioning before any Gamma or K_T statistic is published.
3. H1: unclipped, fixed-band chi estimator; rebuild glider chi.
4. H3: sort key and significance-based floors.
5. H5, M1, M2 together: one epsilon PR (digamma term, eq. 15, eq. 19 with margin 1.0), validated against ATOMIX, then a rebuild.
6. M3, M17, M18, M21 and the documentation items.

Raw per-unit findings files (15 files, about 3000 lines, with scripts and pasted outputs) are held locally and can be committed under `docs/audits/` on request.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01WS76bE39AseLwQq8sYEHbC
