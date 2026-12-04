# ATOMIX Benchmark Validation

The [ATOMIX](https://wiki.app.uib.no/atomix/) shear-probe benchmark datasets
(Fer et al., 2024) provide a community-standard test suite for epsilon
estimation algorithms. Five benchmark datasets from different instruments and
environments are published in a common ATOMIX NetCDF format with four
processing levels (L1--L4), in six files: the Haro Strait (VMP250) dataset is
distributed in two variants — measured speed and constant (declared) speed —
so the table below lists five entries and the comparisons six.

## Benchmark Datasets

| Dataset | Instrument | Environment | DOI |
|---------|-----------|-------------|-----|
| Faroe Bank Channel | VMP2000 | Deep overflow, 860 m | [10.5285/05f21d1d...](https://doi.org/10.5285/05f21d1d-bf9c-5549-e063-6c86abc0b846) |
| Haro Strait | VMP250 | Tidal channel, 80 m | [10.5285/0ec16a65...](https://doi.org/10.5285/0ec16a65-abdf-2822-e063-6c86abc06533) |
| Rockall Trough | Epsilometer | Deep boundary layer, 2200 m | [10.5285/0ebffc86...](https://doi.org/10.5285/0ebffc86-ed32-5dde-e063-6c86abc08b3a) |
| Baltic Sea | MSS90-L | Quiescent, 85 m | [10.5285/0e35f96f...](https://doi.org/10.5285/0e35f96f-57e3-540b-e063-6c86abc06660) |
| Minas Passage | MR1000 | Moored horizontal, tidal | [10.5285/0ec17274...](https://doi.org/10.5285/0ec17274-7a64-2b28-e063-6c86abc0ee02) |

The datasets span about seven decades in epsilon (reference L4 values from
1.2e-10 to 2.6e-3 W/kg over the 1416 spectra compared) and include vertical profilers, a moored horizontal
profiler, and instruments from three manufacturers.

## Comparison Method

The `scor160` package reads each benchmark NetCDF file and re-processes
through the full L1--L4 pipeline (`scor160.l2.process_l2`,
`scor160.l3.process_l3`, `scor160.l4.process_l4`), which implements
section selection, despiking, HP filtering, spectral estimation,
Goodman coherent noise removal, and epsilon estimation via the Lueck
variance method (low dissipation) and inertial subrange fitting (high
dissipation) following Lueck et al. (2024).

Results are compared at each level against the benchmark reference data.

**L2 metrics** (time-domain, within overlapping sections):

- **Speed relative RMS**: RMS(comp - ref) / mean(|ref|)
- **Shear relative RMS**: RMS(comp - ref) / RMS(ref)
- **Correlation**: Pearson r between computed and reference time series

**L4 metrics** (log10-space epsilon):

- **Median ratio**: 10^median(log10(comp/ref)) -- systematic bias
- **RMS log10 diff**: Root-mean-square of log10(comp/ref) -- overall
  agreement
- **Within factor N**: Fraction where |log10(comp/ref)| < log10(N)
- **Method agreement**: Fraction where computed and reference use the
  same method (0 = variance, 1 = ISR)

## Running the Comparison

```bash
scor160-tpw l1-l2 /path/to/benchmark/*.nc      # L1 -> computed L2
scor160-tpw l3-l4 /path/to/benchmark/*.nc      # reference L3 -> computed L4
scor160-tpw l1-l4 /path/to/benchmark/*.nc      # full pipeline L1 -> L4

# The same with the inertial-subrange log-bias correction on, as in
# production (the default here is off: the reference values carry that bias):
scor160-tpw l3-l4 --isr-log-bias-correction /path/to/benchmark/*.nc

# Regenerate the whole L3->L4 comparison report and its plots:
python scripts/compare_atomix.py --data-dir AtomixData --output-dir AtomixData
```

The benchmark NetCDFs are not in the repository (about 375 MB); download
them from the DOIs in the table above, or run `compare_atomix.py --download`
to open the landing pages.

### Re-verification after issue #284 (2026-12)

Three things changed in the estimator
([issue #284](https://github.com/mousebrains/turbulence/issues/284)): the
first estimate `e_1` now uses the viscosity-dependent e/e_10 model of
Lueck et al. (2024, eq. 19) and the method switch has no margin; the shear
spectra are divided by the response of the L2 high-pass filter (their
Sec. 3.3.3); and the inertial-subrange fit removes its own log bias
([epsilon_mathematics.md](epsilon_mathematics.md), Sections 2, 6 and 8). The
last is a deliberate departure from the reference, whose values come from the
uncorrected ODAS fit, so the benchmark is run in the **reference convention**
(correction off) and, separately, as production runs it.

L3 -> L4, log10 bias / log10 RMSD / method agreement, pooled over probes:

| Dataset | Spectra | Before (v0.4.0 estimator) | Reference convention | Production default |
|---------|---------|-----------|-----------|-----------|
| Faroe Bank Channel (VMP2000) | 684 | +0.009 / 0.012 / 99.9% | +0.002 / 0.003 / 100% | same (no ISR spectra) |
| Haro Strait (VMP250) | 64 | +0.009 / 0.025 / 100% | +0.006 / 0.014 / 100% | +0.017 / 0.038 / 100% |
| Haro Strait, constant speed | 64 | +0.007 / 0.023 / 100% | +0.006 / 0.021 / 100% | +0.016 / 0.038 / 100% |
| Rockall Trough (Epsilometer) | 362 | +0.096 / 0.104 / 99.4% | +0.087 / 0.095 / 99.4% | same (2 ISR spectra) |
| Baltic Sea (MSS90-L) | 122 | +0.006 / 0.008 / 100% | +0.002 / 0.003 / 100% | same (no ISR spectra) |
| Minas Passage (MR1000) | 120 | +0.031 / 0.031 / 100% | +0.029 / 0.029 / 100% | +0.038 / 0.038 / 100% |

r is 0.999 or better and every spectrum is within 0.5 decade in all three
columns. ("Before" is the estimator as it was, recomputed on the same files;
the Rockall Trough entry reads 0.007 higher than in the v0.4.0 table below.)

The production column moves only where the reference chose the
inertial-subrange fit, and by what the correction predicts: Minas Passage
(all 120 spectra, 70 degrees of freedom) rises by a factor 1.022 against a
predicted 1.022; the 15 Haro Strait ISR spectra (13.3 degrees of freedom)
rise from +0.029 to +0.076 in log10, a factor 1.115 against 1.122. That is
the reference's own low bias, not a disagreement
([epsilon_mathematics.md](epsilon_mathematics.md), Section 8).

From the benchmark's L2 and L1 (pooled; non-ODAS L1 omitted, their L2 is not
reproducible):

| Dataset | L2 -> L4 before | L2 -> L4 reference convention | L1 -> L4 before | L1 -> L4 reference convention |
|---------|-----------|-----------|-----------|-----------|
| Faroe Bank Channel | +0.003 / 0.014 / 100% | +0.006 / 0.007 / 100% | +0.003 / 0.014 | +0.006 / 0.007 |
| Haro Strait | +0.016 / 0.026 / 98.4% | +0.019 / 0.025 / 98.4% | +0.016 / 0.027 / 98.4% | +0.020 / 0.031 / 98.4% |
| Haro Strait, constant speed | +0.007 / 0.047 / 95.3% | +0.018 / 0.029 / 100% | +0.009 / 0.047 / 96.9% | +0.019 / 0.028 / 100% |
| Minas Passage | +0.022 / 0.023 / 100% | +0.037 / 0.038 / 100% | +0.021 / 0.026 | +0.037 / 0.040 |
| Baltic Sea | -0.016 / 0.070 / 100% | -0.008 / 0.069 / 100% | | |
| Rockall Trough | -0.008 / 0.037 | -0.019 / 0.040 | | |

Minas Passage moves away from the reference from L2 (+0.022 to +0.037): its
bias at L3 -> L4 is +0.029, and before the high-pass correction our own
spectra were low in the first bins, which hid part of it. Rockall Trough
declares `HP_cut = 0` and so gets no correction, as its reference has none.

**The L2 -> L3 low bins.** Ours over the reference, cleaned shear spectra,
median over spectra and probes at the first five non-zero bins:

| Dataset (n spectra) | Before | With the high-pass correction |
|---------|-----------|-----------|
| Faroe Bank Channel (684) | 0.640, 0.886, 0.947, 0.970, 0.981 | 1.000, 1.000, 1.000, 1.000, 1.001 |
| Minas Passage (120) | 0.63, 0.89, 0.948, 0.970, 0.982 | 0.984, 1.005, 1.001, 1.001, 1.001 |
| Haro Strait (64; both variants alike) | 0.70, 0.908, 0.97, 0.98, 0.988 | 0.943, 0.982, 1.005, 0.999, 1.001 |

"Before" is `[1 + (HP_cut/f)^2]^-2` at f = 2, 4, 6, 8, 10 times `HP_cut`
(0.640, 0.886, 0.947, 0.970, 0.980): the whole discrepancy was the missing
correction. Haro Strait's reference was made with a 0.4 Hz cutoff whose
first bin sits at 2.5 times the cutoff; its interquartile range at the first
bin is 0.41, at the fourth 0.004. The reference's accelerometer spectra are
corrected too; this package stores none at L3.

### Re-verification at v0.4.0

*These are the numbers of the v0.4.0 estimator (ODAS e/e_10 constant,
method-switch margin 1.6, no high-pass correction); `hp_correction: false`,
`e10_model: odas`, `isr_margin: 1.6`, `isr_log_bias_correction: false`
reproduce it. The per-probe tables further down are of the same estimator.*

The L3 -> L4 comparison below was re-run at the v0.4.0 release commit
(2026-09-10) over all six benchmark variants, 1416 spectra pooled across
probes. Every dataset passes, and the numbers reproduce the per-probe
tables in this document:

| Dataset | Spectra | log10 bias | log10 RMSD | r | Within 0.5 decade |
|---------|---------|-----------|-----------|-----|------------------|
| Faroe Bank Channel (VMP2000) | 684 | +0.009 | 0.012 | 1.000 | 100% |
| Haro Strait (VMP250) | 64 | +0.009 | 0.025 | 0.999 | 100% |
| Haro Strait, constant speed | 64 | +0.007 | 0.023 | 0.999 | 100% |
| Rockall Trough (Epsilometer) | 362 | +0.089 | 0.096 | 0.999 | 100% |
| Baltic Sea (MSS90-L) | 122 | +0.006 | 0.008 | 1.000 | 100% |
| Minas Passage (MR1000) | 120 | +0.031 | 0.031 | 1.000 | 100% |

What this does and does not establish. It measures **agreement with the
ATOMIX reference L4**, which is a community consensus product, not
independent ground truth -- so a bias shared with the reference would not
show up here. It exercises the **epsilon estimation step only** (L3 -> L4),
starting from the benchmark's own cleaned spectra; the L1 -> L2 and
L1 -> L4 tables further down cover the rest of the chain. The two VMP250
entries rest on 64 spectra each, so their third digit is not meaningful.
The Rockall Trough +20% bias is real and has identified causes -- see
Discrepancy Analysis.

A smaller committed fixture (`tests/data/atomix/VMP250_HaroStrait_L3L4.nc`)
keeps a subset of this comparison running in CI as
`tests/test_atomix_l3l4_gate.py`, so a regression in epsilon estimation
fails a pull request without needing the full 375 MB corpus.

## ODAS-Processed Datasets

The VMP2000, VMP250, and Nemo datasets were processed with Rockland
Scientific's ODAS MATLAB Library (v4.5.1) or compatible code. Our
implementation closely mirrors the ODAS algorithm, enabling validation
at every processing level.

### L1 to L2: Section Selection, HP Filtering, Despiking

| Dataset | Probes | Sections | Speed rel RMS | Shear rel RMS | Shear corr | Vib rel RMS |
|---------|--------|----------|---------------|---------------|------------|-------------|
| VMP2000 Faroe Bank | 2 sh, 3 acc | 1/1 | 0.1% | 0.1--0.3% | 1.0000 | 0.0% |
| VMP250 Haro Strait | 2 sh, 2 vib | 1/1 | 0.3% | 0.03--0.2% | 1.0000 | 0.0% |
| VMP250 Haro Strait (cs) | 2 sh, 2 vib | 1/1 | 0.0% | 0.03--0.2% | 1.0000 | 0.0% |
| Nemo Minas Passage | 4 sh, 2 vib | 1/1 | 1.6% | 0.2--0.4% | 1.0000 | 0.0% |

Section detection, speed, shear, and vibration are near-exact for all
ODAS datasets. Vibration has exactly zero difference (no despiking
applied, identical HP filter on identical input).

The VMP250 constant-speed variant uses a declared speed, so speed
difference is exactly zero.

Two implementation details were critical for matching the ODAS reference:

1. **`filtfilt` edge padding**: MATLAB uses `padlen = 3*(nfilt-1)`
   while scipy defaults to `padlen = 3*nfilt`. For a 1st-order
   Butterworth (nfilt=2) this is padlen=3 vs 6. When the section spans
   the entire record (as with Nemo), the mismatch produces ~1% vibration
   error concentrated at the edges. Using the MATLAB padlen eliminates
   this entirely.

2. **HP filter before despike**: The ODAS reference HP-filters before
   despiking, not after. This is evident from the reference L2 data
   containing exactly-constant replacement values within spike regions
   — the signature of despiking an already-HP-filtered signal. Reversing
   the order (despike→HP) causes the filter to spread the constant
   replacement, adding 1--5% shear error.

**Nemo speed (1.6% RMS)**: The Nemo MR1000 is a moored horizontal
profiler with `speed_tau = 60 s`, giving an ODAS-style LP filter cutoff
of `0.68/60 = 0.011 Hz` — 40x lower than the VMP cutoff (0.45 Hz at
tau = 1.5 s). The difference is uniform across the record (not
edge-concentrated), indicating a filter parameter or implementation
difference in how the reference processed horizontal speed rather than
an edge padding issue. The VMP datasets, with their shorter tau, have
negligible filter sensitivity (0.0--0.3% speed RMS).

Residual shear differences (0.03--0.4%) come from minor despike
algorithm differences (spike detection threshold sensitivity, number
of replacement samples).

### L2 to L3: Wavenumber Spectra (Reference L2)

Using reference L2 data as input isolates the spectral estimation stage:

| Dataset | Spectra (comp/ref) | Speed RMS | Raw median ratio | Raw RMS log₁₀ | Clean median ratio | Clean RMS log₁₀ |
|---------|-------------------|-----------|------------------|----------------|---------------------|-----------------|
| VMP2000 Faroe Bank | 342/342 | 0 | 1.0000 | 0.021 | 1.0000 | 0.028 |
| VMP250 Haro Strait | 32/32 | 0 | 1.0000 | 0.027 | 1.0000 | 0.032 |
| VMP250 Haro Strait (cs) | 32/32 | 0 | 1.0000 | 0.027 | 1.0000 | 0.032 |
| Nemo Minas Passage | 30/30 | 0 | 1.0000 | 0.020 | 1.0000 | 0.021 |
| MSS Baltic Sea | 61/61 | 0 | 1.0000 | 0.016 | 1.0000 | 0.091 |
| Epsifish Rockall Trough | 181/181 | 1.7e-4 | 1.27 | 0.47 | 0.39 | 1.40 |

The five files other than Epsifish (the four ODAS-processed ones and the
MSS, which was not processed with ODAS) achieve median ratio 1.0000 (raw and
cleaned) over all bins. That median hid a deficit in the lowest bins, 0.64 at
the first, which was the uncorrected response of the high-pass filter and is
now divided out (see "Re-verification after issue #284" above). The rest of
the RMS residual comes from the discontinuity in the Macoun-Lueck correction
at 150 cpm.

The Epsifish uses a charge amplifier transfer function correction
(`CA_TF` variable) applied to its reference spectra — an
instrument-specific hardware correction that our pipeline does not
implement. The Epsifish team also used MATLAB's `pwelch` rather than
`csd_odas`, giving different spectral conventions.

Two implementation details were critical for matching the reference L3:

1. **Macoun-Lueck spatial response correction**: The shear probe tip
   has finite size (~1 mm) and averages the velocity field spatially,
   attenuating variance at high wavenumbers. The Macoun & Lueck (2004)
   correction `1 + (k/48)² for k ≤ 150 cpm` compensates for this,
   applied to both raw and Goodman-cleaned wavenumber spectra. This
   correction turns a 2.5× integral discrepancy into a 1.0 match.

2. **Non-ODAS parameter reading**: The MSS (fs_fast=1024 Hz, no L3
   group attributes) and Epsifish (fs_fast=320 Hz, Epsifish-style
   attribute names with percentage-based overlap) required flexible
   parameter inference from the NetCDF metadata and reference data
   structure.

### L1 to L3: Full Pipeline Spectra

The L1→L3 comparison exercises the full time-domain (L2) and spectral
(L3) pipeline together. L2 differences (speed, despiking) propagate
into the wavenumber spectra through the f→k conversion and within-window
averaging:

| Dataset | Spectra (comp/ref) | Speed RMS | Raw median ratio | Raw RMS log₁₀ | Clean median ratio | Clean RMS log₁₀ |
|---------|-------------------|-----------|------------------|----------------|---------------------|-----------------|
| VMP2000 Faroe Bank | 343/342 | 1.1e-4 | 1.001 | 0.022 | 1.002 | 0.029 |
| VMP250 Haro Strait | 32/32 | 4.9e-4 | 1.005 | 0.032 | 1.006 | 0.036 |
| VMP250 Haro Strait (cs) | 54/32 | 0 | 1.005 | 0.028 | 1.006 | 0.032 |
| Nemo Minas Passage | 30/30 | 0.025 | 1.001--1.004 | 0.059 | 1.001--1.004 | 0.060 |

All datasets maintain median ratio within 0.6% of the reference. The
RMS is dominated by a single outlier bin (the Macoun-Lueck correction
discontinuity at 150 cpm, contributing Q100 ≈ 1.0 log₁₀ decade).

The VMP2000 minor section boundary difference (343 vs 342 spectra)
comes from our computed L2 section being 282 samples longer than the
reference. The VMP250_cs produces more spectra (54 vs 32) because its
constant-speed mode yields a longer computed section. Both comparisons
use only the first *n_common* spectra.

Nemo L3 RMS (0.059) is 3× higher than the L2→L3 result (0.020) due
to the 1.6% speed uncertainty propagating through the f→k conversion
(k = f/W), but the median ratio remains excellent (1.001--1.004).

### L3 to L4: Epsilon Estimation (Reference L3)

Using reference L3 spectra isolates the epsilon estimation algorithm:

| Dataset | Probes | Median ratio | RMS log10 | Factor 2 | Method agree |
|---------|--------|-------------|-----------|----------|-------------|
| VMP2000 Faroe Bank | 2 | 1.016--1.018 | 0.012 | 100% | 99.7--100% |
| VMP250 Haro Strait | 2 | 1.000 | 0.015--0.031 | 100% | 100% |
| VMP250 Haro Strait (cs) | 2 | 0.997--1.000 | 0.017--0.029 | 100% | 100% |
| Nemo Minas Passage | 4 | 1.072--1.075 | 0.030--0.032 | 100% | 100% |

VMP2000 and VMP250 show excellent agreement with median ratios within
2% and RMS below 0.031 log10 decades.  VMP250_cs achieves 100% method
agreement with the margin of 1.6 this table was made with (and, since
issue #284, with no margin under the eq. 19 e/e_10 model).  Nemo
has a systematic +7% bias (see Discrepancy Analysis below).

### L1 to L4: Full Pipeline Epsilon

The full pipeline propagates L2 differences through L3 spectral
estimation into L4 epsilon:

| Dataset | Probes | Median ratio | RMS log10 | Factor 2 | Method agree |
|---------|--------|-------------|-----------|----------|-------------|
| VMP250 Haro Strait | 2 | 1.022--1.025 | 0.024--0.031 | 100% | 96.9--100% |
| VMP250 Haro Strait (cs) | 2 | 1.023--1.028 | 0.017--0.064 | 96.9--100% | 96.9% |
| Nemo Minas Passage | 4 | 1.041--1.058 | 0.025--0.028 | 100% | 100% |

The VMP2000 L1→L4 run has a minor section boundary difference (343 vs
342 spectra) that prevents per-probe epsilon statistics; the L3→L4
result above confirms algorithm correctness.

All datasets are within 6% of the reference (median ratio 1.02--1.06)
with RMS below 0.064 log10 decades and 100% within factor 2 (except
one borderline VMP250_cs spectrum). The small systematic overestimate
(2--6%) propagates from the L3 spectral estimation residual.


## Non-ODAS Datasets

The MSS (Sea & Sun Technology, processed by IOW) and Epsifish
(Epsilometer, processed by Scripps/MOD) datasets use instrument-specific
processing software for L2 that differs significantly from ODAS. Our
L1→L2 comparison reveals large discrepancies (35--70% shear relative
RMS) driven by proprietary despike algorithms and different HP filter
parameters.

However, the L3→L4 comparison using reference L3 spectra shows these
instruments work well through our epsilon estimation:

| Dataset | Probes | Median ratio | RMS log10 | Factor 2 | Method agree |
|---------|--------|-------------|-----------|----------|-------------|
| MSS Baltic Sea | 2 | 1.008--1.014 | 0.007--0.009 | 100% | 100% |
| Epsifish Rockall Trough | 2 | 1.203--1.226 | 0.092--0.100 | 100% | 99--100% |

The MSS achieves the best L3→L4 agreement of any dataset (RMS 0.007).
The Epsifish +20% bias has identified causes (see Discrepancy Analysis).

These datasets are excluded from L1→L2 validation because their
reference L2 was produced with non-ODAS software whose despike and
filtering algorithms we cannot replicate from the available metadata.

### Epsifish Speed Note

The epsifish L1 speed contains brief dips (1--7 samples at 320 Hz)
below the `speed_cutout = 0.2 m/s` threshold, caused by oscillations
from the drag screen deployment. Applying the ODAS-style speed
smoothing filter (1st-order Butterworth LP at 0.68/tau Hz, tau = 1.5 s)
eliminates this fragmentation and recovers the correct 3 sections. The
epsifish team used a 1 s moving-mean filter on pressure (per their
metadata comment), which gives a marginally better speed match (RMS diff
0.007 vs 0.012 m/s) but both approaches produce identical section
detection.


## Discrepancy Analysis

### VMP2000, VMP250 (ODAS-processed)

These datasets were processed with Rockland Scientific's ODAS MATLAB
Library (v4.5.1) or compatible code. Our implementation closely mirrors
the ODAS algorithm, giving near-exact agreement:

- **VMP2000 Faroe Bank**: RMS 0.011. All variance method. Residual
  ~1.6% bias from minor differences in polynomial spectral-minimum
  detection.
- **VMP250 Haro Strait**: RMS 0.015--0.031. Mixed variance/ISR.
  Method agreement 100% for both variants (L3→L4), with the fitted
  margin of 1.6 then and with no margin since issue #284. From L1 or L2
  one borderline spectrum of the first variant still differs (98.4%).

### Epsifish Rockall Trough (+20% bias)

The Epsifish (Epsilometer) data was processed by the MOD group at
Scripps, not with ODAS. Systematic +20% overestimate (median ratio
1.20--1.23) with two identified causes:

1. **Integration limit (kmax)**: Our polynomial spectral-minimum
   detection finds no minimum above 10 cpm and defaults to K_95
   (median 26 cpm). The reference caps integration at ~16 cpm
   (0.675 x K_95), likely using a noise-floor-aware algorithm. The
   Epsifish spectra show elevated noise above ~16 cpm
   (observed/Nasmyth ratio 1.7--3.0), so our wider integration range
   includes noise variance that inflates epsilon. Using the reference
   kmax reduces the bias to ~5%, confirming kmax as the dominant factor.

2. **Residual noise in integrated spectrum**: Even with matching kmax,
   ~5% overestimate remains from noise contamination within the
   integration range. The reference processing may subtract a noise
   floor estimate before integration.

3. **FOM definition**: The reference uses FOM relative to the Panchev
   spectrum (per L4 attribute `processing_level`), while we use the
   Nasmyth/Lueck spectrum. This affects QC flags but not epsilon
   estimates directly.

The bias is consistent (low scatter, RMS 0.09--0.10) and all spectra
fall within factor 2, indicating a systematic algorithmic difference
rather than random error.

### Nemo MR1000 Minas Passage (+7% bias)

The Nemo (MicroRider-1000) data was processed by Dalhousie University.
All 120 spectra use the ISR method (epsilon 10^-4 to 10^-3 W/kg in
strong tidal currents). Systematic +7% overestimate (median ratio
1.072--1.075) from:

1. **ISR fit range**: The reference uses a narrower ISR range. Our
   computed kmax (median 77--94 cpm) is ~2x the reference (37--45 cpm),
   consistent with the reference using X_ISR = 0.01 while the ODAS
   code has X_ISR = 0.02 (the ODAS `get_diss_odas.m` source shows
   `x_isr = 0.01; x_isr = 2*x_isr; % test pushing this upward`).
   After correcting X_ISR to 0.01, kmax agreement improved to ~3%,
   but ~7% epsilon bias remains.

2. **Residual spectral contamination**: The wider ISR fit range
   (even at X_ISR = 0.01) includes some bins near the transition from
   inertial to dissipation subrange. In the high-energy Minas Passage
   environment, residual vibration noise at these wavenumbers biases
   the ISR fit slightly upward.

3. **EPSI_FINAL aggregation**: With 4 probes, the reference uses
   QC flags (including flag 4 = diss_ratio check) to select probes
   for the geometric mean. The diss_ratio (bit 4) inter-probe
   consistency flag **is** now implemented in the package, so the
   probe-selection capability gap is closed; any residual EPSI_FINAL
   discrepancy should be re-measured against the current code rather
   than attributed to a missing flag (the previously reported median
   ratio 1.41 is historical, pre-implementation).

### X_ISR constant

The non-dimensional ISR upper wavenumber limit X_ISR controls how far
into the spectrum the ISR fitting extends. The ODAS v4.5.1 code
contains:
```matlab
x_isr = 0.01;           % original value
x_isr = 2*x_isr;        % test pushing this upward
```
All six ATOMIX benchmark files (five datasets) were processed with X_ISR = 0.01
(the original value, before the experimental doubling). This was
confirmed by the consistent 2x kmax ratio observed across VMP250 ISR
spectra and Nemo data when using X_ISR = 0.02.

Both `scor160.l4` and `rsi.dissipation` use X_ISR = 0.01 to
match the benchmark processing.

**Transparency note:** `X_ISR = 0.01` was selected to maximize agreement
with these ATOMIX benchmark datasets, which are then used to validate the
pipeline. Its benchmark agreement is therefore partly circular and not an
independent confirmation; an independent check would require a held-out
dataset. `X_ISR = 0.01` also diverges from ODAS v4.5.1's experimental `0.02`.
Rechecked under the eq. 19 model (issue #284): Haro Strait's L3 -> L4 log10
RMSD is 0.042, 0.014, 0.034 and 0.048 at `X_ISR` = 0.0075, 0.01, 0.015 and
0.02, and Minas Passage goes from +0.029 / 0.029 (bias / RMSD) at 0.01 to
+0.055 / 0.075 at 0.02. The minimum is sharp, which identifies the value the
reference was made with; it does not show that 0.01 is the better estimator.
The method-switch margin, which used to share this note, is no longer
fitted to the benchmark (below).

### FOM discrepancy

Our FOM (observed/Nasmyth variance ratio over the fit range) is
systematically higher than the reference FOM across all datasets. This
is expected because:

- The reference may use the Panchev spectrum (Epsifish) or an
  attenuated Nasmyth spectrum convolved with the instrument transfer
  function, giving a different denominator.
- FOM definitions vary between processing tools. The ATOMIX standard
  specifies the general concept but not the exact computation.

FOM differences do not affect epsilon estimates; they only affect QC
flag assignment.

### Method selection threshold

The ISR/variance method switch is `e_1 >= isr_margin * E_ISR_THRESHOLD`,
with E_ISR_THRESHOLD = 1.5 x 10^-5 W/kg and `isr_margin = 1.0`: no margin,
as in Lueck et al. (2024) and ODAS.

Until 2026-12 the margin was 1.6, a value fitted to this benchmark. It was
needed because `e_1` came from ODAS's viscosity-independent constant
(`e_10 sqrt(1 + 1.0774e9 e_10)`), which is eq. 19's `a = 1.25e-9 nu^-3` at
`nu` = 1.05e-6 m^2/s and reads high in colder water, by 1.2 to 1.9 at the
benchmark's viscosities; the reference was made with the eq. 19 form. With
eq. 19 and no margin, the method agrees with the reference in every spectrum
of the five ODAS-processed L3 records (99.4% on Rockall Trough, 2 of 362,
unchanged). With the old constant and no margin it was 89.1% and 84.4% on the
two Haro Strait variants; with eq. 19 and the 1.6 margin, 89.1% and 81.2%.
The margin is therefore not a tuned constant any more; `X_ISR` still is.

## L2 Processing Details

The `scor160.l2.process_l2` function implements:

1. **Speed smoothing**: ODAS-style 1st-order Butterworth LP filter at
   0.68/tau Hz (tau from metadata `speed_tau`, default 1.5 s). NaN
   values in the speed record are linearly interpolated before filtering
   and restored afterward.

2. **Section selection**: Contiguous runs where speed >= `profile_min_W`
   and pressure >= `profile_min_P` for at least `profile_min_duration`
   seconds. Parameters are read from L2 group attributes, falling back
   to global `speed_cutout` then defaults.

3. **HP filtering**: 1st-order Butterworth HP at `HP_cut` Hz, applied
   forwards and backwards (zero phase) on the entire record. NaN values
   are linearly interpolated before filtering and restored afterward,
   preventing propagation to the entire record. Uses MATLAB-compatible
   `padlen = 3*(nfilt-1)` to match ODAS edge behavior.

4. **Despiking**: Within each section, the HP-filtered shear and
   vibration are despiked using the iterative threshold method with
   parameters from the benchmark metadata (`despike_sh`, `despike_A`).
   HP filtering before despiking matches the ODAS order of operations.


## References

- Fer, I., Dengler, M., Holtermann, P., Le Boyer, A. & Lueck, R.
  (2024). ATOMIX benchmark datasets for dissipation rate measurements
  using shear probes. *Scientific Data*, 11, 518.
  [doi:10.1038/s41597-024-03323-y](https://doi.org/10.1038/s41597-024-03323-y)
- Lueck, R. et al. (2024). Best practices recommendations for
  estimating dissipation rates from shear probes. *Front. Mar. Sci.*,
  11, 1334327.
  [doi:10.3389/fmars.2024.1334327](https://doi.org/10.3389/fmars.2024.1334327)
- [GitHub: SCOR-ATOMIX/ShearProbes_BenchmarkDescriptor](https://github.com/SCOR-ATOMIX/ShearProbes_BenchmarkDescriptor)

See also [Bibliography](bibliography.md#benchmark-datasets) for
individual dataset citations.
