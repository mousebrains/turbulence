# Chi Method Comparison

Comparison of chi (thermal variance dissipation rate) estimates from three
methods across 29 VMP .p files (89572 window-probe observations).

> **Historical numbers.** The table and histograms below were generated on
> 2026-03-15 and have not been regenerated. Four things the estimators do
> differently now, each of which moves these ratios by an amount not measured
> here: Method 1 then fitted the chi amplitude by log-space least squares
> (biased low by `exp(psi(d/2) - ln(d/2))`, 7.6% at 13 degrees of freedom) and
> has since 2026-07-12 used the noise-subtracted band integral with a model
> variance correction; the thermal diffusivity was a fixed 1.4e-7 m^2/s and is
> now computed per window; FFT bin 1 was in the band (it is dropped since
> 2026-10-29, `chi.first_bin`); and the noise was subtracted with negative
> differences set to zero over the bins above twice the noise model (since
> issue #284 it is subtracted with its sign over a band the model sets,
> `chi.noise_subtraction`). The method descriptions below are the current
> ones. Do not cite the medians as properties of the current code; rerun
> `scripts/compare_chi_methods.py` for that.

## Methods

| Method | Description | kB source | Chi estimation |
|:-------|:------------|:----------|:---------------|
| **M1** | Dillon & Caldwell 1980 | Fixed from shear-probe epsilon | Noise-subtracted integral over the measured band x model variance correction, kB fixed (when the numbers below were made: a log-space least-squares fit of the amplitude) |
| **M2-Iter** | after Peterson & Fer 2014 (the iteration is this package's) | MLE grid search (iterative) | Noise-subtracted integration + unresolved variance from model |
| **M2-MLE** | Ruddick et al. 2000 | MLE grid search | Variance correction with fitted kB |

## Spectrum Models

| Model | Reference | Rolloff | Constant |
|:------|:----------|:--------|:---------|
| **Batchelor** | Dillon & Caldwell 1980 | Gaussian (erfc) | q = 3.7 |
| **Kraichnan** | Bogucki et al. 1997 | Exponential | q = 5.26 |

## Ratio Statistics

Ratios are computed per-window, per-probe where both values are finite and positive.
"Std (log10)" is the standard deviation of log₁₀(ratio), measuring spread on
a multiplicative scale.

| Ratio | N | Median | Mean | Std | Q5 | Q95 |
|:------|--:|-------:|-----:|----:|---:|----:|
| M1_M2Iter_batchelor | 44786 | 6.515 | 17.806 | 0.417 (log10) | 2.532 | 39.111 |
| M1_M2Iter_kraichnan | 44786 | 9.011 | 30.141 | 0.479 (log10) | 2.580 | 66.351 |
| M1_kr_ba | 44786 | 1.459 | 1.452 | 0.067 (log10) | 1.077 | 1.788 |
| M2_Iter_kr_ba | 44786 | 1.043 | 1.056 | 0.021 (log10) | 1.017 | 1.129 |

## Histograms

### M1 M2Iter batchelor

![M1_M2Iter_batchelor](M1_M2Iter_batchelor.png)
### M1 M2Iter kraichnan

![M1_M2Iter_kraichnan](M1_M2Iter_kraichnan.png)
### M1 kr ba

![M1_kr_ba](M1_kr_ba.png)
### M2 Iter kr ba

![M2_Iter_kr_ba](M2_Iter_kr_ba.png)

## Notes

- **M1 vs M2-Iter**: M1 uses epsilon from shear probes to fix the Batchelor
  wavenumber kB, then takes chi from the noise-subtracted variance in the
  measured band, scaled by a model variance correction (at the time of these
  numbers: a log-space least-squares fit of the amplitude). M2-Iter
  fits both kB and chi from the temperature gradient spectrum alone. When
  shear-derived epsilon is consistent with the thermal spectrum, these should
  agree; large ratios indicate epsilon/chi inconsistency (variable dissipation
  ratio).

- **Kraichnan vs Batchelor**: The Kraichnan model has a slower (exponential)
  rolloff than Batchelor (Gaussian erfc), which better matches DNS results.
  Both are normalized to integrate to χ/(6κ_T), so chi values should be
  similar; differences arise from the spectral shape affecting the fit and
  variance correction.

- FOM (figure of merit) values near 1.0 indicate the fitted model matches the
  observed spectrum well. Values far from 1 suggest shape mismatch (wrong kB)
  or noise contamination.
