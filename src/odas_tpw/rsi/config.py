# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""YAML configuration file support for rsi-tpw.

Provides loading, validation, three-way merge (defaults <- config <- CLI),
deterministic hashing, and sequential output directory management.

All config management logic lives in :mod:`odas_tpw.config_base.ConfigManager`;
this module defines rsi-specific DEFAULTS, instantiates the manager, and
re-exports the methods as module-level functions for backward compatibility.
"""

from pathlib import Path

from odas_tpw.config_base import ConfigManager, _normalize_value  # noqa: F401

# ---------------------------------------------------------------------------
# Canonical defaults — one dict per processing section
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, dict] = {
    "profiles": {
        "P_min": 0.5,
        "W_min": None,  # null = auto: 0.3 free-fall, 0.05 glide/horizontal
        "direction": "auto",
        "vehicle": None,
        "min_duration": 7.0,
    },
    "epsilon": {
        "fft_length": 1024,
        "diss_length": None,
        "overlap": None,
        "speed": None,
        "speed_method": None,  # null = pressure |dP/dt|; em | flight
        "aoa_deg": 3.0,
        "direction": "auto",
        "vehicle": None,
        "W_min": None,  # null = auto: 0.3 free-fall, 0.05 glide/horizontal
        "goodman": True,
        "f_AA": 98.0,
        "f_limit": None,
        "fit_order": 3,
        "despike_thresh": 8,
        "despike_smooth": 0.5,
        # Shear despike removal half-width [s]. At the 0.04 default the key is
        # dropped from the canonical view, so every existing epsilon hash is
        # unchanged; any other value re-versions the output.
        "despike_half_width": 0.04,
        # Subtract shear interference locked to the .p data record
        # (rsi.record_locked). Dropped from the canonical view while false.
        "record_locked_shear": False,
        # Estimator conventions (issue #284). In the hash at every value: the
        # defaults changed the numbers. hp_correction false, e10_model odas,
        # isr_margin 1.6, isr_log_bias_correction false = before 2026-12.
        "hp_correction": True,
        "e10_model": "lueck2024",
        "isr_margin": 1.0,
        "isr_log_bias_correction": True,
        "salinity": None,
        "temperature": "auto",
        "conductivity": "auto",
    },
    "chi": {
        "fft_length": 1024,
        "diss_length": None,
        "overlap": None,
        "speed": None,
        "speed_method": None,  # null = pressure |dP/dt|; em | flight
        "aoa_deg": 3.0,
        "direction": "auto",
        "vehicle": None,
        "W_min": None,  # null = auto: 0.3 free-fall, 0.05 glide/horizontal
        "fp07_model": "single_pole",
        "goodman": True,
        "f_AA": 98.0,
        "fit_method": "iterative",
        "spectrum_model": "kraichnan",
        # Lowest FFT bin chi uses, DC = bin 0 (chi.chi.FIRST_BIN, issue #191).
        # At 1, the band before the key existed, it is dropped from the
        # canonical view so those hashes are unchanged.
        "first_bin": 2,
        # How the noise model is subtracted in the chi amplitude
        # (chi.chi.NOISE_SUBTRACTION, issue #284). At "clipped", the estimator
        # before the key existed, it is dropped from the canonical view so
        # those hashes are unchanged.
        "noise_subtraction": "signed",
        # The soft spectral QC behind chi_final, K_T and Gamma: its resolution
        # criterion (chi.l4_chi.CHI_QC_CRITERIA; auto = var_resolved for
        # Method 1, k_max_ratio for Method 2) and limits. Read by `rsi-tpw
        # pipeline` only: the `rsi-tpw chi` product is per probe and applies
        # no gate, so the keys are left out of its canonical view (hash and
        # config.yaml) and never reach it.
        "spectral_qc_criterion": "auto",
        "var_resolved_min": 0.5,
        "k_max_ratio_min": 0.5,
        "salinity": None,
        "temperature": "auto",
        "conductivity": "auto",
        # Measured per-bead FP07 corrections (fp07-pair fit). The CLI hashes
        # their CONTENT digests here; unset, the key is dropped from the
        # canonical view so every existing chi hash is unchanged.
        "fp07_response": None,
        # A bead's slow response path, {bead: {beta, tau_s_ms, first, last}}
        # (chi.fp07_slow, issue #252). Hashed with spans as epoch seconds;
        # unset, dropped from the canonical view like fp07_response.
        "fp07_slow_response": None,
    },
    # Background stratification and the mixing coefficients of `rsi-tpw
    # pipeline` (the only command that computes them). Its own section, so no
    # epsilon or chi output-directory hash depends on it.
    "stratification": {
        # What the temperature sort orders: "noise" (a key averaged to the
        # sensor's noise-limited resolution) or "sample" (the raw samples, as
        # before 2026-12). processing.mixing.SORT_RESOLUTIONS.
        "sort_resolution": "noise",
        # K_T/Gamma need |dTdz| >= this x dTdz_se, Gamma/K_rho N2 >= this x
        # N2_se; 0 = no gate (as before 2026-12).
        "significance": 3.0,
    },
}

# chi keys whose unset (None) value is left out of the canonical view, so the
# hash of every chi run from before the key existed is unchanged.
_CHI_DROP_WHEN_UNSET = ("fp07_response", "fp07_slow_response")

# [chi] keys only `rsi-tpw pipeline` reads (the soft-QC gate of chi_final). The
# `rsi-tpw chi` product applies no gate, so they are never part of its hash,
# its config.yaml or its keyword arguments.
CHI_PIPELINE_ONLY_KEYS = ("spectral_qc_criterion", "var_resolved_min", "k_max_ratio_min")


class _RsiConfigManager(ConfigManager):
    def _section_view_postprocess(self, section: str, mapping: dict) -> dict:
        if section == "chi":
            return {
                k: v for k, v in mapping.items()
                if not (k in _CHI_DROP_WHEN_UNSET and v is None)
                and k not in CHI_PIPELINE_ONLY_KEYS
            }
        if section == "epsilon":
            # At the values that reproduce the code from before each key
            # existed, the key is left out, so those hashes are unchanged.
            inert = {"despike_half_width": 0.04, "record_locked_shear": False}
            return {k: v for k, v in mapping.items() if k not in inert or v != inert[k]}
        return mapping

    def _canonicalize_section(self, section: str, params: dict) -> dict:
        # chi.first_bin = 1 (the band from before the key existed) is left out
        # of the HASH only, so those runs keep their output directory. It stays
        # in the written config.yaml: there its absence would read back as the
        # default, 2, a different band.
        out = super()._canonicalize_section(section, params)
        if section == "chi" and out.get("first_bin") == 1:
            out = {k: v for k, v in out.items() if k != "first_bin"}
        # chi.noise_subtraction = "clipped" is the estimator from before the
        # key existed (issue #284): out of the hash, kept in config.yaml, the same.
        if section == "chi" and out.get("noise_subtraction") == "clipped":
            out = {k: v for k, v in out.items() if k != "noise_subtraction"}
        return out

    def validate_config(self, config: dict) -> None:
        """Unknown sections/keys, plus the epsilon despike/record-locked values.

        Checked at load time so a bad value fails once, before the output
        directory is created, rather than once per file inside the workers.
        """
        super().validate_config(config)
        from odas_tpw.rsi.dissipation import validate_epsilon_options

        validate_epsilon_options(config.get("epsilon") or {})
        chi = config.get("chi") or {}
        first_bin = chi.get("first_bin")
        if first_bin is not None:
            from odas_tpw.chi.chi import check_first_bin_fits, validate_first_bin

            first_bin = validate_first_bin(first_bin, where="[chi] first_bin")
            fft = chi.get("fft_length") or DEFAULTS["chi"]["fft_length"]
            if isinstance(fft, int) and not isinstance(fft, bool) and fft > 0:
                check_first_bin_fits(first_bin, fft // 2 + 1, where="[chi] first_bin")
        strat = config.get("stratification") or {}
        if strat:
            from odas_tpw.rsi.pipeline import resolve_stratification_options

            try:
                resolve_stratification_options(
                    strat.get("sort_resolution"), strat.get("significance")
                )
            except ValueError as exc:
                raise ValueError(f"[stratification] {exc}") from None
        noise_subtraction = chi.get("noise_subtraction")
        if noise_subtraction is not None:
            from odas_tpw.chi.chi import validate_noise_subtraction

            validate_noise_subtraction(noise_subtraction, where="[chi] noise_subtraction")
        from odas_tpw.chi.l4_chi import validate_qc_criterion, validate_qc_minimum

        if chi.get("spectral_qc_criterion") is not None:
            validate_qc_criterion(
                chi["spectral_qc_criterion"], where="[chi] spectral_qc_criterion"
            )
        for key in ("var_resolved_min", "k_max_ratio_min"):
            if chi.get(key) is not None:
                validate_qc_minimum(chi[key], where=f"[chi] {key}")
        slow = (config.get("chi") or {}).get("fp07_slow_response")
        if slow is not None:
            from odas_tpw.chi.fp07_slow import parse_slow_response

            parse_slow_response(slow, where="[chi] fp07_slow_response")


_mgr = _RsiConfigManager(DEFAULTS)

# Re-export manager methods as module-level functions
load_config = _mgr.load_config
validate_config = _mgr.validate_config
merge_config = _mgr.merge_config
canonicalize = _mgr.canonicalize
compute_hash = _mgr.compute_hash
resolve_output_dir = _mgr.resolve_output_dir
write_signature = _mgr.write_signature
write_resolved_config = _mgr.write_resolved_config

# Also keep _VALID_SECTIONS for any direct references
_VALID_SECTIONS = _mgr.valid_sections


# ---------------------------------------------------------------------------
# Template generation
# ---------------------------------------------------------------------------

_TEMPLATE = """\
# rsi-tpw configuration
# Values shown are the defaults. Uncomment and edit to customize.
# CLI flags override values in this file.

profiles:
  P_min: 0.5            # minimum pressure [dbar]
  W_min: null           # minimum fall rate [dbar/s] (null = auto: 0.3
                        # free-fall, 0.05 glide/horizontal)
  direction: auto       # profile direction: auto, up, down, glide, horizontal
  vehicle: null         # vehicle override (null = from .p file)
  min_duration: 7.0     # minimum profile duration [s]

epsilon:
  fft_length: 1024      # FFT segment length [samples]
  diss_length: null     # dissipation window [samples] (null = 4 * fft_length)
  overlap: null         # window overlap [samples] (null = diss_length // 2)
  speed: null           # fixed profiling speed [m/s] (null = speed_method)
  speed_method: null    # through-water speed model: null = pressure |dP/dt|;
                        # em (U_EM flowmeter); flight (|W|/sin(|pitch|-aoa))
  aoa_deg: 3.0          # angle of attack [deg] for speed_method: flight
  direction: auto       # profile direction: auto, up, down, glide, horizontal
  vehicle: null         # vehicle override (null = from .p file)
  W_min: null           # minimum fall rate [dbar/s] (null = auto: 0.3
                        # free-fall, 0.05 glide/horizontal)
  goodman: true         # Goodman coherent noise removal
  f_AA: 98.0            # anti-aliasing filter cutoff [Hz]
  f_limit: null         # upper frequency limit [Hz] (null = 0.9 * f_AA)
  fit_order: 3          # polynomial fit order for Nasmyth integration
  despike_thresh: 8     # despike threshold (rectified-HP / LP-envelope ratio, not MAD)
  despike_smooth: 0.5   # despike envelope low-pass cutoff [Hz]
  despike_half_width: 0.04  # despike removal half-width [s]: blanks half of it
                        # before each spike and all of it after (0.04 = ~60 ms
                        # per spike, 0.01 = ~14 ms); in (0, 0.5]
  record_locked_shear: false  # subtract shear interference that sits at fixed
                        # positions in every .p data record (an electrical
                        # pulse the despiker misses below its threshold);
                        # corrects only samples where the per-profile record
                        # mean is significant. Needs a .p file or a profile
                        # NetCDF from rsi-tpw prof
  hp_correction: true   # divide the shear spectra by the response of the
                        # shear high-pass (Lueck et al. 2024, Sec. 3.3.3);
                        # false = before 2026-12, and ODAS
  e10_model: lueck2024  # first estimate e_1: lueck2024 = Lueck et al. 2024
                        # eq. 19 with each window's viscosity; odas = one
                        # constant for every viscosity (before 2026-12)
  isr_margin: 1.0       # e_1 >= isr_margin * 1.5e-5 W/kg selects the
                        # inertial-subrange fit (1.6 before 2026-12)
  isr_log_bias_correction: true  # remove the log bias of the inertial-subrange
                        # fit, exp(1.5 (psi(d/2) - ln(d/2))) for d = dof_spec
                        # (0.85 at 9.5); false = ODAS and the ATOMIX reference
  salinity: null        # PSU value, or "measured" (JAC/selected C+T) (null = 35, fixed S)
  temperature: auto     # reference temperature for viscosity: auto = first
                        # plausible of T1..Tn, T, JAC_T; a channel name (QC
                        # failure warns but proceeds); or a number = constant
                        # reference temperature [degC]
  conductivity: auto    # conductivity channel for salinity "measured"
                        # (auto = JAC_C when present)

chi:
  fft_length: 1024      # FFT segment length [samples]
  diss_length: null     # dissipation window [samples] (null = 4 * fft_length)
  overlap: null         # window overlap [samples] (null = diss_length // 2)
  speed: null           # fixed profiling speed [m/s] (null = speed_method)
  speed_method: null    # through-water speed model: null = pressure |dP/dt|;
                        # em (U_EM flowmeter); flight (|W|/sin(|pitch|-aoa))
  aoa_deg: 3.0          # angle of attack [deg] for speed_method: flight
  direction: auto       # profile direction: auto, up, down, glide, horizontal
  vehicle: null         # vehicle override (null = from .p file)
  W_min: null           # minimum fall rate [dbar/s] (null = auto: 0.3
                        # free-fall, 0.05 glide/horizontal)
  fp07_model: single_pole  # FP07 transfer function: single_pole or double_pole
  goodman: true         # Goodman coherent noise removal
  f_AA: 98.0            # anti-aliasing filter cutoff [Hz]
  fit_method: iterative # Method 2 fitting: iterative or mle
  spectrum_model: kraichnan  # theoretical spectrum: batchelor or kraichnan
  first_bin: 2          # lowest FFT bin chi uses (DC = 0). The per-segment
                        # linear detrend leaves bin 1 ~30% low on a red
                        # spectrum (issue #191); 1 reproduces a product
                        # made before bin 1 was dropped
  noise_subtraction: signed  # chi amplitude: signed = noise subtracted with
                        # its sign over a band the model sets; clipped =
                        # negative differences zeroed over the bins above 2x
                        # noise, which reads high near the noise floor
                        # (issue #284) and reproduces a product made
                        # before the change
  spectral_qc_criterion: auto  # rsi-tpw pipeline only: the resolution
                        # statistic chi_final's probe selection uses beside
                        # the fom band. auto = var_resolved under Method 1
                        # (kB from epsilon), k_max_ratio under Method 2;
                        # k_max_ratio reproduces a Method 1 product made
                        # before 2026-12
  var_resolved_min: 0.5 # var_resolved criterion (0.3 = the looser option)
  k_max_ratio_min: 0.5  # k_max_ratio criterion (1.0 = the stricter option)
  salinity: null        # PSU value, or "measured" (JAC/selected C+T) (null = 35, fixed S)
  temperature: auto     # reference temperature for viscosity/kappa_T: auto =
                        # first plausible of T1..Tn, T, JAC_T; a channel name
                        # (QC failure warns but proceeds); or a number =
                        # constant reference temperature [degC]
  conductivity: auto    # conductivity channel for salinity "measured"
                        # (auto = JAC_C when present)
  fp07_response: null   # per-bead FP07 corrections from `fp07-pair fit` (a
                        # list of files; rsi-tpw chi only -- pipeline refuses
                        # it). See docs/fp07pair/runbook.md
  fp07_slow_response: null  # a bead's slow response path divided out of its
                        # spectra, keyed by bead serial with a mandatory UTC
                        # span (rsi-tpw chi only; never with fp07_response):
                        #   T2005: {beta: 0.124, tau_s_ms: 110,
                        #           first: "2021-06-29T18:00:00Z",
                        #           last: "2022-06-20T08:30:00Z"}
                        # Calibrated temperature only. See chi/fp07_slow.py

stratification:         # rsi-tpw pipeline only: background N2/dTdz and K_T/Gamma/K_rho
  sort_resolution: noise  # what the temperature sort orders: noise = a key
                        # box-car averaged to the sensor's noise-limited
                        # vertical resolution, so sensor noise is not sorted
                        # into a gradient; sample = the raw samples (products
                        # made before 2026-12)
  significance: 3.0     # K_T and Gamma are NaN where |dTdz| < this x dTdz_se,
                        # Gamma and K_rho where N2 < this x N2_se; 0 = no gate
                        # (products made before 2026-12). Near the threshold
                        # the surviving values are biased low: see
                        # docs/mixing_efficiency.md
"""


def generate_template(path: str | Path) -> Path:
    """Write a fully-commented template configuration file."""
    path = Path(path)
    # encoding is explicit: the default is the platform codepage, so on
    # Windows a non-ASCII character (the template has an em dash) is written
    # as cp1252 and load_config, which reads utf-8, then raises
    # UnicodeDecodeError on a file we just generated.
    path.write_text(_TEMPLATE, encoding="utf-8")
    return path
