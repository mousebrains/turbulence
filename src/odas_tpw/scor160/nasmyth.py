# Mar-2026, Claude and Pat Welch, pat@mousebrains.com
"""Nasmyth universal shear spectrum.

Uses Lueck's improved fit from ODAS v4.5.1, documented in
McMillan et al. (2016), J. Atmos. Oceanic Techno., 33, 817-837.
"""

import warnings

import numpy as np
import numpy.typing as npt

# The e/e_10 model: the ratio of the dissipation rate to the estimate from
# integrating the Nasmyth spectrum to 10 cpm only.  Lueck et al. (2024),
# Front. Mar. Sci. 11:1334327, https://doi.org/10.3389/fmars.2024.1334327,
# eq. 19 and Fig. 6:
#     e/e_10 = sqrt(1 + a e_10) + exp(-b e_10) - 1,
#     a = 1.25e-9 nu^-3,  b = 5.5e-8 nu^-5/2      (nu in m^2/s)
# (the typeset eq. 19 prints both constants as "a"; Fig. 6 labels them).
E10_A = 1.25e-9
E10_B = 5.5e-8
# ODAS's form (get_diss_odas.m:433,549) is e/e_10 = sqrt(1 + LUECK_A e_10)
# with one constant for every viscosity: eq. 19's ``a`` at nu = 1.05e-6
# m^2/s, without the exp term.  Its e_1 over the true value goes roughly as
# (nu/1e-6)^1.5: 0.8 at 28 degC, 2.4 at 0 degC.  Kept for reproducing ODAS
# and products made before 2026-12 (``e10_model="odas"``).
LUECK_A = 1.0774e9
E10_MODELS = ("lueck2024", "odas")
# Non-dimensional wavenumber resolving 95% of the shear variance (ODAS
# get_diss_odas.m:437; "0.12" in Lueck et al. 2024, Sec. 3.4.1).
X_95 = 0.1205


def e10_to_e1(e_10: float, nu: float, model: str = "lueck2024") -> float:
    """First estimate of epsilon, ``e_1``, from the 10 cpm integral ``e_10``.

    ``model="lueck2024"`` is Lueck et al. (2024) eq. 19 with the window's own
    viscosity; ``"odas"`` is the viscosity-independent ODAS form (see
    :data:`LUECK_A`).
    """
    if model == "lueck2024":
        a = E10_A * nu**-3
        b = E10_B * nu**-2.5
        return float(e_10 * (np.sqrt(1 + a * e_10) + np.exp(-b * e_10) - 1))
    if model == "odas":
        return float(e_10 * np.sqrt(1 + LUECK_A * e_10))
    raise ValueError(f"e10_model must be one of {E10_MODELS}, got {model!r}")


def nasmyth(epsilon: float, nu: float, k: npt.ArrayLike) -> np.ndarray:
    """Nasmyth shear spectrum at given wavenumbers.

    Parameters
    ----------
    epsilon : float
        Dissipation rate [W/kg].
    nu : float
        Kinematic viscosity [m²/s].
    k : array_like
        Wavenumber(s) [cpm].

    Returns
    -------
    phi : ndarray
        Shear spectrum [s⁻² cpm⁻¹].
    """
    if nu <= 0:
        raise ValueError(f"Kinematic viscosity must be positive, got nu={nu}")
    k = np.asarray(k, dtype=np.float64)
    if epsilon <= 0:
        warnings.warn(
            f"epsilon={epsilon:.2e} <= 0; Nasmyth spectrum will contain NaN",
            stacklevel=2,
        )
        return np.full_like(k, np.nan)
    ks = (epsilon / nu**3) ** 0.25  # Kolmogorov wavenumber
    x = k / ks
    G2 = _nasmyth_g2(x)
    return epsilon ** (3 / 4) * nu ** (-1 / 4) * G2


def nasmyth_nondim(x: npt.ArrayLike) -> np.ndarray:
    """Non-dimensional Nasmyth spectrum G2(x) where x = k/ks.

    Parameters
    ----------
    x : array_like
        Non-dimensional wavenumber k/ks.

    Returns
    -------
    G2 : ndarray
        Non-dimensional spectrum.
    """
    return _nasmyth_g2(np.asarray(x, dtype=np.float64))


def _nasmyth_g2(x: np.ndarray) -> np.ndarray:
    """Lueck's improved fit to the Nasmyth spectrum.

    G2 = 8.05 * x^(1/3) / (1 + (20.6*x)^3.715)
    """
    return 8.05 * x ** (1 / 3) / (1 + (20.6 * x) ** 3.715)


# ---------------------------------------------------------------------------
# Grid-based fast lookup for G2(x)
# ---------------------------------------------------------------------------


class NasmythGrid:
    """Pre-tabulated Nasmyth G2(x) on a log-spaced grid for fast interpolation.

    The non-dimensional Nasmyth spectrum G2(x) depends only on x = k/ks.
    By tabulating log10(G2) vs log10(x) once, subsequent evaluations reduce
    to ``np.interp`` in log-space -- avoiding repeated power operations.

    Parameters
    ----------
    n : int, optional
        Number of grid points (default 2000).
    x_min : float, optional
        Minimum x value (default 1e-6).
    x_max : float, optional
        Maximum x value (default 1.0).
    """

    def __init__(self, n: int = 2000, x_min: float = 1e-6, x_max: float = 1.0) -> None:
        self._log10_x = np.linspace(np.log10(x_min), np.log10(x_max), n)
        x_grid = 10.0**self._log10_x
        g2_grid = _nasmyth_g2(x_grid)
        self._log10_g2 = np.log10(g2_grid)
        # Cache boundary values for extrapolation fallback
        self._x_min = x_min
        self._x_max = x_max

    def interp_g2(self, x: np.ndarray) -> np.ndarray:
        """Interpolate G2 for arbitrary x values.

        For x inside [x_min, x_max], log-space interpolation is used.
        For x outside that range, G2 is computed directly via ``_nasmyth_g2``.

        Parameters
        ----------
        x : ndarray
            Non-dimensional wavenumber(s) k/ks.

        Returns
        -------
        G2 : ndarray
            Non-dimensional spectrum values.
        """
        # Hot caller pattern (1-D float64 ndarray): skip ``np.asarray`` /
        # ``np.atleast_1d`` / ``.item()``-on-scalar; and use ``np.where``
        # to fold the two-mask split into one allocation.  Math identical.
        if isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype == np.float64:
            in_range_mask = (x >= self._x_min) & (x <= self._x_max)
            # Compute the in-range branch on the entire array (interp clips
            # to the lookup table's edges for OOR x; the multiplication by
            # 10**log10_g2 still produces a number).  Then overwrite OOR
            # cells with the direct-formula result.  This avoids the cost
            # of constructing a boolean-indexed sub-array for the in-range
            # case (which dominates when nearly all values are in range).
            # log10 runs on the whole array (incl. out-of-range x<=0, e.g. a k=0
            # DC bin); those cells are overwritten below, so silence the
            # divide-by-zero / invalid warnings they would otherwise emit.
            with np.errstate(divide="ignore", invalid="ignore"):
                log10_g2 = np.interp(np.log10(x), self._log10_x, self._log10_g2)
            result = 10.0**log10_g2
            if not in_range_mask.all():
                result[~in_range_mask] = _nasmyth_g2(x[~in_range_mask])
            return result

        x = np.asarray(x, dtype=np.float64)
        scalar = x.ndim == 0
        x = np.atleast_1d(x)

        result = np.empty_like(x)

        in_range = (x >= self._x_min) & (x <= self._x_max)
        out_range = ~in_range

        if np.any(in_range):
            log10_x_query = np.log10(x[in_range])
            log10_g2 = np.interp(log10_x_query, self._log10_x, self._log10_g2)
            result[in_range] = 10.0**log10_g2

        if np.any(out_range):
            result[out_range] = _nasmyth_g2(x[out_range])

        return result.item() if scalar else result


# Module-level singleton, lazily initialized on first call to nasmyth_grid().
_grid: NasmythGrid | None = None


def _get_grid() -> NasmythGrid:
    """Return the module-level NasmythGrid, creating it on first access."""
    global _grid
    if _grid is None:
        _grid = NasmythGrid()
    return _grid


def nasmyth_grid(epsilon: float, nu: float, k: npt.ArrayLike) -> np.ndarray:
    """Nasmyth shear spectrum using pre-tabulated G2 interpolation.

    Drop-in replacement for :func:`nasmyth` that avoids repeated power
    operations by interpolating on a pre-computed log-spaced grid of the
    non-dimensional spectrum G2(x).

    Parameters
    ----------
    epsilon : float
        Dissipation rate [W/kg].
    nu : float
        Kinematic viscosity [m²/s].
    k : array_like
        Wavenumber(s) [cpm].

    Returns
    -------
    phi : ndarray
        Shear spectrum [s⁻² cpm⁻¹].
    """
    if nu <= 0:
        raise ValueError(f"Kinematic viscosity must be positive, got nu={nu}")
    k = np.asarray(k, dtype=np.float64)
    if epsilon <= 0:
        warnings.warn(
            f"epsilon={epsilon:.2e} <= 0; Nasmyth spectrum will contain NaN",
            stacklevel=2,
        )
        return np.full_like(k, np.nan)
    ks = (epsilon / nu**3) ** 0.25  # Kolmogorov wavenumber
    x = k / ks
    G2 = _get_grid().interp_g2(x)
    return epsilon ** (3 / 4) * nu ** (-1 / 4) * G2
