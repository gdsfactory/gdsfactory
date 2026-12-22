"""tapers.taper_hecken: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from functools import lru_cache

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions.layers import get_layer

__all__ = ["taper_hecken"]

_EPS0 = 8.854e-12
_MU0 = 4 * math.pi * 1e-7


def _microstrip_Z(
    wire_width: float, dielectric_thickness: float, eps_r: float
) -> tuple[float, float]:
    """The impedance and effective dielectric constant of a microstrip:
    gdsfactory9's Hammerstad–Jensen model."""
    u = wire_width / dielectric_thickness
    u4 = u**4
    two_pi = 2 * math.pi
    eta = 376.73
    a = (
        1
        + math.log((u4 + (u / 52) ** 2) / (u4 + 0.432)) / 49
        + math.log(1 + (u / 18.1) ** 3) / 18.7
    )
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3)) ** 0.053
    F = 6 + (two_pi - 6) * math.exp(-((30.666 / u) ** 0.7528))
    eps_eff = 0.5 * (eps_r + 1) + 0.5 * (eps_r - 1) * (1 + 10 / u) ** (-a * b)
    Z = (
        eta
        / two_pi
        * math.log(F / u + math.sqrt(1 + (2 / u) ** 2))
        / math.sqrt(eps_eff)
    )
    return Z, eps_eff


@lru_cache(maxsize=4096)
def _microstrip_Z_with_Lk(
    wire_width: float, dielectric_thickness: float, eps_r: float, Lk_per_sq: float
) -> float:
    """The microstrip impedance with kinetic inductance added."""
    Z, eps_eff = _microstrip_Z(wire_width, dielectric_thickness, eps_r)
    root = math.sqrt(eps_eff * _EPS0 * _MU0)
    L_m = root * Z
    C_m = root / Z
    return math.sqrt((L_m + Lk_per_sq / wire_width) / C_m)


def _microstrip_v_with_Lk(
    wire_width: float, dielectric_thickness: float, eps_r: float, Lk_per_sq: float
) -> float:
    """The propagation velocity in a microstrip with kinetic inductance."""
    Z, eps_eff = _microstrip_Z(wire_width, dielectric_thickness, eps_r)
    root = math.sqrt(eps_eff * _EPS0 * _MU0)
    L_m = root * Z
    C_m = root / Z
    return 1 / math.sqrt((L_m + Lk_per_sq / wire_width) * C_m)


def _find_microstrip_wire_width(
    Z_target: float, dielectric_thickness: float, eps_r: float, Lk_per_sq: float
) -> float:
    """The wire width whose microstrip impedance is `Z_target`: gdsfactory9
    minimizes the squared error with scipy's Nelder–Mead."""

    def error(wire_width: np.ndarray) -> float:
        w = float(wire_width[0])
        return (
            _microstrip_Z_with_Lk(w, dielectric_thickness, eps_r, Lk_per_sq) - Z_target
        ) ** 2

    width, _ = _numerics.nelder_mead(error, dielectric_thickness)
    return float(width[0])


@lru_cache(maxsize=256)
def _G(xi: float, B: float) -> float:
    """The Hecken taper's `G` function: `B/sinh(B) · ∫_0^xi I0(B√(1-t²)) dt`,
    integrating with Gauss–Legendre instead of scipy's `quad`."""
    if xi < 0:
        # G is odd, and the taper's xi grid is symmetric.
        return -_G(-xi, B)
    integrand = lambda t: _numerics.bessel_i0(B * np.sqrt(1 - np.asarray(t) ** 2))
    return float(B / math.sinh(B) * _numerics.quad(integrand, 0, xi))


def _G_values(xis: np.ndarray, B: float) -> np.ndarray:
    """`_G` at every `xi` in `xis`, evaluating all Gauss–Legendre nodes in one
    array instead of one quadrature per point."""
    xis = np.asarray(xis, dtype=float)
    nodes, weights = _numerics.gauss_legendre(64)
    middle = 0.5 * np.abs(xis)
    half = 0.5 * np.abs(xis)
    t = middle[:, None] + half[:, None] * nodes[None, :]
    x = B * np.sqrt(1 - t**2)
    quarter_square = (x / 2) ** 2
    term = np.ones_like(quarter_square)
    total = np.ones_like(quarter_square)
    active = np.ones(quarter_square.shape[0], dtype=bool)
    for k in range(1, 80):
        term = term * quarter_square / (k * k)
        total = total + np.where(active[:, None], term, 0.0)
        converged = (np.abs(term) <= 1e-18 * np.abs(total)).all(axis=1)
        active &= ~converged
        if not active.any():
            break
    result = B / math.sinh(B) * (half * np.sum(weights[None, :] * total, axis=1))
    return np.where(xis < 0, -result, result)


def taper_hecken(
    length: float = 200,
    B: float = 4.0091,
    dielectric_thickness: float = 0.25,
    eps_r: float = 2,
    Lk_per_sq: float = 250e-12,
    Z1: float | None = 50,
    Z2: float | None = 100,
    width1: float | None = 0.0,
    width2: float | None = 0.0,
    num_pts: int = 100,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Creates a Hecken-tapered microstrip.

    Args:
        length: Length of the microstrip.
        B: Controls the intensity of the taper.
        dielectric_thickness: Thickness of the substrate.
        eps_r: Dielectric constant of the substrate.
        Lk_per_sq: Kinetic inductance per square of the microstrip.
        Z1: Impedance of the left side region of the microstrip.
        Z2: Impedance of the right side region of the microstrip.
        width1: Width of the left side of the microstrip.
        width2: Width of the right side of the microstrip.
        num_pts: Number of points comprising the curve of the entire microstrip.
        layer: Specific layer(s) to put polygon geometry on.

    Returns:
        Component containing a Hecken-tapered microstrip.

    Notes:
        A Hecken-tapered microstrip matching `Z1` to `Z2` over `length`; the
        width profile follows the Hecken impedance taper, corrected for the
        microstrip's varying velocity. `width1`/`width2` fix the ends' widths
        instead of their impedances.
    """
    if width1:
        Z1 = _microstrip_Z_with_Lk(
            width1 * 1e-6, dielectric_thickness * 1e-6, eps_r, Lk_per_sq
        )
    if width2:
        Z2 = _microstrip_Z_with_Lk(
            width2 * 1e-6, dielectric_thickness * 1e-6, eps_r, Lk_per_sq
        )
    if Z1 is None or Z2 is None:
        raise ValueError("Z1 and Z2 must be specified")
    xi_list = np.linspace(-1, 1, num_pts)
    g_values = _G_values(xi_list, B)
    Z = [
        math.exp(0.5 * math.log(Z1 * Z2) + 0.5 * math.log(Z2 / Z1) * g)
        for g in g_values
    ]
    widths = np.array(
        [
            _find_microstrip_wire_width(
                z, dielectric_thickness * 1e-6, eps_r, Lk_per_sq
            )
            * 1e6
            for z in Z
        ]
    )
    x = xi_list / 2 * length
    v = np.array(
        [
            _microstrip_v_with_Lk(
                w * 1e-6, dielectric_thickness * 1e-6, eps_r, Lk_per_sq
            )
            for w in widths
        ]
    )
    x_compensated = np.cumsum(np.diff(x) * v[:-1])
    x = np.hstack([0, x_compensated]) / max(x_compensated) * length

    lay = get_layer(layer)
    c = gf.Component("taper_hecken")
    c.add_polygon(
        np.column_stack(
            (
                np.concatenate([x, x[::-1]]),
                np.concatenate([widths / 2, -widths[::-1] / 2]),
            )
        ),
        lay,
    )
    c.add_port("o1", 0, 0, 180, gf.rect(lay, round(widths[0] / 0.002) * 0.002))
    c.add_port("o2", length, 0, 0, gf.rect(lay, round(widths[-1] / 0.002) * 0.002))
    c.info["num_squares"] = float(np.sum(np.diff(x) / widths[:-1]))
    c.info["width1"] = float(widths[0])
    c.info["width2"] = float(widths[-1])
    c.info["Z1"] = float(Z[0])
    c.info["Z2"] = float(Z[-1])
    time_length = float(np.sum(np.diff(x * 1e-6) / v[:-1]))
    c.info["time_length"] = time_length
    c.info["f_cutoff"] = 1 / (2 * time_length)
    c.info["length"] = float(length)
    return c
