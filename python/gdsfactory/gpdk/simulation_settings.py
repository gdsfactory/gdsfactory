"""gdsfactory10's mirror of gdsfactory9's ``gpdk/simulation_settings.py``.

Plain data (wavelengths and refractive indices) plus an interpolation. gdsfactory10
has no scipy, so ``np.interp`` replaces
``scipy.interpolate.interp1d``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray


from gdsfactory._migration import mirrors
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gdsfactory._gdsf import Material

__all__ = [
    "SIMULATION_SETTINGS_LUMERICAL_FDTD",
    "SimulationSettingsLumericalFdtd",
    "material_name_to_lumerical_default",
    "materials_index",
    "refractive_indices_nitride",
    "refractive_indices_oxide",
    "refractive_indices_silicon",
    "si",
    "sin",
    "sio2",
    "wavelengths",
]

material_name_to_lumerical_default = {
    "si": "Si (Silicon) - Palik",
    "sio2": "SiO2 (Glass) - Palik",
    "sin": "Si3N4 (Silicon Nitride) - Phillip",
}
"""gdsfactory's default material-to-Lumerical names."""


@dataclass
class SimulationSettingsLumericalFdtd:
    """Lumerical FDTD simulation settings, as gdsfactory9's."""

    background_material: str = "sio2"
    port_margin: float = 1.5
    port_extension: float = 5.0
    mesh_accuracy: int = 2
    wavelength_start: float = 1.2
    wavelength_stop: float = 1.6
    wavelength_points: int = 500
    simulation_time: float = 10e-12
    simulation_temperature: float = 300
    frequency_dependent_profile: bool = True
    field_profile_samples: int = 15
    distance_monitors_to_pml: float = 0.5
    material_name_to_lumerical: dict[str, str] = field(
        default_factory=lambda: dict(material_name_to_lumerical_default)
    )


SIMULATION_SETTINGS_LUMERICAL_FDTD = SimulationSettingsLumericalFdtd()
"""The default Lumerical FDTD settings, as gdsfactory's."""

wavelengths = [
    0.600,
    0.700,
    0.800,
    0.900,
    1.0,
    1.1,
    1.2,
    1.3,
    1.4,
    1.5,
    1.6,
    1.7,
    1.8,
    1.9,
    2.0,
]
"""The reference wavelengths (um), as gdsfactory's."""

refractive_indices_silicon = [
    3.90700641,
    3.75348253,
    3.66385374,
    3.6063478,
    3.56700863,
    3.53880654,
    3.5178488,
    3.50182331,
    3.48928031,
    3.47927041,
    3.47114944,
    3.46446703,
    3.45890031,
    3.45421262,
    3.45022722,
]
"""Silicon's refractive index at `wavelengths`."""

refractive_indices_nitride = [
    2.04088838,
    2.0261673,
    2.01736617,
    2.01164108,
    2.00769004,
    2.00484054,
    2.00271388,
    2.00108253,
    1.99980257,
    1.99877915,
    1.99794759,
    1.99726249,
    1.99669118,
    1.99620968,
    1.99580002,
]
"""Nitride's refractive index at `wavelengths`."""

refractive_indices_oxide = [
    1.4677275,
    1.46456204,
    1.46253104,
    1.46114913,
    1.46016586,
    1.45944112,
    1.45889147,
    1.45846465,
    1.45812656,
    1.45785418,
    1.45763151,
    1.45744713,
    1.45729274,
    1.45716216,
    1.45705073,
]
"""Oxide's refractive index at `wavelengths`."""


def _interpolate_material(
    wav: npt.NDArray[np.float64],
    wavelengths: list[float],
    refractive_index: list[float],
) -> npt.NDArray[np.float64]:
    """The refractive index interpolated at `wav`, linearly.

    gdsfactory9 uses ``scipy.interpolate.interp1d``; gdsfactory10 uses ``np.interp``
    and raises the same ``ValueError`` outside the tabulated range (``np.interp``
    alone would clamp).
    """
    wav = np.asarray(wav, dtype=float)
    lo, hi = min(wavelengths), max(wavelengths)
    if wav.size and float(wav.min()) < lo:
        msg = (
            f"A value ({float(wav.min())}) in x_new is below the interpolation "
            f"range's minimum value ({lo})."
        )
        raise ValueError(msg)
    if wav.size and float(wav.max()) > hi:
        msg = (
            f"A value ({float(wav.max())}) in x_new is above the interpolation "
            f"range's maximum value ({hi})."
        )
        raise ValueError(msg)
    order = np.argsort(wavelengths)
    xs = np.asarray(wavelengths, dtype=float)[order]
    ys = np.asarray(refractive_index, dtype=float)[order]
    return np.asarray(np.interp(wav, xs, ys))


@mirrors("gdsfactory.gpdk.simulation_settings.si")
def si(
    wav: NDArray[np.float64],
    wavelengths: list[float] = wavelengths,
    refractive_index: list[float] = refractive_indices_silicon,
) -> npt.NDArray[np.float64]:
    """Silicon's refractive index at `wav` (um), interpolated.

    Raises ``ValueError`` when `wav` falls outside `wavelengths`, as gdsfactory9's.

    Args:
        wav: wavelength (um) to interpolate.
        wavelengths: tabulated wavelengths (um); defaults to `wavelengths`.
        refractive_index: refractive index at each of `wavelengths`; defaults to
            `refractive_indices_silicon`.

    Returns:
        Result of type `npt.NDArray[np.float64]`.
    """
    return _interpolate_material(np.asarray(wav), wavelengths, refractive_index)


@mirrors("gdsfactory.gpdk.simulation_settings.sio2")
def sio2(
    wav: NDArray[np.float64],
    wavelengths: list[float] = wavelengths,
    refractive_index: list[float] = refractive_indices_oxide,
) -> npt.NDArray[np.float64]:
    """Oxide's refractive index at `wav` (um), interpolated.

    Raises ``ValueError`` when `wav` falls outside `wavelengths`, as gdsfactory9's.

    Args:
        wav: wavelength (um) to interpolate.
        wavelengths: tabulated wavelengths (um); defaults to `wavelengths`.
        refractive_index: refractive index at each of `wavelengths`; defaults to
            `refractive_indices_oxide`.

    Returns:
        Result of type `npt.NDArray[np.float64]`.
    """
    return _interpolate_material(np.asarray(wav), wavelengths, refractive_index)


@mirrors("gdsfactory.gpdk.simulation_settings.sin")
def sin(
    wav: NDArray[np.float64],
    wavelengths: list[float] = wavelengths,
    refractive_index: list[float] = refractive_indices_nitride,
) -> npt.NDArray[np.float64]:
    """Nitride's refractive index at `wav` (um), interpolated.

    Raises ``ValueError`` when `wav` falls outside `wavelengths`, as gdsfactory9's.

    Args:
        wav: wavelength (um) to interpolate.
        wavelengths: tabulated wavelengths (um); defaults to `wavelengths`.
        refractive_index: refractive index at each of `wavelengths`; defaults to
            `refractive_indices_nitride`.

    Returns:
        Result of type `npt.NDArray[np.float64]`.
    """
    return _interpolate_material(np.asarray(wav), wavelengths, refractive_index)


materials_index = {
    "si": Material("si", wavelengths, refractive_indices_silicon),
    "sio2": Material("sio2", wavelengths, refractive_indices_oxide),
    "sin": Material("sin", wavelengths, refractive_indices_nitride),
}
"""A material name to its refractive-index **data**, as gdsfactory's
(`gdsfactory._gdsf.Material`)."""
