"""Group-delay (time-of-flight) metadata and checks for photonic layouts.

Layout geometry alone does not say how long light takes to traverse a
structure, nor how that delay varies with wavelength.  Two paths with the
same drawn length can arrive at different times, and a reflector whose
penetration depth walks with wavelength distorts reflected pulses even
when its reflectance is flat.

This module adds the missing time dimension as plain, serializable
metadata plus a check, without depending on any solver:

- :func:`group_delay_from_phase` differentiates a simulated/measured
  phase spectrum, ``tau = -d(phi)/d(omega)``.
- :func:`group_delay_metadata` records delay, vacuum transit time, the
  residual over vacuum, and the dimensionless residual coefficient
  ``kappa_t = tau / (L / c) - 1`` for a structure of length ``L``.
  ``kappa_t`` lets a delay measured/simulated on one structure predict
  the band-averaged delay of a scaled copy: ``tau = (1 + kappa_t) L / c``,
  assuming the delay per unit length (equivalently the group index) stays
  constant.  Scaling geometry and wavelength together in a dispersive
  material can change the group index, so reusing ``kappa_t`` across such
  a scaling can give the wrong delay.
- :func:`check_group_delay` flags delay variation (RMS deviation and
  percentile spread) above a tolerance, for use in design checks next
  to the existing grid/DRC-style assertions.
- :func:`phase_compensation_rad` gives the pre-compensation phase that
  cancels the systematic delay at a frequency offset, e.g. when
  programming phase shifters in an interferometer mesh.

All delays are in femtoseconds, lengths in micrometres and wavelengths
in micrometres, matching gdsfactory conventions.  Values are only as
good as the phase spectrum or group index supplied; nothing here
validates a design for fabrication.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "C_UM_PER_FS",
    "GroupDelayCheck",
    "check_group_delay",
    "group_delay_from_phase",
    "group_delay_metadata",
    "phase_compensation_rad",
]

#: Speed of light in vacuum, um/fs.
C_UM_PER_FS = 0.299792458


def group_delay_from_phase(
    wavelength_um: np.ndarray, phase_rad: np.ndarray
) -> np.ndarray:
    """Group delay ``tau = -d(phi)/d(omega)`` in fs from a phase spectrum.

    Args:
        wavelength_um: Wavelengths in um, strictly monotonic.
        phase_rad: Unwrapped phase in radians at each wavelength
            (transmission or reflection; the sign convention is the
            caller's, ``tau`` follows ``-d(phi)/d(omega)``).

    Returns:
        Group delay in fs at each wavelength, same order as the input.
    """
    wavelength = np.asarray(wavelength_um, dtype=np.float64)
    phase = np.asarray(phase_rad, dtype=np.float64)
    if wavelength.shape != phase.shape or wavelength.ndim != 1:
        raise ValueError("wavelength_um and phase_rad must be 1-D, same shape")
    if wavelength.size < 2:
        raise ValueError("need at least two spectral points")
    if not np.all(np.isfinite(wavelength)) or not np.all(np.isfinite(phase)):
        raise ValueError("wavelength_um and phase_rad must be finite")
    if np.any(wavelength <= 0):
        raise ValueError("wavelength_um must be positive")
    omega = 2 * np.pi * C_UM_PER_FS / wavelength  # rad/fs
    order = np.argsort(omega)
    if np.any(np.diff(omega[order]) == 0):
        raise ValueError("wavelength_um values must be distinct")
    tau_sorted = -np.gradient(phase[order], omega[order])
    tau = np.empty_like(tau_sorted)
    tau[order] = tau_sorted
    return tau


def group_delay_metadata(
    length_um: float,
    group_delay_fs: float,
    wavelength_um: float | None = None,
) -> dict[str, float]:
    """Serializable time metadata for a structure of ``length_um``.

    Records the group delay, the vacuum transit time ``L / c``, the
    residual delay over vacuum, and ``kappa_t = tau / (L / c) - 1``,
    the dimensionless coefficient that predicts the delay of a scaled
    copy of the same structure over the same relative band, assuming the
    delay per unit length (equivalently the group index) stays constant.
    Scaling geometry and wavelength together in a dispersive material
    can change the group index, so reusing ``kappa_t`` across such a
    scaling can give the wrong delay.
    """
    if not np.isfinite(length_um) or not np.isfinite(group_delay_fs):
        raise ValueError("length_um and group_delay_fs must be finite")
    if wavelength_um is not None and not np.isfinite(wavelength_um):
        raise ValueError("wavelength_um must be finite")
    if wavelength_um is not None and wavelength_um <= 0:
        raise ValueError("wavelength_um must be positive")
    if length_um <= 0:
        raise ValueError("length_um must be positive")
    vacuum_fs = length_um / C_UM_PER_FS
    metadata = {
        "length_um": float(length_um),
        "group_delay_fs": float(group_delay_fs),
        "vacuum_transit_fs": float(vacuum_fs),
        "residual_fs": float(group_delay_fs - vacuum_fs),
        "kappa_t": float(group_delay_fs / vacuum_fs - 1.0),
    }
    if wavelength_um is not None:
        metadata["wavelength_um"] = float(wavelength_um)
    return metadata


@dataclass(frozen=True)
class GroupDelayCheck:
    """Result of :func:`check_group_delay`."""

    mean_fs: float
    rms_deviation_fs: float
    p95_p5_spread_fs: float
    tolerance_fs: float
    passed: bool

    def to_dict(self) -> dict[str, float | bool]:
        """Return the check as plain metadata."""
        return asdict(self)


def check_group_delay(
    group_delay_fs: np.ndarray, tolerance_fs: float
) -> GroupDelayCheck:
    """Check that group-delay variation over a band stays in tolerance.

    A flat delay only shifts a pulse in time; variation across the band
    distorts it.  The check therefore bounds the RMS deviation from the
    mean delay (and reports the p95-p5 spread), not the mean itself.
    """
    tau = np.asarray(group_delay_fs, dtype=np.float64)
    if tau.ndim != 1 or tau.size < 2:
        raise ValueError("group_delay_fs must be 1-D with at least two points")
    if not np.all(np.isfinite(tau)) or not np.isfinite(tolerance_fs):
        raise ValueError("group_delay_fs and tolerance_fs must be finite")
    if tolerance_fs < 0:
        raise ValueError("tolerance_fs must be non-negative")
    # Center on the first sample so a flat trace has exactly zero RMS
    # deviation instead of a rounding residue from the mean.
    centered = tau - tau[0]
    mean_centered = float(np.mean(centered))
    mean = float(tau[0] + mean_centered)
    rms = float(np.sqrt(np.mean((centered - mean_centered) ** 2)))
    spread = float(np.percentile(centered, 95) - np.percentile(centered, 5))
    return GroupDelayCheck(
        mean_fs=mean,
        rms_deviation_fs=rms,
        p95_p5_spread_fs=spread,
        tolerance_fs=float(tolerance_fs),
        passed=bool(rms <= tolerance_fs),
    )


def phase_compensation_rad(
    frequency_offset_hz: float, kappa_t: float, length_um: float
) -> float:
    """Phase to pre-apply to cancel systematic group delay at an offset.

    ``phi = +2 * pi * df * kappa_t * L / c``.  Programming this phase
    (e.g. on interferometer phase shifters) removes the delay-induced
    phase error at ``frequency_offset_hz`` from the design frequency;
    it does not remove random per-device phase error.
    """
    if not (
        np.isfinite(frequency_offset_hz)
        and np.isfinite(kappa_t)
        and np.isfinite(length_um)
    ):
        raise ValueError("frequency_offset_hz, kappa_t and length_um must be finite")
    if length_um <= 0:
        raise ValueError("length_um must be positive")
    residual_s = kappa_t * (length_um * 1e-6) / 299_792_458.0
    # With tau = -d(phi)/d(omega), the residual delay contributes phase
    # -2*pi*df*tau_residual at the offset; the correction is its negative.
    return float(2 * np.pi * frequency_offset_hz * residual_s)
