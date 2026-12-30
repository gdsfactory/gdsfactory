"""Tests for gdsfactory.group_delay."""

from __future__ import annotations

import numpy as np
import pytest
from gdsfactory.group_delay import (
    C_UM_PER_FS,
    check_group_delay,
    group_delay_from_phase,
    group_delay_metadata,
    phase_compensation_rad,
)


def test_group_delay_from_linear_phase() -> None:
    wavelength = np.linspace(1.2, 2.0, 801)
    omega = 2 * np.pi * C_UM_PER_FS / wavelength
    tau_true = 87.9  # fs
    phase = -tau_true * omega
    tau = group_delay_from_phase(wavelength, phase)
    assert np.allclose(tau[5:-5], tau_true, atol=1e-6)


def test_group_delay_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least two"):
        group_delay_from_phase(np.array([1.55]), np.array([0.0]))
    with pytest.raises(ValueError, match="distinct"):
        group_delay_from_phase(np.array([1.55, 1.55]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="1-D, same shape"):
        group_delay_from_phase(np.array([1.54, 1.55]), np.array([0.0]))
    with pytest.raises(ValueError, match="1-D, same shape"):
        group_delay_from_phase(np.array([[1.54, 1.55]]), np.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="positive"):
        group_delay_from_phase(np.array([0.0, 1.55]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        group_delay_from_phase(
            np.array([1.54, 1.55, np.inf]), np.array([0.0, 1.0, 2.0])
        )
    with pytest.raises(ValueError, match="finite"):
        group_delay_from_phase(np.array([1.54, 1.55]), np.array([0.0, np.nan]))


def test_group_delay_descending_wavelength_order() -> None:
    wavelength = np.linspace(2.0, 1.2, 801)
    omega = 2 * np.pi * C_UM_PER_FS / wavelength
    tau = group_delay_from_phase(wavelength, -87.9 * omega)
    assert np.allclose(tau[5:-5], 87.9, atol=1e-6)


def test_metadata_kappa_t() -> None:
    length_um = 15.26
    vacuum_fs = length_um / C_UM_PER_FS
    metadata = group_delay_metadata(length_um, 1.796 * vacuum_fs, 1.55)
    assert metadata["kappa_t"] == pytest.approx(0.796)
    assert metadata["residual_fs"] == pytest.approx(0.796 * vacuum_fs)
    assert metadata["wavelength_um"] == 1.55


def test_check_group_delay_flat_passes_varying_fails() -> None:
    flat = check_group_delay(np.full(101, 50.0), tolerance_fs=1.0)
    assert flat.passed
    assert flat.rms_deviation_fs == pytest.approx(0.0)

    varying = check_group_delay(
        50.0 + 20.0 * np.sin(np.linspace(0, 2 * np.pi, 101)), tolerance_fs=1.0
    )
    assert not varying.passed
    assert varying.rms_deviation_fs > 10.0
    assert varying.to_dict()["passed"] is False


def test_phase_compensation_cancels_delay_phase() -> None:
    kappa_t, length_um, df = 0.796, 100.0, 10e9
    phi = phase_compensation_rad(df, kappa_t, length_um)
    residual_s = kappa_t * length_um * 1e-6 / 299_792_458.0
    # tau = -d(phi)/d(omega): residual delay leaves -2*pi*df*tau of phase
    # at the offset, so adding the correction cancels it exactly.
    residual_phase = -2 * np.pi * df * residual_s
    assert residual_phase == pytest.approx(-0.01668, abs=1e-5)
    assert phi + residual_phase == pytest.approx(0.0)
    assert phase_compensation_rad(0.0, kappa_t, length_um) == 0.0
    with pytest.raises(ValueError, match="positive"):
        phase_compensation_rad(df, kappa_t, 0.0)
    with pytest.raises(ValueError, match="finite"):
        phase_compensation_rad(np.inf, kappa_t, length_um)


def test_metadata_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="positive"):
        group_delay_metadata(0.0, 10.0)
    with pytest.raises(ValueError, match="finite"):
        group_delay_metadata(np.inf, 10.0)
    with pytest.raises(ValueError, match="finite"):
        group_delay_metadata(10.0, np.nan)
    with pytest.raises(ValueError, match="finite"):
        group_delay_metadata(10.0, 10.0, np.inf)
    with pytest.raises(ValueError, match="positive"):
        group_delay_metadata(10.0, 10.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        group_delay_metadata(10.0, 10.0, -1.55)
    assert "wavelength_um" not in group_delay_metadata(10.0, 10.0)


def test_check_group_delay_flat_zero_tolerance_and_bad_input() -> None:
    flat = check_group_delay(np.full(3, 87.9), tolerance_fs=0.0)
    assert flat.passed
    assert flat.rms_deviation_fs == 0.0
    assert flat.mean_fs == pytest.approx(87.9)
    assert flat.p95_p5_spread_fs == 0.0
    with pytest.raises(ValueError, match="1-D with at least two"):
        check_group_delay(np.array([50.0]), tolerance_fs=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        check_group_delay(np.array([50.0, 51.0]), tolerance_fs=-1.0)
    with pytest.raises(ValueError, match="finite"):
        check_group_delay(np.array([50.0, np.inf]), tolerance_fs=1.0)
    with pytest.raises(ValueError, match="finite"):
        check_group_delay(np.array([50.0, 51.0]), tolerance_fs=np.nan)
