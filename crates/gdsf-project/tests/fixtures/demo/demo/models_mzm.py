"""Compiled Circulox parts for the MZM eye link, from the bundled VA pack (`std`, 0.2.0).

Optical ports expose the pack's ordered real/imaginary scalar terminals.
Only the receiver's electrical output is measured in volts.
"""

import math

import gdsfactory as gf

from demo._native import NativeElectricalModel as E


@gf.model(
    engine="circulox",
    symbol="bessel-driver",
    ports={"inp": (-100, 0, 180), "out": (100, 0, 0)},
)
def bessel3(f3db_Hz: float = 100e9) -> dict[str, object]:
    """Unity-DC-gain driver with a third-order Bessel electrical bandwidth."""
    return E.compiled("std.bessel3", ["inp", "out"], parameters={"f3db_Hz": f3db_Hz})


@gf.model(
    engine="circulox",
    symbol="push-pull-mzm",
    ports={
        "p0_re": (-180, -20, 180),
        "p0_im": (-180, 20, 180),
        "p1_re": (180, -80, 0),
        "p1_im": (180, -40, 0),
        "p2_re": (180, 40, 0),
        "p2_im": (180, 80, 0),
        "drive_p": (-60, -180, 90),
        "drive_n": (60, -180, 90),
    },
)
def push_pull_mzm(
    f3db_Hz: float = 80e9,
    vpi_V: float = 1.0,
    bias_phase_rad: float = 0.0,
    splitter_coupling: float = 0.5,
    combiner_coupling: float = 0.5,
    splitter_loss_dB: float = 0.2,
    combiner_loss_dB: float = 0.2,
    arm_loss_dB: float = 1.0,
) -> dict[str, object]:
    """Lumped MZM: opposite arm phases, two outputs and Bessel3 bandwidth."""
    return E.compiled(
        "std.push_pull_mzm",
        ["p0_re", "p0_im", "p1_re", "p1_im", "p2_re", "p2_im", "drive_p", "drive_n"],
        parameters={
            "f3db_Hz": f3db_Hz,
            "vpi_V": vpi_V,
            "bias_phase_rad": bias_phase_rad,
            "splitter_coupling": splitter_coupling,
            "combiner_coupling": combiner_coupling,
            "splitter_loss_dB": splitter_loss_dB,
            "combiner_loss_dB": combiner_loss_dB,
            "arm_loss_dB": arm_loss_dB,
            "r0": 1.0,
        },
    )


@gf.model(
    engine="circulox",
    symbol="cw-laser",
    ports={"p0_re": (100, -20, 0), "p0_im": (100, 20, 0), "drive": (-100, 0, 180)},
)
def cw_laser(power_W: float = 1e-3) -> dict[str, object]:
    """Matched constant optical source; power in watts, no laser dynamics."""
    return E.compiled(
        "std.source",
        ["p0_re", "p0_im", "drive"],
        parameters={"r0": 1.0, "ur": math.sqrt(power_W), "ui": 0.0},
    )


@gf.model(
    engine="circulox",
    symbol="photodetector",
    ports={"p0_re": (-100, -20, 180), "p0_im": (-100, 20, 180), "out": (100, 0, 0)},
)
def photodetector(
    responsivity_A_per_W: float = 0.8, bandwidth_Hz: float = 100e9
) -> dict[str, object]:
    """Matched optical detector with a first-order photocurrent bandwidth."""
    return E.compiled(
        "std.photodetector",
        ["p0_re", "p0_im", "out"],
        parameters={
            "r0": 1.0,
            "responsivity_A_per_W": responsivity_A_per_W,
            "bandwidth_Hz": bandwidth_Hz,
        },
    )


@gf.model(
    engine="circulox",
    symbol="optical-termination",
    ports={"p0_re": (-100, -20, 180), "p0_im": (-100, 20, 180)},
)
def optical_termination() -> dict[str, object]:
    return E.compiled("std.terminator", ["p0_re", "p0_im"], parameters={"r0": 1.0})
