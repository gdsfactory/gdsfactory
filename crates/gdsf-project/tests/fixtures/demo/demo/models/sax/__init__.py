"""PDK bindings for the adjacent SAX law sources; numerical execution is compiled."""

import gdsfactory as gf
from demo._native import NativeOpticalModel


@gf.model(engine="circulox", cells=["demo.sax_cells.sax_straight"], symbol="straight")
def sax_straight(length=10.0, neff=2.34, loss_dB_cm=2.0, **layout):
    return NativeOpticalModel.compiled(
        "demo_sax_straight.device",
        ["o1", "o2"],
        {"length": length, "neff": neff, "loss_dB_cm": loss_dB_cm},
        reference_ohm=50.0,
    )


@gf.model(
    engine="circulox", cells=["demo.sax_cells.attenuator"], symbol="sax-attenuator"
)
def attenuator(loss_dB=3.0, **layout):
    return NativeOpticalModel.compiled(
        "demo_sax_attenuator.device",
        ["o1", "o2"],
        {"loss_dB": loss_dB},
        reference_ohm=50.0,
    )


@gf.model(
    engine="circulox",
    cells=["demo.sax_cells.phase_shifter"],
    symbol="sax-phase-shifter",
)
def phase_shifter(phase_rad=0.5, **layout):
    return NativeOpticalModel.compiled(
        "demo_sax_phase_shifter.device",
        ["o1", "o2"],
        {"phase_rad": phase_rad},
        reference_ohm=50.0,
    )


@gf.model(engine="circulox", cells=["demo.sax_cells.sax_coupler"], symbol="coupler")
def sax_coupler(coupling=0.5, dk_dwl=0.5, loss_dB=0.0, **layout):
    return NativeOpticalModel.compiled(
        "demo_sax_coupler.device",
        ["o1", "o2", "o3", "o4"],
        {"coupling": coupling, "dk_dwl": dk_dwl, "loss_dB": loss_dB},
        reference_ohm=50.0,
    )
