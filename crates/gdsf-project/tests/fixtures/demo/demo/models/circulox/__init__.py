"""Native descriptors for the basic simulation samples.

These declarations author stored model data. Circulox owns the numerical laws
and analyses; no legacy runtime is called by these models.
"""

import math

import gdsfactory as gf
from demo._native import (
    NativeElectricalModel as E,
    NativeOpticalModel,
    NativeOpticalSource,
)


@gf.model(
    engine="circulox",
    symbol="resistor-p1-p2",
    ports={"p1": (-100, 0, 180), "p2": (100, 0, 0)},
)
def resistor(R=1e3):
    return E.resistor(["p1", "p2"], resistance_ohm=R)


@gf.model(
    engine="circulox",
    symbol="capacitor-p1-p2",
    ports={"p1": (-100, 0, 180), "p2": (100, 0, 0)},
)
def capacitor(C=1e-12):
    return E.capacitor(["p1", "p2"], capacitance_f=C)


@gf.model(
    engine="circulox",
    symbol="inductor-p1-p2",
    ports={"p1": (-100, 0, 180), "p2": (100, 0, 0)},
)
def inductor(L=1e-9):
    return E.inductor(["p1", "p2"], inductance_h=L)


@gf.model(
    engine="circulox",
    symbol="diode-p1-p2",
    ports={"p1": (-100, 0, 180), "p2": (100, 0, 0)},
)
def diode(Is=1e-12, n=1.0, Vt=0.02585):
    return E.diode(
        ["p1", "p2"], saturation_current_a=Is, ideality=n, thermal_voltage_v=Vt
    )


@gf.model(engine="circulox", symbol="ground-p1-east", ports={"p1": (0, 0, 0)})
def ground():
    return E.ground("p1")


@gf.model(
    engine="circulox",
    source="voltage",
    symbol="vsource-p1-p2",
    ports={"p1": (-100, 0, 180), "p2": (100, 0, 0)},
)
def voltage_source(V=1.0, delay=0.0):
    return E.voltage_source(["p1", "p2"], voltage_v=V, delay_s=delay)


@gf.model(
    engine="circulox",
    symbol="pmos-gds",
    ports={"d": (0, -100, 90), "g": (-100, 0, 180), "s": (0, 100, 270)},
)
def pmos(Kp=2e-5, W=1e-5, L=1e-6, Vth=-1.0, lam=0.0):
    return E.pmos(
        ["d", "g", "s"],
        kp_a_per_v2=Kp,
        width_m=W,
        length_m=L,
        threshold_v=Vth,
        channel_modulation_per_v=lam,
    )


@gf.model(
    engine="circulox",
    symbol="op-amp-differential",
    ports={
        "out_p": (100, -50, 0),
        "out_m": (100, 50, 0),
        "in_p": (-100, -50, 180),
        "in_m": (-100, 50, 180),
    },
)
def opamp(A=1e6):
    return E.opamp(["out_p", "out_m", "in_p", "in_m"], gain=A)


def _waveguide(length_um, neff, ng, loss_dB_cm):
    """Standard OSDI waveguide: negative carrier phase and physical group delay."""
    return NativeOpticalModel.compiled(
        "std.waveguide",
        ["o1", "o2"],
        {
            "length_um": length_um,
            "neff": neff,
            "n_group": ng,
            "loss_dB_cm": loss_dB_cm,
            "wavelength_nm": 1550.0,
        },
    )


@gf.model(
    engine="circulox", cells=["demo.waveguides.straight.straight"], symbol="straight"
)
def straight(length=10.0, neff=2.34, ng=3.4, loss_dB_cm=0.0, **layout):
    return _waveguide(length, neff, ng, loss_dB_cm)


@gf.model(engine="circulox", cells=["demo.bends.bend_euler.bend_euler"])
def bend_euler(radius=10.0, angle=90.0, neff=2.34, ng=3.4, loss_dB_cm=0.1, **layout):
    return _waveguide(radius * math.radians(angle), neff, ng, loss_dB_cm)


@gf.model(engine="circulox", cells=["demo.mmis.mmi1x2.mmi1x2"])
def mmi1x2(**layout):
    return NativeOpticalModel.compiled(
        "std.splitter", ["o1", "o2", "o3"], {"coupling": 0.5}
    )


@gf.model(engine="circulox", cells=["demo.mmis.mmi2x2.mmi2x2"])
def mmi2x2(**layout):
    # p2 is the through output (o4); p3 is the negative-quadrature output (o3).
    return NativeOpticalModel.compiled(
        "std.coupler", ["o1", "o2", "o4", "o3"], {"coupling": 0.5}
    )


@gf.model(engine="circulox", cells=["demo.couplers.coupler_ring.coupler_ring"])
def coupler_ring(**_layout):
    """Bus o1–o4 and ring side o2–o3, with a fixed power coupling.

    `coupler_ring` flattens its geometry, so the stored circuit keeps the four
    ports and no internal net. The compiled coupler catalog has no gap or
    length, so every placed ring coupler uses this coupling. Channel order
    matches `mmi2x2`: through is o1–o4 and o2–o3.
    """
    return NativeOpticalModel.compiled(
        "std.coupler", ["o1", "o2", "o4", "o3"], {"coupling": 0.2}
    )


@gf.model(engine="circulox", ports={"p1": (0, 0, 180), "p2": (0, 0, 0)})
def zener_diode(Vz=5.1, Is=1e-12, n=1.0, Vt=0.02585, **layout):
    return E.zener_diode(
        ["p1", "p2"],
        breakdown_voltage_v=Vz,
        saturation_current_a=Is,
        ideality=n,
        thermal_voltage_v=Vt,
    )


@gf.model(
    engine="circulox",
    ports={"d": (0, -100, 90), "g": (-100, 0, 180), "s": (0, 100, 270)},
)
def nmos(Kp=2e-5, W=1e-5, L=1e-6, Vth=1.0, lam=0.0, **layout):
    return E.nmos(
        ["d", "g", "s"],
        kp_a_per_v2=Kp,
        width_m=W,
        length_m=L,
        threshold_v=Vth,
        channel_modulation_per_v=lam,
    )


@gf.model(engine="circulox", ports={"p1": (0, 0, 180), "p2": (0, 0, 0)})
def transmission_line(tau=1e-12, z0=50.0, attenuation=0.0, **layout):
    """attenuation is a field-amplitude multiplier; the historical default is zero."""
    return E.transmission_line(
        ["p1", "p2"], delay_s=tau, impedance_ohm=z0, attenuation=attenuation
    )


@gf.model(
    engine="circulox", source="current", ports={"p1": (0, 0, 180), "p2": (0, 0, 0)}
)
def current_source(I=1e-3, **layout):  # noqa: E741 - preserved authored source parameter
    return E.current_source(["p1", "p2"], current_a=I)


@gf.model(
    engine="circulox", source="voltage", ports={"p1": (0, 0, 180), "p2": (0, 0, 0)}
)
def voltage_source_ac(V=1.0, freq=1e9, phase=0.0, delay=0.0, **layout):
    return E.waveform_source(
        ["p1", "p2"],
        "voltage",
        {
            "kind": "sinusoid",
            "offset": 0.0,
            "amplitude": V,
            "frequency_hz": freq,
            "phase_rad": phase,
            "delay_s": delay,
        },
    )


@gf.model(
    engine="circulox", source="voltage", ports={"p1": (0, 0, 180), "p2": (0, 0, 0)}
)
def smooth_pulse(V=1.0, delay=0.0, tr=1e-12, **layout):
    return E.waveform_source(
        ["p1", "p2"],
        "voltage",
        {
            "kind": "smooth_step",
            "low": 0.0,
            "high": V,
            "delay_s": delay,
            "rise_s": tr / 10.0,
        },
    )


@gf.model(
    engine="circulox", source="voltage", ports={"p1": (0, 0, 180), "p2": (0, 0, 0)}
)
def pulse_voltage_source(
    v1=0.0, v2=1.0, td=0.0, tr=1e-12, tf=1e-12, pw=1e-9, per=2e-9, **layout
):
    return E.waveform_source(
        ["p1", "p2"],
        "voltage",
        {
            "kind": "pulse",
            "low": v1,
            "high": v2,
            "delay_s": td,
            "rise_s": tr,
            "fall_s": tf,
            "width_s": pw,
            "period_s": per,
        },
    )


@gf.model(
    engine="circulox",
    source="optical_field",
    ports={"p1": (0, 0, 180), "p2": (0, 0, 0)},
)
def optical_source(power=1.0, phase=0.0, **layout):
    """Differential total field, positive p1 relative to p2, power in W."""
    return NativeOpticalSource(
        ["p1", "p2"], {"kind": "constant", "value": math.sqrt(power)}, phase_rad=phase
    )


@gf.model(
    engine="circulox",
    source="optical_field",
    ports={"p1": (0, 0, 180), "p2": (0, 0, 0)},
)
def optical_source_pulse(power=1.0, phase=0.0, delay=0.0, rise=1e-12, **layout):
    """Legacy optical logistic envelope: direct rise seconds, field sqrt(power)."""
    return NativeOpticalSource(
        ["p1", "p2"],
        {
            "kind": "smooth_step",
            "low": 0.0,
            "high": math.sqrt(power),
            "delay_s": delay,
            "rise_s": rise,
        },
        phase_rad=phase,
    )
