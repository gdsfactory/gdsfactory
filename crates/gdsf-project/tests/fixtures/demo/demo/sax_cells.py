"""Layout targets bound by demo.models.sax PDK declarations.

Numerical laws live in the source packs declared by demo/model-packs.json.
"""

import gdsfactory as gf


def _two_port(length: float) -> gf.Component:
    c = gf.Component()
    c.add_polygon(
        [(0, -0.25), (length, -0.25), (length, 0.25), (0, 0.25)], layer=(1, 0)
    )
    c.add_port(
        "o1",
        center=(0, 0),
        width=0.5,
        orientation=180,
        layer=(1, 0),
        port_type="optical",
    )
    c.add_port(
        "o2",
        center=(length, 0),
        width=0.5,
        orientation=0,
        layer=(1, 0),
        port_type="optical",
    )
    return c


@gf.cell(symbol="straight")
def sax_straight(length: float = 10.0) -> gf.Component:
    return _two_port(length)


@gf.cell(symbol="sax-attenuator")
def attenuator() -> gf.Component:
    return _two_port(10.0)


@gf.cell(symbol="sax-phase-shifter")
def phase_shifter() -> gf.Component:
    return _two_port(10.0)


@gf.cell(symbol="coupler")
def sax_coupler(gap: float = 2.0, length: float = 10.0) -> gf.Component:
    """Four-port target: o1/o2 left (bottom, top), o3/o4 right (top, bottom)."""
    c = gf.Component()
    half = (gap + 0.5) / 2
    for y in (-half, half):
        c.add_polygon(
            [(0, y - 0.25), (length, y - 0.25), (length, y + 0.25), (0, y + 0.25)],
            layer=(1, 0),
        )
    for name, x, y, orientation in (
        ("o1", 0, -half, 180),
        ("o2", 0, half, 180),
        ("o3", length, half, 0),
        ("o4", length, -half, 0),
    ):
        c.add_port(
            name,
            center=(x, y),
            width=0.5,
            orientation=orientation,
            layer=(1, 0),
            port_type="optical",
        )
    return c
