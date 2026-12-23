"""The loopback of a grating coupler array meets its couplers."""

import gdsfactory as gf
import pytest


def _joined(a: gf.Port, b: gf.Port) -> bool:
    return a.center == pytest.approx(b.center, abs=1e-3) and (
        a.orientation - b.orientation
    ) % 360 == pytest.approx(180)


@pytest.mark.parametrize("width", [0.3, 0.5, 2.0])
def test_loopback_is_connected_at_any_width(width: float) -> None:
    c = gf.c.grating_coupler_array(
        n=3,
        with_loopback=True,
        cross_section=gf.cross_section.strip(width=width),
    )
    loop = [i for i in c.insts if not i.cell.name.startswith("grating_coupler")]
    ports = [port for inst in c.insts for port in inst.ports]
    assert loop
    assert len([i for i in loop if i.cell.name.startswith("taper")]) == (
        0 if width == 0.5 else 2
    )
    for inst in loop:
        for port in inst.ports:
            assert any(_joined(port, other) for other in ports), (inst, port)


def test_loopback_needs_two_couplers() -> None:
    with pytest.raises(ValueError, match="at least two"):
        gf.c.grating_coupler_array(n=1, with_loopback=True)
