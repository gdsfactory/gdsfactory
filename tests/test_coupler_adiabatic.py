import pytest

import gdsfactory as gf

# gdsfactory v9.51: the S-bends' separations are center-to-center and a 10 um
# taper sits between the input S-bend and the coupling straight.


@pytest.mark.parametrize("length2", [35.0, 50.0])
def test_coupler_adiabatic_length(length2: float) -> None:
    c = gf.components.coupler_adiabatic(length2=length2)
    assert c.ports["o3"].center[0] - c.ports["o1"].center[0] == pytest.approx(
        20.0 + length2 + 30.0 + 10.0
    )


@pytest.mark.parametrize(
    ("wg_sep", "input_pitch", "output_pitch"), [(0.6, 4.17, 5.17), (1.0, 3.77, 4.77)]
)
def test_coupler_adiabatic_port_pitch(
    wg_sep: float, input_pitch: float, output_pitch: float
) -> None:
    """Port pitches as gdsfactory v9.51 draws them."""
    c = gf.components.coupler_adiabatic(
        wg_sep=wg_sep, input_wg_sep=4.0, output_wg_sep=5.0
    )
    for bottom, top, pitch in [("o1", "o2", input_pitch), ("o4", "o3", output_pitch)]:
        p1, p2 = c.ports[bottom], c.ports[top]
        assert abs(p2.center[1] - p1.center[1]) == pytest.approx(pitch, abs=0.002)
