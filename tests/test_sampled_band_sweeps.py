"""Adding samples to a straight path must not change a linear taper."""

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    "xs",
    [
        (0, 1, 10),
        (0, 0.0004, 10),
        (0, 9.9996, 10),
        (0, 5, 5.0004, 10),
        (0, 5, 5, 10),
    ],
)
def test_linear_taper_uses_arc_length_and_keeps_endpoint_samples(
    xs: tuple[float, ...],
) -> None:
    stack = gf.CrossSection(
        "stack",
        [((70, 0), -0.25, 0.25), ((71, 0), -2, 2)],
        domain="optical",
    )
    c = gf.Path([(x, 0) for x in xs]).extrude(
        stack,
        ports={0: ("a", "b"), 1: ("u", "v")},
        width_function={0: lambda t: 0.5 + t, 1: lambda t: 4 + 2 * t},
    )
    assert c.area((70, 0)) == 10
    assert c.area((71, 0)) == 50
    assert [c[name].width for name in ("a", "b", "u", "v")] == [0.5, 1.5, 4, 6]


def test_sampled_rail_ports_use_both_end_faces() -> None:
    c = gf.Component()
    xs = gf.CrossSection(
        "stack", [((70, 0), -0.25, 0.25), ((71, 0), 1, 3)], domain="optical"
    )
    gf.extrude(
        c,
        xs,
        [(0, 0), (10, 0)],
        extra_ports={1: ("left", "right")},
        band_offsets={1: ([1, 2], [3, 6])},
    )
    assert c["left"].center == (0, -2)
    assert c["right"].center == (10, -4)
    assert c["right"].width == 4
    assert c["o1"].cross_section == xs
    assert c["o2"].cross_section.bands()[1] == ((71, 0), 2, 6)


def test_low_level_sweep_uses_actual_core_edges() -> None:
    c = gf.Component()
    xs = gf.CrossSection(
        "stack", [((70, 0), -2, 2), ((71, 0), -1, 1)], [1], 7, domain="optical"
    )
    gf.extrude(c, xs, [(0, 0), (10, 0)], band_offsets={1: ([0, -0.2], [0.6, 0.2])})
    assert c["o1"].mirror
    for name, x in (("o1", 0), ("o2", 10)):
        face = c[name].cross_section
        assert face.core_bands == [1]
        assert face.radius_min == 7
        for layer, lo, hi in face.bands():
            assert {y for px, y in c.polygons(layer)[0] if px == x} == {-lo, -hi}


def test_mismatched_edge_samples_do_not_draw_a_constant_band() -> None:
    c = gf.Component()
    with pytest.raises(ValueError, match="sample"):
        gf.extrude(
            c,
            "strip",
            [(0, 0), (5, 0), (10, 0)],
            band_offsets={0: ([-1, -2], [1, 2, 3])},
        )
    assert not c.layers
