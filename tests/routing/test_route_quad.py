import gdsfactory as gf


def test_route_quad() -> None:
    c = gf.Component()
    pad1 = c << gf.components.pad(size=(50, 50))
    pad2 = c << gf.components.pad(size=(10, 10))
    pad2.dmovex(100)
    pad2.dmovey(50)
    gf.routing.route_quad(
        c,
        pad1.ports["e2"],
        pad2.ports["e4"],
        width1=None,
        width2=None,
        manhattan_target_step=0.1,
    )


def test_route_quad_skips_a_collinear_quad() -> None:
    c = gf.Component()
    p1 = c.add_port("p1", center=(0, 0), orientation=180, width=10, layer=(1, 0))
    p2 = c.add_port("p2", center=(0, 0), orientation=180, width=20, layer=(1, 0))
    gf.routing.route_quad(c, p1, p2, layer=(1, 0))
    assert c.element_count() == 0


def test_route_quad_draws_on_metal_1_by_default() -> None:
    c = gf.Component()
    pad = gf.components.pad(size=(50, 50))
    left = c << pad
    right = c << pad
    right.dmovex(100)
    gf.routing.route_quad(c, left.ports["e3"], right.ports["e1"])
    assert c.layers == [gf.get_layer_tuple("M1")]
