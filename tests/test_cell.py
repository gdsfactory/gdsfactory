import gdsfactory as gf
from gdsfactory import partial


@gf.cell
def inner(a: int = 1) -> gf.Component:
    c = gf.Component()
    c.add_ref(gf.components.rectangle(size=(a, a)))
    return c


@gf.cell
def outer(b: int = 1) -> gf.Component:
    return inner(b)


def test_double_decorated_cell() -> None:
    c = outer(b=10)
    d = c.settings.model_dump()
    assert d == dict(b=10), d


def test_partial() -> None:
    x1 = partial(gf.cross_section.strip, layer=(902, 0), width=0.6)
    x2 = partial(gf.cross_section.strip, layer=(902, 0), width=0.6)
    b1 = gf.components.bend_euler(cross_section=x1, radius=10)
    b2 = gf.components.bend_euler(cross_section=x2, radius=10)
    assert b1.base is b2.base
