import gdsfactory
from demo.xsections import strip


import gdsfactory as gf
import numpy as np
from gdsfactory.component import Component
from gdsfactory.typings import Float2, Layer

# `rectangle` is the implementation, so it names the `compass` it places as
# a part rather than relying on a wrapper's default.
from gdsfactory.component_functions import rectangle


layer = (1, 0)
layer1 = (1, 0)


@gf.cell
def _width_min(size: Float2 = (0.1, 0.1)) -> Component:
    return rectangle(size=size, layer=layer, compass="compass")


@gf.cell
def _area_min() -> Component:
    size = (0.2, 0.2)
    return rectangle(size=size, layer=layer, compass="compass")


@gf.cell
def _gap_min(gap: float = 0.1) -> Component:
    c = gf.Component()
    r1 = c << rectangle(size=(1, 1), layer=layer, compass="compass")
    r2 = c << rectangle(size=(1, 1), layer=layer, compass="compass")
    r1.xmax = 0
    r2.xmin = gap
    return c


@gf.cell
def _separation(
    gap: float = 0.1, layer1: Layer = (47, 0), layer2: Layer = (41, 0)
) -> Component:
    c = gf.Component()
    r1 = c << rectangle(size=(1, 1), layer=layer1, compass="compass")
    r2 = c << rectangle(size=(1, 1), layer=layer2, compass="compass")
    r1.xmax = 0
    r2.xmin = gap
    return c


@gf.cell
def _enclosing(
    enclosing: float = 0.1, layer1: Layer = (40, 0), layer2: Layer = (41, 0)
) -> Component:
    """Layer1 must be enclosed by layer2 by value.

    checks if layer1 encloses (is bigger than) layer2 by value
    """
    w1 = 1
    w2 = w1 + enclosing
    c = gf.Component()
    _ = c << rectangle(size=(w1, w1), layer=layer1, centered=True, compass="compass")
    r2 = c << rectangle(size=(w2, w2), layer=layer2, centered=True, compass="compass")
    r2.movex(0.5)
    return c


@gf.cell
def sample_drc_errors() -> Component:
    components = [_width_min(), _separation(), _enclosing()]
    components += [_width_min()] * 100

    for gap in np.linspace(0.1, 0.2, 5):
        components.append(_gap_min(gap=gap))

    c = gf.Component()
    _ = c << gf.pack(components, spacing=1)[0]

    return c
