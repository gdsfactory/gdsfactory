import math

import gdsfactory as gf

from fp import sub

from .helpers import width

SUBMODULE = sub


@gf.cell
def wire(length: float = 1.0) -> gf.Component:
    from fp.sub.deep import DEPTH

    component = gf.Component("wire")
    component.add_rectangle((1, 0), 0, 0, length * DEPTH, width() * math.pi)
    return component
