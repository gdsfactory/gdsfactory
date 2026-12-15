import math

import gdsfactory as gf

from .helpers import width
from fp import sub

SUBMODULE = sub


@gf.cell
def wire(length=1.0):
    from fp.sub.deep import DEPTH

    component = gf.Component("wire")
    component.add_rectangle((1, 0), 0, 0, length * DEPTH, width() * math.pi)
    return component
