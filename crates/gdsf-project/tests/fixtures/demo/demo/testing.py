"""testing: a deliberately slow pcell for the build-cancellation tests.

Not part of the gdsfactory comparison: the benchmark only builds demo cells
with a gdsfactory counterpart, and this one has none. Its default `delay` is
zero, so importing the library and building the benchmark are unaffected.
"""

import time

import gdsfactory as gf

from demo.layers import get_layer


@gf.cell
def slow(delay: float = 0.0) -> gf.Component:
    """A small box, after sleeping `delay` seconds.

    The cancellation tests build it with a non-zero delay, so a build lasts
    long enough to cancel; at the default it is instant."""
    time.sleep(delay)
    c = gf.Component("slow")
    c.add_rectangle(get_layer("WG"), 0, 0, 2.0, 2.0)
    return c
