"""The completed first pass of two-pass row routing."""

import gdsfactory as gf


@gf.cell
def add_fiber_single_first(component: gf.Component) -> gf.Component:
    """Freeze a completed intermediate row when a second pass places it.

    The component parameter keys the row by its actual contents, unlike
    staging a caller's still-mutable builder by name with no parameters.
    """
    return component.copy()


@gf.cell
def add_pads_first(component: gf.Component) -> gf.Component:
    """The completed bottom row that add_pads_top mirrors."""
    return component.copy()
