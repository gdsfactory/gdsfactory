"""gdsfactory10's mirror of gdsfactory9's ``grid.py``.

gdsfactory9 places with kfactory's `grid`/`flexgrid`; gdsfactory10 follows the same
placement rules over its references: each child is mirrored and rotated at the
origin, aligned on its own bounding box, then moved to its grid cell. `grid`
uses one pitch (the largest child plus `spacing`); `flex=True` sizes each
column and row to its own children.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from gdsfactory import _gdsf

if TYPE_CHECKING:
    from typing import Literal

    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        Anchor,
        ComponentSpec,
        ComponentSpecs,
        Float2,
        Spacing,
    )


from collections.abc import Sequence
from itertools import zip_longest

from gdsfactory._migration import mirrors

__all__ = ["grid", "grid_with_text"]


@overload
def _anchor(reference: _gdsf.Instance, name: Anchor) -> tuple[float, float]: ...


@overload
def _anchor(reference: _gdsf.Instance, name: str) -> tuple[float, float] | float: ...


def _anchor(reference: _gdsf.Instance, name: str) -> tuple[float, float] | float:
    """The point `name` of `reference`'s bounding box, as kfactory's `SizeInfo`.

    `name` is one of `center`/`cc`, `sw`, `nw`, `se`, `ne`, `cw`, `ce`, `sc`,
    `nc`, or one of the scalars `west`/`east`/`south`/`north`.
    """
    xmin, ymin, xmax, ymax = (
        reference.xmin,
        reference.ymin,
        reference.xmax,
        reference.ymax,
    )
    xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
    points = {
        "center": (xc, yc),
        "cc": (xc, yc),
        "sw": (xmin, ymin),
        "nw": (xmin, ymax),
        "se": (xmax, ymin),
        "ne": (xmax, ymax),
        "cw": (xmin, yc),
        "ce": (xmax, yc),
        "sc": (xc, ymin),
        "nc": (xc, ymax),
        "west": xmin,
        "east": xmax,
        "south": ymin,
        "north": ymax,
    }
    if name not in points:
        raise AttributeError(f"no anchor {name!r} on a bounding box")
    return points[name]


def _alignment(
    reference: _gdsf.Instance, align_x: str, align_y: str
) -> tuple[float, float]:
    """The move that puts `reference`'s aligned bbox point on the origin."""
    match align_x:
        case "xmin":
            x = -reference.xmin
        case "xmax":
            x = -reference.xmax
        case "center":
            x = -(reference.xmin + reference.xmax) / 2
        case _:
            x = 0.0
    match align_y:
        case "ymin":
            y = -reference.ymin
        case "ymax":
            y = -reference.ymax
        case "center":
            y = -(reference.ymin + reference.ymax) / 2
        case _:
            y = 0.0
    return x, y


def _place_grid(
    c: _gdsf.Component,
    components: Sequence[_gdsf.Component],
    spacing: Spacing | float,
    shape: tuple[int, int] | None,
    align_x: str,
    align_y: str,
    rotation: int,
    mirror: bool,
    flex: bool,
) -> list[_gdsf.Instance]:
    """Place `components` in `c` as kfactory's `grid`/`flexgrid`; the references in order.

    `shape` is `(rows, columns)`, filled row by row; it must hold every
    component. Without it the components form one row. A fixed grid puts the
    first row's cell centres at `w/2, 3w/2, ...` without a shape and at
    `0, w, ...` with one, as kfactory does.
    """
    if isinstance(spacing, tuple | list):
        spacing_x, spacing_y = float(spacing[0]), float(spacing[1])
    else:
        spacing_x = spacing_y = float(spacing)
    if shape is not None and len(components) > shape[0] * shape[1]:
        raise ValueError(
            f"Shape container size {shape[0] * shape[1]=!r} must be bigger "
            f"than the number of kcells {len(components)}"
        )
    references = []
    for component in components:
        reference = c << component
        if mirror:
            reference.mirror_y()
        if rotation:
            reference.rotate(rotation)
        references.append(reference)
    columns = shape[1] if shape is not None else max(len(references), 1)

    def cell(index: int) -> tuple[int, int]:
        return index % columns, index // columns

    if not flex:
        w = max((r.xmax - r.xmin + spacing_x for r in references), default=0.0)
        h = max((r.ymax - r.ymin + spacing_y for r in references), default=0.0)
        for index, reference in enumerate(references):
            i_x, i_y = cell(index)
            x0 = (i_x + (0.0 if shape is not None else 0.5)) * w
            y0 = (i_y + 0.5) * h
            dx, dy = _alignment(reference, align_x, align_y)
            reference.dmove((x0 + dx, y0 + dy))
        return references

    xmin: dict[int, float] = {}
    xmax: dict[int, float] = {}
    ymin: dict[int, float] = {}
    ymax: dict[int, float] = {}
    for index, reference in enumerate(references):
        i_x, i_y = cell(index)
        reference.dmove(_alignment(reference, align_x, align_y))
        # kfactory's `min(xmin.get(i) or left, left - spacing)`: a running
        # bound of exactly 0 counts as unset, as there.
        xmin[i_x] = min(xmin.get(i_x) or reference.xmin, reference.xmin - spacing_x)
        xmax[i_x] = max(xmax.get(i_x) or reference.xmax, reference.xmax)
        ymin[i_y] = min(ymin.get(i_y) or reference.ymin, reference.ymin - spacing_y)
        ymax[i_y] = max(ymax.get(i_y) or reference.ymax, reference.ymax)
    x0 = y0 = 0.0
    for index, reference in enumerate(references):
        i_x, i_y = cell(index)
        if i_x == 0:
            y0 -= ymin.get(i_y, 0.0)
            x0 = 0.0 if shape is not None else -xmin.get(0, 0.0)
        else:
            x0 -= xmin.get(i_x, 0.0)
        reference.dmove((x0, y0))
        if i_x == columns - 1:
            y0 += ymax.get(i_y, 0.0)
        else:
            x0 += xmax.get(i_x, 0.0)
    return references


@mirrors("gdsfactory.grid.grid")
def grid(
    components: ComponentSpecs = ("rectangle", "triangle"),
    spacing: Spacing | float = (5.0, 5.0),
    shape: tuple[int, int] | None = None,
    align_x: Literal["origin", "xmin", "xmax", "center"] = "center",
    align_y: Literal["origin", "ymin", "ymax", "center"] = "center",
    rotation: int = 0,
    mirror: bool = False,
    flex: bool = False,
) -> Component:
    """A component holding a 1D or 2D grid of components, as gdsfactory9's.

    Placement follows kfactory's `grid` (one pitch: the largest child plus
    `spacing`) or, with `flex`, its `flexgrid` (each column as wide and each row
    as tall as its own children). Each child is mirrored across the x axis
    (`mirror`), then rotated, then aligned on its bounding box. A `shape` too
    small for the components raises `ValueError`.

    Args:
        components: Iterable to be placed onto a grid. (can be 1D or 2D).
        spacing: between adjacent elements on the grid, can be a tuple for different distances in height and width or a single float.
        shape: x, y shape of the grid (see np.reshape). If no shape and the list is 1D, if np.reshape were run with (1, -1).
        align_x: x alignment along (origin, xmin, xmax, center).
        align_y: y alignment along (origin, ymin, ymax, center).
        rotation: for each component in degrees.
        mirror: horizontal mirror y axis (x, 1) (1, 0). most common mirror.
        flex: use minimal row height and column width where possible.

    Returns:
        Component containing components grid.

    Example:
        ```gdsf
        import gdsfactory as gf

        sizes = [(2, 8), (12, 2), (4, 4), (6, 6)]
        c = gf.grid([gf.components.rectangle(size=s) for s in sizes], shape=(2, 2), flex=True)
        c.plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component

    comps = [c if isinstance(c, Component) else get_component(c) for c in components]
    c = Component()
    references = _place_grid(
        c, comps, spacing, shape, align_x, align_y, rotation, mirror, flex
    )
    for i, reference in enumerate(references):
        c.add_ports(reference.ports, prefix=f"{i}_")
    return c


@mirrors("gdsfactory.grid.grid_with_text")
def grid_with_text(
    components: Sequence[ComponentSpec] = ("rectangle", "triangle"),
    text_prefix: str = "",
    text_offsets: Sequence[Float2] | None = None,
    text_anchors: Sequence[Anchor] | None = None,
    text_mirror: bool = False,
    text_rotation: int = 0,
    text: ComponentSpec | None = "text_rectangular",
    spacing: Spacing | float = (5.0, 5.0),
    shape: tuple[int, int] | None = None,
    align_x: Literal["origin", "xmin", "xmax", "center"] = "center",
    align_y: Literal["origin", "ymin", "ymax", "center"] = "center",
    rotation: int = 0,
    mirror: bool = False,
    labels: Sequence[str] | None = None,
    flex: bool = False,
) -> Component:
    """A grid of components with text labels, as gdsfactory9's.

    The components are placed as `grid` places them. Each gets one `text`
    component per `(text_offsets, text_anchors)` pair (the shorter list is
    padded with `(0, 0)` and `center`), with its origin on the anchor point of
    the component's bounding box plus the offset. The text is `labels[i]`, or
    `f"{text_prefix}_{i}"` (0-based) without labels; a `labels` list whose
    length differs from the components raises `ValueError`.

    Args:
        components: Iterable to be placed onto a grid. (can be 1D or 2D).
        text_prefix: for labels. For example. 'A' will produce 'A1', 'A2', ...
        text_offsets: relative to component anchor. Defaults to center.
        text_anchors: relative to component (ce cw nc ne nw sc se sw center cc).
        text_mirror: if True mirrors text.
        text_rotation: Optional text rotation.
        text: function to add text labels.
        spacing: between adjacent elements on the grid, can be a tuple for different distances in height and width.
        shape: x, y shape of the grid (see np.reshape).
        align_x: x alignment along (origin, xmin, xmax, center).
        align_y: y alignment along (origin, ymin, ymax, center).
        rotation: for each component in degrees.
        mirror: horizontal mirror y axis (x, 1) (1, 0). most common mirror.
        labels: list of labels for each component.
        flex: use minimal row height and column width where possible.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.grid_with_text(
            [gf.components.rectangle(size=(6, 4)), gf.components.circle(radius=3)],
            text_prefix="R",
            text_anchors=("nc",),
            text_offsets=((0, 2),),
        )
        c.plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component

    component_list = [
        c if isinstance(c, Component) else get_component(c) for c in components
    ]
    text_offsets = text_offsets or ((0, 0),)
    text_anchors = text_anchors or ("center",)
    labels_not_none: list[str | None] = (
        list(labels) if labels else [None] * len(component_list)
    )
    if len(labels_not_none) != len(component_list):
        raise ValueError(
            f"Number of labels {len(labels_not_none)} must match number of components {len(component_list)}"
        )

    c = Component()
    references = _place_grid(
        c, component_list, spacing, shape, align_x, align_y, rotation, mirror, flex
    )
    for i, reference in enumerate(references):
        c.add_ports(reference.ports, prefix=f"{i}_")
        text_string = labels_not_none[i] or f"{text_prefix}_{i}"
        if not text:
            continue
        for text_offset, text_anchor in zip_longest(text_offsets, text_anchors):
            label = c << get_component(text, text=text_string)
            if text_mirror:
                label.mirror_x()
            if text_rotation:
                label.rotate(text_rotation)
            ox, oy = text_offset or (0, 0)
            ax, ay = _anchor(reference, text_anchor or "center")
            label.dmove((ox + ax, oy + ay))
    return c
