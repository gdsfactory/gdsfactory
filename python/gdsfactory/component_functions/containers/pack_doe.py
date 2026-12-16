"""containers.pack_doe: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import itertools
from collections.abc import Mapping, Sequence
from typing import TypedDict, Unpack

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._resolve import _is_component_spec
from gdsfactory._stub import stub
from gdsfactory.component_functions.containers._helpers import _as_component

__all__ = ["ANCHORS", "generate_doe", "pack_doe", "pack_doe_grid"]


def _generate_doe(
    doe: gt.ComponentSpecOrComponent,
    settings: Mapping[str, Sequence[object]],
    do_permutations: bool = False,
    function: gt.ComponentSpecOrComponent | None = None,
) -> tuple[list[gf.Component], list[dict[str, object]]]:
    """A DOE's components and their settings: `settings` zipped column-wise, or
    its product when `do_permutations`. `function`, when given, wraps each
    component."""
    if do_permutations:
        settings_list = [
            dict(zip(settings, values))
            for values in itertools.product(*settings.values())
        ]
    else:
        settings_list = [
            dict(zip(settings, values)) for values in zip(*settings.values())
        ]

    def build(**values: object) -> gf.Component:
        # `settings` is a keyword of get_component itself, not a cell parameter.
        overrides = values.pop("settings", None)
        if overrides is not None and not isinstance(overrides, dict):
            raise TypeError("DOE settings overrides must be a dictionary")
        cell = gf.get_component(doe, settings=overrides, **values)
        return cell if function is None else gf.get_component(function, cell)

    component_list = [build(**values) for values in settings_list]
    return component_list, settings_list


class _GridOptions(TypedDict, total=False):
    spacing: tuple[float, float]
    shape: tuple[int, int] | None
    align_x: str
    align_y: str
    rotation: int
    mirror: bool


def _grid_refs(
    components: Sequence[gt.ComponentSpecOrComponent],
    spacing: tuple[float, float] = (5.0, 5.0),
    shape: tuple[int, int] | None = None,
    align_x: str = "center",
    align_y: str = "center",
    rotation: int = 0,
    mirror: bool = False,
) -> tuple[gf.Component, list[gf.Instance]]:
    """Place `components` on a grid in a new component (gdsfactory9's `grid`,
    reimplemented without kfactory): every cell is as wide as the widest
    component plus `spacing` and as tall as the tallest plus `spacing`, and
    each component is aligned in its cell. Returns the component and its placed
    references, in order."""
    c = gf.Component("grid")
    space_x, space_y = (
        spacing if isinstance(spacing, (tuple, list)) else (spacing, spacing)
    )
    rows = (
        components
        if components and isinstance(components[0], (list, tuple))
        else [list(components)]
    )
    if shape is not None:
        flat = [component for row in rows for component in row]
        if len(flat) > shape[0] * shape[1]:
            raise ValueError(f"shape {shape} is smaller than {len(flat)} components")
        flat += [None] * (shape[0] * shape[1] - len(flat))
        rows = [
            flat[index * shape[1] : (index + 1) * shape[1]] for index in range(shape[0])
        ]

    placed, boxes = [], []
    for row in rows:
        row_refs, row_boxes = [], []
        for spec in row:
            if spec is None:
                row_refs.append(None)
                row_boxes.append(None)
                continue
            if not _is_component_spec(spec):
                raise TypeError(f"invalid grid component: {spec!r}")
            ref = c << _as_component(spec)
            if rotation:
                ref.rotate(rotation)
            if mirror:
                ref.mirror()
            row_refs.append(ref)
            (left, bottom), (right, top) = ref.bbox
            row_boxes.append((left, bottom, right, top))
        placed.append(row_refs)
        boxes.append(row_boxes)

    w = max(
        (box[2] - box[0] + space_x for row in boxes for box in row if box), default=0.0
    )
    h = max(
        (box[3] - box[1] + space_y for row in boxes for box in row if box), default=0.0
    )
    x0 = y0 = 0.0
    for row_refs, row_boxes in zip(placed, boxes):
        y0 += h / 2
        for ref, box in zip(row_refs, row_boxes):
            x0 += w / 2
            if ref is not None:
                (left, bottom), (right, top) = ref.bbox
                if align_x == "xmin":
                    x = x0 - left
                elif align_x == "xmax":
                    x = x0 - right
                elif align_x == "origin":
                    x = x0 - ref.origin[0]
                else:
                    x = x0 - (left + right) / 2
                if align_y == "ymin":
                    y = y0 - bottom
                elif align_y == "ymax":
                    y = y0 - top
                elif align_y == "origin":
                    y = y0 - ref.origin[1]
                else:
                    y = y0 - (bottom + top) / 2
                ref.move((0.0, 0.0), (x, y))
            x0 += w / 2
        y0 += h / 2
        x0 = 0.0

    refs = [ref for row in placed for ref in row if ref is not None]
    return c, refs


def _grid(
    components: Sequence[gt.ComponentSpecOrComponent], **kwargs: Unpack[_GridOptions]
) -> gf.Component:
    """`_grid_refs` with each component's ports prefixed by its index."""
    c, refs = _grid_refs(components, **kwargs)
    for index, ref in enumerate(refs):
        c.add_ports(ref.ports, prefix=f"{index}_")
    return c


ANCHORS = {
    "center": (0.5, 0.5),
    "cc": (0.5, 0.5),
    "nc": (0.5, 1.0),
    "sc": (0.5, 0.0),
    "ne": (1.0, 1.0),
    "nw": (0.0, 1.0),
    "se": (1.0, 0.0),
    "sw": (0.0, 0.0),
    "ce": (1.0, 0.5),
    "cw": (0.0, 0.5),
    "n": (0.5, 1.0),
    "s": (0.5, 0.0),
    "e": (1.0, 0.5),
    "w": (0.0, 0.5),
    "c": (0.5, 0.5),
}


def _anchor(
    box: tuple[tuple[float, float], tuple[float, float]], anchor: str
) -> tuple[float, float]:
    """The point on a bounding box gdsfactory9's `size_info` anchor names."""
    (left, bottom), (right, top) = box
    fx, fy = ANCHORS[anchor]
    return left + (right - left) * fx, bottom + (top - bottom) * fy


def _grid_with_text(
    components: Sequence[gt.ComponentSpecOrComponent],
    text: str = "text_rectangular",
    text_prefix: str = "",
    text_offsets: Sequence[tuple[float, float]] | None = None,
    text_anchors: Sequence[str] | None = None,
    text_mirror: bool = False,
    text_rotation: int = 0,
    labels: Sequence[str] | None = None,
    **kwargs: Unpack[_GridOptions],
) -> gf.Component:
    """`_grid` with a text label placed on each component (gdsfactory9's
    `grid_with_text`)."""
    c, refs = _grid_refs(components, **kwargs)
    for index, ref in enumerate(refs):
        c.add_ports(ref.ports, prefix=f"{index}_")
    text_offsets = text_offsets or ((0.0, 0.0),)
    text_anchors = text_anchors or ("center",)
    labels = list(labels) if labels else [None] * len(refs)
    if len(labels) != len(refs):
        raise ValueError(
            f"Number of labels {len(labels)} must match number of components {len(refs)}"
        )
    for index, ref in enumerate(refs):
        label = labels[index] or f"{text_prefix}_{index}"
        for text_offset, text_anchor in itertools.zip_longest(
            text_offsets, text_anchors
        ):
            if text is None:
                continue
            placed = c << gf.get_component(text, text=label)
            if text_mirror:
                placed.mirror()
            if text_rotation:
                placed.rotate(text_rotation)
            ax, ay = _anchor(ref.bbox, text_anchor or "center")
            ox, oy = text_offset or (0.0, 0.0)
            placed.move((ox + ax, oy + ay))
    return c


def pack_doe_grid(
    doe: gt.ComponentSpecOrComponent | None = "straight",
    settings: Mapping[str, Sequence[object]] = {"length": (5.0,)},
    do_permutations: bool = False,
    function: gt.ComponentSpec = "",
    with_text: bool = False,
    spacing: tuple[float, float] = (5.0, 5.0),
    shape: tuple[int, int] | tuple[()] = (),
    align_x: str = "center",
    align_y: str = "center",
    rotation: int = 0,
    mirror: bool = False,
    text: str = "text_rectangular",
    text_prefix: str = "",
    text_offsets: Sequence[tuple[float, float]] = (),
    text_anchors: Sequence[str] = (),
    text_mirror: bool = False,
    text_rotation: int = 0,
    labels: Sequence[str] = (),
) -> gf.Component:
    """Packs a component DOE (Design of Experiment) using grid.

    Args:
        doe: function to return Components.
        settings: component settings.
        do_permutations: for each setting.
        function: to apply to component (add padding, grating couplers).
        with_text: includes text label.
        spacing:
        shape:
        align_x:
        align_y:
        rotation:
        mirror:
        text:
        text_prefix:
        text_offsets:
        text_anchors:
        text_mirror:
        text_rotation:
        labels:

    Keyword Args:
        spacing: between adjacent elements on the grid, can be a tuple for
        different distances in height and width.
        separation: If True, guarantees elements are separated with fixed spacing
        if False, elements are spaced evenly along a grid.
        shape: x, y shape of the grid (see np.reshape).
        If no shape and the list is 1D, if np.reshape were run with (1, -1).
        align_x: {'x', 'xmin', 'xmax'} for x (column) alignment along.
        align_y: {'y', 'ymin', 'ymax'} for y (row) alignment along.
        edge_x: {'x', 'xmin', 'xmax'} for x (column) (ignored if separation = True).
        edge_y: {'y', 'ymin', 'ymax'} for y (row) (ignored if separation = True).
        rotation: for each component in degrees.
        h_mirror: horizontal mirror y axis (x, 1) (1, 0). most common mirror.
        v_mirror: vertical mirror using x axis (1, y) (0, y).

    Notes:
        Packs a component DOE (Design of Experiment) on a grid: `settings`, as
        `(name, values)` pairs, is zipped column-wise (or all products with
        `do_permutations`), the resulting components placed with `spacing`,
        optionally labelled (`with_text`). Records the component names and
        settings in `info`.
    """
    if doe is None:
        raise TypeError("DOE requires a component specification")
    settings = dict(settings) or {"length": (5.0,)}
    component_list, settings_list = _generate_doe(
        doe, settings, do_permutations, function or None
    )
    if with_text:
        c = _grid_with_text(
            component_list,
            text=text,
            text_prefix=text_prefix,
            text_offsets=text_offsets or None,
            text_anchors=text_anchors or None,
            text_mirror=text_mirror,
            text_rotation=text_rotation,
            labels=labels or None,
            spacing=spacing,
            shape=shape or None,
            align_x=align_x,
            align_y=align_y,
            rotation=rotation,
            mirror=mirror,
        )
    else:
        c = _grid(
            component_list,
            spacing=spacing,
            shape=shape or None,
            align_x=align_x,
            align_y=align_y,
            rotation=rotation,
            mirror=mirror,
        )
    c.info["doe_names"] = [component.name for component in component_list]
    c.info["doe_settings"] = settings_list
    return c


generate_doe = _generate_doe


@stub(reason="needs: port")
def pack_doe(*args: object, **kwargs: object) -> None:
    """Packs a component DOE (Design of Experiment) using pack.

    Args:

    Keyword Args:
        spacing: Minimum distance between adjacent shapes.
        aspect_ratio: (width, height) ratio of the rectangular bin.
        max_size: Limits the size into which the shapes will be packed.
        sort_by_area: Pre-sorts the shapes by area.
        density: Values closer to 1 pack tighter but require more computation.
        precision: Desired precision for rounding vertex coordinates.
        text: Optional function to add text labels.
        text_prefix: for labels. For example. 'A' for 'A1', 'A2'...
        text_offsets: relative to component size info anchor. Defaults to center.
        text_anchors: relative to component (ce cw nc ne nw sc se sw center cc).
        name_prefix: for each packed component (avoids the Unnamed cells warning).
            Note that the suffix contains a uuid so the name will not be deterministic.
        rotation: for each component in degrees.
        h_mirror: horizontal mirror in y axis (x, 1) (1, 0). This is the most common.
        v_mirror: vertical mirror using x axis (1, y) (0, y).

    Notes:
        gdsfactory9's ``pack_doe``; gdsfactory10 has ``pack_doe_grid``.
    """
