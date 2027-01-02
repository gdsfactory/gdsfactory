"""gdsfactory10's mirror of gdsfactory9's ``pack.py``.

gdsfactory9 packs with rectpack's MaxRects algorithm. gdsfactory10 re-models it with a
shelf packer (rows of components in a bin, a new bin when the height cap is
reached), preserving the component order and port prefixes. The row width is
the one whose packed bounding box is closest to ``aspect_ratio``. The text
labels and the `csvpath` placement file follow gdsfactory9's.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory as gf
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import Anchor, ComponentSpec, Float2


__all__ = ["TextFunction", "pack"]

_CSV_COLUMNS = ("x", "y", "w", "h")


class TextFunction(Protocol):
    """Protocol for a text-component factory, as gdsfactory9's."""

    def __call__(self, text: str) -> gf.Component: ...


def _shelf_bbox(
    sizes: Sequence[tuple[float, float]], spacing: float, width: float
) -> tuple[float, float]:
    """Width and height of packing `sizes` into rows no wider than `width`.

    The same rules as the placement loop in `pack`: a shape that does not fit
    the current row starts the next one, with `spacing` between neighbours.
    """
    x = 0.0
    y = 0.0
    row_height = 0.0
    used_width = 0.0
    for shape_width, shape_height in sizes:
        if x > 0.0 and x + shape_width > width:
            x = 0.0
            y += row_height + spacing
            row_height = 0.0
        row_height = max(row_height, shape_height)
        x += shape_width + spacing
        used_width = max(used_width, x - spacing)
    return used_width, y + row_height


def _row_width(
    sizes: Sequence[tuple[float, float]],
    spacing: float,
    aspect_ratio: tuple[float, float],
    max_width: float | None,
) -> float:
    """Shelf width whose bounding box is closest to `aspect_ratio`.

    Widening the row shortens the packing, and the aspect only changes when
    one more shape fits on a row. `max_width` caps the row.
    """
    if not sizes:
        return 0.0
    width_ratio = float(aspect_ratio[0])
    height_ratio = float(aspect_ratio[1])
    target = width_ratio / height_ratio if height_ratio else 1.0
    if target <= 0.0:
        target = 1.0

    widest = max(shape_width for shape_width, _shape_height in sizes)
    span = sum(shape_width for shape_width, _shape_height in sizes) + spacing * (
        len(sizes) - 1
    )
    high = max(span, widest)
    low = widest
    if max_width is not None:
        high = min(high, float(max_width))
        low = min(low, high)

    def ratio_at(width: float) -> float:
        packed_width, packed_height = _shelf_bbox(sizes, spacing, width)
        if packed_height <= 0.0 or packed_width <= 0.0:
            return target
        return packed_width / packed_height

    # `below` is still taller than the target aspect; `above` meets it.
    # A wider row does not make the packing taller.
    below = low
    above = high
    left, right = low, high
    for _step in range(48):
        if right - left <= 1e-4:
            break
        mid = (left + right) / 2.0
        if ratio_at(mid) < target:
            below = mid
            left = mid
        else:
            above = mid
            right = mid

    def error(width: float) -> tuple[float, float]:
        return abs(ratio_at(width) - target), width

    _error, width = min((error(below), error(above)))
    # A hair past the measured width, so rounding cannot wrap the last shape
    # of the chosen row onto the next one.
    width += 1e-6
    if max_width is not None:
        width = min(width, float(max_width))
    return width


def _rotated_size(component: Component, rotation: int) -> tuple[float, float]:
    """Bounding-box `(xsize, ysize)` of `component` after rotating by `rotation`."""
    angle = rotation % 360
    if angle in (0, 180):
        return component.xsize, component.ysize
    if angle in (90, 270):
        return component.ysize, component.xsize
    from gdsfactory import Component as _Component

    tmp = _Component()
    ref = tmp << component
    ref.rotate(rotation)
    return ref.xsize, ref.ysize


@mirrors("gdsfactory.pack.pack")
def pack(
    component_list: Sequence[ComponentSpec],
    spacing: float = 10.0,
    aspect_ratio: Float2 = (1.0, 1.0),
    max_size: tuple[float | None, float | None] = (None, None),
    sort_by_area: bool = True,
    density: float = 1.1,
    precision: float = 0.01,
    text: TextFunction | None = None,
    text_prefix: str = "",
    text_mirror: bool = False,
    text_rotation: int = 0,
    text_offsets: tuple[Float2, ...] = ((0, 0),),
    text_anchors: tuple[Anchor, ...] = ("cc",),
    name_prefix: str | None = None,
    rotation: int = 0,
    h_mirror: bool = False,
    v_mirror: bool = False,
    add_ports_prefix: bool = True,
    add_ports_suffix: bool = False,
    csvpath: str | None = None,
) -> list[Component]:
    """Pack components into as few components as possible, as gdsfactory9's `pack`.

    Re-modeled: a shelf packer (rows in a bin, a new bin at the height cap)
    rather than rectpack's MaxRects. The row width is chosen so the bin's
    bounding box meets `aspect_ratio` (the default is a square). `density` is
    gdsfactory9's rectpack growth step; the shelf fits in one pass, and a value
    below 1.01 is rejected as there. A component larger than `max_size`
    (with `spacing`) raises `ValueError`, as there.

    Each child is rotated and mirrored, then centred on its slot. With `text`,
    each child gets one `text(f"{text_prefix}{n}")` label per
    `(text_offsets, text_anchors)` pair (`n` counts from 1 across all bins),
    its origin on that anchor of the child's bounding box plus the offset.
    gdsfactory9 also writes the label into the child's `info['text_label']`;
    gdsfactory10 does not, as the child is an immutable store cell.

    With `csvpath`, a row `name,x,y,w,h` (gdsfactory9's units: `precision`
    steps, `w`/`h` including `spacing`) is kept per placed child, keyed
    `f"{component.name}_{i}"` (`i` counts from 0 across all bins). A row already
    in the file overrides the packer's slot, so a saved packing is reproduced; the
    file is rewritten with every row.

    Args:
        component_list: list or tuple.
        spacing: Minimum distance between adjacent shapes.
        aspect_ratio: (width, height) ratio of the rectangular bin.
        max_size: Limits the size into which the shapes will be packed.
        sort_by_area: Pre-sorts the shapes by area.
        density: Values closer to 1 pack tighter but require more computation.
        precision: Desired precision for rounding vertex coordinates.
        text: Optional function to add text labels.
        text_prefix: for labels. For example. 'A' will produce 'A1', 'A2', ...
        text_mirror: if True mirrors text.
        text_rotation: Optional text rotation.
        text_offsets: relative to component size info anchor. Defaults to center.
        text_anchors: relative to component (ce cw nc ne nw sc se sw center cc).
        name_prefix: for each packed component (avoids the Unnamed cells warning). Note that the suffix contains a uuid so the name will not be deterministic.
        rotation: optional component rotation in degrees.
        h_mirror: horizontal mirror in y axis (x, 1) (1, 0). This is the most common.
        v_mirror: vertical mirror using x axis (1, y) (0, y).
        add_ports_prefix: adds port names with prefix.
        add_ports_suffix: adds port names with suffix.
        csvpath: optional path to save the packed component list as a CSV file.

    Returns:
        Result of type `list[Component]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        from functools import partial

        bins = gf.pack(
            [gf.components.rectangle(size=(w, 5)) for w in (5, 10, 15, 20)],
            spacing=2,
            text=partial(gf.components.text, size=2),
            text_prefix="R",
            text_anchors=("nc",),
            text_offsets=((0, 1),),
        )
        bins[0].plot()
        ```
    """
    import csv
    import math
    import pathlib

    from gdsfactory import Component
    from gdsfactory._resolve import get_component
    from gdsfactory.grid import _anchor

    rows: dict[str, tuple[float, float, float, float]] = {}
    if csvpath and pathlib.Path(csvpath).exists():
        with open(csvpath, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows[row["name"]] = tuple(float(row[key]) for key in _CSV_COLUMNS)

    if density < 1.01:
        raise ValueError(
            "pack() `density` argument is too small. "
            "The density argument must be >= 1.01"
        )
    max_steps = tuple(
        math.inf if value is None else float(value) / precision for value in max_size
    )

    components = [
        c if isinstance(c, Component) else get_component(c) for c in component_list
    ]
    items = [
        (component, _rotated_size(component, rotation)) for component in components
    ]
    for component, (cx, cy) in items:
        w = int((cx + spacing) / precision)
        h = int((cy + spacing) / precision)
        if w > max_steps[0]:
            raise ValueError(
                f"pack() failed because Component {component.name!r} has x dimension "
                "larger than `max_size` and cannot be packed.\n"
                f"xsize = {cx}, max_xsize = {int(precision * w)}"
            )
        if h > max_steps[1]:
            raise ValueError(
                f"pack() failed because Component {component.name!r} has y dimension "
                "larger than `max_size` and cannot be packed.\n"
                f"ysize = {cy}, max_ysize = {int(precision * h)}"
            )
    if sort_by_area:
        items.sort(key=lambda item: item[1][0] * item[1][1], reverse=True)
    sizes = [size for _component, size in items]
    width = _row_width(sizes, spacing, aspect_ratio, max_size[0])

    # The shelf slots: (bin, x, y) of each component's rotated box.
    slots = []
    bin_index = 0
    x = y = row_height = 0.0
    for _component, (cx, cy) in items:
        if x > 0 and x + cx > width:
            x = 0.0
            y += row_height + spacing
            row_height = 0.0
        if max_size[1] is not None and y + cy > max_size[1] and slots:
            bin_index += 1
            x = y = row_height = 0.0
        slots.append((bin_index, x, y))
        x += cx + spacing
        row_height = max(row_height, cy)

    bins = [Component() for _ in range(bin_index + 1)] if items else [Component()]
    index = 0
    for (component, (cx, cy)), (slot_bin, x, y) in zip(items, slots):
        packed = bins[slot_bin]
        w = int((cx + spacing) / precision)
        h = int((cy + spacing) / precision)
        # `index` counts over all bins: gdsfactory9 restarts it in each bin, where
        # a repeated component then takes its namesake's slot in an earlier bin.
        name = f"{component.name}_{index}"
        # gdsfactory's slot: `(x, y, w, h)` in `precision` steps, `w`/`h`
        # including `spacing`, centred at `(x + w/2 + spacing/2) * precision`.
        rx, ry, rw, rh = rows.setdefault(
            name, (round(x / precision), round(y / precision), w, h)
        )
        center = (
            (rx + rw / 2 + spacing / 2) * precision,
            (ry + rh / 2 + spacing / 2) * precision,
        )
        reference = packed << component
        if rotation:
            reference.rotate(rotation)
        if h_mirror:
            reference.mirror_x()
        if v_mirror:
            reference.mirror_y()
        reference.center = center
        if add_ports_prefix:
            packed.add_ports(reference.ports, prefix=f"{index}_")
        elif add_ports_suffix:
            packed.add_ports(reference.ports, suffix=f"_{index}")
        else:
            # gdsfactory falls back to a suffix when `add_ports` rejects a name;
            # neither its `add_ports` nor gdsfactory10's rejects one, so the names repeat.
            packed.add_ports(reference.ports)
        index += 1
        if text:
            for text_offset, text_anchor in zip(
                text_offsets, text_anchors, strict=False
            ):
                label = packed << text(f"{text_prefix}{index}")
                if text_mirror:
                    label.mirror_x()
                if text_rotation:
                    label.rotate(text_rotation)
                ax, ay = _anchor(reference, text_anchor)
                label.dmove((text_offset[0] + ax, text_offset[1] + ay))

    if csvpath:
        path = pathlib.Path(csvpath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("name", *_CSV_COLUMNS))
            for name, values in rows.items():
                writer.writerow(
                    (name, *(int(v) if float(v).is_integer() else v for v in values))
                )
    return bins
