# grid

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

2 mirrored callable(s) · 2 with runnable examples.

## `gdsfactory.grid.grid`

```python
def grid(components: ComponentSpecs = ('rectangle', 'triangle'), spacing: Spacing | float = (5.0, 5.0), shape: tuple[int, int] | None = None, align_x: Literal['origin', 'xmin', 'xmax', 'center'] = 'center', align_y: Literal['origin', 'ymin', 'ymax', 'center'] = 'center', rotation: int = 0, mirror: bool = False, flex: bool = False) -> Component
```

*Source: [`python/gdsfactory/grid.py:184`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/grid.py#L184)*

A component holding a 1D or 2D grid of components, as gdsfactory9's.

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

```gdsf
import gdsfactory as gf

sizes = [(2, 8), (12, 2), (4, 4), (6, 6)]
c = gf.grid([gf.components.rectangle(size=s) for s in sizes], shape=(2, 2), flex=True)
c.plot()
```

## `gdsfactory.grid.grid_with_text`

```python
def grid_with_text(components: Sequence[ComponentSpec] = ('rectangle', 'triangle'), text_prefix: str = '', text_offsets: Sequence[Float2] | None = None, text_anchors: Sequence[Anchor] | None = None, text_mirror: bool = False, text_rotation: int = 0, text: ComponentSpec | None = 'text_rectangular', spacing: Spacing | float = (5.0, 5.0), shape: tuple[int, int] | None = None, align_x: Literal['origin', 'xmin', 'xmax', 'center'] = 'center', align_y: Literal['origin', 'ymin', 'ymax', 'center'] = 'center', rotation: int = 0, mirror: bool = False, labels: Sequence[str] | None = None, flex: bool = False) -> Component
```

*Source: [`python/gdsfactory/grid.py:238`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/grid.py#L238)*

A grid of components with text labels, as gdsfactory9's.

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
