# pack

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

1 mirrored callable(s) · 1 with runnable examples.

## `gdsfactory.pack.pack`

```python
def pack(component_list: Sequence[ComponentSpec], spacing: float = 10.0, aspect_ratio: Float2 = (1.0, 1.0), max_size: tuple[float | None, float | None] = (None, None), sort_by_area: bool = True, density: float = 1.1, precision: float = 0.01, text: TextFunction | None = None, text_prefix: str = '', text_mirror: bool = False, text_rotation: int = 0, text_offsets: tuple[Float2, ...] = ((0, 0),), text_anchors: tuple[Anchor, ...] = ('cc',), name_prefix: str | None = None, rotation: int = 0, h_mirror: bool = False, v_mirror: bool = False, add_ports_prefix: bool = True, add_ports_suffix: bool = False, csvpath: str | None = None) -> list[Component]
```

*Source: [`python/gdsfactory/pack.py:122`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/pack.py#L122)*

Pack components into as few components as possible, as gdsfactory9's `pack`.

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
