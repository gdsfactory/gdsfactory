import itertools
import gdsfactory as gf
from gdsfactory._stub import stub
from gdsfactory.component_functions.containers._helpers import _as_component
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.containers.pack_doe import (
    _generate_doe,
    _grid_refs,
    _grid,
    ANCHORS,
    _anchor,
    _grid_with_text,
)
from gdsfactory.component_functions.containers.pack_doe import generate_doe


@gf.cell
def pack_doe_grid(
    doe="straight",
    settings={"length": (5.0,)},
    do_permutations=False,
    function="",
    with_text=False,
    spacing=(5.0, 5.0),
    shape=(),
    align_x="center",
    align_y="center",
    rotation=0,
    mirror=False,
    text="text_rectangular",
    text_prefix="",
    text_offsets=(),
    text_anchors=(),
    text_mirror=False,
    text_rotation=0,
    labels=(),
):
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
    return cf.pack_doe_grid(
        doe=doe,
        settings=settings,
        do_permutations=do_permutations,
        function=function,
        with_text=with_text,
        spacing=spacing,
        shape=shape,
        align_x=align_x,
        align_y=align_y,
        rotation=rotation,
        mirror=mirror,
        text=text,
        text_prefix=text_prefix,
        text_offsets=text_offsets,
        text_anchors=text_anchors,
        text_mirror=text_mirror,
        text_rotation=text_rotation,
        labels=labels,
    )


@stub(reason="needs: port")
def pack_doe(*args, **kwargs):
    """gdsfactory9's ``pack_doe``; gdsfactory10 has ``pack_doe_grid``."""
