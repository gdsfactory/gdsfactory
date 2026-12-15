from collections.abc import Mapping, Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory._stub import stub
from gdsfactory.component_functions.containers.pack_doe import generate_doe

__all__ = ["generate_doe", "pack_doe", "pack_doe_grid"]


@gf.cell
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
def pack_doe(*args: object, **kwargs: object) -> None:
    """gdsfactory9's ``pack_doe``; gdsfactory10 has ``pack_doe_grid``."""
