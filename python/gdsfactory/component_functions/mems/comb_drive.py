"""mems.comb_drive: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box

__all__ = ["comb_drive"]


def comb_drive(
    finger_width: float = 0.5,
    finger_length: float = 10.0,
    finger_gap: float = 0.5,
    n_fingers: int = 20,
    finger_overlap: float = 5.0,
    shuttle_width: float = 5.0,
    shuttle_length: float = 30.0,
    spring_width: float = 0.5,
    spring_length: float = 20.0,
    n_spring_folds: int = 4,
    anchor_size: float = 10.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a comb drive actuator with interdigitated fingers and folded springs.

    A central shuttle with comb fingers on both sides, fixed electrodes
    with interleaving fingers, and folded springs connecting the shuttle
    to corner anchor pads.

    Args:
        finger_width: width of each comb finger.
        finger_length: length of each comb finger.
        finger_gap: gap between adjacent moving and fixed fingers.
        n_fingers: number of moving fingers on each side.
        finger_overlap: overlap length between moving and fixed fingers in the actuation direction.
        shuttle_width: width (vertical) of the shuttle mass.
        shuttle_length: length (horizontal) of the shuttle mass.
        spring_width: width of spring beam segments.
        spring_length: length of each spring fold segment.
        n_spring_folds: number of folds in each folded spring.
        anchor_size: size of each square anchor pad.
        layer: layer spec.

    Notes:
        A comb drive: a shuttle with fingers on both sides between fixed
        combs, held by four folded springs ending in anchors.
    """
    c = gf.Component("comb_drive")
    lay = get_layer(layer)
    shw, shl = shuttle_width / 2, shuttle_length / 2
    _box(c, lay, -shl, -shw, shl, shw)
    pitch = 2 * (finger_width + finger_gap)
    height = n_fingers * pitch
    start_y = -height / 2
    for i in range(n_fingers):
        fy = start_y + i * pitch
        _box(c, lay, shl, fy, shl + finger_length, fy + finger_width)
        _box(c, lay, -shl - finger_length, fy, -shl, fy + finger_width)
    bar_x = shl + 2 * finger_length - finger_overlap
    _box(
        c,
        lay,
        bar_x,
        -height / 2 - shuttle_width,
        bar_x + shuttle_width,
        height / 2 + shuttle_width,
    )
    _box(
        c,
        lay,
        -bar_x - shuttle_width,
        -height / 2 - shuttle_width,
        -bar_x,
        height / 2 + shuttle_width,
    )
    for i in range(n_fingers):
        fy = start_y + i * pitch + finger_width + finger_gap
        _box(c, lay, bar_x - finger_length, fy, bar_x, fy + finger_width)
        _box(c, lay, -bar_x, fy, -bar_x + finger_length, fy + finger_width)
    fold_pitch = spring_width + finger_gap
    sw = spring_width / 2
    for y_sign in (1, -1):
        for x_sign in (1, -1):
            x, y, direction = x_sign * shl * 0.5, y_sign * shw, y_sign
            for fold in range(n_spring_folds):
                y_end = y + direction * spring_length
                _box(c, lay, x - sw, y, x + sw, y_end)
                if fold < n_spring_folds - 1:
                    next_x = x + x_sign * fold_pitch
                    _box(
                        c,
                        lay,
                        min(x, next_x) - sw,
                        y_end - sw,
                        max(x, next_x) + sw,
                        y_end + sw,
                    )
                    x, direction = next_x, -direction
                y = y_end
    for x_sign in (1, -1):
        for y_sign in (1, -1):
            last_x = x_sign * shl * 0.5 + (n_spring_folds - 1) * x_sign * fold_pitch
            last_y = (
                y_sign * (shw + spring_length)
                if n_spring_folds % 2 == 1
                else y_sign * shw
            )
            y0 = last_y - anchor_size / 2 * y_sign + anchor_size * y_sign / 2
            y1 = last_y + anchor_size / 2 * y_sign + anchor_size * y_sign / 2
            _box(c, lay, last_x - anchor_size / 2, y0, last_x + anchor_size / 2, y1)
    return c
