"""vias._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf


import math

from gdsfactory.component_functions.vias.via import via1, via2, viac


def _fill(c, size_x, size_y, one, center=(0.0, 0.0)):
    """A grid of `one` filling `size_x` x `size_y`, as many as fit at the via's
    pitch inside its enclosure, centred on `center`. The geometry is
    gdsfactory9's `via_stack`."""
    w = one.info["xsize"]
    h = one.info["ysize"]
    enclosure = one.info["enclosure"]
    pitch_x = one.info["column_pitch"]
    pitch_y = one.info["row_pitch"]
    columns = int(math.floor(max(0.0, (size_x - w - 2 * enclosure) / pitch_x + 1))) or 1
    rows = int(math.floor(max(0.0, (size_y - h - 2 * enclosure) / pitch_y + 1))) or 1
    margin_x = (size_x - (columns - 1) * pitch_x - w) / 2
    margin_y = (size_y - (rows - 1) * pitch_y - h) / 2
    if margin_x < enclosure - 1e-9 or margin_y < enclosure - 1e-9:
        raise ValueError(
            f"size ({size_x}, {size_y}) is too small for a via with enclosure {enclosure}"
        )
    x0 = -size_x / 2 + margin_x + w / 2 + center[0]
    y0 = -size_y / 2 + margin_y + h / 2 + center[1]
    c.add_ref(
        one, x0, y0, columns=columns, rows=rows, column_pitch=pitch_x, row_pitch=pitch_y
    )
