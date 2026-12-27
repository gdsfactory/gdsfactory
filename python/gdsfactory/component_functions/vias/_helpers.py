"""vias._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf


def _fit_count(room: float, pitch: float) -> int:
    """How many vias fit at `pitch` when `room` is left beside the first one;
    at least one."""
    # (1.4 - 0.1 - 2 * 0.05) / 0.2 is 5.999...: allow for the float error of
    # an exact fit.
    return max(math.floor(room / pitch + 1e-9) + 1, 1)


def _fill(
    c: "gf.Component",
    size_x: float,
    size_y: float,
    one: gf.Component,
    center: tuple[float, float] = (0.0, 0.0),
) -> None:
    """A grid of `one` filling `size_x` x `size_y`, as many as fit at the via's
    pitch inside its enclosure, centred on `center`. The geometry is
    gdsfactory9's `via_stack`."""
    w = one.info["xsize"]
    h = one.info["ysize"]
    enclosure = one.info["enclosure"]
    pitch_x = one.info["column_pitch"]
    pitch_y = one.info["row_pitch"]
    columns = _fit_count(size_x - w - 2 * enclosure, pitch_x)
    rows = _fit_count(size_y - h - 2 * enclosure, pitch_y)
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
