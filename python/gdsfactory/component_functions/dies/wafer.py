"""dies.wafer: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["wafer"]


def wafer(
    reticle: gt.ComponentSpecOrComponent = "die",
    cols: tuple[int, ...] = (2, 6, 6, 8, 8, 6, 6, 2),
    xspacing: float | None = 0.0,
    yspacing: float | None = 0.0,
    die_name_col_row: bool = False,
) -> gf.Component:
    """Returns complete wafer. Useful for mask aligner steps.

    Args:
        reticle: spec for each wafer reticle.
        cols: how many columns per row.
        xspacing: optional spacing, defaults to reticle.xsize.
        yspacing: optional spacing, defaults to reticle.ysize.
        die_name_col_row: if True, die name is row_col, otherwise is a number

    Notes:
        A wafer of `reticle`s: `cols` dies per row, each row on a pitch of the
        reticle's own size unless `xspacing`/`yspacing`. gdsfactory9 takes the
        reticle as a spec and builds it once per die so each carries its number as
        `die_name`; here it is resolved through the demo's `get_component`.
    """
    c = gf.Component("wafer")
    xspacing = xspacing or gf.get_component(reticle).xsize
    yspacing = yspacing or gf.get_component(reticle).ysize
    get_component = gf.get_component
    reticle_factory = gf.get_cell(reticle) if isinstance(reticle, str) else None
    i = 1
    for col in range(len(cols)):
        for row in range(cols[col]):
            die_name = f"{col + 1}_{row + 1}" if die_name_col_row else str(i)
            ref = c << (
                reticle_factory(die_name=die_name)
                if reticle_factory is not None
                else get_component(reticle, die_name=die_name)
            )
            ref.movex((row - cols[col] / 2) * xspacing)
            ref.movey(col * yspacing)
            i += 1
    return c
