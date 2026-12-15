import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["wafer"]


@gf.cell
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
    return cf.wafer(
        reticle=reticle,
        cols=cols,
        xspacing=xspacing,
        yspacing=yspacing,
        die_name_col_row=die_name_col_row,
    )
