"""tapers.taper_from_csv: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._taper_data import TAPERS
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = [
    "taper_0p5_to_3_l36",
    "taper_from_csv",
    "taper_w10_l100",
    "taper_w10_l150",
    "taper_w10_l200",
    "taper_w11_l200",
    "taper_w12_l200",
]


def taper_from_csv(
    name: str = "taper_strip_0p5_3_36",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    filepath: str | None = None,
) -> gf.Component:
    """Returns taper from CSV file.

    Args:
        name:
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        filepath: for CSV file.

    Notes:
        An adiabatic taper whose profile follows gdsfactory9's CSV table `name`
        (position and width in metres, embedded in `demo._taper_data`), or the
        CSV at `filepath` when given.
    """
    cross_section = gf.get_cross_section(cross_section)
    if filepath is not None:
        import csv

        with open(filepath, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        xs = [float(row["x"]) * 1e6 for row in rows]
        ys = [round(float(row["width"]) * 1e6 / 2, 3) for row in rows]
    else:
        xs, ys = TAPERS[name]
    layer, _ = core(cross_section)
    c = gf.Component("taper_from_csv")
    points = [(float(x), float(y)) for x, y in zip(xs, ys)]
    points += [(float(x), -float(y)) for x, y in zip(xs, ys)][::-1]
    c.add_polygon(points, layer)
    c.add_port("o1", xs[0], 0, 180, profile(cross_section, 2 * ys[0], layer))
    c.add_port("o2", xs[-1], 0, 0, profile(cross_section, 2 * ys[-1], layer))
    return c


def _csv_taper(
    cell_name: str, table: str, *, taper_from_csv: gt.ComponentSpecOrComponent
) -> gf.Component:
    c = gf.Component(cell_name)
    c.add_ports((c << gf.get_cell(taper_from_csv)(name=table)).ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def taper_0p5_to_3_l36(*, taper_from_csv: gt.ComponentSpecOrComponent) -> gf.Component:
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_3_36`.

    Args:
    """
    return _csv_taper(
        "taper_0p5_to_3_l36", "taper_strip_0p5_3_36", taper_from_csv=taper_from_csv
    )


def taper_w10_l100(*, taper_from_csv: gt.ComponentSpecOrComponent) -> gf.Component:
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_100`.

    Args:
    """
    return _csv_taper(
        "taper_w10_l100", "taper_strip_0p5_10_100", taper_from_csv=taper_from_csv
    )


def taper_w10_l150(*, taper_from_csv: gt.ComponentSpecOrComponent) -> gf.Component:
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_150`.

    Args:
    """
    return _csv_taper(
        "taper_w10_l150", "taper_strip_0p5_10_150", taper_from_csv=taper_from_csv
    )


def taper_w10_l200(*, taper_from_csv: gt.ComponentSpecOrComponent) -> gf.Component:
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_200`.

    Args:
    """
    return _csv_taper(
        "taper_w10_l200", "taper_strip_0p5_10_200", taper_from_csv=taper_from_csv
    )


def taper_w11_l200(*, taper_from_csv: gt.ComponentSpecOrComponent) -> gf.Component:
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_11_200`.

    Args:
    """
    return _csv_taper(
        "taper_w11_l200", "taper_strip_0p5_11_200", taper_from_csv=taper_from_csv
    )


def taper_w12_l200(*, taper_from_csv: gt.ComponentSpecOrComponent) -> gf.Component:
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_12_200`.

    Args:
    """
    return _csv_taper(
        "taper_w12_l200", "taper_strip_0p5_12_200", taper_from_csv=taper_from_csv
    )
