"""tapers.taper_from_csv: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._taper_data import TAPERS
from gdsfactory.component_functions.tapers._helpers import at_width

__all__ = [
    "taper_0p5_to_3_l36",
    "taper_from_csv",
    "taper_w10_l100",
    "taper_w10_l150",
    "taper_w10_l200",
    "taper_w11_l200",
    "taper_w12_l200",
]


def _band_edges(
    cross_section: gf.cross_section.CrossSectionSpec, widths: list[float]
) -> tuple[
    list[tuple[tuple[int, int], list[float], list[float]]],
    gf.CrossSection,
    gf.CrossSection,
]:
    """Per band, the lower and upper edge at each of `widths`, evaluated at
    that width so a slab or cladding derived from the core follows it."""
    from gdsfactory.pdk import cross_section_factory

    # Keep the actual sampled faces for the ports. Rebuilding them from a
    # scalar width loses an offset core and can change the factory settings.
    start = at_width(cross_section, widths[0])
    end = start if widths[-1] == widths[0] else at_width(cross_section, widths[-1])
    initial = start.bands()
    # The library strip has just one centered band. Snap each sample exactly
    # as its factory does without building hundreds of intermediate profiles.
    # A PDK can redefine even the name "strip", so check the factory too.
    if (
        isinstance(cross_section, str)
        and cross_section == "strip"
        and cross_section_factory(cross_section) is gf.cross_section.strip
    ):
        half = [gf._gdsf._snap_width(width) / 2 for width in widths]
        return [(initial[0][0], [-h for h in half], half)], start, end
    layers = [layer for layer, _, _ in initial]
    edges = [(layer, [], []) for layer in layers]
    cache = {widths[0]: initial}
    for width in widths:
        bands = cache.get(width)
        if bands is None:
            bands = (
                end if width == widths[-1] else at_width(cross_section, width)
            ).bands()
            if [layer for layer, _, _ in bands] != layers:
                raise ValueError(
                    "taper_from_csv needs a cross-section whose bands do not change with width"
                )
            cache[width] = bands
        for (layer, lows, highs), (_, low, high) in zip(edges, bands, strict=True):
            lows.append(low)
            highs.append(high)
    return edges, start, end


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
        CSV at `filepath` when given. The table gives the core width. A band
        whose factory derives it from `width`, such as a slab, follows it, and
        the ports sit on `cross_section` at the end widths.
    """
    if filepath is not None:
        import csv

        with open(filepath, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        xs = [float(row["x"]) * 1e6 for row in rows]
        ys = [round(float(row["width"]) * 1e6 / 2, 3) for row in rows]
    else:
        xs, ys = TAPERS[name]
    c = gf.Component("taper_from_csv")
    xs = [float(x) for x in xs]
    edges, start, end = _band_edges(cross_section, [2 * float(y) for y in ys])
    for layer, lows, highs in edges:
        points = [(x, -low) for x, low in zip(xs, lows)]
        points += [(x, -high) for x, high in zip(xs, highs)][::-1]
        c.add_polygon(points, layer)
    c.add_port("o1", xs[0], 0, 180, start, mirror=start.is_asymmetric())
    c.add_port("o2", xs[-1], 0, 0, end)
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
