import gdsfactory as gf
from gdsfactory.component_functions._taper_data import TAPERS
from gdsfactory.component_functions.tapers._helpers import core, profile
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.tapers.taper_from_csv import _csv_taper


@gf.cell(symbol="taper")
def taper_from_csv(
    name="taper_strip_0p5_3_36",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    filepath=None,
):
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
    return cf.taper_from_csv(name=name, cross_section=cross_section, filepath=filepath)


@gf.cell(symbol="taper")
def taper_0p5_to_3_l36():
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_3_36`.

    Args:
    """
    return cf.taper_0p5_to_3_l36(taper_from_csv="taper_from_csv")


@gf.cell(symbol="taper")
def taper_w10_l100():
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_100`.

    Args:
    """
    return cf.taper_w10_l100(taper_from_csv="taper_from_csv")


@gf.cell(symbol="taper")
def taper_w10_l150():
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_150`.

    Args:
    """
    return cf.taper_w10_l150(taper_from_csv="taper_from_csv")


@gf.cell(symbol="taper")
def taper_w10_l200():
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_200`.

    Args:
    """
    return cf.taper_w10_l200(taper_from_csv="taper_from_csv")


@gf.cell(symbol="taper")
def taper_w11_l200():
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_11_200`.

    Args:
    """
    return cf.taper_w11_l200(taper_from_csv="taper_from_csv")


@gf.cell(symbol="taper")
def taper_w12_l200():
    """`taper_from_csv` on gdsfactory9's `taper_strip_0p5_12_200`.

    Args:
    """
    return cf.taper_w12_l200(taper_from_csv="taper_from_csv")
