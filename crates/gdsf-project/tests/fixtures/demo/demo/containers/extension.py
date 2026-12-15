import math
import gdsfactory as gf
import numpy as np
from gdsfactory.functions import DEG2RAD
from gdsfactory.component_functions.mmis.mmi1x2 import mmi1x2
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.containers.extension import (
    ExtendPortsOptions,
    line,
    move_polar_rad_copy,
)
from typing import Unpack


@gf.cell
def extend_ports(
    component="mmi1x2",
    length=5.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    extension=None,
    port_names=None,
    extension_port_names=None,
    auto_taper=True,
    centered=False,
    allow_width_mismatch=False,
    port1=None,
    port2=None,
    port_type="optical",
    **kwargs: Unpack[ExtendPortsOptions],
):
    """Returns a new component with some ports extended.

    You can define extension Spec
    defaults to port cross_section of each port to extend.

    Args:
        component: component to extend ports.
        length: extension length, added after any automatic taper, so the total extension is taper_length + length when a taper is inserted.
        cross_section: extension cross_section, defaults to port cross_section if port has no cross_section it creates one using width and layer.
        extension: function to extend ports (defaults to a straight).
        port_names: list of ports names to extend, if None it extends all ports.
        extension_port_names: extension port names add to the new component.
        auto_taper: if True adds automatic tapers.
        centered: if True centers rectangle at (0, 0).
        allow_width_mismatch: allow width mismatches.
        port1: extension input port name.
        port2: extension output port name.
        port_type: type of the ports to extend.

    Keyword Args:
        layer: port GDS layer.
        prefix: port name prefix.
        orientation: in degrees.
        width: port width.
        layers_excluded: List of layers to exclude.
        port_type: optical, electrical, ....
        clockwise: if True, sort ports clockwise, False: counter-clockwise.

    Notes:
        A copy of `component` with a `length`-long `cross_section` straight (or
        `extension`) on the named ports, each keeping its name (the extension's far
        end is the new port). `auto_taper` plants a taper when the extension's
        width mismatches a port's; `centered` centres the copy on the origin.
    """
    return cf.extend_ports(
        component=component,
        length=length,
        cross_section=cross_section,
        extension=extension,
        port_names=port_names,
        extension_port_names=extension_port_names,
        auto_taper=auto_taper,
        centered=centered,
        allow_width_mismatch=allow_width_mismatch,
        port1=port1,
        port2=port2,
        port_type=port_type,
        straight="straight",
        **kwargs,
    )
