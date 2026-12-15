import gdsfactory as gf
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.layers import layer_name
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def dbr_tapered(
    length=10.0,
    period=0.85,
    dc=0.5,
    w1=0.4,
    w2=1.0,
    taper_length=20.0,
    fins=False,
    fin_size=(0.2, 0.05),
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Distributed Bragg Reflector Cell class.

    Tapers the input straight to a
    periodic straight structure with varying width (1-D photonic crystal).

    Args:
        length:
        period:
        dc:
        w1:
        w2:
        taper_length:
        fins:
        fin_size:
        cross_section:

       length: Length of the DBR region.
       period: Period of the repeated unit.
       dc: Duty cycle of the repeated unit (must be a float between 0 and 1.0).
       w1: thin section width. w1 = 0 corresponds to disconnected periodic blocks.
       w2: wide section width.
       taper_length: between the input/output straight and the DBR region.
       fins: If `True`, adds fins to the input/output straights.
       fin_size: Specifies the x- and y-size of the `fins`. Defaults to 200 nm x 50 nm
       cross_section: cross_section spec.

    ```text
                 period
        <-----><-------->
                _________
        _______|
    ```

    ```text
          w1       w2       ...  n times
        _______
               |_________
    ```

    Notes:
        A tapered DBR: a `w1` straight of `length` centred on the origin,
        tapered to `w2` over `taper_length` at both ends, under a row of `w2`
        teeth `period` apart (duty cycle `dc`), with optional fins at the ends.
    """
    return cf.dbr_tapered(
        length=length,
        period=period,
        dc=dc,
        w1=w1,
        w2=w2,
        taper_length=taper_length,
        fins=fins,
        fin_size=fin_size,
        cross_section=cross_section,
        rectangle="rectangle",
        straight="straight",
        taper="taper",
    )
