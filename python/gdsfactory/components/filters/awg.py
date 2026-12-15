import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "awg",
    "free_propagation_region",
    "free_propagation_region_input",
    "free_propagation_region_output",
]


@gf.cell
def free_propagation_region(
    width1: float = 2.0,
    width2: float = 20.0,
    length: float = 20.0,
    wg_width: float = 0.5,
    inputs: int = 1,
    outputs: int = 10,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""Free propagation region.

    Args:
        width1: width of the input region.
        width2: width of the output region.
        length: length of the free propagation region.
        wg_width: waveguide width.
        inputs: number of inputs.
        outputs: number of outputs.
        cross_section: cross_section function.

                 length
                 <-->
                   /|
                  / |
           width1|  | width2
                  \ |
                   \|

    Notes:
        A slab widening from `width1` to `width2` over `length`, as in an AWG:
        `inputs` ports `W<i>` (one: `o1`) on its narrow side and `outputs`
        ports `E<i>` spread over its wide side.
    """
    return cf.free_propagation_region(
        width1=width1,
        width2=width2,
        length=length,
        wg_width=wg_width,
        inputs=inputs,
        outputs=outputs,
        cross_section=cross_section,
    )


@gf.cell
def free_propagation_region_input(
    width1: float = 2.0,
    width2: float = 20.0,
    length: float = 20.0,
    wg_width: float = 0.5,
    inputs: int = 1,
    outputs: int = 10,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""A `free_propagation_region` with one input.

    Args:
        width1: width of the input region.
        width2: width of the output region.
        length: length of the free propagation region.
        wg_width: waveguide width.
        inputs: number of inputs.
        outputs: number of outputs.
        cross_section: cross_section function.

                 length
                 <-->
                   /|
                  / |
           width1|  | width2
                  \ |
                   \|
    """
    return cf.free_propagation_region_input(
        width1=width1,
        width2=width2,
        length=length,
        wg_width=wg_width,
        inputs=inputs,
        outputs=outputs,
        cross_section=cross_section,
    )


@gf.cell
def free_propagation_region_output(
    width1: float = 10.0,
    width2: float = 20.0,
    length: float = 20.0,
    wg_width: float = 0.5,
    inputs: int = 10,
    outputs: int = 10,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""A `free_propagation_region` with ten inputs over a 10 um side.

    Args:
        width1: width of the input region.
        width2: width of the output region.
        length: length of the free propagation region.
        wg_width: waveguide width.
        inputs: number of inputs.
        outputs: number of outputs.
        cross_section: cross_section function.

                 length
                 <-->
                   /|
                  / |
           width1|  | width2
                  \ |
                   \|
    """
    return cf.free_propagation_region_output(
        width1=width1,
        width2=width2,
        length=length,
        wg_width=wg_width,
        inputs=inputs,
        outputs=outputs,
        cross_section=cross_section,
    )


@gf.cell
def awg(
    arms: int = 10,
    outputs: int = 3,
    free_propagation_region_input_function: gt.ComponentSpecOrComponent = "free_propagation_region_input",
    free_propagation_region_output_function: gt.ComponentSpecOrComponent = "free_propagation_region_output",
    fpr_spacing: float = 50.0,
    arm_spacing: float = 1.0,
    length_increment: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns an Arrayed Waveguide grating.

    To simulate you can use
    <https://github.com/dnrobin/awg-python>

    Args:
        arms: number of arms.
        outputs: number of outputs.
        free_propagation_region_input_function: for input.
        free_propagation_region_output_function: for output.
        fpr_spacing: x separation between input/output free propagation region.
        arm_spacing: y separation between arms (used when length_increment == 0).
        length_increment: constant length step dL (um); when > 0 the arms form a nested fan where arm i is exactly i*dL longer than arm 0 -- the property that makes an AWG disperse light by wavelength.
        cross_section: cross_section function.

    Notes:
        An arrayed waveguide grating: two free-propagation regions, their arms
        joined by a `route_bundle`, as gdsfactory9's `awg` with `length_increment=0`.
    """
    return cf.awg(
        arms=arms,
        outputs=outputs,
        free_propagation_region_input_function=free_propagation_region_input_function,
        free_propagation_region_output_function=free_propagation_region_output_function,
        fpr_spacing=fpr_spacing,
        arm_spacing=arm_spacing,
        length_increment=length_increment,
        cross_section=cross_section,
    )
