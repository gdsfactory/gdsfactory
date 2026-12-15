import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "taper",
    "taper_electrical",
    "taper_nc_sc",
    "taper_sc_nc",
    "taper_strip_to_ridge",
    "taper_strip_to_ridge_trenches",
    "taper_strip_to_slab150",
    "taper_terminator",
]


@gf.cell(symbol="taper")
def taper(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float | None = 0.0,
    layer: gt.LayerSpec = "",
    port: gf.Port | None = None,
    with_two_ports: bool = True,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port_names: tuple[str, str] = ("o1", "o2"),
    port_types: tuple[str, str] = ("optical", "optical"),
    with_bbox: bool = True,
) -> gf.Component:
    """Linear taper, which tapers only the main cross section section.

    Args:
        length: taper length.
        width1: width of the west/left port.
        width2: width of the east/right port. Defaults to width1.
        layer: layer for the taper.
        port: can taper from a port instead of defining width1.
        with_two_ports: includes a second port. False for terminator and edge coupler fiber interface.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        port_names: input and output port names. Second name only used if with_two_ports.
        port_types: input and output port types. Second type only used if with_two_ports.
        with_bbox: box in bbox_layers and bbox_offsets to avoid DRC sharp edges.

    Notes:
        A linear taper from `width1` to `width2` (0 means `width1`), on the core
        layer of `cross_section` (or `layer`). The profile's other bands follow the
        core, keeping their distance from its edges. As gdsfactory9's, a given
        `width2` is snapped to the 2x grid (`snap_to_grid2x`) and a given `port`
        supplies `width1`. `with_bbox` is accepted but has no effect: gdsfactory10's
        profiles carry no bounding-box sections, so there is nothing to draw (and
        gdsfactory9's default `strip` adds none either).
    """
    return cf.taper(
        length=length,
        width1=width1,
        width2=width2,
        layer=layer,
        port=port,
        with_two_ports=with_two_ports,
        cross_section=cross_section,
        port_names=port_names,
        port_types=port_types,
        with_bbox=with_bbox,
    )


@gf.cell(symbol="taper")
def taper_strip_to_ridge(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float = 0.5,
    w_slab1: float = 0.15,
    w_slab2: float = 6.0,
    layer_wg: gt.LayerSpec = "WG",
    layer_slab: gt.LayerSpec = "SLAB90",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    use_slab_port: bool = False,
    slab_port_layer: gt.LayerSpec | None = None,
) -> gf.Component:
    r"""Linear taper from strip to rib.

    Ports carry both waveguide and slab sections for geometry-matched extensions.

    Args:
        length: taper length (um).
        width1: in um.
        width2: in um.
        w_slab1: slab width in um.
        w_slab2: slab width in um.
        layer_wg: for input waveguide.
        layer_slab: for output waveguide with slab.
        cross_section: for input waveguide.
        use_slab_port: if True adds a second port for the slab.
        slab_port_layer: if specified, overrides the layer for the slab port.

    ```text
                      __________________________
                     /           |
             _______/____________|______________
                   /             |
       width1     |w_slab1       | w_slab2  width2
             ______\_____________|______________
                    \            |
                     \__________________________
    ```

    Notes:
        A strip-to-rib transition: the core tapers `width1` -> `width2` while a
        slab grows `w_slab1` -> `w_slab2` under it. The `o2` port carries the core
        profile by default; `use_slab_port` puts the slab taper's own profile on it,
        and `slab_port_layer` overrides the layer of that profile.
    """
    return cf.taper_strip_to_ridge(
        length=length,
        width1=width1,
        width2=width2,
        w_slab1=w_slab1,
        w_slab2=w_slab2,
        layer_wg=layer_wg,
        layer_slab=layer_slab,
        cross_section=cross_section,
        use_slab_port=use_slab_port,
        slab_port_layer=slab_port_layer,
        taper="taper",
    )


@gf.cell(symbol="taper")
def taper_sc_nc(
    width1: float = 0.5,
    width2: float = 1.0,
    length: float = 20.0,
    layer_wg: gt.LayerSpec = "WG",
    layer_nitride: gt.LayerSpec = "WGN",
    width_tip_nitride: float = 0.15,
    width_tip_silicon: float = 0.15,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Taper from strip to nitride.

    Args:
        width1: strip width.
        width2: nitride width.
        length: taper length.
        layer_wg: strip layer.
        layer_nitride: nitride layer.
        width_tip_nitride: tip width for nitride.
        width_tip_silicon: tip width for strip.
        cross_section: cross_section specification.

    Notes:
        A silicon-to-nitride transition: silicon `width1` tapers to a
        `width_tip_silicon` tip while nitride grows from `width_tip_nitride` to
        `width2`; the far port is on the nitride.
    """
    return cf.taper_sc_nc(
        width1=width1,
        width2=width2,
        length=length,
        layer_wg=layer_wg,
        layer_nitride=layer_nitride,
        width_tip_nitride=width_tip_nitride,
        width_tip_silicon=width_tip_silicon,
        cross_section=cross_section,
        taper_strip_to_ridge="taper_strip_to_ridge",
    )


@gf.cell(symbol="taper")
def taper_nc_sc(
    width1: float = 1.0,
    width2: float = 0.5,
    length: float = 20.0,
    layer_wg: gt.LayerSpec = "WG",
    layer_nitride: gt.LayerSpec = "WGN",
    width_tip_nitride: float = 0.15,
    width_tip_silicon: float = 0.15,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Taper from nitride to strip.

    Args:
        width1: nitride width.
        width2: silicon width.
        length: taper length.
        layer_wg: nitride layer.
        layer_nitride: strip layer.
        width_tip_nitride: tip width for nitride.
        width_tip_silicon: tip width for strip.
        cross_section: cross_section specification.

    Notes:
        A nitride-to-silicon transition: `taper_sc_nc` mirrored, from nitride
        `width1` at x=-`length` to silicon `width2` at the origin.
    """
    return cf.taper_nc_sc(
        width1=width1,
        width2=width2,
        length=length,
        layer_wg=layer_wg,
        layer_nitride=layer_nitride,
        width_tip_nitride=width_tip_nitride,
        width_tip_silicon=width_tip_silicon,
        cross_section=cross_section,
        taper_sc_nc="taper_sc_nc",
    )


@gf.cell
def taper_terminator(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float = 0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `taper` ending at `0.1`, as gdsfactory9's `taper_terminator`.

    Args:
        length: taper length.
        width1: width of the west/left port.
        width2: width of the east/right port. Defaults to width1.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
    """
    return cf.taper_terminator(
        length=length,
        width1=width1,
        width2=width2,
        cross_section=cross_section,
        taper="taper",
    )


@gf.cell
def taper_strip_to_slab150(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float = 0.5,
    w_slab1: float = 0.15,
    w_slab2: float = 6.0,
    layer_wg: gt.LayerSpec = "WG",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""A `taper_strip_to_ridge` on `SLAB150`, as gdsfactory9's alias.

    Args:
        length: taper length (um).
        width1: in um.
        width2: in um.
        w_slab1: slab width in um.
        w_slab2: slab width in um.
        layer_wg: for input waveguide.
        cross_section: for input waveguide.

    ```text
                      __________________________
                     /           |
             _______/____________|______________
                   /             |
       width1     |w_slab1       | w_slab2  width2
             ______\_____________|______________
                    \            |
                     \__________________________
    ```
    """
    return cf.taper_strip_to_slab150(
        length=length,
        width1=width1,
        width2=width2,
        w_slab1=w_slab1,
        w_slab2=w_slab2,
        layer_wg=layer_wg,
        cross_section=cross_section,
        taper_strip_to_ridge="taper_strip_to_ridge",
    )


@gf.cell
def taper_electrical(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing",
) -> gf.Component:
    """A `taper` on the metal profile with `e1`/`e2` ports, as gdsfactory9's
    `taper_electrical`; `width2=None` means the same width as `width1`.

    Args:
        length: taper length.
        width1: width of the west/left port.
        width2: width of the east/right port. Defaults to width1.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
    """
    return cf.taper_electrical(
        length=length,
        width1=width1,
        width2=width2,
        cross_section=cross_section,
        taper="taper",
    )


@gf.cell(symbol="taper")
def taper_strip_to_ridge_trenches(
    length: float = 10.0,
    width: float = 0.5,
    slab_offset: float = 3.0,
    trench_width: float = 2.0,
    trench_layer: gt.LayerSpec = "DEEP_ETCH",
    layer_wg: gt.LayerSpec = "WG",
    trench_offset: float = 0.1,
) -> gf.Component:
    """Defines taper using trenches to define the etch.

    Ports carry the core, surrounding waveguide, and both trench sections.

    Args:
        length: in um.
        width: in um.
        slab_offset: in um.
        trench_width: in um.
        trench_layer: trench layer.
        layer_wg: waveguide layer.
        trench_offset: after waveguide in um.

    Notes:
        A taper whose etch is defined by trenches, as gdsfactory9's
        `taper_strip_to_ridge_trenches`.
    """
    return cf.taper_strip_to_ridge_trenches(
        length=length,
        width=width,
        slab_offset=slab_offset,
        trench_width=trench_width,
        trench_layer=trench_layer,
        layer_wg=layer_wg,
        trench_offset=trench_offset,
    )
