"""tapers.taper: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.snap import snap_to_grid2x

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


def _face(xs: gf.CrossSection, width: float, layer: tuple[int, int]) -> gf.CrossSection:
    """Resize the primary and spanning bands about their own centres.

    Split the change in integer grid steps so an odd width stays odd. Put
    the spare step on the positive edge, as for a rectangular port.
    """
    dbu = gf.kcl.dbu
    delta = round(gf.snap.snap(width) / dbu) - round(xs.width / dbu)
    if delta == 0 and layer == xs.layer:
        return xs
    primary = xs.core_bands[0]
    bands = xs.bands()
    for i, (band_layer, lo, hi) in enumerate(bands):
        if i == primary or lo < 0 < hi:
            # Keep the centre fixed when possible. For a half-step centre,
            # favour the positive edge only if the new width is odd.
            steps = round((hi - lo) / dbu)
            if steps + delta < 0:
                raise ValueError(f"taper would invert band {i}")
            left = (steps + delta) // 2 - steps // 2
            bands[i] = (
                layer if i == primary else band_layer,
                lo - left * dbu,
                hi + (delta - left) * dbu,
            )
    return gf.CrossSection(
        xs.name,
        bands,
        xs.core_bands,
        xs.radius_min,
        domain=xs.domain,
        simplify=xs.simplify,
    )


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
    """Linear taper with a physical cross-section at each end.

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
        layer of `cross_section` (or `layer`). Bands spanning the spine grow or
        shrink with the core; side bands stay fixed. As gdsfactory9's, a given
        `width2` is snapped to the 2x grid (`snap_to_grid2x`) and a given `port`
        supplies `width1`. `with_bbox` is accepted but has no effect: gdsfactory10's
        profiles carry no bounding-box sections, so there is nothing to draw (and
        gdsfactory9's default `strip` adds none either).
    """
    cross_section = gf.get_cross_section(cross_section)
    if port is not None:
        width1 = port.width
    width2 = snap_to_grid2x(width2, nm=gf.kcl.dbu * 1000) if width2 else width1
    core_layer, _ = core(cross_section)
    lay = get_layer(layer) if layer else core_layer
    start = _face(cross_section, width1, lay)
    end = _face(cross_section, width2, lay)
    c = gf.Component("taper")
    if length:
        # A positive band offset is to the right of the +x spine, i.e. -y.
        for (band_layer, low1, high1), (_, low2, high2) in zip(
            start.bands(), end.bands(), strict=True
        ):
            c.add_polygon(
                [(0, -low1), (length, -low2), (length, -high2), (0, -high1)],
                band_layer,
            )
    c.add_port(
        port_names[0],
        0,
        0,
        180,
        start,
        port_type=port_types[0],
        mirror=start.is_asymmetric(),
    )
    if with_two_ports:
        c.add_port(port_names[1], length, 0, 0, end, port_type=port_types[1])
    return c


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
    *,
    taper: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("taper_strip_to_ridge")
    core_taper = c << gf.get_cell(taper)(
        length=length,
        width1=width1,
        width2=width2,
        layer=layer_wg,
        cross_section=cross_section,
    )
    slab_taper = c << gf.get_cell(taper)(
        length=length,
        width1=w_slab1,
        width2=w_slab2,
        layer=layer_slab,
        cross_section=cross_section,
    )
    if slab_port_layer is not None:
        o2 = gf.rect(get_layer(slab_port_layer), width2)
    elif use_slab_port:
        o2 = slab_taper.ports["o2"].cross_section
    else:
        o2 = core_taper.ports["o2"].cross_section
    c.add_port("o1", port=core_taper.ports["o1"])
    c.add_port("o2", port=core_taper.ports["o2"], cross_section=o2)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def taper_sc_nc(
    width1: float = 0.5,
    width2: float = 1.0,
    length: float = 20.0,
    layer_wg: gt.LayerSpec = "WG",
    layer_nitride: gt.LayerSpec = "WGN",
    width_tip_nitride: float = 0.15,
    width_tip_silicon: float = 0.15,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    taper_strip_to_ridge: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("taper_sc_nc")
    ref = c << gf.get_cell(taper_strip_to_ridge)(
        length=length,
        width1=width1,
        width2=width_tip_silicon,
        w_slab1=width_tip_nitride,
        w_slab2=width2,
        layer_wg=layer_wg,
        layer_slab=layer_nitride,
        cross_section=cross_section,
    )
    c.add_port("o1", port=ref["o1"])
    # The far end is on the nitride, not the silicon tip.
    c.add_port(
        "o2", port=ref["o2"], cross_section=gf.rect(get_layer(layer_nitride), width2)
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def taper_nc_sc(
    width1: float = 1.0,
    width2: float = 0.5,
    length: float = 20.0,
    layer_wg: gt.LayerSpec = "WG",
    layer_nitride: gt.LayerSpec = "WGN",
    width_tip_nitride: float = 0.15,
    width_tip_silicon: float = 0.15,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    taper_sc_nc: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("taper_nc_sc")
    child = gf.get_cell(taper_sc_nc)(
        width1=width2,
        width2=width1,
        length=length,
        layer_wg=layer_wg,
        layer_nitride=layer_nitride,
        width_tip_nitride=width_tip_nitride,
        width_tip_silicon=width_tip_silicon,
        cross_section=cross_section,
    )
    ref = (c << child).mirror_x()
    c.add_port("o1", port=ref["o2"])
    c.add_port("o2", port=ref["o1"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def taper_terminator(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float = 0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `taper` ending at `0.1`, as gdsfactory9's `taper_terminator`.

    Args:
        length: taper length.
        width1: width of the west/left port.
        width2: width of the east/right port. Defaults to width1.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
    """
    cross_section = gf.get_cross_section(cross_section)
    return gf.get_cell(taper)(
        length=length, width1=width1, width2=width2, cross_section=cross_section
    )


def taper_strip_to_slab150(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float = 0.5,
    w_slab1: float = 0.15,
    w_slab2: float = 6.0,
    layer_wg: gt.LayerSpec = "WG",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    taper_strip_to_ridge: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    return gf.get_cell(taper_strip_to_ridge)(
        length=length,
        width1=width1,
        width2=width2,
        w_slab1=w_slab1,
        w_slab2=w_slab2,
        layer_wg=layer_wg,
        layer_slab="SLAB150",
        cross_section=cross_section,
    )


def taper_electrical(
    length: float = 10.0,
    width1: float = 0.5,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing",
    *,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `taper` on the metal profile with `e1`/`e2` ports, as gdsfactory9's
    `taper_electrical`; `width2=None` means the same width as `width1`.

    Args:
        length: taper length.
        width1: width of the west/left port.
        width2: width of the east/right port. Defaults to width1.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("taper_electrical")
    ref = c << gf.get_cell(taper)(
        length=length,
        width1=width1,
        width2=width2 if width2 is not None else width1,
        cross_section=cross_section,
        port_types=("electrical", "electrical"),
    )
    c.add_port("e1", port=ref["o1"], port_type="electrical", keep_mirror=True)
    c.add_port("e2", port=ref["o2"], port_type="electrical", keep_mirror=True)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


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
    c = gf.Component("taper_strip_to_ridge_trenches")
    y0 = width / 2 + trench_width - trench_offset
    yL = width / 2 + trench_width - trench_offset + slab_offset
    wg = get_layer(layer_wg)
    c.add_polygon([(0.0, y0), (length, yL), (length, -yL), (0.0, -y0)], wg)

    ymax0 = width / 2 + trench_width
    ymaxL = width / 2 + trench_width + slab_offset
    trench = get_layer(trench_layer)
    c.add_polygon(
        [(0.0, width / 2), (length, width / 2), (length, ymaxL), (0.0, ymax0)], trench
    )
    c.add_polygon(
        [(0.0, -width / 2), (length, -width / 2), (length, -ymaxL), (0.0, -ymax0)],
        trench,
    )

    core = gf.CrossSection(
        "trench_core", [(wg, -width / 2, width / 2)], domain="optical"
    )
    c.add_port("o1", 0.0, 0.0, 180.0, core)
    c.add_port("o2", length, 0.0, 0.0, core)
    return c
