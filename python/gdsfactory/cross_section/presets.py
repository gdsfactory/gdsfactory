"""Preset cross-section factory functions.

Includes strip, rib, slot, nitride, metal, and other standard waveguide
cross-sections.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorAdded, mirrors
from gdsfactory._stub import stub
from gdsfactory.cross_section.base import (
    CrossSection,
    Section,
    Sections,
    SectionSpec,
)
from gdsfactory.cross_section.utils import (
    MAIN_SECTION_NAME_REMOVED,
    RADIUS_REMOVED,
    XS_ALTERNATIVE,
    cross_section,
    xsection,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory.typings import Floats, IOPorts, LayerSpec, LayerSpecs, PathType


__all__ = [
    "gs",
    "gsg",
    "heater_metal",
    "l_with_trenches",
    "metal1",
    "metal2",
    "metal3",
    "metal_routing",
    "nitride",
    "npp",
    "radius_nitride",
    "radius_rib",
    "rib",
    "rib2",
    "rib_bbox",
    "rib_with_trenches",
    "slot",
    "strip",
    "strip_nitride_tip",
    "strip_no_ports",
    "strip_rib_tip",
]

radius_nitride = 20
radius_rib = 20


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.strip",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def strip(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    radius: float = 10.0,
    radius_min: float = 3.5,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Strip cross_section.

    Args:
        width: main strip width (um).
        layer: main section layer.
        radius: routing bend radius (um).
        radius_min: min acceptable bend radius.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Strip cross_section.
    """
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.rib",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def rib(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    radius: float = radius_rib,
    radius_min: float | None = 7,
    cladding_layers: LayerSpecs = ("SLAB90",),
    cladding_offsets: Floats = (3,),
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = (0.05,),
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Rib cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Rib cross_section.
    """
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.rib_bbox",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def rib_bbox(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    radius: float = radius_rib,
    radius_min: float | None = None,
    bbox_layers: LayerSpecs = ("SLAB90",),
    bbox_offsets: Floats = (3,),
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Rib cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Rib cross_section.
    """
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.rib2",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def rib2(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    layer_slab: LayerSpec = "SLAB90",
    radius: float = radius_rib,
    radius_min: float | None = None,
    width_slab: float = 6,
    offset: int = 0,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Rib cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        layer_slab: Layer slab.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        width_slab: Width slab.
        offset: Transverse offset in um.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Rib cross_section.
    """
    sections = ((layer_slab, -(width_slab / 2), width_slab / 2),)
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        sections=sections,
        simplify={1: 0.05},
        domain=domain,
        offset=offset,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.nitride",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def nitride(
    width: float = 1.0,
    layer: LayerSpec = "WGN",
    radius: float = radius_nitride,
    radius_min: float | None = None,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Strip cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Strip cross_section.
    """
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.strip_rib_tip",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def strip_rib_tip(
    width: float = 0.5,
    width_tip: float = 0.2,
    layer: LayerSpec = "WG",
    layer_slab: LayerSpec = "SLAB90",
    radius: float = 10.0,
    radius_min: float | None = 5,
    offset: int = 0,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Rib tip cross_section.

    Args:
        width: Main waveguide or strip width in um.
        width_tip: Width tip.
        layer: Layer specification.
        layer_slab: Layer slab.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        offset: Transverse offset in um.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Rib tip cross_section.
    """
    sections = ((layer_slab, -(width_tip / 2), width_tip / 2),)
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        sections=sections,
        domain=domain,
        offset=offset,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.strip_nitride_tip",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def strip_nitride_tip(
    width: float = 1.0,
    layer: LayerSpec = "WGN",
    layer_silicon: LayerSpec = "WG",
    width_tip_nitride: float = 0.2,
    width_tip_silicon: float = 0.1,
    radius: float = radius_nitride,
    radius_min: float | None = None,
    offset: int = 0,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return the end of the nitride tip.

    Args:
        width: main strip width (um).
        layer: main section layer.
        layer_silicon: silicon layer.
        width_tip_nitride: in um.
        width_tip_silicon: in um.
        radius: routing bend radius (um).
        radius_min: min acceptable bend radius.
        offset: Transverse offset in um.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        The end of the nitride tip.
    """
    sections = (
        (layer, -(width_tip_nitride / 2), width_tip_nitride / 2),
        (layer_silicon, -(width_tip_silicon / 2), width_tip_silicon / 2),
    )
    return cross_section(
        width=width,
        layer=layer,
        radius_min=radius_min,
        sections=sections,
        domain=domain,
        offset=offset,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.slot",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def slot(
    width: float = 0.5,
    layer: LayerSpec = "WG_ABSTRACT",
    slot_width: float = 0.04,
    rail_layer: LayerSpec = "WG",
    sections: Sections | None = None,
    radius: float = 10.0,
    radius_min: float = 3.5,
    offset: int = 0,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return CrossSection Slot (with an etched region in the center).

    Args:
        width: main strip width (um).
        layer: main section layer.
        slot_width: in um.
        rail_layer: rail layer.
        sections: list of (layer, minimum, maximum) strips.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        offset: Transverse offset in um.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        CrossSection Slot (with an etched region in the center).

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.slot(width=0.5, slot_width=0.05, layer='WG')
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    if slot_width >= width:
        raise ValueError(f"{width=} must be greater than {slot_width=}")

    rail_width = (width - slot_width) / 2
    rail_offset = (rail_width + slot_width) / 2

    section_list: list[SectionSpec | Section] = list(sections or [])
    section_list.extend(
        [
            (
                rail_layer,
                rail_offset - rail_width / 2,
                rail_offset + rail_width / 2,
            ),
            (
                rail_layer,
                -rail_offset - rail_width / 2,
                -rail_offset + rail_width / 2,
            ),
        ]
    )

    return strip(
        width=width,
        layer=layer,
        sections=section_list,
        radius_min=radius_min,
        offset=offset,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        name=name,
        port_type=port_type,
        port_types=port_types,
        domain=domain,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.rib_with_trenches",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def rib_with_trenches(
    width: float = 0.5,
    width_trench: float = 2.0,
    slab_offset: float | None = 0.3,
    width_slab: float | None = None,
    layer: LayerSpec = "WG",
    layer_trench: LayerSpec = "DEEP_ETCH",
    wg_marking_layer: LayerSpec = "WG_ABSTRACT",
    sections: Sections | None = None,
    offset: int = 0,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    simplify_slab: float | None = None,
    radius: float | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return CrossSection of rib waveguide defined by trenches.

    Args:
        width: main strip width (um).
        width_trench: in um.
        slab_offset: from the edge of the trench to the edge of the slab.
        width_slab: in um.
        layer: slab layer.
        layer_trench: layer to etch trenches.
        wg_marking_layer: layer to draw over the actual waveguide. This can be useful for booleans, routing, placement ...
        sections: list of (layer, minimum, maximum) strips. ┌─────────┐ │ │ wg_marking_layer └─────────┘ ┌────────┐ ┌────────┐ │ │ │ │layer_trench └────────┘ └────────┘ ┌─────────────────────────────────────────┐ │ layer │ │ │ └─────────────────────────────────────────┘ ◄─────────► width ┌─────┐ ┌────────┐ ┌───────┐ │ │ │ │ │ │ │ └─────────┘ └────────┘ │ │ ◄---------► ◄-------► │ └─────────────────────────────────────────┘ slab_offset width_trench ──────► | ◄────────────────────────────────────────► width_slab.
        offset: Transverse offset in um.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        simplify_slab: tolerance (um) the slab's outline is simplified at on every extrusion; `None` keeps every point.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        CrossSection of rib waveguide defined by trenches.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.rib_with_trenches(width=0.5)
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    if slab_offset is None and width_slab is None:
        raise ValueError("Must specify either slab_offset or width_slab")

    if slab_offset is not None and width_slab is not None:
        raise ValueError("Cannot specify both slab_offset and width_slab")

    if slab_offset is not None:
        width_slab = width + 2 * width_trench + 2 * slab_offset

    trench_offset = width / 2 + width_trench / 2
    section_list: list[SectionSpec | Section] = list(sections or ())
    assert width_slab is not None
    # The slab lands after the main band and the caller's sections.
    slab = 1 + len(section_list)
    section_list.append((layer, -(width_slab / 2), width_slab / 2))
    section_list += [
        (layer_trench, offset - width_trench / 2, offset + width_trench / 2)
        for i, offset in enumerate([+trench_offset, -trench_offset])
    ]

    return cross_section(
        layer=wg_marking_layer,
        width=width,
        sections=tuple(section_list),
        simplify={slab: simplify_slab} if simplify_slab else None,
        domain=domain,
        offset=offset,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.l_with_trenches",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def l_with_trenches(
    width: float = 0.5,
    width_trench: float = 2.0,
    width_slab: float = 7.0,
    layer: LayerSpec = "WG",
    layer_slab: LayerSpec = "WG",
    layer_trench: LayerSpec = "DEEP_ETCH",
    mirror: bool = False,
    sections: Sections | None = None,
    offset: int = 0,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    radius: float | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return CrossSection of l waveguide defined by trenches.

    Args:
        width: main strip width (um).
        width_trench: in um.
        width_slab: in um.
        layer: ridge layer. None adds only ridge.
        layer_slab: slab layer.
        layer_trench: layer to etch trenches.
        mirror: this cross section is not symmetric and you can switch orientation.
        sections: list of (layer, minimum, maximum) strips. x = 0 | | _____ __________ | | | |________| | ```text _________________________ <-------> | width_trench <--------> width | <------------------------> width_slab ```
        offset: Transverse offset in um.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        radius: Bend radius in um.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        CrossSection of l waveguide defined by trenches.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.l_with_trenches(width=0.5)
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    mult = 1 if mirror else -1
    trench_offset = mult * (width / 2 + width_trench / 2)
    section_list: list[SectionSpec | Section] = list(sections or ())
    section_list += [
        (
            layer_slab,
            mult * (width_slab / 2 - width / 2) - width_slab / 2,
            mult * (width_slab / 2 - width / 2) + width_slab / 2,
        )
    ]
    section_list += [
        (
            layer_trench,
            trench_offset - width_trench / 2,
            trench_offset + width_trench / 2,
        )
    ]

    return cross_section(
        width=width,
        layer=layer,
        sections=tuple(section_list),
        domain=domain,
        offset=offset,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.metal1",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def metal1(
    width: float = 10,
    layer: LayerSpec = "M1",
    radius: float | None = None,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[IOPorts | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "electrical",
) -> CrossSection:
    """Return Metal Strip cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Metal Strip cross_section.
    """
    radius = radius or width
    return cross_section(
        width=width,
        layer=layer,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.metal2",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def metal2(
    width: float = 10,
    layer: LayerSpec = "M2",
    radius: float | None = None,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[IOPorts | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "electrical",
) -> CrossSection:
    """Return Metal Strip cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Metal Strip cross_section.
    """
    radius = radius or width
    return cross_section(
        width=width,
        layer=layer,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.metal3",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def metal3(
    width: float = 10,
    layer: LayerSpec = "M3",
    radius: float | None = None,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[IOPorts | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "electrical",
) -> CrossSection:
    """Return Metal Strip cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Metal Strip cross_section.
    """
    radius = radius or width
    return cross_section(
        width=width,
        layer=layer,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@stub(reason="needs: port")
def strip_no_ports(*args: object, **kwargs: object) -> None:
    """gdsfactory9's ``strip_no_ports``; a gdsfactory10 profile carries no port names (they belong to ``extrude``)."""


@xsection
@mirrors("gdsfactory.cross_section.presets.gs", removed={"radius": RADIUS_REMOVED})
def gs(
    trace_width: float = 140,
    layer: gt.LayerSpec = "M3",
    gap: float = 120,
    layer_port: gt.LayerSpec = "M3_ABSTRACT",
    radius: float | None = None,
) -> CrossSection:
    """Return Ground-Signal-Ground cross_section.

    Args:
        trace_width: in um.
        layer: metal layer.
        gap: between metal lines in um.
        layer_port: port layer.
        radius: [removed] radius is a materializer property: pass it to the bend or the route instead.
    """
    width = trace_width
    sections = [
        (layer_port, -(gap / 2), gap / 2),
        (
            layer,
            gap / 2 + width / 2 - width / 2,
            gap / 2 + width / 2 + width / 2,
        ),
        (
            layer,
            -gap / 2 - width / 2 - width / 2,
            -gap / 2 - width / 2 + width / 2,
        ),
    ]
    return cross_section(
        width=None,
        sections=tuple(sections),
        domain="electrical",
    )


@xsection
@mirrors("gdsfactory.cross_section.presets.gsg", removed={"radius": RADIUS_REMOVED})
def gsg(
    trace_width: float = 140,
    layer: gt.LayerSpec = "M3",
    gap: float = 100,
    radius: float | None = None,
) -> CrossSection:
    """Return Ground-Signal-Ground cross_section.

    Args:
        trace_width: in um.
        layer: metal layer.
        gap: between metal lines in um.
        layer_port: port layer.
        radius: [removed] radius is a materializer property: pass it to the bend or the route instead.
    """
    width = trace_width
    sections = [
        (layer, -(width / 2), width / 2),
        (layer, -gap - width - width / 2, -gap - width + width / 2),
        (layer, gap + width - width / 2, gap + width + width / 2),
    ]
    return cross_section(
        width=None,
        sections=tuple(sections),
        domain="electrical",
    )


metal_routing = metal3


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.heater_metal",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def heater_metal(
    width: float = 2.5,
    layer: LayerSpec = "HEATER",
    radius: float | None = None,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[IOPorts | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "electrical",
) -> CrossSection:
    """Return Metal Strip cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Metal Strip cross_section.
    """
    radius = radius or width
    return cross_section(
        width=width,
        layer=layer,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )


@xsection
@mirrors(
    "gdsfactory.cross_section.presets.npp",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def npp(
    width: float = 0.5,
    layer: LayerSpec = "NPP",
    radius: float | None = None,
    offset: int = 0,
    sections: gf.cross_section.Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: LayerSpecs | None = None,
    bbox_offsets: Sequence[float] | None = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: Sequence[float] | None = None,
    cladding_centers: Sequence[float] | None = None,
    cladding_simplify: float | Floats | None = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: _gdsf.KCLayout | None = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[IOPorts | None, MirrorAdded] = None,
    domain: Annotated[str, MirrorAdded] = "optical",
) -> CrossSection:
    """Return Doped NPP cross_section.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        radius: Bend radius in um.
        offset: Transverse offset in um.
        sections: Sections.
        components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
        bbox_layers: Bbox layers.
        bbox_offsets: Bbox offsets.
        cladding_layers: Cladding layers.
        cladding_offsets: Cladding offsets.
        cladding_centers: Cladding centers.
        cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
        radius_min: Minimum allowed bend radius in um.
        name: Optional component or cell name.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        port_type: [adds] Port type string.
        port_types: [adds] Port types for the primary ports.
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).

    Returns:
        Doped NPP cross_section.
    """
    return cross_section(
        width=width,
        layer=layer,
        domain=domain,
        offset=offset,
        sections=sections,
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        cladding_layers=cladding_layers,
        cladding_offsets=cladding_offsets,
        cladding_centers=cladding_centers,
        cladding_simplify=cladding_simplify,
        radius_min=radius_min,
        name=name,
        port_type=port_type,
        port_types=port_types,
    )
