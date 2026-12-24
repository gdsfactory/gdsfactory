"""Heater cross-section variants."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorAdded, mirrors
from gdsfactory.cross_section.base import (
    CrossSection,
    Section,
    Sections,
    SectionSpec,
)
from gdsfactory.cross_section.presets import strip
from gdsfactory.cross_section.utils import (
    INSETS_ALTERNATIVE,
    MAIN_SECTION_NAME_REMOVED,
    RADIUS_REMOVED,
    XS_ALTERNATIVE,
    xsection,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gdsfactory.typings import Floats, LayerSpec, LayerSpecs, PathType


__all__ = [
    "rib_heater_doped",
    "rib_heater_doped_via_stack",
    "strip_heater_doped",
    "strip_heater_metal",
    "strip_heater_metal_undercut",
]


@xsection
@mirrors(
    "gdsfactory.cross_section.heater.strip_heater_metal_undercut",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def strip_heater_metal_undercut(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    heater_width: float = 2.5,
    trench_width: float = 6.5,
    trench_gap: float = 2.0,
    layer_heater: LayerSpec = "HEATER",
    layer_trench: LayerSpec = "DEEPTRENCH",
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
    """Returns strip cross_section with top metal and undercut trenches on both.

    sides.

    dimensions from https://doi.org/10.1364/OE.18.020298

    Args:
        width: waveguide width.
        layer: waveguide layer.
        heater_width: of metal heater.
        trench_width: in um.
        trench_gap: from waveguide edge to trench edge.
        layer_heater: heater layer.
        layer_trench: tench layer.
        sections: cross_section sections. |<-------heater_width--------->| ______________________________ | | | layer_heater | |______________________________| |<------width------>| ____________________ trench_gap | |<----------->| | | | | undercut | | width | | | | | |<------------>| |___________________| | trench_width | | | | |.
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
        Strip cross_section with top metal and undercut trenches on both.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.strip_heater_metal_undercut(width=0.5, heater_width=2, trench_width=4, trench_gap=4)
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    trench_offset = trench_gap + trench_width / 2 + width / 2
    section_list: list[SectionSpec | Section] = list(sections or [])
    section_list += [
        (layer_heater, -(heater_width / 2), heater_width / 2),
        (
            layer_trench,
            trench_offset - trench_width / 2,
            trench_offset + trench_width / 2,
        ),
        (
            layer_trench,
            -trench_offset - trench_width / 2,
            -trench_offset + trench_width / 2,
        ),
    ]

    return strip(
        width=width,
        layer=layer,
        sections=tuple(section_list),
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
    "gdsfactory.cross_section.heater.strip_heater_metal",
    alternative={**XS_ALTERNATIVE, "insets": INSETS_ALTERNATIVE},
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def strip_heater_metal(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    heater_width: float = 2.5,
    layer_heater: LayerSpec = "HEATER",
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
    """Returns strip cross_section with top heater metal.

    dimensions from https://doi.org/10.1364/OE.18.020298

    Args:
        width: waveguide width (um).
        layer: waveguide layer.
        heater_width: of metal heater.
        layer_heater: for the metal.
        sections: cross_section sections.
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
        Strip cross_section with top heater metal.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.strip_heater_metal(width=0.5, heater_width=2)
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    section_list: list[SectionSpec | Section] = list(sections or [])
    section_list += [(layer_heater, -(heater_width / 2), heater_width / 2)]

    return strip(
        width=width,
        layer=layer,
        sections=tuple(section_list),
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
    "gdsfactory.cross_section.heater.strip_heater_doped",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def strip_heater_doped(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    heater_width: float = 2.0,
    heater_gap: float = 0.8,
    layers_heater: LayerSpecs = ("WG", "NPP"),
    bbox_offsets_heater: tuple[float, ...] = (0, 0.1),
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
    """Returns strip cross_section with N++ doped heaters on both sides.

    Args:
        width: in um.
        layer: waveguide spec.
        heater_width: in um.
        heater_gap: in um.
        layers_heater: for doped heater.
        bbox_offsets_heater: for each layers_heater.
        sections: cross_section sections. |<------width------>| ____________ ___________________ ______________ | | | undoped Si | | | |layer_heater| | intrinsic region |<----------->| layer_heater | |____________| |___________________| |______________| <------------> heater_gap heater_width.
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
        Strip cross_section with N++ doped heaters on both sides.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.strip_heater_doped(width=0.5, heater_width=2, heater_gap=0.5)
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    heater_offset = width / 2 + heater_gap + heater_width / 2

    section_list: list[SectionSpec | Section] = list(sections or [])
    section_list += [
        (
            layer,
            heater_offset - (heater_width + 2 * cladding_offset) / 2,
            heater_offset + (heater_width + 2 * cladding_offset) / 2,
        )
        for layer, cladding_offset in zip(
            layers_heater, bbox_offsets_heater, strict=False
        )
    ]

    section_list += [
        (
            layer,
            -heater_offset - (heater_width + 2 * cladding_offset) / 2,
            -heater_offset + (heater_width + 2 * cladding_offset) / 2,
        )
        for layer, cladding_offset in zip(
            layers_heater, bbox_offsets_heater, strict=False
        )
    ]

    return strip(
        width=width,
        layer=layer,
        sections=tuple(section_list),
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
    "gdsfactory.cross_section.heater.rib_heater_doped",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def rib_heater_doped(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    heater_width: float = 2.0,
    heater_gap: float = 0.8,
    layer_heater: LayerSpec = "NPP",
    layer_slab: LayerSpec = "SLAB90",
    slab_gap: float = 0.2,
    with_top_heater: bool = True,
    with_bot_heater: bool = True,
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
    """Returns rib cross_section with N++ doped heaters on both sides.

    dimensions from https://doi.org/10.1364/OE.27.010456

                                    |<------width------>|
                                     ____________________  heater_gap           slab_gap
                                    |                   |<----------->|             <-->
         ___ _______________________|                   |__________________________|___
        |   |            |                undoped Si                  |            |   |
        |   |layer_heater|                intrinsic region            |layer_heater|   |
        |___|____________|____________________________________________|____________|___|
                                                                       <---------->
                                                                        heater_width
        <------------------------------------------------------------------------------>
                                        slab_width

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        heater_width: Heater width.
        heater_gap: Heater gap.
        layer_heater: Layer heater.
        layer_slab: Layer slab.
        slab_gap: Slab gap.
        with_top_heater: With top heater.
        with_bot_heater: With bot heater.
        sections: Sections.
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
        Rib cross_section with N++ doped heaters on both sides.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.rib_heater_doped(width=0.5, heater_width=2, heater_gap=0.5, layer_heater='NPP')
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    heater_offset = width / 2 + heater_gap + heater_width / 2

    if with_bot_heater and with_top_heater:
        slab_width = width + 2 * heater_gap + 2 * heater_width + 2 * slab_gap
        slab_offset = 0.0
    elif with_top_heater:
        slab_width = width + heater_gap + heater_width + slab_gap
        slab_offset = -slab_width / 2
    elif with_bot_heater:
        slab_width = width + heater_gap + heater_width + slab_gap
        slab_offset = +slab_width / 2
    else:
        raise ValueError("At least one heater must be True")

    section_list: list[SectionSpec | Section] = list(sections or [])
    section_list += [
        (layer_slab, slab_offset - slab_width / 2, slab_offset + slab_width / 2)
    ]

    if with_bot_heater:
        section_list += [
            (
                layer_heater,
                heater_offset - heater_width / 2,
                heater_offset + heater_width / 2,
            )
        ]
    if with_top_heater:
        section_list += [
            (
                layer_heater,
                -heater_offset - heater_width / 2,
                -heater_offset + heater_width / 2,
            )
        ]
    return strip(
        width=width,
        layer=layer,
        sections=tuple(section_list),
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
    "gdsfactory.cross_section.heater.rib_heater_doped_via_stack",
    alternative=XS_ALTERNATIVE,
    removed={
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
        "radius": RADIUS_REMOVED,
    },
    adds=("components_along_path", "domain", "port_type", "port_types", "kcl", "name"),
)
def rib_heater_doped_via_stack(
    width: float = 0.5,
    layer: LayerSpec = "WG",
    heater_width: float = 1.0,
    heater_gap: float = 0.8,
    layer_slab: LayerSpec = "SLAB90",
    layer_heater: LayerSpec = "NPP",
    via_stack_width: float = 2.0,
    via_stack_gap: float = 0.8,
    layers_via_stack: LayerSpecs = ("NPP", "VIAC"),
    bbox_offsets_via_stack: tuple[float, ...] = (0, -0.2),
    slab_gap: float = 0.2,
    slab_offset: float = 0,
    with_top_heater: bool = True,
    with_bot_heater: bool = True,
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
    """Returns rib cross_section with N++ doped heaters on both sides.

    dimensions from https://doi.org/10.1364/OE.27.010456

    Args:
        width: in um.
        layer: for main waveguide section.
        heater_width: in um.
        heater_gap: in um.
        layer_slab: for pedestal.
        layer_heater: for doped heater.
        via_stack_width: for the contact.
        via_stack_gap: in um.
        layers_via_stack: for the contact.
        bbox_offsets_via_stack: for the contact.
        slab_gap: from heater edge.
        slab_offset: over the center of the slab.
        with_top_heater: adds top/left heater.
        with_bot_heater: adds bottom/right heater.
        sections: list of sections to add to the cross_section. ```text |<----width------>| slab_gap __________________ via_stack_gap via_stack width <--> | |<------------>|<---------------> | | heater_gap | | |<---------->| ___ _______________________| |___________________________ ____ | | | undoped Si | | | | |layer_heater| intrinsic region |layer_heater | | |___|____________|_________________________________________|______________|____| <------------> heater_width <------------------------------------------------------------------------------> slab_width ```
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
        Rib cross_section with N++ doped heaters on both sides.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.rib_heater_doped_via_stack(width=0.5, heater_width=2, heater_gap=0.5, layer_heater='NPP')
        p = gf.path.arc(radius=10, angle=45)
        c = p.extrude(xs)
        c.plot()
        ```
    """
    if with_bot_heater and with_top_heater:
        slab_width = width + 2 * heater_gap + 2 * heater_width + 2 * slab_gap
    elif with_top_heater:
        slab_width = width + heater_gap + heater_width + slab_gap
        slab_offset -= slab_width / 2
    elif with_bot_heater:
        slab_width = width + heater_gap + heater_width + slab_gap
        slab_offset += slab_width / 2
    else:
        raise ValueError("At least one heater must be True")

    heater_offset = width / 2 + heater_gap + heater_width / 2
    via_stack_offset = width / 2 + via_stack_gap + via_stack_width / 2
    section_list: list[SectionSpec | Section] = list(sections or [])
    section_list += [
        (
            layer_slab,
            slab_offset - slab_width / 2,
            slab_offset + slab_width / 2,
        ),
    ]
    if with_bot_heater:
        section_list += [
            (
                layer_heater,
                heater_offset - heater_width / 2,
                heater_offset + heater_width / 2,
            )
        ]

    if with_top_heater:
        section_list += [
            (
                layer_heater,
                -heater_offset - heater_width / 2,
                -heater_offset + heater_width / 2,
            )
        ]

    if with_bot_heater:
        section_list += [
            (
                layer,
                via_stack_offset - (heater_width + 2 * cladding_offset) / 2,
                via_stack_offset + (heater_width + 2 * cladding_offset) / 2,
            )
            for layer, cladding_offset in zip(
                layers_via_stack, bbox_offsets_via_stack, strict=False
            )
        ]

    if with_top_heater:
        section_list += [
            (
                layer,
                -via_stack_offset - (heater_width + 2 * cladding_offset) / 2,
                -via_stack_offset + (heater_width + 2 * cladding_offset) / 2,
            )
            for layer, cladding_offset in zip(
                layers_via_stack, bbox_offsets_via_stack, strict=False
            )
        ]

    return strip(
        sections=tuple(section_list),
        width=width,
        layer=layer,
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
