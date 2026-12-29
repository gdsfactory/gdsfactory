# cross_section

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

35 mirrored callable(s) · 21 with runnable examples.

## `gdsfactory.cross_section.heater.rib_heater_doped`

```python
def rib_heater_doped(width: float = 0.5, layer: LayerSpec = 'WG', heater_width: float = 2.0, heater_gap: float = 0.8, layer_heater: LayerSpec = 'NPP', layer_slab: LayerSpec = 'SLAB90', slab_gap: float = 0.2, with_top_heater: bool = True, with_bot_heater: bool = True, sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/heater.py:367`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/heater.py#L367)*

Returns rib cross_section with N++ doped heaters on both sides.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.rib_heater_doped(width=0.5, heater_width=2, heater_gap=0.5, layer_heater='NPP')
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.heater.rib_heater_doped_via_stack`

```python
def rib_heater_doped_via_stack(width: float = 0.5, layer: LayerSpec = 'WG', heater_width: float = 1.0, heater_gap: float = 0.8, layer_slab: LayerSpec = 'SLAB90', layer_heater: LayerSpec = 'NPP', via_stack_width: float = 2.0, via_stack_gap: float = 0.8, layers_via_stack: LayerSpecs = ('NPP', 'VIAC'), bbox_offsets_via_stack: tuple[float, ...] = (0, -0.2), slab_gap: float = 0.2, slab_offset: float = 0, with_top_heater: bool = True, with_bot_heater: bool = True, sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/heater.py:515`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/heater.py#L515)*

Returns rib cross_section with N++ doped heaters on both sides.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.rib_heater_doped_via_stack(width=0.5, heater_width=2, heater_gap=0.5, layer_heater='NPP')
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.heater.strip_heater_doped`

```python
def strip_heater_doped(width: float = 0.5, layer: LayerSpec = 'WG', heater_width: float = 2.0, heater_gap: float = 0.8, layers_heater: LayerSpecs = ('WG', 'NPP'), bbox_offsets_heater: tuple[float, ...] = (0, 0.1), sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/heater.py:249`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/heater.py#L249)*

Returns strip cross_section with N++ doped heaters on both sides.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.strip_heater_doped(width=0.5, heater_width=2, heater_gap=0.5)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.heater.strip_heater_metal`

```python
def strip_heater_metal(width: float = 0.5, layer: LayerSpec = 'WG', heater_width: float = 2.5, layer_heater: LayerSpec = 'HEATER', sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/heater.py:155`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/heater.py#L155)*

Returns strip cross_section with top heater metal.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.strip_heater_metal(width=0.5, heater_width=2)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.heater.strip_heater_metal_undercut`

```python
def strip_heater_metal_undercut(width: float = 0.5, layer: LayerSpec = 'WG', heater_width: float = 2.5, trench_width: float = 6.5, trench_gap: float = 2.0, layer_heater: LayerSpec = 'HEATER', layer_trench: LayerSpec = 'DEEPTRENCH', sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/heater.py:40`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/heater.py#L40)*

Returns strip cross_section with top metal and undercut trenches on both.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.strip_heater_metal_undercut(width=0.5, heater_width=2, trench_width=4, trench_gap=4)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.pn_junction.l_wg_doped_with_trenches`

```python
def l_wg_doped_with_trenches(width: float = 0.5, layer: LayerSpec = 'WG', layer_trench: LayerSpec = 'DEEP_ETCH', gap_low_doping: float = 0.0, gap_medium_doping: float | None = 0.5, gap_high_doping: float | None = 1.0, width_doping: float = 8.0, slab_offset: float | None = 0.3, width_slab: float | None = None, width_trench: float = 2.0, layer_low: LayerSpec = 'P', layer_mid: LayerSpec = 'PP', layer_high: LayerSpec = 'PPP', layer_via: gt.LayerSpec | None = None, width_via: float = 1.0, layer_metal: gt.LayerSpec | None = None, width_metal: float = 1.0, cladding_layers: Sequence[gt.LayerSpec] | None = cladding_layers_optical, cladding_offsets: Sequence[float] | None = cladding_offsets_optical, wg_marking_layer: gt.LayerSpec | None = None, sections: Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/pn_junction.py:883`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/pn_junction.py#L883)*

L waveguide PN doped cross_section.

Args:
    width: width of the ridge in um.
    layer: ridge layer. None adds only ridge.
    layer_trench: layer to etch trenches.
    gap_low_doping: from waveguide outer edge to low doping. Only used for PIN.
    gap_medium_doping: from waveguide edge to medium doping. None removes it.
    gap_high_doping: from edge to high doping. None removes it.
    width_doping: in um.
    slab_offset: from the edge of the trench to the edge of the slab.
    width_slab: in um.
    width_trench: in um.
    layer_low: low doping layer.
    layer_mid: mid doping layer.
    layer_high: high doping layer.
    layer_via: via layer.
    width_via: via width in um.
    layer_metal: metal layer.
    width_metal: metal width in um.
    cladding_layers: optional list of cladding layers.
    cladding_offsets: optional list of cladding offsets.
    wg_marking_layer: layer to mark where the actual guiding section is.
    sections: optional list of sections. ```text gap_low_doping <------> | wg edge | _____ _______ ______ | | | |_____________________| | | | <------------> width <---------------------> | width_trench | | | | |<----------------->| gap_medium_doping |<--------------------------->| gap_high_doping <-------------------------------------------> width_slab ```
    components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
    bbox_layers: Bbox layers.
    bbox_offsets: Bbox offsets.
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
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.pn_with_trenches(width=0.5, gap_low_doping=0, width_doping=2.)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.pn_junction.pin`

```python
def pin(width: float = 0.5, layer: LayerSpec = 'WG', layer_slab: LayerSpec = 'SLAB90', layers_via_stack1: LayerSpecs = ('PPP',), layers_via_stack2: LayerSpecs = ('NPP',), bbox_offsets_via_stack1: tuple[float, ...] = (0, -0.2), bbox_offsets_via_stack2: tuple[float, ...] = (0, -0.2), via_stack_width: float = 9.0, via_stack_gap: float = 0.55, slab_gap: float = -0.2, layer_via: gt.LayerSpec | None = None, via_width: float = 1, via_offsets: tuple[float, ...] | None = None, sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/pn_junction.py:46`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/pn_junction.py#L46)*

Rib PIN doped cross_section.

Args:
    width: ridge width.
    layer: ridge layer.
    layer_slab: slab layer.
    layers_via_stack1: list of bot layer.
    layers_via_stack2: list of top layer.
    bbox_offsets_via_stack1: for bot.
    bbox_offsets_via_stack2: for top.
    via_stack_width: in um.
    via_stack_gap: offset from via_stack to ridge edge.
    slab_gap: extra slab gap (negative: via_stack goes beyond slab).
    layer_via: for via.
    via_width: in um.
    via_offsets: in um.
    sections: cross_section sections. https://doi.org/10.1364/OE.26.029983 ```text layer |<----width--->| _______________ via_stack_gap slab_gap | |<----------->| <--> ___ ____________________| |__________________________|___ | | | | | | | | P++ | undoped silicon | N++ | | |___|_________|_______________________________________|____________|___| <-----------> via_stack_width <----------------------------------------------------------------------> slab_width ```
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
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.pin(width=0.5, via_stack_gap=1, via_stack_width=1)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.pn_junction.pn`

```python
def pn(width: float = 0.5, layer: LayerSpec = 'WG', layer_slab: LayerSpec = 'SLAB90', gap_low_doping: float = 0.0, gap_medium_doping: float = 0.5, gap_high_doping: float = 1.0, offset_low_doping: float = 0.0, width_doping: float = 8.0, width_slab: float = 7.0, layer_p: gt.LayerSpec | None = 'P', layer_pp: gt.LayerSpec | None = 'PP', layer_ppp: gt.LayerSpec | None = 'PPP', layer_n: gt.LayerSpec | None = 'N', layer_np: gt.LayerSpec | None = 'NP', layer_npp: gt.LayerSpec | None = 'NPP', layer_via: gt.LayerSpec | None = None, width_via: float = 1.0, layer_metal: gt.LayerSpec | None = None, width_metal: float = 1.0, sections: Sections | None = None, cladding_layers: Sequence[gt.LayerSpec] | None = None, cladding_offsets: Sequence[float] | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/pn_junction.py:184`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/pn_junction.py#L184)*

Rib PN doped cross_section.

Args:
    width: width of the ridge in um.
    layer: ridge layer.
    layer_slab: slab layer.
    gap_low_doping: from waveguide center to low doping. Only used for PIN.
    gap_medium_doping: from waveguide center to medium doping. None removes it.
    gap_high_doping: from center to high doping. None removes it.
    offset_low_doping: from center to junction center.
    width_doping: in um.
    width_slab: in um.
    layer_p: p doping layer.
    layer_pp: p+ doping layer.
    layer_ppp: p++ doping layer.
    layer_n: n doping layer.
    layer_np: n+ doping layer.
    layer_npp: n++ doping layer.
    layer_via: via layer.
    width_via: via width in um.
    layer_metal: metal layer.
    width_metal: metal width in um.
    sections: optional list of sections.
    cladding_layers: optional list of cladding layers.
    cladding_offsets: optional list of cladding offsets. offset_low_doping <------> | | wg junction center center | | ______________|_______|______ | | | | _________| | | |_________________| P | | N | width_p | | width_n | <----------------------------->|<--------------------->| | | N+ | | | width_n | | |<------------->| |<------------->| gap_medium_doping.
    components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
    bbox_layers: Bbox layers.
    bbox_offsets: Bbox offsets.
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
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.pn(width=0.5, gap_low_doping=0, width_doping=2.)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.pn_junction.pn_ge_detector_si_contacts`

```python
def pn_ge_detector_si_contacts(width_si: float = 6.0, layer_si: LayerSpec = 'WG', width_ge: float = 3.0, layer_ge: LayerSpec = 'GE', gap_low_doping: float = 0.6, gap_medium_doping: float = 0.9, gap_high_doping: float = 1.1, width_doping: float = 8.0, layer_p: LayerSpec = 'P', layer_pp: LayerSpec = 'PP', layer_ppp: LayerSpec = 'PPP', layer_n: LayerSpec = 'N', layer_np: LayerSpec = 'NP', layer_npp: LayerSpec = 'NPP', layer_via: gt.LayerSpec | None = None, width_via: float = 1.0, layer_metal: gt.LayerSpec | None = None, cladding_layers: Sequence[gt.LayerSpec] | None = cladding_layers_optical, cladding_offsets: Sequence[float] | None = cladding_offsets_optical, offset: int = 0, layer: str = 'WG', components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/pn_junction.py:1082`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/pn_junction.py#L1082)*

Linear Ge detector cross section based on a lateral p(i)n junction.

It has silicon contacts (no contact on the Ge). The contacts need to be
created in the component generating function (they can't be created here).

See Chen et al., "High-Responsivity Low-Voltage 28-Gb/s Ge p-i-n Photodetector
With Silicon Contacts", Journal of Lightwave Technology 33(4), 2015.

Notice it is possible to have dopings going beyond the ridge waveguide. This
is fine, and it is to account for the
presence of the contacts. Such contacts can be subwavelength or not.

Args:
    width_si: width of the full etch si in um.
    layer_si: si ridge layer.
    width_ge: width of the ge in um.
    layer_ge: ge layer.
    gap_low_doping: from waveguide center to low doping.
    gap_medium_doping: from waveguide center to medium doping. None removes it.
    gap_high_doping: from center to high doping. None removes it.
    width_doping: distance from waveguide center to doping edge in um.
    layer_p: p doping layer.
    layer_pp: p+ doping layer.
    layer_ppp: p++ doping layer.
    layer_n: n doping layer.
    layer_np: n+ doping layer.
    layer_npp: n++ doping layer.
    layer_via: via layer.
    width_via: via width in um.
    layer_metal: metal layer.
    cladding_layers: list of layers to extrude.
    cladding_offsets: list of offset from main strip edge. layer_si |<------width_si---->| layer_ge |<--width_ge->| ______________ | | __|_____________|___ | | | | | | | | P | | | | N | width_p |_____|_______|_____| width_n | <----------------------->| |<------------------------------>| |<->| gap_low_doping | | N+ | | | width_np | | |<------------------------>| |<------->| | gap_medium_doping | |<---------------------------------->| width_doping.
    offset: Transverse offset in um.
    layer: Layer specification.
    components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
    bbox_layers: Bbox layers.
    bbox_offsets: Bbox offsets.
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
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `bbox_layers`, `bbox_offsets`, `cladding_centers`, `components_along_path`, `domain`, `kcl`, `layer`, `name`, `offset`, `port_type`, `port_types`, `radius_min`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.pn()
p = gf.path.straight()
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.pn_junction.pn_with_trenches`

```python
def pn_with_trenches(width: float = 0.5, layer: LayerSpec = 'WG', layer_trench: LayerSpec = 'DEEP_ETCH', gap_low_doping: float = 0.0, gap_medium_doping: float | None = 0.5, gap_high_doping: float | None = 1.0, offset_low_doping: float = 0.0, width_doping: float = 8.0, slab_offset: float | None = 0.3, width_slab: float | None = None, width_trench: float = 2.0, layer_p: gt.LayerSpec | None = 'P', layer_pp: gt.LayerSpec | None = 'PP', layer_ppp: gt.LayerSpec | None = 'PPP', layer_n: gt.LayerSpec | None = 'N', layer_np: gt.LayerSpec | None = 'NP', layer_npp: gt.LayerSpec | None = 'NPP', layer_via: gt.LayerSpec | None = None, width_via: float = 1.0, layer_metal: gt.LayerSpec | None = None, width_metal: float = 1.0, cladding_layers: Sequence[gt.LayerSpec] | None = cladding_layers_optical, cladding_offsets: Sequence[float] | None = cladding_offsets_optical, wg_marking_layer: gt.LayerSpec | None = None, sections: Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/pn_junction.py:388`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/pn_junction.py#L388)*

Rib PN doped cross_section.

Args:
    width: width of the ridge in um.
    layer: ridge layer. None adds only ridge.
    layer_trench: layer to etch trenches.
    gap_low_doping: from waveguide center to low doping. Only used for PIN.
    gap_medium_doping: from waveguide center to medium doping. None removes it.
    gap_high_doping: from center to high doping. None removes it.
    offset_low_doping: from center to junction center.
    width_doping: in um.
    slab_offset: from the edge of the trench to the edge of the slab.
    width_slab: in um.
    width_trench: in um.
    layer_p: p doping layer.
    layer_pp: p+ doping layer.
    layer_ppp: p++ doping layer.
    layer_n: n doping layer.
    layer_np: n+ doping layer.
    layer_npp: n++ doping layer.
    layer_via: via layer.
    width_via: via width in um.
    layer_metal: metal layer.
    width_metal: metal width in um.
    cladding_layers: optional list of cladding layers.
    cladding_offsets: optional list of cladding offsets.
    wg_marking_layer: layer to draw over the actual waveguide.
    sections: optional list of sections. ```text offset_low_doping <------> | | wg junction center center slab_offset | | <------> _____ ______________|_______ ______ ________ | | | | | | | |________| | |_________| | P | | N | width_p | width_n | <-------------------------------->|<--------------------->| <-------> | | N+ | width_trench | | width_n | | |<------------->| |<------------->| gap_medium_doping <------------------------------------------------------------> width_slab ```
    components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
    bbox_layers: Bbox layers.
    bbox_offsets: Bbox offsets.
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
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.pn_with_trenches(width=0.5, gap_low_doping=0, width_doping=2.)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.pn_junction.pn_with_trenches_asymmetric`

```python
def pn_with_trenches_asymmetric(width: float = 0.5, layer: LayerSpec = 'WG', layer_trench: LayerSpec = 'DEEP_ETCH', gap_low_doping: float | tuple[float, float] = (0.0, 0.0), gap_medium_doping: float | tuple[float, float] | None = (0.5, 0.2), gap_high_doping: float | tuple[float, float] | None = (1.0, 0.8), width_doping: float = 8.0, slab_offset: float | None = 0.3, width_slab: float | None = None, width_trench: float = 2.0, layer_p: gt.LayerSpec | None = 'P', layer_pp: gt.LayerSpec | None = 'PP', layer_ppp: gt.LayerSpec | None = 'PPP', layer_n: gt.LayerSpec | None = 'N', layer_np: gt.LayerSpec | None = 'NP', layer_npp: gt.LayerSpec | None = 'NPP', layer_via: gt.LayerSpec | None = None, width_via: float = 1.0, layer_metal: gt.LayerSpec | None = None, width_metal: float = 1.0, cladding_layers: Sequence[gt.LayerSpec] | None = cladding_layers_optical, cladding_offsets: Sequence[float] | None = cladding_offsets_optical, wg_marking_layer: gt.LayerSpec | None = None, sections: Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/pn_junction.py:626`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/pn_junction.py#L626)*

Rib PN doped cross_section with asymmetric dimensions left and right.

Args:
    width: width of the ridge in um.
    layer: ridge layer. None adds only ridge.
    layer_trench: layer to etch trenches.
    gap_low_doping: from waveguide center to low doping. Only used for PIN. If a list, it considers the first element is [p_side, n_side]. If a number, it assumes the same for both sides.
    gap_medium_doping: from waveguide center to medium doping. None removes it. If a list, it considers the first element is [p_side, n_side]. If a number, it assumes the same for both sides.
    gap_high_doping: from center to high doping. None removes it. If a list, it considers the first element is [p_side, n_side]. If a number, it assumes the same for both sides.
    width_doping: in um.
    slab_offset: from the edge of the trench to the edge of the slab.
    width_slab: in um.
    width_trench: in um.
    layer_p: p doping layer.
    layer_pp: p+ doping layer.
    layer_ppp: p++ doping layer.
    layer_n: n doping layer.
    layer_np: n+ doping layer.
    layer_npp: n++ doping layer.
    layer_via: via layer.
    width_via: via width in um.
    layer_metal: metal layer.
    width_metal: metal width in um.
    cladding_layers: optional list of cladding layers.
    cladding_offsets: optional list of cladding offsets.
    wg_marking_layer: layer to draw over the actual waveguide.
    sections: optional list of sections. ```text gap_low_doping[1] <------> | | wg junction center center slab_offset | | <------> _____ ______________|_______ ______ ________ | | | | | | | |________| | |_________| | P | | N | width_p | width_n | <-------------------------------->|<--------------------->| <-------> | | N+ | width_trench | | width_n | | |<------------->| |<------------->| gap_medium_doping[1] <------------------------------------------------------------> width_slab ```
    components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
    bbox_layers: Bbox layers.
    bbox_offsets: Bbox offsets.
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
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.pn_with_trenches_asymmetric(width=0.5, gap_low_doping=(0, 0), width_doping=2.)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.presets.gs`

```python
def gs(trace_width: float = 140, layer: gt.LayerSpec = 'M3', gap: float = 120, layer_port: gt.LayerSpec = 'M3_ABSTRACT', radius: float | None = None) -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:1180`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L1180)*

Return Ground-Signal-Ground cross_section.

Args:
    trace_width: in um.
    layer: metal layer.
    gap: between metal lines in um.
    layer_port: port layer.
    radius: [removed] radius is a materializer property: pass it to the bend or the route instead.

## `gdsfactory.cross_section.presets.gsg`

```python
def gsg(trace_width: float = 140, layer: gt.LayerSpec = 'M3', gap: float = 100, radius: float | None = None) -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:1219`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L1219)*

Return Ground-Signal-Ground cross_section.

Args:
    trace_width: in um.
    layer: metal layer.
    gap: between metal lines in um.
    layer_port: port layer.
    radius: [removed] radius is a materializer property: pass it to the bend or the route instead.

## `gdsfactory.cross_section.presets.heater_metal`

```python
def heater_metal(width: float = 2.5, layer: LayerSpec = 'HEATER', radius: float | None = None, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[IOPorts | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'electrical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:1252`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L1252)*

Return Metal Strip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.l_with_trenches`

```python
def l_with_trenches(width: float = 0.5, width_trench: float = 2.0, width_slab: float = 7.0, layer: LayerSpec = 'WG', layer_slab: LayerSpec = 'WG', layer_trench: LayerSpec = 'DEEP_ETCH', mirror: bool = False, sections: Sections | None = None, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:834`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L834)*

Return CrossSection of l waveguide defined by trenches.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.l_with_trenches(width=0.5)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.presets.metal1`

```python
def metal1(width: float = 10, layer: LayerSpec = 'M1', radius: float | None = None, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[IOPorts | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'electrical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:947`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L947)*

Return Metal Strip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.metal2`

```python
def metal2(width: float = 10, layer: LayerSpec = 'M2', radius: float | None = None, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[IOPorts | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'electrical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:1023`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L1023)*

Return Metal Strip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.metal3`

```python
def metal3(width: float = 10, layer: LayerSpec = 'M3', radius: float | None = None, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[IOPorts | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'electrical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:1099`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L1099)*

Return Metal Strip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.nitride`

```python
def nitride(width: float = 1.0, layer: LayerSpec = 'WGN', radius: float = radius_nitride, radius_min: float | None = None, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:369`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L369)*

Return Strip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.npp`

```python
def npp(width: float = 0.5, layer: LayerSpec = 'NPP', radius: float | None = None, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[IOPorts | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:1328`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L1328)*

Return Doped NPP cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.rib`

```python
def rib(width: float = 0.5, layer: LayerSpec = 'WG', radius: float = radius_rib, radius_min: float | None = 7, cladding_layers: LayerSpecs = ('SLAB90',), cladding_offsets: Floats = (3,), offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = (0.05,), name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:140`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L140)*

Return Rib cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.rib2`

```python
def rib2(width: float = 0.5, layer: LayerSpec = 'WG', layer_slab: LayerSpec = 'SLAB90', radius: float = radius_rib, radius_min: float | None = None, width_slab: float = 6, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:290`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L290)*

Return Rib cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.rib_bbox`

```python
def rib_bbox(width: float = 0.5, layer: LayerSpec = 'WG', radius: float = radius_rib, radius_min: float | None = None, bbox_layers: LayerSpecs = ('SLAB90',), bbox_offsets: Floats = (3,), offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:215`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L215)*

Return Rib cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.rib_with_trenches`

```python
def rib_with_trenches(width: float = 0.5, width_trench: float = 2.0, slab_offset: float | None = 0.3, width_slab: float | None = None, layer: LayerSpec = 'WG', layer_trench: LayerSpec = 'DEEP_ETCH', wg_marking_layer: LayerSpec = 'WG_ABSTRACT', sections: Sections | None = None, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, simplify_slab: float | None = None, radius: float | None = None, radius_min: float | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:716`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L716)*

Return CrossSection of rib waveguide defined by trenches.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.rib_with_trenches(width=0.5)
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.presets.slot`

```python
def slot(width: float = 0.5, layer: LayerSpec = 'WG_ABSTRACT', slot_width: float = 0.04, rail_layer: LayerSpec = 'WG', sections: Sections | None = None, radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:605`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L605)*

Return CrossSection Slot (with an etched region in the center).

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.slot(width=0.5, slot_width=0.05, layer='WG')
p = gf.path.arc(radius=10, angle=45)
c = p.extrude(xs)
c.plot()
```

## `gdsfactory.cross_section.presets.strip`

```python
def strip(width: float = 0.5, layer: LayerSpec = 'WG', radius: float = 10.0, radius_min: float = 3.5, offset: int = 0, sections: gf.cross_section.Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:65`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L65)*

Return Strip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.strip_nitride_tip`

```python
def strip_nitride_tip(width: float = 1.0, layer: LayerSpec = 'WGN', layer_silicon: LayerSpec = 'WG', width_tip_nitride: float = 0.2, width_tip_silicon: float = 0.1, radius: float = radius_nitride, radius_min: float | None = None, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:522`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L522)*

Return the end of the nitride tip.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.presets.strip_rib_tip`

```python
def strip_rib_tip(width: float = 0.5, width_tip: float = 0.2, layer: LayerSpec = 'WG', layer_slab: LayerSpec = 'SLAB90', radius: float = 10.0, radius_min: float | None = 5, offset: int = 0, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: LayerSpecs | None = None, bbox_offsets: Sequence[float] | None = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: Sequence[float] | None = None, cladding_centers: Sequence[float] | None = None, cladding_simplify: float | Floats | None = None, name: str | None = None, kcl: _gdsf.KCLayout | None = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[tuple[str, str] | None, MirrorAdded] = None, domain: Annotated[str, MirrorAdded] = 'optical') -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/presets.py:444`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/presets.py#L444)*

Return Rib tip cross_section.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`

## `gdsfactory.cross_section.utils.cross_section`

```python
def cross_section(width: float | WidthFunction = 0.5, offset: float | OffsetFunction = 0, layer: LayerSpec = 'WG', sections: Sections | None = None, components_along_path: Annotated[PathType | None, MirrorAdded] = None, bbox_layers: Annotated[LayerSpecs | None, MirrorAlternative('gdsfactory.add_padding(layers=)')] = None, bbox_offsets: Annotated[Floats | None, MirrorAlternative('gdsfactory.add_padding(default=)')] = None, cladding_layers: LayerSpecs | None = None, cladding_offsets: float | Floats | None = None, cladding_centers: float | Floats | None = None, cladding_simplify: float | Floats | None = None, radius: Annotated[float | None, MirrorRemoved(RADIUS_REMOVED)] = None, radius_min: float | None = None, name: str | None = None, kcl: Annotated[_gdsf.KCLayout | None, MirrorAdded] = None, domain: Annotated[str | None, MirrorAdded] = None, port_type: Annotated[str | None, MirrorAdded] = None, port_types: Annotated[IOPorts | None, MirrorAdded] = None, simplify: Annotated[Mapping[int, float] | None, MirrorAdded] = None) -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/utils.py:149`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L149)*

Build a `CrossSection` from a width and layer bands, as gdsfactory9's.

Scalar widths snap to the nearest two project DBU (ties up); offsets
snap to one DBU. Pass band tuples to preserve explicit edges instead.

Re-modeled: layers are names in `gdsfactory.gpdk.LAYER` or `(layer, datatype)`
pairs (no PDK); the bbox and `kcl` are not honored, and `radius` (gdsfactory9's
default bend radius) is dropped — gdsfactory10's `CrossSection` carries only
`radius_min`, the minimum it supports. `domain` is what
its ports carry (`optical`, `electrical`, or `unspecified`); if omitted,
it is derived from `port_type`, `port_types`, or a primary
`Section.port_types`, else defaults to `unspecified` with a warning.

Args:
    width: main Section width (um) or parameterized function from 0 to 1.
    offset: main Section center offset (um) or parameterized function from 0 to 1.
    layer: main section layer.
    sections: list of Sections(width, offset, layer, ports).
    components_along_path: [adds] Legacy gdsfactory9 components along path (ignored with warning).
    bbox_layers: [alternative] ignored with a warning; pad the cell with `gdsfactory.add_padding(c, layers=)`.
    bbox_offsets: [alternative] ignored with a warning; `gdsfactory.add_padding(c, default=)` sets the margin.
    cladding_layers: list of layers to extrude.
    cladding_offsets: offset from main Section edge. Single float is broadcast to all cladding layers.
    cladding_centers: center offset for each cladding layer. Defaults to 0. Single float is broadcast to all cladding layers.
    cladding_simplify: tolerance (um) each cladding layer's outline is simplified at on every extrusion; `None` keeps every point. Single float is broadcast to all cladding layers.
    radius: [removed: radius is a materializer property: pass it to the bend or the route instead] routing bend radius (um).
    radius_min: min acceptable bend radius.
    name: Optional component or cell name.
    kcl: [adds] Legacy kfactory KCLayout parameter (unused in gdsfactory10).
    domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).
    port_type: [adds] Port type string.
    port_types: [adds] for input and output: electrical, optical, vertical_te ...
    simplify: [adds] simplification tolerance (um) by band index in the final stack (main band 0, then `sections`, then claddings), for bands that are not claddings.

Returns:
    Constructed cross-section.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `components_along_path`, `domain`, `kcl`, `name`, `port_type`, `port_types`, `simplify`

```gdsf
import gdsfactory as gf

xs = gf.cross_section.cross_section(width=0.6, layer=(1, 0), domain="optical")
gf.components.straight(length=10, cross_section=xs).plot()
```

## `gdsfactory.cross_section.utils.get_cross_sections`

```python
def get_cross_sections(modules: Sequence[ModuleType] | ModuleType, verbose: bool = False) -> dict[str, CrossSectionFactory]
```

*Source: [`python/gdsfactory/cross_section/utils.py:571`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L571)*

Collect profile factories from modules, as gdsfactory9's.

Args:
    modules: module or iterable of modules.
    verbose: prints in case any errors occur.

Returns:
    Result of type `dict[str, CrossSectionFactory]`.

```gdsf
import gdsfactory.cross_section as cs
from gdsfactory.cross_section.utils import get_cross_sections

len(get_cross_sections(cs))
```

## `gdsfactory.cross_section.utils.get_port_cross_section`

```python
def get_port_cross_section(width: float, layer: LayerSpec, kcl: _gdsf.KCLayout | None = None, *, offset: float = 0) -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/utils.py:496`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L496)*

A port profile of `width` on `layer`, as gdsfactory9's.

Re-modeled: gdsfactory10 has no PDK port-cross-section factories, so this is a
bare profile; `kcl` is accepted for compatibility.

Args:
    width: Main waveguide or strip width in um.
    layer: Layer specification.
    kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
    offset: Transverse offset in um.

Returns:
    Constructed cross-section.

```gdsf
from gdsfactory.cross_section.utils import get_port_cross_section

get_port_cross_section(width=0.5, layer=(1, 0)).width
```

## `gdsfactory.cross_section.utils.is_cross_section`

```python
def is_cross_section(name: str, obj: object, verbose: bool = False) -> bool
```

*Source: [`python/gdsfactory/cross_section/utils.py:528`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L528)*

Whether an object is a cross-section factory, as gdsfactory9's.

gdsfactory10 has no PDK: a factory is recognized by its registered name or by a
`CrossSection` return annotation (gdsfactory9 additionally consults the
active PDK's `cross_sections`).

Args:
    name: Name of the object.
    obj: Object to check.
    verbose: Whether to print warnings for errors.

Returns:
    True if the object is a cross-section factory function.

```gdsf
import gdsfactory as gf
from gdsfactory.cross_section.utils import is_cross_section

is_cross_section("strip", gf.cross_section.strip)
```

## `gdsfactory.cross_section.utils.section_cross_section`

```python
def section_cross_section(section: SectionSpec, kcl: _gdsf.KCLayout | None = None) -> tuple[CrossSection, float]
```

*Source: [`python/gdsfactory/cross_section/utils.py:602`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L602)*

A strip's own profile and transverse origin, as gdsfactory9's.

Re-modeled: `section` is a `(layer, min, max)` band in microns (no klayout
cross-section layer object); `kcl` is accepted for compatibility.

Args:
    section: Section.
    kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).

Returns:
    Result of type `tuple[CrossSection, float]`.

```gdsf
from gdsfactory.cross_section.utils import section_cross_section

xs, offset = section_cross_section(((1, 0), -0.25, 0.25))
(xs.width, offset)
```

## `gdsfactory.cross_section.utils.validate_radius`

```python
def validate_radius(xs: CrossSection, radius: float, error_type: str | None = None) -> None
```

*Source: [`python/gdsfactory/cross_section/utils.py:631`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L631)*

Check a bend against the profile's design radius, as gdsfactory9's.

Re-modeled: gdsfactory10's `CrossSection` keeps only `radius_min`, the
smallest bend radius the profile supports.

Args:
    xs: Cross-section object.
    radius: Bend radius in um.
    error_type: Error type.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.cross_section.utils import validate_radius

validate_radius(gf.cross_section.strip(), radius=10.0)
```

## `gdsfactory.cross_section.utils.with_width`

```python
def with_width(xs: CrossSection, width: float) -> CrossSection
```

*Source: [`python/gdsfactory/cross_section/utils.py:668`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/cross_section/utils.py#L668)*

Replace the main width, keeping auxiliary strips, as gdsfactory9's.

Args:
    xs: Cross-section object.
    width: Main waveguide or strip width in um.

Returns:
    Constructed cross-section.

```gdsf
import gdsfactory as gf
from gdsfactory.cross_section.utils import with_width

with_width(gf.cross_section.strip(), 0.8).width
```
