"""gdsfactory10's mirror of gdsfactory9's ``cross_section/utils.py``."""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping, Sequence
from inspect import signature
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, ParamSpec, Protocol

from gdsfactory import _gdsf
from gdsfactory._migration import (
    GdsfDeprecationWarning,
    GdsfDivergenceWarning,
    MirrorAdded,
    MirrorAlternative,
    MirrorRemoved,
    mirrors,
)
from gdsfactory._xsection import xsection

from .base import (
    CrossSection,
    CrossSectionFactory,
    CrossSectionSpec,
    Section,
    Sections,
    SectionSpec,
)

if TYPE_CHECKING:
    import collections.abc

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory.typings import (
        Floats,
        IOPorts,
        LayerSpec,
        LayerSpecs,
        OffsetFunction,
        PathType,
        WidthFunction,
    )


# gdsfactory 9's profile-level port names and main-section name, which every
# profile factory accepts and gdsfactory10 answers the same way.
PORT_NAMES_ALTERNATIVE = {"port_names": "gdsfactory.path.extrude(ports=)"}
# The bbox rectangle is sized from the finished cell and an inset from the
# path's ends: neither is a property of a 2D profile, so each lives where it is
# decided, the cell (`add_padding`) and the extrusion (`extrude(insets=)`).
BBOX_ALTERNATIVE = {
    "bbox_layers": "gdsfactory.add_padding(layers=)",
    "bbox_offsets": "gdsfactory.add_padding(default=)",
}
XS_ALTERNATIVE = {**PORT_NAMES_ALTERNATIVE, **BBOX_ALTERNATIVE}
INSETS_ALTERNATIVE = "gdsfactory.path.extrude(insets=)"
MAIN_SECTION_NAME_REMOVED = (
    "a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a "
    "name to look it up by"
)


class _RegisteredCrossSections(Mapping):
    """The profile factories `@xsection` registered, as gdsfactory9's `cross_sections`.

    A read-only view over the extension's factory registry
    (`_gdsf.factory_names("xsection")`), which the one `@xsection` decorator
    (`gdsfactory._xsection`, store-declaring) fills: there is no dict of its own
    to fall out of step with the store, and no second decorator writes to it.
    Keys are qualified names (`gdsfactory.cross_section.presets.strip`); a leaf
    (`cross_sections["strip"]`, gdsfactory9's key) is accepted. Short names use the same build context as
    `get_cross_section`; an absent or ambiguous key raises `KeyError`.

    """

    def _names(self) -> list[str]:
        return sorted(_gdsf.factory_names("xsection"))

    def __getitem__(self, key: str) -> CrossSectionFactory:
        try:
            qualified = _gdsf.resolve_cross_section_name(key)
        except ValueError as error:
            raise KeyError(str(error)) from error
        factory = _gdsf.factory(qualified, "xsection")
        if factory is None and "." not in key:
            # A public preset can be a re-export under a different name.
            # Admit only registered factories, not arbitrary module attributes.
            from gdsfactory.cross_section import presets

            exported = vars(presets).get(key)
            if callable(exported):
                factory = _gdsf.factory(
                    f"{exported.__module__}.{exported.__name__}", "xsection"
                )
        if factory is None:
            raise KeyError(key)
        return factory

    def __iter__(self) -> collections.abc.Iterator[str]:
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __repr__(self) -> str:
        return f"cross_sections({len(self)} registered)"


# The registered profile factories, as gdsfactory's `cross_sections`: a view,
# not a dict.
cross_sections: Mapping[str, CrossSectionFactory] = _RegisteredCrossSections()


def _library_cross_sections() -> dict[str, CrossSectionFactory]:
    """gdsfactory10's generic profile factories by leaf name, as gdsfactory9's generic
    PDK `cross_sections` dict: the `gdsfactory.cross_section` presets, plus
    gdsfactory9's `metal_routing` alias of `metal3`."""
    library = {
        name.rpartition(".")[2]: cross_sections[name]
        for name in cross_sections
        if name.startswith("gdsfactory.cross_section.")
    }
    return {**library, "metal_routing": library["metal3"]}


P = ParamSpec("P")


class CrossSectionCallable(Protocol[P]):
    """A callable that builds a `CrossSection`, as gdsfactory9's protocol."""

    __name__: str

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> CrossSection: ...


def _width_edges(width: float, offset: float) -> tuple[float, float]:
    """A centred width request, unlike a pair of explicit band edges."""
    half = _gdsf._snap_width(width) / 2
    centre = _gdsf.snap(offset)
    return centre - half, centre + half


@mirrors(
    "gdsfactory.cross_section.utils.cross_section",
    alternative=XS_ALTERNATIVE,
    removed={
        "radius": "radius is a materializer property",
        "main_section_name": MAIN_SECTION_NAME_REMOVED,
    },
    adds=(
        "components_along_path",
        "domain",
        "port_type",
        "port_types",
        "kcl",
        "name",
        "simplify",
    ),
)
def cross_section(
    width: float | WidthFunction = 0.5,
    offset: float | OffsetFunction = 0,
    layer: LayerSpec = "WG",
    sections: Sections | None = None,
    components_along_path: Annotated[PathType | None, MirrorAdded] = None,
    bbox_layers: Annotated[
        LayerSpecs | None, MirrorAlternative("gdsfactory.add_padding(layers=)")
    ] = None,
    bbox_offsets: Annotated[
        Floats | None, MirrorAlternative("gdsfactory.add_padding(default=)")
    ] = None,
    cladding_layers: LayerSpecs | None = None,
    cladding_offsets: float | Floats | None = None,
    cladding_centers: float | Floats | None = None,
    cladding_simplify: float | Floats | None = None,
    radius: Annotated[
        float | None, MirrorRemoved("radius is a materializer property")
    ] = None,
    radius_min: float | None = None,
    name: str | None = None,
    kcl: Annotated[_gdsf.KCLayout | None, MirrorAdded] = None,
    domain: Annotated[str | None, MirrorAdded] = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    port_types: Annotated[IOPorts | None, MirrorAdded] = None,
    simplify: Annotated[Mapping[int, float] | None, MirrorAdded] = None,
) -> CrossSection:
    """Build a `CrossSection` from a width and layer bands, as gdsfactory9's.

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
        radius: [removed: radius is a materializer property] routing bend radius (um).
        radius_min: min acceptable bend radius.
        name: Optional component or cell name.
        kcl: [adds] Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        domain: [adds] Port domain (`optical`, `electrical`, or `unspecified`).
        port_type: [adds] Port type string.
        port_types: [adds] for input and output: electrical, optical, vertical_te ...
        simplify: [adds] simplification tolerance (um) by band index in the final stack (main band 0, then `sections`, then claddings), for bands that are not claddings.

    Returns:
        Constructed cross-section.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs = gf.cross_section.cross_section(width=0.6, layer=(1, 0), domain="optical")
        gf.components.straight(length=10, cross_section=xs).plot()
        ```
    """
    from gdsfactory.pdk import get_layer_tuple

    _warn_ignored(
        components_along_path=components_along_path,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
    )
    raw_sections = tuple(sections or ())
    section_port_types = (
        list(raw_sections[0].port_types)
        if width is None
        and raw_sections
        and isinstance(raw_sections[0], Section)
        and raw_sections[0].port_types is not None
        else None
    )
    sections = _reduce_sections(raw_sections, keeps_simplify=True)
    width_is_from_sections = width is None
    if width is None:
        if not sections:
            raise ValueError("A main width or a nonempty list of sections is required")
        first, *sections = sections
        main = first
        lo = first[1]
        hi = first[2]
        width = hi - lo
    else:
        if callable(width) or callable(offset):
            raise TypeError("use width_function or offset_function on path.extrude")
        lo, hi = _width_edges(width, offset)
        if hi <= lo:
            raise ValueError(f"width={width!r} snaps to a non-positive width")
        main = (get_layer_tuple(layer), lo, hi)

    bands = [main, *sections]
    # A `Section.simplify` lands on the section's own band: band 0 is the main
    # band when `width` is given, else the first section is.
    first_section = 0 if width_is_from_sections else 1
    tolerances = {
        first_section + i: section.simplify
        for i, section in enumerate(raw_sections)
        if isinstance(section, Section) and section.simplify
    }
    tolerances.update(simplify or {})

    if cladding_layers:
        count = len(cladding_layers)
        offsets = (
            list(cladding_offsets)
            if isinstance(cladding_offsets, Sequence)
            else [cladding_offsets or 0.0] * count
        )
        centers = (
            list(cladding_centers)
            if isinstance(cladding_centers, Sequence)
            else [cladding_centers or 0.0] * count
        )
        simplifies = (
            list(cladding_simplify)
            if isinstance(cladding_simplify, (list, tuple))
            else [cladding_simplify] * count
        )
        if len(simplifies) != count:
            raise ValueError(
                f"cladding_simplify has {len(simplifies)} entries for {count} cladding layers"
            )
        for cladding_layer, d, center, tolerance in zip(
            cladding_layers, offsets, centers, simplifies
        ):
            if tolerance is not None:
                tolerances[len(bands)] = tolerance
            bands.append(
                (
                    get_layer_tuple(cladding_layer),
                    *_width_edges(width + 2 * d, center),
                )
            )

    resolved_port_types = port_types if port_types is not None else section_port_types
    if domain is None and port_type is None and resolved_port_types is None:
        warnings.warn(
            "cross_section() called without `domain=` (defaulting to 'unspecified'); "
            "pass `domain='optical'`, `domain='electrical'`, or `domain='unspecified'` "
            "explicitly",
            UserWarning,
            stacklevel=3,
        )
        domain = "unspecified"

    return CrossSection(
        name or "",
        bands,
        [0],
        radius_min if radius_min is not None else 0.0,
        domain=domain,
        port_type=port_type,
        port_types=resolved_port_types,
        simplify=list(tolerances.items()) or None,
    )


def _warn_ignored(
    components_along_path: Sequence[gf.cross_section.ComponentAlongPath]
    | PathType
    | None = None,
    radius: float | None = None,
    bbox_layers: Sequence[gt.LayerSpec] | None = None,
    bbox_offsets: Sequence[float] | None = None,
) -> None:
    """Warn for the gdsfactory9 arguments gdsfactory10 drops.

    `radius`, `components_along_path` and the dynamic section widths are a
    **materializer**'s business, and the bbox layers are a backlog item: each is
    accepted for compatibility and ignored, `GdsfDivergenceWarning` naming the
    destination.

    """
    if components_along_path is not None:
        warnings.warn(
            "gdsfactory9's `components_along_path` is ignored: a gdsfactory10 "
            "**materializer** places components along a route",
            GdsfDivergenceWarning,
            stacklevel=3,
        )
    if radius is not None:
        warnings.warn(
            "gdsfactory9's `radius` is ignored: radius is a materializer "
            "property in gdsfactory10",
            GdsfDivergenceWarning,
            stacklevel=3,
        )
    if bbox_layers is not None or bbox_offsets is not None:
        warnings.warn(
            "gdsfactory9's `bbox_layers`/`bbox_offsets` are ignored: the bbox "
            "rectangle belongs to the cell, so pad it with "
            "`gdsfactory.add_padding(c, layers=, default=)`",
            GdsfDivergenceWarning,
            stacklevel=3,
        )


def _warn_section(section: Section, keeps_simplify: bool = False) -> None:
    """Warn for a gdsfactory9 `Section`'s fields.

    The `Section` itself and the fields gdsfactory10 moved to `extrude()` warn with
    `GdsfDeprecationWarning` (a gdsfactory10 spelling exists); the fields with no gdsfactory10
    home warn with `GdsfDivergenceWarning`.

    """
    warnings.warn(
        "gdsfactory9's `Section` is not a gdsfactory10 profile: pass its "
        "`(layer, min, max)` band in `sections=` instead",
        GdsfDeprecationWarning,
        stacklevel=4,
    )
    if section.port_names != (None, None):
        warnings.warn(
            "`Section.port_names` belongs to "
            "`extrude(ports=, extra_ports=)` in gdsfactory10",
            GdsfDeprecationWarning,
            stacklevel=4,
        )
    if section.insets:
        warnings.warn(
            "`Section.insets` belongs to `extrude(insets=)` in gdsfactory10 ",
            GdsfDeprecationWarning,
            stacklevel=4,
        )
    if section.simplify and not keeps_simplify:
        warnings.warn(
            "`Section.simplify` belongs to `extrude(simplify=)` in gdsfactory10 ",
            GdsfDeprecationWarning,
            stacklevel=4,
        )
    if section.hidden:
        warnings.warn(
            "`Section.hidden` has no gdsfactory10 equivalent and is ignored ",
            GdsfDivergenceWarning,
            stacklevel=4,
        )
    if section.width_function is not None or section.offset_function is not None:
        warnings.warn(
            "`Section.width_function`/`offset_function` are ignored: a "
            "materializer owns a dynamic width in gdsfactory10",
            GdsfDivergenceWarning,
            stacklevel=4,
        )
    if section.skip_transition:
        warnings.warn(
            "`Section.skip_transition` has no gdsfactory10 equivalent and is ignored ",
            GdsfDivergenceWarning,
            stacklevel=4,
        )


def _reduce_sections(
    sections: Sections, keeps_simplify: bool = False
) -> list[SectionSpec]:
    """Reduce gdsfactory9 `Section`s (or band tuples) to bands.

    A `(layer, min, max)` tuple is the pin's own form and passes through; a
    `Section` reduces to `((layer, datatype), offset - width/2, offset +
    width/2)` after warning for the fields gdsfactory10 moved or dropped. A caller
    that carries `Section.simplify` onto the profile passes `keeps_simplify`
    so that field does not warn.

    """
    from gdsfactory.pdk import get_layer_tuple

    bands: list[SectionSpec] = []
    for section in sections:
        if isinstance(section, Section):
            _warn_section(section, keeps_simplify)
            bands.append(
                (
                    get_layer_tuple(section.layer),
                    *_width_edges(section.width, section.offset),
                )
            )
        else:
            layer, low, high = section
            bands.append((get_layer_tuple(layer), low, high))
    return bands


def _legacy_bands(
    name: str | None,
    sections: Sections,
    components_along_path: Sequence[gf.cross_section.ComponentAlongPath] | PathType,
    radius: float,
    radius_min: float,
    bbox_layers: Sequence[gt.LayerSpec],
    bbox_offsets: Sequence[float],
) -> tuple[str, list[SectionSpec], list[int], float, list[str] | None]:
    """Reduce gdsfactory9's `CrossSection` arguments to a canonical profile.

    The legacy `CrossSection(...)` constructor calls this (the Rust `__new__`
    hands it its arguments), so the reduction lives here once; this module hands it to the extension when it is
    imported, since the extension imports nothing from the package.

    """
    _warn_ignored(components_along_path, radius, bbox_layers, bbox_offsets)
    raw_sections = tuple(sections or ())
    if not raw_sections:
        raise ValueError("CrossSection requires a nonempty `sections`")
    section_port_types = (
        list(raw_sections[0].port_types)
        if isinstance(raw_sections[0], Section)
        and raw_sections[0].port_types is not None
        else None
    )
    return (
        name or "",
        _reduce_sections(raw_sections),
        [0],
        radius_min,
        section_port_types,
    )


@mirrors("gdsfactory.cross_section.utils.get_port_cross_section")
def get_port_cross_section(
    width: float,
    layer: LayerSpec,
    kcl: _gdsf.KCLayout | None = None,
    *,
    offset: float = 0,
) -> CrossSection:
    """A port profile of `width` on `layer`, as gdsfactory9's.

    Re-modeled: gdsfactory10 has no PDK port-cross-section factories, so this is a
    bare profile; `kcl` is accepted for compatibility.

    Args:
        width: Main waveguide or strip width in um.
        layer: Layer specification.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).
        offset: Transverse offset in um.

    Returns:
        Constructed cross-section.

    Example:
        ```gdsf
        from gdsfactory.cross_section.utils import get_port_cross_section

        get_port_cross_section(width=0.5, layer=(1, 0)).width
        ```
    """
    return cross_section(width=width, offset=offset, layer=layer, domain="unspecified")


@mirrors("gdsfactory.cross_section.utils.is_cross_section")
def is_cross_section(
    name: str,
    obj: object,
    verbose: bool = False,
) -> bool:
    """Whether an object is a cross-section factory, as gdsfactory9's.

    gdsfactory10 has no PDK: a factory is recognized by its registered name or by a
    `CrossSection` return annotation (gdsfactory9 additionally consults the
    active PDK's `cross_sections`).

    Args:
        name: Name of the object.
        obj: Object to check.
        verbose: Whether to print warnings for errors.

    Returns:
        True if the object is a cross-section factory function.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.cross_section.utils import is_cross_section

        is_cross_section("strip", gf.cross_section.strip)
        ```
    """
    if name.startswith("_") or not callable(obj):
        return False
    if getattr(obj, "cross_section_name", None) is not None:  # declared by `@xsection`
        return True
    try:
        annotation = signature(obj).return_annotation
    except (TypeError, ValueError):
        return False
    return annotation is CrossSection or annotation in (
        "CrossSection",
        "gf.CrossSection",
        "gdsfactory.CrossSection",
    )


@mirrors("gdsfactory.cross_section.utils.get_cross_sections")
def get_cross_sections(
    modules: Sequence[ModuleType] | ModuleType,
    verbose: bool = False,
) -> dict[str, CrossSectionFactory]:
    """Collect profile factories from modules, as gdsfactory9's.

    Args:
        modules: module or iterable of modules.
        verbose: prints in case any errors occur.

    Returns:
        Result of type `dict[str, CrossSectionFactory]`.

    Example:
        ```gdsf
        import gdsfactory.cross_section as cs
        from gdsfactory.cross_section.utils import get_cross_sections

        len(get_cross_sections(cs))
        ```
    """
    modules = [modules] if isinstance(modules, ModuleType) else modules
    return {
        name: obj
        for module in modules
        for name, obj in vars(module).items()
        if is_cross_section(name, obj, verbose)
    }


@mirrors("gdsfactory.cross_section.utils.section_cross_section")
def section_cross_section(
    section: SectionSpec, kcl: _gdsf.KCLayout | None = None
) -> tuple[CrossSection, float]:
    """A strip's own profile and transverse origin, as gdsfactory9's.

    Re-modeled: `section` is a `(layer, min, max)` band in microns (no klayout
    cross-section layer object); `kcl` is accepted for compatibility.

    Args:
        section: Section.
        kcl: Legacy kfactory KCLayout parameter (unused in gdsfactory10).

    Returns:
        Result of type `tuple[CrossSection, float]`.

    Example:
        ```gdsf
        from gdsfactory.cross_section.utils import section_cross_section

        xs, offset = section_cross_section(((1, 0), -0.25, 0.25))
        (xs.width, offset)
        ```
    """
    _, lo, hi = section
    profile = cross_section(width=None, sections=(section,), domain="unspecified")
    return profile, (lo + hi) / 2


@mirrors("gdsfactory.cross_section.utils.validate_radius")
def validate_radius(
    xs: CrossSection,
    radius: float,
    error_type: str | None = None,
) -> None:
    """Check a bend against the profile's design radius, as gdsfactory9's.

    Re-modeled: gdsfactory10's `CrossSection` keeps only `radius_min`, the
    smallest bend radius the profile supports.

    Args:
        xs: Cross-section object.
        radius: Bend radius in um.
        error_type: Error type.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.cross_section.utils import validate_radius

        validate_radius(gf.cross_section.strip(), radius=10.0)
        ```
    """
    import warnings

    if radius < xs.radius_min:
        message = f"min_bend_radius {radius} < CrossSection.radius_min {xs.radius_min}."
        if error_type in ("error", None):
            raise ValueError(message)
        if error_type == "warn":
            warnings.warn(message, stacklevel=2)


@mirrors("gdsfactory.cross_section.utils.with_width")
def with_width(xs: CrossSection, width: float) -> CrossSection:
    """Replace the main width, keeping auxiliary strips, as gdsfactory9's.

    Args:
        xs: Cross-section object.
        width: Main waveguide or strip width in um.

    Returns:
        Constructed cross-section.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.cross_section.utils import with_width

        with_width(gf.cross_section.strip(), 0.8).width
        ```
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    width = _gdsf._snap_width(width)
    if width <= 0:
        raise ValueError("width snaps to a non-positive width")
    if width == xs.width:
        return xs
    bands = list(xs.bands())
    core = list(xs.core_bands) or [0]
    for index in core:
        layer, lo, hi = bands[index]
        dbu = _gdsf.dbu()
        mid = (round(lo / dbu) + round(hi / dbu)) // 2
        bands[index] = (layer, mid * dbu - width / 2, mid * dbu + width / 2)
    return CrossSection(
        xs.name,
        bands,
        core,
        xs.radius_min,
        domain=xs.domain,
        simplify=list(xs.simplify) or None,
    )


type Band = tuple[tuple[int, int], float, float]


def _transition_pairs(
    start: Sequence[tuple[tuple[int, int], float, float]],
    end: Sequence[tuple[tuple[int, int], float, float]],
    start_cores: Sequence[int],
    end_cores: Sequence[int],
) -> list[tuple[int, int]]:
    """Pair cores in profile order and auxiliaries by layer and occurrence."""
    # Exclude *all* cores from layer matching, even unmatched ones: a
    # same-layer auxiliary must never be routed into a spare core.
    pairs = list(zip(start_cores, end_cores))
    left, right = set(start_cores), set(end_cores)
    layers = dict.fromkeys(band[0] for i, band in enumerate(start) if i not in left)
    for layer in layers:
        a = (i for i, band in enumerate(start) if i not in left and band[0] == layer)
        b = (i for i, band in enumerate(end) if i not in right and band[0] == layer)
        pairs.extend(zip(a, b))
    return pairs


def _sweep_bands(
    start: Sequence[Band],
    end: Sequence[Band],
    sweeps: Sequence[tuple[int | None, int | None]],
    tip_width: float | Mapping[str, float] | Mapping[LayerSpec, float] | None,
) -> list[tuple[Band, Band]]:
    """The bands at both ends of each `(start, end)` sweep. None is a tip: the layer
    and centre of the other end, `tip_width` wide."""
    from gdsfactory.pdk import get_layer_tuple

    by_layer = (
        {get_layer_tuple(layer): width for layer, width in tip_width.items()}
        if isinstance(tip_width, Mapping)
        else None
    )

    def tip(band: Band) -> Band:
        layer, low, high = band
        width = tip_width if by_layer is None else by_layer.get(layer)
        if not isinstance(width, (int, float)):
            raise ValueError(
                f"the strip on {layer} ends in a tip, but tip_width={tip_width!r} "
                "gives no width for that layer"
            )
        if not 0 <= width <= high - low + 1e-9:
            raise ValueError(
                f"the tip on {layer} is {width:g} um wide: it must be between 0 and "
                f"the {high - low:g} um of its strip"
            )
        center = (low + high) / 2
        return layer, center - width / 2, center + width / 2

    bands = []
    for i, j in sweeps:
        first = None if i is None else start[i]
        last = None if j is None else end[j]
        if first is not None:
            bands.append((first, tip(first) if last is None else last))
        elif last is not None:
            bands.append((tip(last), last))
        else:
            raise ValueError("a section pair needs a strip at one end at least")
    return bands


def _transition_sweeps(
    start: CrossSection,
    end: CrossSection,
    pairs: Sequence[tuple[int, int]],
    unpaired: str | None = None,
    skip: Collection[int] = (),
) -> list[tuple[int | None, int | None]]:
    """The strips that a transition draws, as `(start, end)` band indices.

    `pairs` come from `_transition_pairs`. A pair on two layers can't morph, so it
    counts as two unpaired strips. None stands for a tip, which only
    `unpaired="tip"` gives. `skip` leaves out bands of `start`, and their partners.
    """
    if unpaired not in (None, "drop", "tip", "error"):
        raise ValueError(
            f"unpaired must be 'drop', 'tip', 'error' or None, got {unpaired!r}"
        )
    s1, s2 = start.bands(), end.bands()
    left = [i for i in range(len(s1)) if i not in skip]
    right = [j for j in range(len(s2)) if j not in {b for a, b in pairs if a in skip}]
    pairs = [(i, j) for i, j in pairs if i not in skip]
    drawn = [(i, j) for i, j in pairs if s1[i][0] == s2[j][0]]
    if unpaired == "drop":
        return [*drawn]
    crossed = [(i, j) for i, j in pairs if s1[i][0] != s2[j][0]]
    if unpaired == "tip":
        # A core whose partner is on another layer may go on as an auxiliary
        # band there, such as silicon under nitride. Two tips would pinch it.
        crossed1, crossed2 = {i for i, _ in crossed}, {j for _, j in crossed}
        for i in left:
            for j in right:
                if (
                    s1[i][0] == s2[j][0]
                    and (i in crossed1 or j in crossed2)
                    and all(i != a and j != b for a, b in drawn)
                ):
                    drawn.append((i, j))
    left = [i for i in left if i not in {a for a, _ in drawn}]
    right = [j for j in right if j not in {b for _, b in drawn}]
    if unpaired == "tip":
        return [*drawn, *((i, None) for i in left), *((None, j) for j in right)]
    if left or right:
        only = " and ".join(
            f"{[s[i][0] for i in at]} of cross_section{n}"
            for n, s, at in ((1, s1, left), (2, s2, right))
            if at
        )
        message = f"the transition finds no strip to pair with {only}"
        if unpaired == "error":
            raise ValueError(message)
        warnings.warn(
            f"{message}, and leaves them out. Pass unpaired='tip' and a tip_width to "
            "taper them, or unpaired='drop' to silence this warning.",
            stacklevel=3,
        )
    return [*drawn]


__all__ = [
    "CrossSectionCallable",
    "CrossSectionFactory",
    "CrossSectionSpec",
    "P",
    "SectionSpec",
    "Sections",
    "cross_section",
    "cross_sections",
    "get_cross_sections",
    "get_port_cross_section",
    "is_cross_section",
    "section_cross_section",
    "validate_radius",
    "with_width",
    "xsection",
]


# The extension reduces gdsfactory 9's `CrossSection(...)` arguments through this
# callable, handed over here.
_gdsf.set_legacy_cross_section(_legacy_bands)
