"""tapers._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import inspect
from collections.abc import Mapping

import gdsfactory as gf
import gdsfactory.typings as gt


def _resolve(cross_section: gf.cross_section.CrossSectionSpec) -> gf.CrossSection:
    """A cross-section name the PDK resolves, a reference dict, or the object
    itself."""
    if isinstance(cross_section, (str, Mapping)):
        from gdsfactory.pdk import get_cross_section

        return get_cross_section(cross_section)
    if callable(cross_section):
        return cross_section()
    return cross_section


def core(
    cross_section: gf.cross_section.CrossSectionSpec,
) -> tuple[tuple[int, int], float]:
    """The first designated core's layer and width, not an auxiliary band."""
    xs = _resolve(cross_section)
    if xs.layer is None:
        raise ValueError("the cross-section has no core band")
    return xs.layer, xs.width


def profile(
    cross_section: gf.cross_section.CrossSectionSpec,
    width: float,
    layer: "gt.LayerSpec | None" = None,
    *,
    side_bands: bool = False,
) -> gf.CrossSection:
    """The profile a port of `width` sits on: `cross_section` when that is its
    core width (and layer), else the built-in profile of `width`.

    Preserve a matching physical profile. Otherwise the new width follows
    the same rule as a scalar port or rectangle. With `side_bands`, a profile
    with more than one band is rebuilt at `width` as `at_width` does, where
    otherwise only a rectangle of `width` is left.
    """
    spec = cross_section
    cross_section = _resolve(cross_section)
    core_layer, core_width = core(cross_section)
    layer = layer or core_layer
    if layer == core_layer and abs(width - core_width) < 1e-9:
        return cross_section
    width = gf._gdsf._snap_width(width)
    if layer == core_layer and len(cross_section.bands()) == 1:
        return gf.CrossSection(
            cross_section.name,
            [(layer, -width / 2, width / 2)],
            radius_min=cross_section.radius_min,
            domain=cross_section.domain,
        )
    if side_bands and layer == core_layer:
        return at_width(spec, width)
    return gf.CrossSection(
        "rect", [(layer, -width / 2, width / 2)], domain=cross_section.domain
    )


def resize_bands(
    cs: gf.CrossSection,
    width: float,
    layer: tuple[int, int] | None = None,
) -> gf.CrossSection:
    """Resize the primary and spanning bands about their own centres.

    Split the change in integer grid steps so an odd width stays odd. Put
    the spare step on the positive edge, as for a rectangular port.
    """
    dbu = gf._gdsf.dbu()
    width = gf.snap.snap(width)
    if width <= 0:
        raise ValueError("width snaps to a non-positive width")
    layer = layer or core(cs)[0]
    delta = round(width / dbu) - round(cs.width / dbu)
    if delta == 0 and layer == cs.layer:
        return cs
    primary = cs.core_bands[0]
    bands = cs.bands()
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
        cs.name,
        bands,
        cs.core_bands,
        cs.radius_min,
        domain=cs.domain,
        simplify=cs.simplify,
    )


def at_width(spec: gf.cross_section.CrossSectionSpec, width: float) -> gf.CrossSection:
    """`spec` with its core `width` replaced, cladding and slabs following.

    A cross-section whose factory takes `width` is built at that width,
    so a slab or cladding derived from it follows the core. Any other spec
    resizes the core and every band spanning it by the same width change, as
    the linear `taper` does; side bands stay where they are.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    from gdsfactory.pdk import cross_section_factory

    # A bound factory and its result share a cell cache key. Replay the
    # recorded settings, not the profile's display name or factory defaults.
    request = spec
    if isinstance(spec, gf.CrossSection) and spec.reference is not None:
        request = spec.reference
    if callable(request):
        factory = request
    else:
        name = request
        if isinstance(request, Mapping):
            name = request.get("cross_section")
            if name is None and request.get("kind") == "cross_section":
                name = request.get("definition")
        factory = cross_section_factory(name) if isinstance(name, str) else None
    if factory is not None and "width" in inspect.signature(factory).parameters:
        return gf.get_cross_section(request, width=width)
    return resize_bands(gf.get_cross_section(spec), width)


def add_bands(
    component: gf.Component,
    cross_section: gf.CrossSection,
    x1: float,
    x2: float,
    y: float = 0.0,
) -> None:
    """Draw every band of `cross_section` as a rectangle from `x1` to `x2`
    around the spine at `y`. A band offset is positive to the right of +x."""
    for layer, low, high in cross_section.bands():
        component.add_rectangle(layer, x1, y - high, x2, y - low)
