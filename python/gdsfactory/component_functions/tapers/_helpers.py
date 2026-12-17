"""tapers._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._resolve import _rehydrate


def _resolve(cross_section: gf.cross_section.CrossSectionSpec) -> gf.CrossSection:
    """A cross-section name the PDK resolves, a reference dict, or the object
    itself."""
    if isinstance(cross_section, str):
        from gdsfactory.pdk import get_cross_section

        return get_cross_section(cross_section)
    if isinstance(cross_section, dict):
        return _rehydrate(cross_section)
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
) -> gf.CrossSection:
    """The profile a port of `width` sits on: `cross_section` when that is its
    core width (and layer), else the built-in profile of `width`.

    Preserve a matching physical profile. Otherwise the new width follows
    the same rule as a scalar port or rectangle.
    """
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
    return gf.CrossSection(
        "rect", [(layer, -width / 2, width / 2)], domain=cross_section.domain
    )
