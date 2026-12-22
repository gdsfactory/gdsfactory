"""Resolve a component's profile.

A cell that gdsfactory9 gives both `cross_section` and `layer`/`width` accepts all
three here: `cross_section` is gdsfactory10's spelling, `layer`/`width` are the
deprecated in gdsfactory9 ones. Passing both is an error; passing only `layer`/`width`
builds a built-in rectangular cross-section (`gdsfactory.rect`) and warns; passing
neither uses the cell's default.

"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import gdsfactory as gf
from gdsfactory._migration import GdsfDeprecationWarning

if TYPE_CHECKING:
    import gdsfactory.typings as gt


__all__ = ["resolve_profile"]


def resolve_profile(
    cross_section: gt.CrossSectionSpec | None = None,
    *,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    default: gt.CrossSectionSpec | None = None,
) -> gf.CrossSection:
    """Resolve a cell's profile from its `cross_section` or deprecated
    `layer`/`width`.

    `cross_section` and either of `layer`/`width` together is an error; only
    `layer`/`width` builds `gdsfactory.rect(layer, width)` and warns; neither uses
    `default`.
    """
    if cross_section is not None and (layer is not None or width is not None):
        raise ValueError(
            "pass either cross_section or the deprecated layer/width, not both"
        )
    if cross_section is not None:
        return gf.get_cross_section(cross_section)
    if layer is not None or width is not None:
        warnings.warn(
            "layer/width are deprecated; pass cross_section instead",
            GdsfDeprecationWarning,
            stacklevel=2,
        )
        if layer is not None and width is not None:
            return gf.rect(layer, width)
    if default is None:
        raise ValueError("a default cross-section is required")
    base = gf.get_cross_section(default)
    if layer is None and width is None:
        return base
    if layer is not None:
        if base.layer is None:
            raise ValueError("the default cross-section has no core band")
        return gf.rect(layer, width if width is not None else base.width)
    from gdsfactory.cross_section import with_width

    return with_width(base, width)
