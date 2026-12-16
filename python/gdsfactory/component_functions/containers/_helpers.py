"""containers._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt


def _as_component(spec: "gt.ComponentSpecOrComponent") -> gf.Component:
    """A built component as-is, or a factory name resolved through the store."""
    if isinstance(spec, gf.Component):
        return spec
    return gf.get_component(spec)
