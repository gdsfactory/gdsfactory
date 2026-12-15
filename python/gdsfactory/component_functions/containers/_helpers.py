"""containers._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import gdsfactory as gf


def _as_component(spec):
    """A built component as-is, or a factory name resolved through the store."""
    if isinstance(spec, gf.Component):
        return spec
    return gf.get_component(spec)
