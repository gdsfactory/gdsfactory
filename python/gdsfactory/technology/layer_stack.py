"""gdsfactory10's mirror of gdsfactory9's ``technology/layer_stack.py``.

The stack is a **Rust** type now: ``gdsfactory._gdsf.LayerStack``,
``LayerLevel``, ``LogicalLayer`` and ``DerivedLayer``, exposed through PyO3.
The shape-extraction helpers (which drive the Rust geometry reader) and the
source rendering stay here; the model does not.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from gdsfactory._gdsf import DerivedLayer, LayerLevel, LayerStack, LogicalLayer

if TYPE_CHECKING:
    import gdsfactory as gf


__all__ = [
    "AbstractLayer",
    "BroadLayer",
    "DerivedLayer",
    "LayerLevel",
    "LayerStack",
    "LogicalLayer",
    "get_component_with_derived_layers",
]

#: A layer expression: a `LogicalLayer` or a `DerivedLayer`.
AbstractLayer = LogicalLayer | DerivedLayer

#: gdsfactory's TypeVar over the layer types; kept for the mirror.
T = TypeVar("T", bound="AbstractLayer")

# A layer as a level refers to it: a name, a pair, a number, or a layer object.
BroadLayer = "LogicalLayer | DerivedLayer | int | str | tuple[int, int]"


def _get_shapes(
    self: LogicalLayer | DerivedLayer, component: gf.Component
) -> gf.Component:
    """The layer's geometry in a component, as a `Component`.

    A `LogicalLayer` reads its base layer's polygons; a `DerivedLayer`
    evaluates its boolean operation over its two operands.
    """
    from gdsfactory._gdsf import Component, boolean
    from gdsfactory.pdk import get_layer_tuple

    if isinstance(self, LogicalLayer):
        layer = tuple(get_layer_tuple(self.layer))
        c = Component()
        for polygon in component.polygon_contours(layer):
            c.add_polygon(polygon.exterior, layer, holes=polygon.holes)
        return c
    if isinstance(self, DerivedLayer):
        a = self.layer1.get_shapes(component)
        b = self.layer2.get_shapes(component)
        from gdsfactory.component import boolean_not, boolean_or

        op = self.operation
        if op in ("and", "&"):
            return boolean(a, boolean(a, b, "not"), "not")
        if op in ("or", "|"):
            c = Component()
            c << a
            c << b
            return c
        if op in ("xor", "^"):
            return boolean_or(boolean_not(a, b), boolean_not(b, a))
        if op in ("not", "-"):
            return boolean(a, b, "not")
    raise ValueError(f"cannot extract shapes from {self!r}")


def _sized(
    self: LogicalLayer | DerivedLayer,
    xoffset: int | tuple[int, ...],
    yoffset: int | tuple[int, ...] | None = None,
    mode: int | tuple[int, ...] | None = None,
) -> LogicalLayer | DerivedLayer:
    """Accumulate sizing operations (in dbu) on a copy of the layer."""
    x = [xoffset] if isinstance(xoffset, int) else list(xoffset)
    if isinstance(yoffset, tuple):
        if len(yoffset) != len(x):
            raise ValueError("yoffset tuple length must equal xoffset")
        y = list(yoffset)
    elif yoffset is None:
        y = x
    else:
        y = [yoffset] * len(x)
    if isinstance(mode, tuple):
        if len(mode) != len(x):
            raise ValueError("mode tuple length must equal xoffset")
        m = list(mode)
    elif mode is None:
        m = [2] * len(x)
    else:
        m = [mode] * len(x)
    if isinstance(self, LogicalLayer):
        return LogicalLayer(
            layer=self.layer,
            sizings_xoffsets=list(self.sizings_xoffsets) + x,
            sizings_yoffsets=list(self.sizings_yoffsets) + y,
            sizings_modes=list(self.sizings_modes) + m,
        )
    return self


LogicalLayer.get_shapes = _get_shapes
DerivedLayer.get_shapes = _get_shapes
LogicalLayer.sized = _sized
DerivedLayer.sized = _sized


def get_component_with_derived_layers(
    component: gf.Component, layer_stack: LayerStack
) -> gf.Component:
    """A component with its derived layers, as gdsfactory9's.

    Each level's geometry is placed on the derived layer (the level's
    `derived_layer` when it has one, else its own layer), with the boolean
    operations evaluated over the Rust components.
    """
    from gdsfactory._gdsf import Component
    from gdsfactory.pdk import get_layer_tuple

    out = Component()
    for level in layer_stack.layers.values():
        base = level.layer
        if level.derived_layer is not None:
            shapes = base.get_shapes(component)
            layer = tuple(get_layer_tuple(level.derived_layer.layer))
            for source in shapes.layer_pairs():
                for polygon in shapes.polygon_contours(source):
                    out.add_polygon(polygon.exterior, layer, holes=polygon.holes)
        elif isinstance(base, LogicalLayer):
            layer = tuple(get_layer_tuple(base.layer))
            for polygon in component.polygon_contours(layer):
                out.add_polygon(polygon.exterior, layer, holes=polygon.holes)
    return out
