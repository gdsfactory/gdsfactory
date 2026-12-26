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


def _flat(component: gf.Component) -> gf.Component:
    """The component without references, whose shapes a layer reads."""
    if not list(component.insts):
        return component
    flat = component.copy_anonymous()
    flat.flatten()
    return flat


def _shapes_layer(spec: object) -> tuple[int, int]:
    """The layer `get_shapes` draws on: the leftmost one of an expression."""
    from gdsfactory.pdk import get_layer_tuple

    while isinstance(spec, DerivedLayer):
        spec = spec.layer1
    return tuple(get_layer_tuple(getattr(spec, "layer", spec)))


def _get_shapes(
    self: LogicalLayer | DerivedLayer, component: gf.Component
) -> gf.Component:
    """The layer's geometry in a component, as a `Component`.

    A `LogicalLayer` reads its base layer's polygons, those of child cells
    included; a `DerivedLayer` evaluates its boolean operation over its two
    operands and draws the result on the leftmost layer of the expression. The
    sizings of either are applied to the result.
    """
    from gdsfactory._gdsf import Component, boolean, dbu

    component = _flat(component)
    layer = _shapes_layer(self)
    if isinstance(self, LogicalLayer):
        shapes = Component()
        shapes._copy_polygons_from(component, layer, layer)
    elif isinstance(self, DerivedLayer):
        a, b = (
            operand
            if isinstance(operand, LogicalLayer | DerivedLayer)
            else LogicalLayer(layer=operand)
            for operand in (self.layer1, self.layer2)
        )
        shapes = boolean(
            a.get_shapes(component),
            b.get_shapes(component),
            self.operation,
            layer=layer,
            layer1=layer,
            layer2=_shapes_layer(b),
        )
    else:
        raise ValueError(f"cannot extract shapes from {self!r}")
    for x, y, mode in zip(
        self.sizings_xoffsets, self.sizings_yoffsets, self.sizings_modes
    ):
        if x != y:
            raise ValueError(
                f"a layer is sized by the same offset in x and y, got {x} and {y}"
            )
        if x:
            shapes.offset(layer, x * dbu(), corner_mode=mode)
    return shapes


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
    sizings = {
        "sizings_xoffsets": [*self.sizings_xoffsets, *x],
        "sizings_yoffsets": [*self.sizings_yoffsets, *y],
        "sizings_modes": [*self.sizings_modes, *m],
    }
    if isinstance(self, LogicalLayer):
        return LogicalLayer(layer=self.layer, **sizings)
    return DerivedLayer(
        layer1=self.layer1, layer2=self.layer2, operation=self.operation, **sizings
    )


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
    operations evaluated over the Rust components. The ports are kept. A level
    with a `DerivedLayer` and no `derived_layer` raises a `ValueError`.
    """
    from gdsfactory._gdsf import Component
    from gdsfactory.pdk import get_layer_tuple

    flat = _flat(component)
    out = Component()
    for name, level in layer_stack.layers.items():
        base = level.layer
        if level.derived_layer is not None:
            layer = tuple(get_layer_tuple(level.derived_layer.layer))
        elif isinstance(base, DerivedLayer):
            raise ValueError(
                f"level {name!r}: derived_layer is required when layer is a DerivedLayer"
            )
        else:
            layer = _shapes_layer(base)
        if not isinstance(base, LogicalLayer | DerivedLayer):
            base = LogicalLayer(layer=base)
        out._copy_polygons_from(base.get_shapes(flat), _shapes_layer(base), layer)
    out.add_ports(component.ports)
    return out
