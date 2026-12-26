"""gdsfactory10's mirror of gdsfactory9's ``symbols.py``."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Never, Protocol, TypeVar

from gdsfactory._migration import mirrors
from gdsfactory._removed import module_getattr, removed

# gdsfactory9's `symbol` is `cell` under a second name; gdsfactory10 keeps one name.
removed(
    "gdsfactory.symbols",
    "symbol",
    "it was `gdsfactory.cell` under another name; decorate with `@gf.cell`",
)

if TYPE_CHECKING:
    from typing import Callable

    import gdsfactory as gf
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import LayerSpec, LayerSpecs


__all__ = ["ToSymbol", "floorplan_with_block_letters", "symbol_from_cell"]


def __getattr__(name: str) -> Never:
    return module_getattr("gdsfactory.symbols", name)


_F = TypeVar("_F", bound="Callable[..., Component]")


class ToSymbol(Protocol):
    """Protocol for a component-to-symbol function, as gdsfactory9's."""

    def __call__(
        self, component: gf.Component, *args: object, **kwargs: object
    ) -> gf.Component: ...


@mirrors("gdsfactory.symbols.floorplan_with_block_letters")
def floorplan_with_block_letters(
    component: Component,
    copy_layers: LayerSpecs = ("WG",),
    text_layer: LayerSpec = (2, 0),
    bbox_layer: LayerSpec = (90, 0),
) -> Component:
    """A symbol keeping the component floorplan, as gdsfactory9's.

    Re-modeled: `copy_layers` are `(layer, datatype)` pairs, the text is
    `text_freetype`, and the text name is the component's cell name (gdsfactory10 has
    no separate function name).

    Args:
        component: the layout component.
        copy_layers: if specified, copies layers from the layout into the symbol.
        text_layer: the layer for the text.
        bbox_layer: the layer for the bounding box.

    Returns:
        A component representing the symbol.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.symbols import floorplan_with_block_letters

        sym = floorplan_with_block_letters(gf.components.straight(length=10))
        sym.flatten()
        sym.plot()
        ```
    """
    from gdsfactory._gdsf import Component, text_freetype
    from gdsfactory.pdk import get_layer_tuple

    (xmin, ymin), (xmax, ymax) = component.bbox
    width = xmax - xmin
    height = ymax - ymin
    cx, cy = component.center
    sym = Component()
    sym.add_rectangle(
        bbox_layer,
        cx - width / 2,
        cy - height / 2,
        cx + width / 2,
        cy + height / 2,
    )
    text = text_freetype(component.name)
    (txmin, tymin), (txmax, tymax) = text.bbox
    tw, th = txmax - txmin, tymax - tymin
    scale = min((width * 0.8) / tw if tw else 1.0, (height * 0.8) / th if th else 1.0)
    reference = sym << text_freetype(component.name, size=10 * scale, layer=text_layer)
    reference.center = (cx, cy)
    sym.add_ports(component.ports)
    if copy_layers:
        for layer in copy_layers:
            layer_tuple = tuple(get_layer_tuple(layer))
            for polygon in component.polygons(layer_tuple):
                sym.add_polygon(polygon, layer_tuple)
    return sym


@mirrors("gdsfactory.symbols.symbol_from_cell")
def symbol_from_cell(func: _F, to_symbol: ToSymbol) -> _F:
    """A symbol function for a component function, as gdsfactory9's.

    `to_symbol(component, prefix=...)` builds the symbol; the wrapper marks
    itself with `_symbol`.

    Args:
        func: the cell function.
        to_symbol: the function that transforms the output of the cell function into a symbol.

    Returns:
        a symbol function.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.symbols import floorplan_with_block_letters, symbol_from_cell

        sym_fn = symbol_from_cell(
            gf.components.straight,
            lambda c, prefix="": floorplan_with_block_letters(c),
        )
        sym = sym_fn(length=10)
        sym.flatten()
        sym.plot()
        ```
    """

    @functools.wraps(func)
    def _symbol(*args: object, **kwargs: object) -> gf.Component:
        component = func(*args, **kwargs)
        name = getattr(func, "__name__", str(func))
        return to_symbol(component, prefix=f"SYMBOL_{name}")

    _symbol._symbol = True
    return _symbol
