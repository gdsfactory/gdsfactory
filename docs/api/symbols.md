# symbols

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

2 mirrored callable(s) · 2 with runnable examples.

## `gdsfactory.symbols.floorplan_with_block_letters`

```python
def floorplan_with_block_letters(component: Component, copy_layers: LayerSpecs = ('WG',), text_layer: LayerSpec = (2, 0), bbox_layer: LayerSpec = (90, 0)) -> Component
```

*Source: [`python/gdsfactory/symbols.py:44`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/symbols.py#L44)*

A symbol keeping the component floorplan, as gdsfactory9's.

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

```gdsf
import gdsfactory as gf
from gdsfactory.symbols import floorplan_with_block_letters

sym = floorplan_with_block_letters(gf.components.straight(length=10))
sym.flatten()
sym.plot()
```

## `gdsfactory.symbols.symbol_from_cell`

```python
def symbol_from_cell(func: _F, to_symbol: ToSymbol) -> _F
```

*Source: [`python/gdsfactory/symbols.py:106`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/symbols.py#L106)*

A symbol function for a component function, as gdsfactory9's.

`to_symbol(component, prefix=...)` builds the symbol; the wrapper marks
itself with `_symbol`.

Args:
    func: the cell function.
    to_symbol: the function that transforms the output of the cell function into a symbol.

Returns:
    a symbol function.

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
