# add_padding

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

3 mirrored callable(s) · 3 with runnable examples.

## `gdsfactory.add_padding.add_padding`

```python
def add_padding(component: ComponentSpec | Component, layers: LayerSpecs = ('PADDING',), default: float = 50.0, top: float | None = None, bottom: float | None = None, right: float | None = None, left: float | None = None) -> Component
```

*Source: [`python/gdsfactory/add_padding.py:31`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_padding.py#L31)*

Add padding layers to a component, as gdsfactory9's.

Re-modeled: `layers` are `(layer, datatype)` pairs, not string specs (gdsfactory10
has no PDK), and the default is no layer.

Args:
    component: to add padding.
    layers: list of layers.
    default: default padding.
    top: north padding in um.
    bottom: south padding in um.
    right: east padding in um.
    left: west padding in um.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_padding import add_padding

c = gf.Component()
c << gf.components.straight(length=10)
add_padding(c, layers=((67, 0),), default=2.0)
c.plot()
```

## `gdsfactory.add_padding.add_padding_to_size`

```python
def add_padding_to_size(component: ComponentSpec | Component, layers: LayerSpecs = ('PADDING',), xsize: float | None = None, ysize: float | None = None, left: float = 0, bottom: float = 0) -> Component
```

*Source: [`python/gdsfactory/add_padding.py:84`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_padding.py#L84)*

Grow a component to a size with padding layers, as gdsfactory9's.

Re-modeled: `layers` are `(layer, datatype)` pairs.

Args:
    component: to add padding.
    layers: list of layers.
    xsize: x size to fill up in um.
    ysize: y size to fill up in um.
    left: left padding in um to fill up in um.
    bottom: bottom padding in um to fill up in um.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_padding import add_padding_to_size

c = gf.Component()
c << gf.components.straight(length=10)
add_padding_to_size(c, layers=((67, 0),), xsize=20, ysize=10)
c.plot()
```

## `gdsfactory.add_padding.get_padding_points`

```python
def get_padding_points(component: Annotated[Component | Instance | Any, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference; gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell; gdsfactory10 has no kfactory type (ComponentBase | ComponentReference | kf.kcell.ProtoKCell[float, Any])")], default: float = 50.0, top: float | None = None, bottom: float | None = None, right: float | None = None, left: float | None = None) -> list[Coordinate]
```

*Source: [`python/gdsfactory/add_padding.py:140`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_padding.py#L140)*

The padding outline points for a component, as gdsfactory9's.

Args:
    component: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference; gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell; gdsfactory10 has no kfactory type (ComponentBase | ComponentReference | kf.kcell.ProtoKCell[float, Any])] to add padding.
    default: default padding in um.
    top: north padding in um.
    bottom: south padding in um.
    right: east padding in um.
    left: west padding in um.

Returns:
    Result of type `list[Coordinate]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `component` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference; gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell; gdsfactory10 has no kfactory type (ComponentBase | ComponentReference | kf.kcell.ProtoKCell[float, Any]))

```gdsf
import gdsfactory as gf
from gdsfactory.add_padding import get_padding_points

c = gf.components.straight(length=10)
get_padding_points(c, default=2.0)
```
