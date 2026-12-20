# name

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

6 mirrored callable(s) · 6 with runnable examples.

## `gdsfactory.name.clean_name`

```python
def clean_name(name: str, remove_dots: bool = False, allowed_characters: list[str] | None = None) -> str
```

*Source: [`python/gdsfactory/name.py:52`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/name.py#L52)*

Return a cell-name-safe string, as `gf.name.clean_name`.

This is the map `gdsfactory10`'s naming path applies to a generated name:
the Rust encoder (`crates/gdsf-types/src/export.rs`) spells a value the same
way, so a name this function would clean is the name a factory-built cell
carries. A minus reads `m`, a dot `p`, `@` reads `_`, and other punctuation
reads `_` or is dropped.

Args:
    name: The name to clean.
    remove_dots: Whether to remove dots from the name. Defaults to False.
    allowed_characters: List of additional allowed characters. Defaults to an empty list.

Returns:
    str: The cleaned name.

```gdsf
from gdsfactory.name import clean_name

clean_name("wg-1.5um (test)")
```

## `gdsfactory.name.get_instance_name_from_alias`

```python
def get_instance_name_from_alias(reference: Annotated[Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")]) -> str
```

*Source: [`python/gdsfactory/name.py:161`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/name.py#L161)*

The instance name from a reference's name or a hash, as gdsfactory9's.

Args:
    reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] reference that needs naming.

Returns:
    instance name.

!!! note "Argument dispositions"
    - **Type divergence (review):** `reference` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.name import get_instance_name_from_alias

c = gf.Component()
ref = c << gf.components.straight(length=5)
get_instance_name_from_alias(ref)
```

## `gdsfactory.name.get_instance_name_from_label`

```python
def get_instance_name_from_label(component: Component, reference: Annotated[Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], layer_label: LayerSpec = 'LABEL_INSTANCE') -> str
```

*Source: [`python/gdsfactory/name.py:197`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/name.py#L197)*

The instance name from a label at the reference, as gdsfactory9's.

Re-modeled: `layer_label` is a `(layer, datatype)` pair or a name in
`gdsfactory.gpdk.LAYER` (no PDK), read through the Rust `Component.labels()`.

Args:
    component: with labels.
    reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] reference that needs naming.
    layer_label: ignores layer_label[1].

Returns:
    Formatted string result.

!!! note "Argument dispositions"
    - **Type divergence (review):** `reference` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.name import get_instance_name_from_label

c = gf.Component()
ref = c << gf.components.straight(length=5)
get_instance_name_from_label(c, ref)
```

## `gdsfactory.name.get_name_short`

```python
def get_name_short(name: str, max_cellname_length: int = 64) -> str
```

*Source: [`python/gdsfactory/name.py:266`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/name.py#L266)*

Shorten a name over `max_cellname_length` with a hash suffix, as gdsfactory9's.

gdsfactory9's default is the PDK's `max_cellname_length`; gdsfactory10 has no PDK, so
it is 64.

Args:
    name: Optional component or cell name.
    max_cellname_length: Max cellname length.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.name import get_name_short

get_name_short("a_very_long_component_name_" * 4, max_cellname_length=32)
```

## `gdsfactory.name.join_first_letters`

```python
def join_first_letters(name: str) -> str
```

*Source: [`python/gdsfactory/name.py:293`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/name.py#L293)*

Join the first letter of each underscore-separated word, as gdsfactory9's.

`taper_length` -> `TL`.

Args:
    name: Optional component or cell name.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.name import join_first_letters

join_first_letters("taper_length")
```

## `gdsfactory.name.test_clean_name`

```python
def test_clean_name() -> None
```

*Source: [`python/gdsfactory/name.py:330`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/name.py#L330)*

Assert `clean_name` strips unsafe characters, as gdsfactory9's.

Returns:
    None.

```gdsf
from gdsfactory.name import test_clean_name

test_clean_name()
```
