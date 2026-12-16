# pdk

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

2 mirrored callable(s) · 2 with runnable examples.

## `gdsfactory.pdk.Pdk.activate`

```python
def activate(self, force: bool = False) -> None
```

*Source: [`python/gdsfactory/pdk.py:344`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/pdk.py#L344)*

Warn that gdsfactory10 has no PDK activation (gdsfactory9's ``Pdk.activate``).

The current build's context resolves names: the project's
declared cross-sections first, then gdsfactory10's generic library, and a profile
or a dict spec is used as given. Kept only so gdsfactory9 code that calls
it keeps running; `force` is ignored.

Args:
    force: Force.

Returns:
    None.

```gdsf
import warnings
import gdsfactory as gf

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    gf.get_active_pdk().activate()
```

## `gdsfactory.pdk.extract_args_from_docstring`

```python
def extract_args_from_docstring(docstring: str) -> dict[str, object]
```

*Source: [`python/gdsfactory/pdk.py:147`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/pdk.py#L147)*

Settings from a uPDK-style function docstring, as gdsfactory9's.

Args:
    docstring: The function from which to extract YAML in the docstring.

Returns:
    settings (dict): The extracted YAML data as a dictionary.

```gdsf
from gdsfactory.pdk import evanescent_coupler_sample, extract_args_from_docstring

extract_args_from_docstring(evanescent_coupler_sample.__doc__)
```
