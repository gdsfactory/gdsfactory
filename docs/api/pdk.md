# pdk

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

1 mirrored callable(s) · 1 with runnable examples.

## `gdsfactory.pdk.extract_args_from_docstring`

```python
def extract_args_from_docstring(docstring: str) -> dict[str, object]
```

*Source: [`python/gdsfactory/pdk.py:146`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/pdk.py#L146)*

Settings from a uPDK-style function docstring, as gdsfactory9's.

Args:
    docstring: The function from which to extract YAML in the docstring.

Returns:
    settings (dict): The extracted YAML data as a dictionary.

```gdsf
from gdsfactory.pdk import evanescent_coupler_sample, extract_args_from_docstring

extract_args_from_docstring(evanescent_coupler_sample.__doc__)
```
