# config

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

1 mirrored callable(s) · 1 with runnable examples.

## `gdsfactory.config.get_number_of_cores`

```python
def get_number_of_cores() -> int
```

*Source: [`python/gdsfactory/config.py:206`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/config.py#L206)*

The number of cores/threads available, as gdsfactory9's.

Returns:
    Computed integer value.

```gdsf
from gdsfactory.config import get_number_of_cores

n = get_number_of_cores()
assert n >= 1
n
```
