"""gdsfactory10's mirror of gdsfactory9's ``_deprecation.py``."""

from __future__ import annotations

import warnings

from gdsfactory._migration import mirrors

__next_major_version__ = "gdsfactory 11"


@mirrors("gdsfactory._deprecation.deprecate")
def deprecate(
    old_name: str,
    new_name: str | None = None,
    stacklevel: int = 3,
) -> None:
    """Warn that `old_name` is deprecated, as gdsfactory9's.

    Args:
        old_name: Old name.
        new_name: New name.
        stacklevel: Stacklevel.

    Returns:
        None.

    Example:
        ```gdsf
        import warnings
        from gdsfactory._deprecation import deprecate

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            deprecate("old_fn", new_name="new_fn")
            print(caught[0].message)
        ```
    """
    warnings.warn(
        f"{old_name} is deprecated."
        + (f" Use {new_name} instead." if new_name else "")
        + f" It will be removed in {__next_major_version__}.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
