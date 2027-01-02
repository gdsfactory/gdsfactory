"""gdsfactory10's mirror of gdsfactory9's ``_kcl.py``.

gdsfactory10 has no kfactory layout cache: the store's `Session` replaces it, so
`temporary_kcl` yields a `Session` on a temporary store and `clear_cache`
drops the Rust fingerprint cache.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Annotated, Iterator

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorTypeDivergence, mirrors

__all__ = ["clear_cache", "kcl", "temporary_kcl"]


@mirrors(
    "gdsfactory._kcl.temporary_kcl",
    type_divergence={
        "return": "gdsfactory10 yields a lightweight stub context instead of gdsfactory9's Iterator[kf.KCLayout]",
    },
)
@contextmanager
def temporary_kcl(
    name: str,
) -> Annotated[
    Iterator[_gdsf.Session],
    MirrorTypeDivergence(
        "gdsfactory10 yields a lightweight stub context instead of gdsfactory9's Iterator[kf.KCLayout]"
    ),
]:
    """Yield a temporary store `Session` and remove it on every exit path.

    Re-modeled: gdsfactory9 yields a kfactory `KCLayout`; gdsfactory10 has no layout
    cache, so it yields a `Session` on a temporary store.

    Args:
        name: Optional component or cell name.

    Yields:
        [type_divergence: gdsfactory10 yields a lightweight stub context instead of gdsfactory9's Iterator[kf.KCLayout]] Yielded `Iterator[Session]` context.

    Example:
        ```gdsf
        from gdsfactory._kcl import temporary_kcl

        with temporary_kcl("scratch") as session:
            print(type(session).__name__)
        ```
    """
    import os
    import shutil
    import tempfile

    from gdsfactory._gdsf import Session

    directory = tempfile.mkdtemp()
    session = Session(os.path.join(directory, f"{name}.gdsf"))
    try:
        yield session
    finally:
        # LMDB keeps its files mapped until the store closes; Windows refuses
        # to remove a directory with open handles.
        session.close()
        shutil.rmtree(directory, ignore_errors=True)


@mirrors(
    "gdsfactory._kcl.clear_cache",
    type_divergence={"kcl": "gdsfactory10 has no kfactory KCLayout"},
)
def clear_cache(
    kcl: Annotated[
        _gdsf.KCLayout | _gdsf.Session | None,
        MirrorTypeDivergence("gdsfactory10 has no kfactory KCLayout"),
    ] = None,
) -> None:
    """Drop gdsfactory10's in-process caches, as gdsfactory9's `clear_cache`.

    Re-modeled: gdsfactory10 has no layout to clear, so it drops the Rust fingerprint
    cache; the `kcl` argument is accepted for compatibility.

    Args:
        kcl: [type_divergence: gdsfactory10 has no kfactory KCLayout] Legacy kfactory KCLayout parameter (unused in gdsfactory10).

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf

        gf.clear_cache()
        ```
    """
    from gdsfactory._gdsf import forget_fingerprints

    forget_fingerprints()


# `gf.kcl` is the object, as gdsfactory9 (a `KCLayout`), not the module stub: the
# extension's one `kcl`, the project's grid and kfactory's `metadata_for`.
kcl = _gdsf.kcl()
