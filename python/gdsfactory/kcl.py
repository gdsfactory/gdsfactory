"""The global ``kcl`` (kfactory's ``KCLayout``): the store's grid.

gdsfactory10 has no process-global kfactory layout, but the grid
helpers (``dbu``, ``to_dbu``, ``to_um``) are constants of the store's 1 nm
database unit and must not require anything to be open — a PDK reads
``gf.kcl.dbu`` while it is *imported*, before any cell is built. They are the
same object ``Component.kcl`` carries (``_gdsf.kcl()``), so ``gf.kcl.dbu`` and
``c.kcl.dbu`` agree.

The store itself already opens implicitly: ``gdsfactory10`` uses the project's
``.gdsf`` (or a temporary store outside a project) on first use, and
``gdsfactory.open_store`` only *chooses* a path.

Every other kfactory layout name says where to go instead.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import MigrationError


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    from gdsfactory import _gdsf

    try:
        return getattr(_gdsf.kcl(), name)
    except AttributeError:
        raise MigrationError(
            f"gdsfactory.kcl.{name}: gdsfactory10 has no global layout; only the store's "
            "grid (kcl.dbu / to_dbu / to_um) is carried, and the store opens on "
            "use (gdsfactory.open_store only chooses a path)"
        ) from None


__all__ = []
