"""gdsfactory10's mirror of gdsfactory9's ``component_functions/_alias.py``.

gdsfactory9's ``CellAlias`` is a ``functools.partial`` subclass that looks its
base cell up by name in the active PDK when called. gdsfactory10 has no ``CellAlias``:
a cell alias is a ``@gdsfactory.cell`` wrapper defined where it lives, and the cell
registry resolves by name.
"""

from __future__ import annotations

from gdsfactory._stub import stub

__all__ = ["CellAlias"]


@stub(reason="needs: port", outcome="re-model")
class CellAlias:
    """gdsfactory9's ``CellAlias``; gdsfactory10 names a cell where it is defined."""
