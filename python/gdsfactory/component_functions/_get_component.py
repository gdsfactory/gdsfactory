"""gdsfactory10's mirror of gdsfactory9's ``component_functions/_get_component.py``.

The sub-component lookup is gdsfactory10's own PDK lookup (``gdsfactory.get_component``).
gdsfactory9's fallback warning has no gdsfactory10 counterpart: a name the PDK does not
hold raises rather than falling back to another library.
"""

from __future__ import annotations

from gdsfactory._stub import stub
from gdsfactory.pdk import get_component

__all__ = ["ComponentFallbackWarning", "get_component"]


@stub(reason="needs: port", outcome="migrate")
class ComponentFallbackWarning(UserWarning):
    """gdsfactory9's ``ComponentFallbackWarning``; gdsfactory10 has no fallback."""
