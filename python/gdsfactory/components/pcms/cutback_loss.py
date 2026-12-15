"""gdsfactory10's mirror of gdsfactory9's ``components/pcms/cutback_loss.py``.

gdsfactory10 implements ``cutback_loss_spirals``; the rest of gdsfactory9's cutback-loss
family is a stub until a DOE needs it.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._stub import stub, stub_value
from gdsfactory.component_functions.pcms.cutback_loss import cutback_loss_spirals

__all__ = [
    "cutback_loss",
    "cutback_loss_bend90",
    "cutback_loss_bend180",
    "cutback_loss_mmi1x2",
    "cutback_loss_spirals",
]


@stub(reason="needs: port")
def cutback_loss(*args: Any, **kwargs: Any) -> Any:
    """gdsfactory9's ``cutback_loss``."""


cutback_loss_bend90 = stub_value(
    "gdsfactory.components.pcms.cutback_loss.cutback_loss_bend90"
)
cutback_loss_bend180 = stub_value(
    "gdsfactory.components.pcms.cutback_loss.cutback_loss_bend180"
)
cutback_loss_mmi1x2 = stub_value(
    "gdsfactory.components.pcms.cutback_loss.cutback_loss_mmi1x2"
)
