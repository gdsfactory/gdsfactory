from __future__ import annotations

import pytest

import gdsfactory as gf
from gdsfactory.components.containers.extension import extend_ports


@pytest.mark.accepted_divergence(
    "the store caches the cell body, so a warning emitted only on a build "
    "miss is not re-emitted (gdsfactory10's caching divergence)"
)
def test_warning_for_invalid_port_name() -> None:
    c0 = gf.c.straight(width=5)
    with pytest.warns(UserWarning, match="Port Name 'invalid_port' not in"):
        extend_ports(component=c0, port_names=["invalid_port"])
