from __future__ import annotations

import pytest
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf



@pytest.mark.accepted_divergence(
    "gdsfactory10 derives `Port.info` from the port's cross-section reference rather than storing a writable map on the port model (a re-model)"
)
def test_add_port_preserves_info() -> None:
    """Component.add_port(port=...) must keep the source port's info (#4554)."""
    gf.gpdk.PDK.activate()

    child = gf.Component()
    child.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
    child.add_port(
        name="signal",
        center=(1, 0.5),
        width=1.0,
        orientation=0,
        layer=(1, 0),
    )
    child.ports["signal"].info["my_extra"] = "value"
    child.ports["signal"].info["tags"] = ["a", "b"]

    parent = gf.Component()
    parent.add_ref(child)
    promoted = parent.add_port(port=child.ports["signal"])

    assert promoted.info["my_extra"] == "value"
    assert promoted.info["tags"] == ["a", "b"]

    # mutable info values are deep-copied, not shared with the source port
    promoted.info["tags"].append("c")
    assert child.ports["signal"].info["tags"] == ["a", "b"]

