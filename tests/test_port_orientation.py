"""Port headings are stored and written wrapped into [0, 360)."""

from __future__ import annotations

import pathlib

import pytest

import gdsfactory as gf


@pytest.mark.parametrize(
    ("given", "expected"),
    [(-90.0, 270.0), (360.0, 0.0), (450.0, 90.0), (-270.0, 90.0), (22.5, 22.5)],
)
def test_port_heading_is_wrapped(given: float, expected: float) -> None:
    component = gf.Component("orientation")
    added = component.add_port(
        "o1", center=(0, 0), orientation=given, width=0.5, layer=(1, 0)
    )
    detached = gf.Port(
        name="p1", center=(0, 0), orientation=given, width=0.5, layer=(1, 0)
    )
    assert added.orientation == expected
    assert detached.orientation == expected


def test_metadata_writes_a_wrapped_transform(tmp_path: pathlib.Path) -> None:
    component = gf.Component("orientation")
    component.add_polygon([(0, 0), (2, 0), (2, 1), (0, 1)], layer=(1, 0))
    component.add_port("o1", center=(0, 0), orientation=-90, width=0.5, layer=(1, 0))
    path = component.write(tmp_path / "orientation.gds")
    data = path.read_bytes()
    assert b"r-90" not in data
    assert b"trans:r270" in data
    assert gf.Component.read(path).ports["o1"].orientation == 270.0
