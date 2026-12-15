"""`cutback_2x2` records both rails of its chain."""

from __future__ import annotations

import pathlib

import gdsfactory as gf
import pytest


@pytest.fixture(autouse=True)
def _fresh_store(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store"))


def test_cutback_2x2_records_both_rails() -> None:
    c = gf.components.cutback_2x2()
    netlist = c.get_netlist()
    assert len(netlist["instances"]) == 90
    assert len(netlist["ports"]) == 4
    assert len(netlist["nets"]) == 178
    pairs = [{net["p1"], net["p2"]} for net in netlist["nets"]]
    assert {"A1,o3", "B1,o4"} in pairs
    assert {"A1,o4", "B1,o3"} in pairs
    assert c.stale_circuit_nets() == []
