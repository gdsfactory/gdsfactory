"""Manifest cell centres and placed port dimensions share one unit (#4951)."""

import csv
import json
from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory.labels.write_test_manifest import write_test_manifest


def _rows(c: gf.Component, path: Path) -> list[dict[str, str]]:
    write_test_manifest(c, path, parameters=("length",), warn_if_missing=False)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("dbu", [0.001, 0.0005])
def test_manifest_ports_in_microns(tmp_path: Path, dbu: float) -> None:
    with gf.build(tech=gf.gpdk.TECH.copy(dbu=dbu)):
        c = gf.Component()
        child = gf.c.straight(length=7, width=0.8)
        c.add_ref(child, name="rotated", x=13, y=-4, angle=90, reflection=True)
        c.add_ref(child, x=25, y=7, angle=180)
        rows = _rows(c, tmp_path / "manifest.csv")

    assert len(rows) == 2
    by_center = {(float(r["x"]), float(r["y"])): r for r in rows}
    for xy, end, angle in [((13, -0.5), [13, 3], 90), ((21.5, 7), [18, 7], 180)]:
        row = by_center[xy]
        assert float(row["length"]) == 7
        ports = json.loads(row["ports"])
        assert set(ports) == {"o1", "o2"}
        assert ports["o2"]["center"] == end
        assert ports["o2"]["width"] == pytest.approx(0.8)
        assert ports["o2"]["orientation"] == angle
        assert ports["o2"]["port_type"] == "optical"


def test_manifest_uses_the_reflected_port_pose(tmp_path: Path) -> None:
    c = gf.Component()
    c.add_ref(gf.c.bend_circular(radius=10), x=50, y=60, reflection=True)
    (row,) = _rows(c, tmp_path / "mirror.csv")
    port = json.loads(row["ports"])["o2"]
    assert port["center"] == pytest.approx([60, 50])
    assert port["orientation"] == 270


def test_manifest_array_keeps_each_element(tmp_path: Path) -> None:
    c = gf.Component()
    c.add_ref(
        gf.c.straight(length=7),
        name="array",
        angle=90,
        columns=3,
        rows=2,
        column_pitch=20,
        row_pitch=30,
    )
    (row,) = _rows(c, tmp_path / "array.csv")
    ports = json.loads(row["ports"])
    assert len(ports) == 12
    for column in range(3):
        for index in range(2):
            key = f"o2_{index + 1}_{column + 1}"
            assert ports[key]["name"] == key
            assert ports[key]["center"] == [-30 * index, 7 + 20 * column]


def test_manifest_portless_reference(tmp_path: Path) -> None:
    c = gf.Component()
    c << gf.c.rectangle(port_type=None)
    (row,) = _rows(c, tmp_path / "none.csv")
    assert json.loads(row["ports"]) == {}
