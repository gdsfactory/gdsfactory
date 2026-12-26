from __future__ import annotations

import csv
from pathlib import Path

import gdsfactory as gf
from gdsfactory.gpdk.layer_map import LAYER


def test_write_labels() -> None:
    """Write labels to a CSV file."""
    c = gf.c.straight()
    c = gf.add_pins.add_pins_siepic_container(c)

    gdspath = c.write_gds()
    labels = list(
        gf.labels.find_labels(gdspath, layer_label=LAYER.PORT, prefixes=["o"])
    )
    gf.labels.write_labels(gdspath, layer_label=LAYER.PORT, prefixes=["o"])
    assert len(labels) == 2


def test_write_labels_places_the_labels_of_referenced_cells(tmp_path: Path) -> None:
    """Each placement of a cell gives its label, in the top cell's frame."""
    dut = gf.Component("labels_dut")
    dut.add_polygon([(0, 0), (10, 0), (10, 5), (0, 5)], layer=(1, 0))
    dut.add_label(text="opt-dut", position=(1, 2), layer=(66, 0))

    # Two levels deep, and an array that is itself rotated.
    block = gf.Component("labels_block")
    array = block.add_ref(dut, columns=2, rows=1, column_pitch=20)
    array.rotate(90)

    top = gf.Component("labels_top")
    top.add_label(text="opt-top", position=(7, 7), layer=(66, 0))
    (top << dut).move((100, 50))
    (top << dut).mirror_x()
    (top << block).move((500, 0))
    gdspath = top.write_gds(tmp_path / "labels.gds")

    csvpath = gf.labels.write_labels(gdspath, layer_label=(66, 0))
    with open(csvpath, newline="", encoding="utf-8") as handle:
        rows = [
            (row["text"], float(row["x"]), float(row["y"]))
            for row in csv.DictReader(handle)
        ]

    assert sorted(rows) == [
        ("opt-dut", -1.0, 2.0),
        ("opt-dut", 101.0, 52.0),
        ("opt-dut", 498.0, 1.0),
        ("opt-dut", 498.0, 21.0),
        ("opt-top", 7.0, 7.0),
    ]
