"""Regenerate the OASIS reader fixtures with KLayout (`pip install klayout`).

- `<name>.klayout.oas`: KLayout's OASIS writer output for three vendored
  gdsfactory test-data GDS files (default options: CBLOCK compression,
  repetition detection, name tables) and, for `array`, strict mode (tables
  with offsets in the END record and S_GDS_PROPERTY/S_CELL_OFFSET standard
  properties). The Rust test compares them with the GDS sources.
- `shapes.oas`: hand-encoded records KLayout's writer never emits (all 26
  compact trapezoid types, trapezoids in both orientations, a circle, all
  point-list types, irregular repetitions and relative coordinates), with
  `shapes.json`: KLayout's reading of it (cell, layer, datatype, shape
  string), the reference for the Rust reader.
"""

import json
import pathlib
from pathlib import Path
from typing import Any

import klayout.db as db

HERE = Path(__file__).parent
GDS = HERE / "../../../../../vendor/gdsfactory-test-data/gds"


def u(v: int) -> bytes:
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def s(v: int) -> bytes:
    return u((abs(v) << 1) | (1 if v < 0 else 0))


def string(x: str) -> bytes:
    x = x.encode()
    return u(len(x)) + x


def g(dx: int, dy: int) -> bytes:
    """g-delta, second form."""
    return u((abs(dx) << 2) | ((1 if dx < 0 else 0) << 1) | 1) + s(dy)


def shapes() -> bytes:
    data = b"%SEMI-OASIS\r\n" + b"\x01" + string("1.0") + u(0) + u(1000) + u(0)
    data += b"\x00" * 12
    # Name tables with explicit and implicit reference numbers.
    data += b"\x04" + string("CHILD") + u(0)  # cell name 0
    data += b"\x04" + string("TOP") + u(7)  # cell name 7
    data += b"\x05" + string("label")  # text string 0
    data += b"\x0e" + string("CHILD")
    data += b"\x14" + bytes([0b0111_1011]) + u(1) + u(0) + u(4) + u(2) + s(0) + s(0)
    data += b"\x0d" + u(7)
    for t in range(26):
        w, h = (30, 10) if t < 8 else (10, 30)
        if t in (16, 17, 18, 19, 25, 22, 23):
            w, h = 10, 0
        if t in (20, 21):
            w, h = 0, 10
        info = 0b1000_1011 | (0x40 if w else 0) | (0x20 if h else 0)
        data += b"\x1a" + bytes([info]) + u(10) + u(t) + u(t)
        data += (u(w) if w else b"") + (u(h) if h else b"")
        data += s(100 * t) + s(0)
    for o in (0, 1):
        for i, (a, b) in enumerate([(3, 0), (-3, 0), (0, 3), (0, -3), (2, -4)]):
            data += b"\x17" + bytes([(o << 7) | 0b0111_1011]) + u(20 + o) + u(i)
            data += u(30) + u(20) + s(a) + s(b) + s(100 * i) + s(0)
        data += b"\x18" + bytes([(o << 7) | 0b0111_1011]) + u(22 + o) + u(0)
        data += u(30) + u(20) + s(5) + s(500) + s(0)
        data += b"\x19" + bytes([(o << 7) | 0b0111_1011]) + u(24 + o) + u(0)
        data += u(30) + u(20) + s(5) + s(600) + s(0)
    data += b"\x1b" + bytes([0b0011_1011]) + u(30) + u(0) + u(50) + s(0) + s(1000)
    # Point lists 0-5 (polygon and path).
    lists = {
        0: u(0) + u(4) + s(10) + s(5) + s(-4) + s(3),
        1: u(1) + u(2) + s(10) + s(6),
        2: u(2) + u(3) + u((10 << 2) | 0) + u((5 << 2) | 1) + u((10 << 2) | 2),
        3: u(3) + u(3) + u((10 << 3) | 0) + u((5 << 3) | 4) + u((7 << 3) | 2),
        4: u(4) + u(3) + g(10, 0) + g(-3, 8) + u((4 << 4) | (6 << 1)),
        5: u(5) + u(3) + g(10, 0) + g(-10, 5) + g(-5, -2),
    }
    for kind, points in lists.items():
        data += b"\x15" + bytes([0b0011_1011]) + u(40) + u(kind) + points
        data += s(100 * kind) + s(2000)
        data += b"\x16" + bytes([0b1111_1011]) + u(41) + u(kind) + u(2)
        data += u(0b1101) + s(3) + points + s(100 * kind) + s(3000)
    # Relative coordinates and modal reuse.
    data += b"\x10"
    data += b"\x14" + bytes([0b0111_1011]) + u(50) + u(0) + u(5) + u(5) + s(0) + s(4000)
    data += b"\x14" + bytes([0b0001_0000]) + s(10)
    data += b"\x14" + bytes([0b1101_1000]) + u(7) + s(10) + s(10)
    data += b"\x0f"
    # Repetitions: regular placements, irregular placements and geometry.
    reps = [
        u(1) + u(1) + u(0) + u(20) + u(30),
        u(2) + u(2) + u(15),
        u(3) + u(1) + u(12),
        u(4) + u(1) + u(5) + u(7),
        u(5) + u(1) + u(3) + u(2) + u(4),
        u(6) + u(1) + u(9) + u(4),
        u(7) + u(2) + u(2) + u(3) + u(1) + u(5),
        u(8) + u(0) + u(1) + g(10, 3) + g(-2, 20),
        u(9) + u(1) + g(7, 7),
        u(10) + u(1) + g(5, 1) + g(-3, 4),
        u(11) + u(1) + u(5) + g(1, 1) + g(2, -1),
    ]
    for i, rep in enumerate(reps):
        data += b"\x11" + bytes([0b1011_1000]) + string("CHILD") + s(1000 * i) + s(5000)
        data += rep
        data += b"\x14" + bytes([0b0111_1111]) + u(60) + u(i) + u(2) + u(2)
        data += s(1000 * i) + s(6000) + rep
    data += (
        b"\x11" + bytes([0b0011_1000]) + s(0) + s(7000) + u(0)
    )  # modal cell, repetition
    data += (
        b"\x12"
        + bytes([0b1011_0111])
        + string("CHILD")
        + u(7)
        + bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40])
        + u(0)
        + u(45)
        + s(0)
        + s(8000)
    )
    data += b"\x13" + bytes([0b0111_1011]) + u(0) + u(70) + u(1) + s(5) + s(9000)
    data += (
        b"\x13" + bytes([0b0101_1111]) + string("hi") + u(70) + u(2) + s(5) + s(9100)
    )
    data += u(9) + u(0) + g(0, 50)  # repetition type 9 on the text
    data += b"\x02" + u(252) + b"\x00" * 252 + u(0)
    return data


def dump(path: str | pathlib.Path) -> Any:
    layout = db.Layout()
    layout.read(str(path))
    rows = []
    for cell in layout.each_cell():
        for index in layout.layer_indexes():
            info = layout.get_info(index)
            for shape in cell.shapes(index).each():
                if shape.is_box() or shape.is_polygon() or shape.is_simple_polygon():
                    text = shape.polygon.to_s()
                else:
                    text = shape.to_s()
                rows.append([cell.name, info.layer, info.datatype, text])
        for inst in cell.each_inst():
            rows.append(
                [cell.name, -1, -1, f"{inst.cell.name} {inst.cell_inst.to_s()}"]
            )
    return sorted(rows)


def main() -> None:
    for name in ("array", "mzi", "ge_detector_straight_si_contacts"):
        layout = db.Layout()
        layout.read(str(GDS / f"{name}.gds"))
        layout.write(str(HERE / f"{name}.klayout.oas"))
    options = db.SaveLayoutOptions()
    options.format = "OASIS"
    options.oasis_strict_mode = True
    options.oasis_write_std_properties = 2
    layout = db.Layout()
    layout.read(str(GDS / "array.gds"))
    layout.write(str(HERE / "array.strict.klayout.oas"), options)
    (HERE / "shapes.oas").write_bytes(shapes())
    (HERE / "shapes.json").write_text(json.dumps(dump(HERE / "shapes.oas"), indent=0))


if __name__ == "__main__":
    main()
