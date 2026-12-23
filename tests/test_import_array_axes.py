"""An imported array keeps every copy, along whichever axes the file steps it."""

from __future__ import annotations

import struct
from pathlib import Path

import gdsfactory as gf
import pytest

LAYER = (1, 0)


def _record(kind: int, data: bytes = b"") -> bytes:
    return struct.pack(">HH", 4 + len(data), kind) + data


def _name(text: str) -> bytes:
    return text.encode() + b"\0" * (len(text) % 2)


def _array_file(column: tuple[int, int], row: tuple[int, int]) -> bytes:
    """A 3 by 4 array of 1 um squares, each turned by 90 degrees."""
    corners = (0, 0, 3 * column[0], 3 * column[1], 4 * row[0], 4 * row[1])
    square = (0, 0, 1000, 0, 1000, 1000, 0, 1000, 0, 0)
    dates = bytes(24)
    return b"".join(
        [
            _record(0x0002, struct.pack(">h", 600)),
            _record(0x0102, dates),
            _record(0x0206, _name("LIB")),
            # 0.001 and 1e-9 as GDSII reals
            _record(0x0305, bytes.fromhex("3e4189374bc6a7f03944b82fa09b5a54")),
            _record(0x0502, dates),
            _record(0x0606, _name("UNIT")),
            _record(0x0800),
            _record(0x0D02, struct.pack(">h", LAYER[0])),
            _record(0x0E02, struct.pack(">h", LAYER[1])),
            _record(0x1003, struct.pack(">10i", *square)),
            _record(0x1100),
            _record(0x0700),
            _record(0x0502, dates),
            _record(0x0606, _name("TOP")),
            _record(0x0B00),
            _record(0x1206, _name("UNIT")),
            _record(0x1A01, bytes(2)),
            # 90.0 as a GDSII real
            _record(0x1C05, bytes.fromhex("425a000000000000")),
            _record(0x1302, struct.pack(">hh", 3, 4)),
            _record(0x1003, struct.pack(">6i", *corners)),
            _record(0x1100),
            _record(0x0700),
            _record(0x0400),
        ]
    )


@pytest.mark.parametrize(
    ("column", "row"),
    [
        ((0, 5000), (10000, 0)),
        ((5000, 0), (0, 10000)),
        ((5000, 1000), (0, 10000)),
    ],
)
@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_imported_array_keeps_every_copy(
    tmp_path: Path, column: tuple[int, int], row: tuple[int, int], suffix: str
) -> None:
    source = tmp_path / "source.gds"
    source.write_bytes(_array_file(column, row))
    expected = sorted(
        (i * column[0] + j * row[0] - 1000, i * column[1] + j * row[1])
        for i in range(3)
        for j in range(4)
    )
    imported = gf.import_gds(source)
    again = tmp_path / f"again.{suffix}"
    imported.write(str(again), with_metadata=False)
    for component in (imported, gf.import_gds(again)):
        corners = sorted(
            tuple(round(1000 * min(axis)) for axis in zip(*polygon, strict=True))
            for polygon in component.get_polygons()[LAYER]
        )
        assert corners == expected
