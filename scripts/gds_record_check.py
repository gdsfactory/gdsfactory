#!/usr/bin/env python3
"""Check that a GDS file's records are ones another tool will read.

The layout is written in the core; the file is then opened by KLayout, by a
manufacturer's tools, by a DRC service. Those readers do not all agree on how much a
single record may hold: GDSII's record length is a 16-bit field, so the standard
allows 65535 bytes, but a reader that treats it as a signed 16-bit value fails on
anything above 32767. KLayout opens such a file and says so on stderr
("Record length larger than 0x8000 encountered: interpreting as unsigned"); a
stricter reader stops.

This script reads the file's records directly, without a layout library, and
reports every boundary, path, node or text whose record is too long, plus the
point count that produced it. With `--klayout` it also opens the file with the
`klayout` module and reports what that reader makes of it, so a run says both
"the bytes are portable" and "a real tool reads them".

    python3 scripts/gds_record_check.py FILE.gds [--portable 32767] [--klayout]

Exit status is 1 when a record exceeds the limit, so it can gate a build.

The record layout, per the GDSII stream format: every record is a 2-byte length,
1-byte type, 1-byte data-type, then the payload, so the length is always even and
includes the four header bytes. A `BOUNDARY` is `XY` (0x10) points followed by
`ENDEL` (0x11); each point is two 4-byte integers.

A file padded past `ENDLIB` with zero bytes reads a length of zero there; the
scan stops at that point rather than stepping by zero forever.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

# A record's type is the byte after its length; the byte after that is the
# data type, so a `BOUNDARY`'s `XY` record reads its type as 0x10.
XY = 0x10
ELEMENT_NAMES = {
    0x08: "BOUNDARY",
    0x09: "PATH",
    0x0A: "SREF",
    0x0B: "AREF",
    0x0C: "TEXT",
    0x15: "NODE",
    0x2D: "BOX",
}
# Records that can grow large on their own, named so a report says which one it
# was; anything else is reported by its type byte.
RECORD_NAMES = {
    0x10: "XY",
    0x19: "STRING",
    0x1F: "REFLIBS",
    0x20: "FONTS",
}


def scan(path: Path, portable_limit: int) -> list[tuple[int, str, int, int]]:
    """Every too-long record: `(offset, kind, bytes, points)`.

    `points` is the vertex count for an `XY` record and 0 otherwise.
    """
    data = path.read_bytes()
    found: list[tuple[int, str, int, int]] = []
    at = 0
    element = "?"
    while at + 4 <= len(data):
        length, record_type = struct.unpack(">HB", data[at : at + 3])
        if length < 4:
            # Padding past `ENDLIB`, or a record no reader has. Stepping by its
            # length would keep the scan at the same offset forever.
            break
        element = ELEMENT_NAMES.get(record_type, element)
        points = (length - 4) // 8 if record_type == XY else 0
        if length > portable_limit:
            if record_type == XY:
                kind = element or "XY"
            else:
                kind = RECORD_NAMES.get(record_type, f"0x{record_type:02X}")
            found.append((at, kind, length, points))
        at += length
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--portable",
        type=int,
        default=0x7FFF,
        help="longest record a signed-16-bit reader takes (default 32767)",
    )
    parser.add_argument(
        "--klayout", action="store_true", help="also open each file with klayout"
    )
    args = parser.parse_args()

    status = 0
    for path in args.files:
        found = scan(path, args.portable)
        print(f"{path}: {path.stat().st_size} bytes, {len(found)} oversized record(s)")
        for offset, kind, length, points in found[:10]:
            print(
                f"  at {offset}: {kind} holds {length} bytes"
                + (f" ({points} points)" if points else "")
            )
        if len(found) > 10:
            print(f"  ... and {len(found) - 10} more")
        if found:
            status = 1
        if args.klayout:
            # klayout is optional and not a dependency of the package.
            import klayout.db as kdb  # ty: ignore[import-not-found]

            layout = kdb.Layout()
            layout.read(str(path))
            print(
                f"  klayout: read {layout.cells()} cell(s), dbu {layout.dbu}"
                " (warnings, if any, are printed above by klayout itself)"
            )
    return status


if __name__ == "__main__":
    sys.exit(main())
