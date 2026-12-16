"""`scripts/gds_record_check.py` reports what a reader of the file would see.

The checker scans the records itself, so it is what says a written file is one
another tool takes. It named the wrong records, never reported an `XY` record's
point count, and stepped by a zero length for ever on a file padded past
`ENDLIB`.
"""

import struct
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gds_record_check.py"


def _record(record_type: int, payload: bytes) -> bytes:
    return struct.pack(">HBB", 4 + len(payload), record_type, 0) + payload


def _gds(points: int) -> bytes:
    """A library holding one boundary of `points` vertices, its closing point included."""
    ring = [(i, i) for i in range(points - 1)]
    ring.append(ring[0])
    return b"".join(
        [
            _record(0x00, struct.pack(">H", 600)),
            _record(0x01, bytes(24)),
            _record(0x02, b"lib\x00"),
            _record(0x03, bytes(16)),
            _record(0x05, bytes(24)),
            _record(0x06, b"comb\x00"),
            _record(0x08, b""),
            _record(0x0D, struct.pack(">H", 1)),
            _record(0x0E, struct.pack(">H", 0)),
            _record(0x10, b"".join(struct.pack(">ii", x, y) for x, y in ring)),
            _record(0x11, b""),
            _record(0x07, b""),
            _record(0x04, b""),
        ]
    )


def _check(tmp_path: Path, data: bytes) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "check.gds"
    path.write_bytes(data)
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_an_oversized_record_names_its_element_and_point_count(
    tmp_path: Path,
) -> None:
    """The limit is on the `XY` record, so the report names the boundary holding it."""
    result = _check(tmp_path, _gds(5000))
    assert result.returncode == 1, result.stderr
    assert "BOUNDARY" in result.stdout
    assert "(5000 points)" in result.stdout


def test_padding_past_the_end_does_not_stall_the_scan(tmp_path: Path) -> None:
    """Padding reads a length of zero; stepping by it never advances the scan."""
    result = _check(tmp_path, _gds(20) + bytes(8))
    assert result.returncode == 0, result.stdout
    assert "0 oversized record(s)" in result.stdout


def test_a_finding_before_the_padding_is_still_reported(tmp_path: Path) -> None:
    result = _check(tmp_path, _gds(5000) + bytes(64))
    assert result.returncode == 1, result.stdout
    assert "(5000 points)" in result.stdout
