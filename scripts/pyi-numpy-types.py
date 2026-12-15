#!/usr/bin/env python3
"""Restore the NumPy annotations in the generated extension stub.

`maturin generate-stubs` reads PyO3's `experimental-inspect` output, which
cannot see through the `numpy` crate's `PyArrayLike2`/`PyArray2` types and
records them as `_typeshed.Incomplete`.  Those signatures should
carry their precise array types (`numpy.typing.ArrayLike` and `NDArray`),
so this post-processing step rewrites the known signatures and adds the NumPy
imports after generation.

Regenerating and checking the stub both run it (see `specs/gdsf-python.md`,
"Type stubs"), so the check still detects real drift: it only touches
signatures it recognises and fails loudly if a known one is missing.

    uv run python scripts/pyi-numpy-types.py [path]   # from the repository root
"""

import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "python" / "gdsfactory" / "_gdsf.pyi"

# The generated signature (with `Incomplete`) and its NumPy-typed replacement.
REWRITES = [
    (
        "    def add_path(self, /, layer: tuple[int, int], width: float, points: Incomplete) -> None: ...",
        "    def add_path(self, /, layer: tuple[int, int], width: float, points: npt.ArrayLike) -> None: ...",
    ),
    (
        "    def add_polygon(self, /, points: Incomplete, layer: tuple[int, int]) -> None: ...",
        "    def add_polygon(self, /, points: npt.ArrayLike, layer: tuple[int, int]) -> None: ...",
    ),
    (
        "def extrude(component: Component, cross_section: CrossSection, points: Incomplete,",
        "def extrude(component: Component, cross_section: CrossSection, points: npt.ArrayLike,",
    ),
    (
        "def simplify(points: Incomplete, tolerance: float) -> Incomplete: ...",
        "def simplify(points: npt.ArrayLike, tolerance: float) -> npt.NDArray[np.float64]: ...",
    ),
    (
        "def qr_matrix(data: str) -> Incomplete: ...",
        "def qr_matrix(data: str) -> npt.NDArray[np.bool_]: ...",
    ),
]

IMPORTS = "import numpy as np\nimport numpy.typing as npt\n"


def patch(stub: str) -> str:
    for generated, typed in REWRITES:
        if typed in stub:  # already patched
            continue
        if stub.count(generated) != 1:
            raise SystemExit(
                f"expected exactly one {generated!r} in the stub; "
                "has the Rust signature changed? Update this script."
            )
        stub = stub.replace(generated, typed)
    if "import numpy.typing as npt" not in stub:
        marker = "from typing import Any, final\n"
        if stub.count(marker) != 1:
            raise SystemExit(f"expected exactly one {marker!r} in the stub")
        stub = stub.replace(marker, marker + IMPORTS)
    return stub


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    path.write_text(patch(path.read_text()))


if __name__ == "__main__":
    main()
