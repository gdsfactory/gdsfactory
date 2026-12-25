#!/usr/bin/env python3
"""Restore NumPy types and Python-installed methods in the extension stub.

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

import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "python" / "gdsfactory"
DEFAULT = PACKAGE / "_gdsf" / "__init__.pyi"

# The generated signature (with `Incomplete`) and its NumPy-typed replacement.
REWRITES = [
    (
        "    def first_invalid(self, /, values: Incomplete) -> int | None: ...",
        "    def first_invalid(self, /, values: npt.NDArray[np.float64]) -> int | None: ...",
    ),
    (
        "    def add_path(self, /, layer: tuple[int, int] | int | str | LayerValue, width: float, points: Incomplete) -> None: ...",
        "    def add_path(self, /, layer: tuple[int, int] | int | str | LayerValue, width: float, points: npt.ArrayLike) -> None: ...",
    ),
    (
        "    def add_polygon(self, /, points: Incomplete, layer: tuple[int, int] | int | str | LayerValue) -> None: ...",
        "    @overload\n"
        "    def add_polygon(self, /, points: npt.ArrayLike, layer: tuple[int, int] | int | str | LayerValue, *, holes: Sequence[npt.ArrayLike] = ()) -> None: ...\n"
        "    @overload\n"
        "    def add_polygon(self, layer: gt.LayerSpec | int, points: npt.ArrayLike, /, *, holes: Sequence[npt.ArrayLike] = ()) -> None: ...",
    ),
    (
        "    def add_rectangle(self, /, layer: tuple[int, int] | int | str | LayerValue, x0: float, y0: float, x1: float, y1: float) -> None: ...",
        "    @overload\n"
        "    def add_rectangle(self, /, layer: tuple[int, int] | int | str | LayerValue, x0: float, y0: float, x1: float, y1: float) -> None: ...\n"
        "    @overload\n"
        "    def add_rectangle(self, /, layer: gt.LayerSpec | int, x0: kdb.Box | kdb.DBox) -> None: ...",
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


def bbox_points(stub: str, module: ast.Module) -> str:
    """Expose the installed point names and instance-only setters to editors."""
    if "from .._component import BBoxPoint\n" in stub:
        return stub
    table = next(
        node.value
        for node in module.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_BBOX_POINTS"
    )
    for cls in ("Component", "Instance"):
        header = f"class {cls}:\n"
        if stub.count(header) != 1:
            raise SystemExit(f"expected exactly one {header!r} in the stub")
        methods = []
        for short, long, _, _ in ast.literal_eval(table):
            for name in (short, long):
                if name == "center":  # Native getter and setter.
                    continue
                methods.append(
                    f"    @property\n    def {name}(self) -> BBoxPoint: ...\n"
                )
                if cls == "Instance":
                    methods.append(
                        f"    @{name}.setter\n"
                        f"    def {name}(self, value: tuple[float, float]) -> None: ...\n"
                    )
        stub = stub.replace(header, header + "".join(methods))
    return "from .._component import BBoxPoint\n" + stub


def component_methods(stub: str) -> str:
    """Read the methods installed by _component.py without importing the SDK.

    Keep Rust signatures for existing methods. Only the added descriptors
    need Python signatures: maturin never sees those assignments.
    """
    module = ast.parse((PACKAGE / "_component.py").read_text(encoding="utf-8"))
    functions = {f.name: f for f in module.body if isinstance(f, ast.FunctionDef)}
    component = next(
        c
        for c in ast.parse(stub).body
        if isinstance(c, ast.ClassDef) and c.name == "Component"
    )
    existing = {f.name for f in component.body if isinstance(f, ast.FunctionDef)}
    methods = []
    for node in module.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            not isinstance(target, ast.Attribute)
            or ast.unparse(target.value) != "Component"
        ):
            continue
        if target.attr in existing:
            continue
        value = node.value
        if isinstance(value, ast.Call):
            decorator = ast.unparse(value.func)
            if decorator not in ("classmethod", "property"):
                raise ValueError(f"unexpected descriptor {decorator}")
            methods.append(f"    @{decorator}")
            value = value.args[0]
        function = functions[ast.unparse(value)]
        function.args.args[0].annotation = None
        assert function.returns is not None
        signature = f"    def {target.attr}({ast.unparse(function.args)}) -> {ast.unparse(function.returns)}: ..."
        methods.append(signature.replace("_gdsf.", ""))
    if not methods:
        return bbox_points(stub, module)
    lines = stub.splitlines(keepends=True)
    lines.insert(component.end_lineno or component.lineno, "\n".join(methods) + "\n")
    stub = (
        "import pathlib\nimport trimesh\nfrom typing import Unpack, overload\n"
        "from .. import kdb, typings as gt\n"
        "from .._component import PolygonContours, VirtualInstance, _PlotOptions\n"
        + "".join(lines)
    )
    return bbox_points(stub, module)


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
    # PyO3 emits a setter without a preceding property for this write-only field.
    setter = "    @display_name.setter\n"
    if setter in stub and "def display_name(self, /) -> Never" not in stub:
        stub = "from typing import Never\n" + stub.replace(
            setter,
            "    @property\n    def display_name(self, /) -> Never: ...\n" + setter,
        )
    return component_methods(stub)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    path.write_text(patch(path.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
