"""The placement and planning layers must not call back into legacy routers."""

import ast
from pathlib import Path

import gdsfactory as gf


def test_modern_routing_imports_only_private_routing_kernels() -> None:
    package = Path(gf.__file__).parent
    routing = package / "routing"
    layers = [
        package / name
        for name in (
            "materialize.py",
            "plan.py",
            "_planning.py",
            "_materializer.py",
            "_materializer_properties.py",
            "_materializers.py",
            "_routes.py",
        )
    ]
    layers.extend(routing.glob("_[!_]*.py"))
    for path in layers:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level == 1 and path.parent == routing:
                    module = f"gdsfactory.routing.{module}".rstrip(".")
                names = [f"{module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Attribute):
                names = [
                    ast.unparse(node).replace("gf.routing.", "gdsfactory.routing.")
                ]
            else:
                continue
            for name in names:
                if name.startswith("gdsfactory.routing."):
                    assert name.startswith("gdsfactory.routing._"), (
                        path,
                        node.lineno,
                        name,
                    )
