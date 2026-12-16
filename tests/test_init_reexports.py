"""Every `__init__.py` is re-exports only.

An `__init__.py` holds imports, `__all__`, the PEP 562 `__getattr__`/`__dir__`
(and the literal tables a lazy `__getattr__` reads), and the `removed(...)`
records of the names it no longer binds. The private machinery modules import
downward only, never through the root package. Runs under `just python-test`.

"""

import ast
import pathlib
import subprocess
import sys

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "python" / "gdsfactory"

MACHINERY = [
    "_fingerprints",
    "_session",
    "_params",
    "_resolve",
    "_cell",
    "_xsection",
    "_materializer",
    "_routes",
    "_realize",
    "_write",
    "_show",
    "_circuit",
    "_component",
]


def _allowed(node: ast.stmt) -> bool:
    if isinstance(node, ast.If) and not node.orelse:
        # Lazy exports may be imported or declared only for type checkers.
        if ast.unparse(node.test) == "TYPE_CHECKING":
            return all(
                _allowed(item)
                or (isinstance(item, ast.AnnAssign) and item.value is None)
                or (isinstance(item, ast.Assign) and isinstance(item.value, ast.Name))
                for item in node.body
            )
        if ast.unparse(node.test) == "not TYPE_CHECKING":
            return all(_allowed(item) for item in node.body)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return True  # a docstring
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return ast.unparse(node.value.func) == "removed"
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name in ("__getattr__", "__dir__")
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "__all__":
            return True
        # The literal tables a lazy `__getattr__` reads.
        return (
            isinstance(target, ast.Name)
            and target.id.startswith("_")
            and isinstance(
                node.value, (ast.Dict, ast.Tuple, ast.List, ast.Set, ast.DictComp)
            )
        )
    return False


def test_public_exports_resolve() -> None:
    # Importing every submodule binds names on its parent (e.g. gdsfactory.kcl
    # shadows gf.kcl). Do not leak those bindings into unrelated tests.
    subprocess.run([sys.executable, __file__], check=True)


def _check_exports() -> None:
    from importlib import import_module

    from gdsfactory._removed import lookup

    for source in sorted(PACKAGE.rglob("*.py")):
        if source.stem.startswith("_") and source.stem != "__init__":
            continue
        path = ".".join(source.relative_to(PACKAGE.parent).with_suffix("").parts)
        path = path.removesuffix(".__init__")
        module = import_module(path)
        assert len(module.__all__) == len(set(module.__all__))
        for name in module.__all__:
            assert lookup(path, name) is None
            getattr(module, name)


def test_every_init_is_re_exports_only() -> None:
    offenders = []
    for init in sorted(PACKAGE.rglob("__init__.py")):
        for node in ast.parse(init.read_text()).body:
            if not _allowed(node):
                offenders.append(f"{init.relative_to(PACKAGE)}:{node.lineno}")
    assert offenders == []


def test_the_machinery_imports_downward_only() -> None:
    # `_gdsf` is the compiled extension, not a `.py` file.
    submodules = (
        {"_gdsf"}
        | {path.stem for path in PACKAGE.glob("*.py")}
        | {path.name for path in PACKAGE.iterdir() if (path / "__init__.py").exists()}
    )
    order = {name: index for index, name in enumerate(MACHINERY)}
    offenders = []
    for name in MACHINERY:
        tree = ast.parse((PACKAGE / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name == "gdsfactory" for alias in node.names
            ):
                offenders.append(f"{name}: import gdsfactory")
            if isinstance(node, ast.ImportFrom) and node.module == "gdsfactory":
                for alias in node.names:
                    if alias.name not in submodules:
                        offenders.append(f"{name}: from gdsfactory import {alias.name}")
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "gdsfactory._"
            ):
                other = node.module.split(".")[1]
                if other in order and order[other] >= order[name]:
                    offenders.append(f"{name} imports {other}, which is not below it")
    assert offenders == []


if __name__ == "__main__":
    _check_exports()
