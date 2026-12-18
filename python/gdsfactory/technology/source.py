"""A project's tech, written back as the source that declares it.

A host application reads a project's tech from its Python declaration; an edit is an edit of
that declaration. This module is the one place that turns a value back into
Python: `literal` renders a structure as the call that builds it, `write`
replaces the binding that holds it — touching nothing else in the module — and
reports what it replaced, so a save that loses an indirection says so instead of
doing it silently.

Text in, text out: the caller reads the file and writes it back.

"""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import re
from typing import TypedDict

__all__ = ["binding_line", "literal", "origin_of", "write"]

#: The module each declaration class is imported from, so a module the
#: declaration lands in new gets the imports it needs.
MODULES = {
    "LayerStack": "gdsfactory.technology.layer_stack",
    "LayerLevel": "gdsfactory.technology.layer_stack",
    "LogicalLayer": "gdsfactory.technology.layer_stack",
    "DerivedLayer": "gdsfactory.technology.layer_stack",
    "LayerViews": "gdsfactory.technology.layer_views",
    "LayerView": "gdsfactory.technology.layer_views",
    "HatchPattern": "gdsfactory.technology.layer_views",
    "LineStyle": "gdsfactory.technology.layer_views",
    "LayerMap": "gdsfactory.technology.layer_map",
    "MaterialLibrary": "gdsfactory.technology.materials",
    "LibraryMaterial": "gdsfactory.technology.materials",
}


def _call(name: str, arguments: list[tuple[str, object]], indent: int) -> str:
    """`Name(...)`, inline while that stays readable, else one argument a line.

    A wrapper like `LogicalLayer(layer=(1, 0))` reads as a hand-written
    declaration does when it fits on one line; a level's dozen fields do not.
    """
    if not arguments:
        return f"{name}()"
    inline = ", ".join(f"{key}={literal(value)}" for key, value in arguments)
    if "\n" not in inline and indent + len(name) + len(inline) + 2 <= 88:
        return f"{name}({inline})"
    inner = " " * (indent + 4)
    lines = [f"{inner}{key}={literal(value, indent + 4)}," for key, value in arguments]
    return f"{name}(\n" + "".join(line + "\n" for line in lines) + " " * indent + ")"


def literal(value: object, indent: int = 0) -> str:
    """`value` as Python source, the way a project would declare it.

    A dataclass becomes the call that builds it, with the fields that are not at
    their default — and its own `name`, which a stack level carries because a
    level is keyed by it. A colour is written as its hex string, which is what a
    hand-written declaration says.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if hasattr(value, "as_hex") and callable(value.as_hex):  # a `Color`
        return repr(value.as_hex())
    if isinstance(value, tuple):  # a layer pair, or a `_LayerValue`
        # A layer spec that carries a **name** is written as that name: the map is where it is defined, and flattening it to the pair
        # it means today would take the name out of the declaration. Only a pair
        # carries one - a level and a view have a `name` of their own, which is
        # not a layer's.
        #
        named = getattr(value, "name", None)
        if isinstance(named, str) and named:
            return repr(named)
        return "(" + ", ".join(literal(item, indent) for item in value) + ")"
    if isinstance(value, list):
        if not value:
            return "[]"
        if all(
            isinstance(item, (bool, int, float, str)) or item is None for item in value
        ):
            return "[" + ", ".join(literal(item, indent) for item in value) + "]"
        inner = " " * (indent + 4)
        return (
            "[\n"
            + "".join(f"{inner}{literal(item, indent + 4)},\n" for item in value)
            + " " * indent
            + "]"
        )
    if isinstance(value, dict):
        if not value:
            return "{}"
        inner = " " * (indent + 4)
        return (
            "{\n"
            + "".join(
                f"{inner}{key!r}: {literal(item, indent + 4)},\n"
                for key, item in value.items()
            )
            + " " * indent
            + "}"
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        defaults = {}
        for field in dataclasses.fields(value):
            default = field.default
            if default is dataclasses.MISSING:
                default = field.default_factory  # type: ignore[misc]
            defaults[field.name] = default
        arguments = []
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            default = defaults[field.name]
            if callable(default):
                default = default()
            if item == default:
                continue
            arguments.append((field.name, item))
        return _call(type(value).__name__, arguments, indent)
    # Not a dataclass but with an opinion about its own source: a `LayerMap` is
    # built from keyword pairs rather than fields, so it renders its own call.
    if hasattr(value, "to_source") and callable(value.to_source):
        source = value.to_source()
        if not isinstance(source, str):
            raise TypeError("to_source must return Python source text")
        return source
    return repr(value)


def _starts(source: str) -> list[int]:
    """The byte offset each line starts at, so a span can be spliced in bytes."""
    out, at = [0], 0
    for line in source.splitlines(keepends=True):
        at += len(line.encode())
        out.append(at)
    return out


def _span(node: ast.AST, starts: list[int]) -> tuple[int, int]:
    return (
        starts[node.lineno - 1] + node.col_offset,
        starts[node.end_lineno - 1] + node.end_col_offset,
    )


def _bound_names(tree: ast.Module) -> set[str]:
    """The names a module binds at its top level, imports included."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names |= {
                    part.id for part in ast.walk(target) if isinstance(part, ast.Name)
                }
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            names |= {
                (alias.asname or alias.name).split(".")[0] for alias in node.names
            }
        elif isinstance(node, ast.ImportFrom):
            names |= {alias.asname or alias.name for alias in node.names}
    return names


def _aliases(tree: ast.Module) -> dict[str, str]:
    """The module's own name for each name it imports from a declaration module."""
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "") in set(
            MODULES.values()
        ):
            for alias in node.names:
                out.setdefault(alias.name, alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.setdefault(alias.name.split(".")[0], alias.asname or alias.name)
    return {name: own for name, own in out.items() if name in MODULES}


def _loaded_names(expression: str) -> set[str]:
    """The names `expression` reads, so a call's callee is not a loss."""
    tree = ast.parse(expression, mode="eval")
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _module_names(source: str) -> set[str]:
    """The names `source` reads at module level, a class body included.

    A class-form declaration is not an expression, so it is read as a
    module when the write reports what the replaced declaration leaned on.

    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def binding_line(path: str | pathlib.Path, name: str) -> int:
    """The 1-based line the module at `path` binds `name` at, or 0.

    An editor places the caret on the line a browser entry's source opens at, so
    the line is the `Assign`/`AnnAssign` that makes the binding, not the top of
    the file. A `ClassDef` binds the name too —
    gdsfactory9's `class LAYER(LayerMap):` is a layer-map declaration.

    """
    file = pathlib.Path(path)
    if not name or file.suffix != ".py" or not file.exists():
        return 0
    try:
        tree = ast.parse(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return 0
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node.lineno
        targets = node.targets if isinstance(node, ast.Assign) else []
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            return node.lineno
    return 0


def origin_of(path: str | pathlib.Path, names: tuple[str, ...]) -> str | None:
    """The module the file at `path` imports one of `names` from, or `None`.

    A file that only re-exports a structure points at the module that defines
    it, so a reader is sent there rather than to the shim.

    """
    file = pathlib.Path(path)
    if file.suffix != ".py" or not file.exists():
        return None
    try:
        tree = ast.parse(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            if any(alias.name == "*" or alias.name in names for alias in node.names):
                return node.module
    return None


def assigns(path: str | pathlib.Path, name: str) -> bool:
    """Whether the module at `path` binds `name` at its top level itself.

    False for a name the module only imported: a re-export is answered where the
    declaration is made, so a write goes there, not here. A
    `ClassDef` binds the name itself.

    """
    file = pathlib.Path(path)
    # A compiled module (`__file__` a `.so`) has no source to parse; it declares
    # nothing here, so a caller looks where the binding really is rather than
    # raising (a `UnicodeDecodeError` from the binary).
    if file.suffix != ".py" or not file.exists():
        return False
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(part, ast.Name) and part.id == name for part in node.targets
        ):
            return True
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
        ):
            return True
    return False


class _WriteResult(TypedDict):
    file: str
    name: str
    replaced: str | None
    computed: list[str]
    added_imports: list[str]


def technology_binding(path: str | pathlib.Path, field: str) -> str | None:
    """Return the local assignment supplying a field of the selected TECH.

    This is an editing query, not discovery. Computed technology values and
    re-exports need not have an independently writable field.
    """
    file = pathlib.Path(path)
    if not file.is_file():
        return None
    for node in reversed(ast.parse(file.read_text(encoding="utf-8")).body):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "TECH" for t in targets):
            continue
        if isinstance(node.value, ast.Call):
            for arg in node.value.keywords:
                if arg.arg == field and isinstance(arg.value, ast.Name):
                    return arg.value.id if assigns(file, arg.value.id) else None
            func = node.value.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "copy"
                and isinstance(func.value, ast.Name)
                and func.value.id == "TECH"
            ):
                continue
        break
    return None


def write(
    path: str | pathlib.Path,
    name: str,
    value: object,
    *,
    technology_field: str | None = None,
) -> _WriteResult:
    """Bind `name` to `value` in the module at `path`, and report what changed.

    The binding's own statement is rewritten when the module has one — only its
    value, so the rest of the file is untouched — and otherwise the declaration
    is appended after the module's last import. The imports it needs are added
    there too, under the names the module already binds.

    The report names the file, the binding, the source that was replaced and the
    names that expression read: a declaration that was *computed* becomes the
    literals it held, and that is exactly what the caller has to say out loud.
    """
    file = pathlib.Path(path)
    source = file.read_text(encoding="utf-8") if file.exists() else ""
    expression = literal(value)
    tree = ast.parse(source) if source.strip() else ast.parse("")
    starts = _starts(source)
    bound = _bound_names(tree)
    # The module's own name for each class it already imports: a declaration is
    # written in the module's terms, so `LayerStack as LS` is written `LS` rather than importing a second spelling.
    #
    aliases = _aliases(tree)
    for used, own in aliases.items():
        if used != own and re.search(rf"\b{used}\b", expression):
            expression = re.sub(rf"\b{used}\b", own, expression)

    missing = sorted(
        {
            used
            for used in _loaded_names(expression)
            if used in MODULES and used not in aliases
        }
        - bound
    )
    added = []
    for used in missing:
        module = MODULES[used]
        line = f"from {module} import {used}"
        if line not in added:
            added.append(line)

    replaced: str | None = None
    computed: list[str] = []
    start = end = None
    # A `ClassDef` binds the name to a class body rather than a value; the write
    # replaces the whole statement with the value form.
    #
    whole = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            start, end = _span(node, starts)
            replaced = source.encode()[start:end].decode().strip()
            computed = sorted(
                used for used in _module_names(replaced) if used not in MODULES
            )
            whole = True
            break
        target = None
        if isinstance(node, ast.Assign):
            if any(
                isinstance(part, ast.Name) and part.id == name for part in node.targets
            ):
                target = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                target = node.value
        if target is None:
            continue
        start, end = _span(target, starts)
        replaced = source.encode()[start:end].decode().strip()
        # What the declaration leaned on: the names this module's declaration
        # classes provide are the declaration's own shape, and anything else is
        # an indirection the write replaces with the literals it held.
        computed = sorted(
            used for used in _loaded_names(replaced) if used not in MODULES
        )
        break

    raw = source.encode()
    if start is None:
        # No statement binds the name yet: put the declaration after the last
        # import, so the module reads in the order it did.
        head, tail = _after_imports(tree, starts, source)
        additions = "".join(line + "\n" for line in added)
        separator = "\n" if head.strip() and not head.endswith("\n\n") else ""
        text = f"{head}{additions}{separator}{name} = {expression}\n{tail}"
    else:
        # A class body has no value expression of its own: replace the whole
        # statement with the value form, so the result parses on its own.
        replacement = f"{name} = {expression}" if whole else expression
        text = raw[:start].decode() + replacement + raw[end:].decode()
        if added:
            # A later import (often the base TECH) may follow the edited
            # assignment. Insert before use, at an unchanged line boundary;
            # offsets after the replacement no longer refer to the same bytes.
            at = starts[node.lineno - 1]
            spliced = text.encode()
            text = (
                spliced[:at].decode()
                + "".join(line + "\n" for line in added)
                + spliced[at:].decode()
            )

    if (
        technology_field is not None
        and technology_binding(file, technology_field) != name
    ):
        # A new field must be consumed, not just placed beside the process.
        # Keep arbitrary construction code intact and derive a new value.
        if not technology_field.isidentifier() or not name.isidentifier():
            raise ValueError("invalid technology field or binding")
        if name in bound:
            raise ValueError(f"{name} already has a different use in {file}")
        if "TECH" not in bound:
            text += "\nfrom gdsfactory.gpdk.tech import TECH as _BASE_TECH\n"
            base = "_BASE_TECH"
        else:
            base = "TECH"
        text += f"\nTECH = {base}.copy({technology_field}={name})\n"
    ast.parse(text)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return {
        # A `/`-separated path, as the SDK's other relative paths are: a
        # Windows `str(path)` would report backslashes.
        "file": file.as_posix(),
        "name": name,
        "replaced": replaced,
        "computed": computed,
        "added_imports": added,
    }


def _after_imports(tree: ast.Module, starts: list[int], source: str) -> tuple[str, str]:
    """The module split after its last top-level import, comments included."""
    at = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = _span(node, starts)[1]
            newline = source.encode().find(b"\n", end)
            at = len(source.encode()) if newline < 0 else newline + 1
    raw = source.encode()
    return raw[:at].decode(), raw[at:].decode()
