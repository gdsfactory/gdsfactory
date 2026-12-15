#!/usr/bin/env python3
"""Execute the ```gdsf blocks of a guide page, exactly as the browser does.

The docs runtime (docs/javascripts/gdsf-exec.js) runs each page's `gdsf` fences
in one shared namespace. This mirrors it natively so a page can be checked
without a browser:

    uv run python scripts/docs-check-exec.py docs/guide/geometry.md

Each block is written to a real file before `exec`, so `inspect.getsource`
(which gdsfactory10's `@cell` uses) and tracebacks work. A minimal `IPython.display`
shim captures the PNGs `gdsfactory.plot` shows. Exits non-zero on the first error.
"""

from __future__ import annotations

import argparse
import ast
import os
import pathlib
import re
import shutil
import sys
import tempfile
import traceback
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"^(`{3,})gdsf[^\n]*\n(.*?)^\1\s*$", re.DOTALL | re.MULTILINE)
DATA_FILES = re.compile(r'class="gdsf-files"[^>]*data-files="([^"]+)"')


def _install_ipython_shim(captured: list) -> None:
    class _Image:
        def __init__(
            self,
            data: bytes | bytearray | memoryview | None = None,
            format: str = "png",
            **kwargs: object,
        ) -> None:
            self.data = bytes(data) if data is not None else b""
            self.format = format

    def _display(obj: object = None, *args: object, **kwargs: object) -> None:
        captured.append(obj)

    ipython = types.ModuleType("IPython")
    display = types.ModuleType("IPython.display")
    display.Image = _Image
    display.display = _display
    ipython.display = display
    ipython.get_ipython = lambda: None
    ipython.version_info = (8, 24, 0, "")
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display


def _run(source: str, filename: str, namespace: dict) -> None:
    """Run a block, evaluating a trailing expression as the notebook would."""
    tree = ast.parse(source, filename, "exec")
    body = tree.body
    if body and isinstance(body[-1], ast.Expr):
        head, last = body[:-1], body[-1]
        if head:
            exec(compile(ast.Module(head, []), filename, "exec"), namespace)
        eval(compile(ast.Expression(last.value), filename, "eval"), namespace)
    else:
        exec(compile(tree, filename, "exec"), namespace)


def _stage_page_files(text: str, workdir: pathlib.Path) -> None:
    """Copy sidecar files declared by `.gdsf-files[data-files]` into `workdir`."""
    for match in DATA_FILES.finditer(text):
        for entry in match.group(1).split(","):
            name = entry.strip()
            if not name:
                continue
            for base in (ROOT / "docs/assets/notebooks", ROOT / "notebooks"):
                src = base / name
                if src.is_file():
                    dst = workdir / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    break
            else:
                raise FileNotFoundError(
                    f"Declared notebook data file not found: {name}"
                )


def check(path: pathlib.Path, *, verbose: bool = False) -> bool:
    text = path.read_text(encoding="utf-8")
    blocks = [m.group(2) for m in BLOCK.finditer(text)]
    if not blocks:
        print(f"{path}: no ```gdsf blocks (nothing to check)")
        return True
    os.environ.setdefault("MPLBACKEND", "Agg")
    captured: list = []
    _install_ipython_shim(captured)
    # PDK lookups resolve decorated factories by module and attribute.
    page = types.ModuleType("_gdsf_page")
    sys.modules[page.__name__] = page
    namespace = vars(page)
    workdir = pathlib.Path(tempfile.gettempdir()) / "gdsf-docs-check" / path.stem
    workdir.mkdir(parents=True, exist_ok=True)
    _stage_page_files(text, workdir)
    # Blocks write files (`c.write_gds("demo.gds")`); run from the scratch dir so
    # they never land in the repository. The page's relative paths stay relative.
    previous = os.getcwd()
    os.chdir(workdir)
    try:
        for index, block in enumerate(blocks):
            filename = str(workdir / f"block_{index}.py")
            pathlib.Path(filename).write_text(block)
            try:
                _run(block, filename, namespace)
            except BaseException:
                print(
                    f"FAIL {path} block {index}:\n{traceback.format_exc()}",
                    file=sys.stderr,
                )
                return False
            if verbose:
                print(f"ok {path} block {index}")
    finally:
        os.chdir(previous)
    print(f"PASS {path} ({len(blocks)} blocks)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    return 0 if all(check(path, verbose=args.verbose) for path in args.paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
