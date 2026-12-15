"""Validate and execute the SDK notebooks in notebooks/.

    just notebooks-check

Kernels run in the core SDK environment (`uv run --project . --with ipykernel
--with matplotlib`), or in `--python`. Stores, working directories and executed
copies stay in a temporary folder so running the check never modifies the repo.
`--only 'routing*'` executes a subset; every notebook is still statically
validated.
"""

import ast
import json
import os
import re
import shutil
import tempfile
from argparse import ArgumentParser
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"


def kernel_argv(python: Path | None) -> list[str]:
    """The kernel command: --python if given, else the SDK project via uv."""
    if python:
        return [
            str(python.absolute()),
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ]
    return [
        "uv",
        "run",
        "--project",
        str(ROOT),
        "--with",
        "ipykernel",
        "--with",
        "matplotlib",
        "python",
        "-m",
        "ipykernel_launcher",
        "-f",
        "{connection_file}",
    ]


def validate(path: Path, book: Any) -> None:
    """Structure, an import of `gdsfactory`, clean outputs, syntax, local links."""
    nbformat.validate(book)
    imports = set()
    for cell in book.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is None and not cell.outputs, (
                f"{path}: outputs not cleared"
            )
            tree = ast.parse(cell.source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
            compile(cell.source, str(path), "exec")
        elif cell.cell_type == "markdown":
            for target in re.findall(r"\]\(([^)]+)\)", cell.source):
                if not target.startswith(("https:", "http:", "#")):
                    assert (path.parent / target.split("#", 1)[0]).exists(), (
                        path,
                        target,
                    )
    assert "gdsfactory" in imports, f"{path}: does not import gdsfactory"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python",
        type=Path,
        help="Kernel interpreter (needs ipykernel + matplotlib); default: the SDK project via uv",
    )
    parser.add_argument(
        "--only",
        default="*",
        help="Execute matching notebook filenames; still validate all",
    )
    parser.add_argument(
        "--executed-dir",
        type=Path,
        help="Optionally retain executed copies outside source notebooks",
    )
    args = parser.parse_args()
    books = [
        (path, nbformat.read(path, as_version=4))
        for path in sorted(NOTEBOOKS.glob("*.ipynb"))
    ]
    assert books, "No notebooks"
    for path, book in books:
        validate(path, book)
    books = [(path, book) for path, book in books if fnmatchcase(path.name, args.only)]
    assert books, "No notebooks matched --only"
    if args.executed_dir:
        destination = args.executed_dir.resolve()
        assert destination != NOTEBOOKS, "Do not overwrite clean source notebooks"
        destination.mkdir(parents=True, exist_ok=True)
    failures = []
    with tempfile.TemporaryDirectory(prefix="gdsf-notebooks-") as temporary:
        base = Path(temporary)
        kernels = base / "jupyter/kernels/gdsf-notebooks"
        kernels.mkdir(parents=True)
        (kernels / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": kernel_argv(args.python),
                    "display_name": "gdsfactory10",
                    "language": "python",
                }
            )
        )
        os.environ["JUPYTER_PATH"] = str(base / "jupyter")
        for path, book in books:
            work = base / f"run-{path.stem}"
            work.mkdir(parents=True)
            # Anchor root discovery in `work` so notebooks open a disposable
            # store there rather than touching the checkout's `.gdsf`.
            (work / "pyproject.toml").write_text('[project]\nname = "notebook-run"\n')
            for asset in NOTEBOOKS.iterdir():
                if asset.is_file() and asset.suffix not in {".ipynb", ".md"}:
                    shutil.copyfile(asset, work / asset.name)
            try:
                NotebookClient(
                    book,
                    timeout=300,
                    kernel_name="gdsf-notebooks",
                    resources={"metadata": {"path": str(work)}},
                ).execute()
                images = sum(
                    1
                    for cell in book.cells
                    if cell.cell_type == "code"
                    for output in cell.outputs
                    if output.get("data", {}).get("image/png")
                )
                print(f"PASS {path.name} ({images} images)", flush=True)
            except Exception as error:
                failures.append(path.name)
                detail = getattr(error, "evalue", None) or type(error).__name__
                print(f"FAIL {path.name}: {detail}", flush=True)
            finally:
                if args.executed_dir:
                    nbformat.write(book, destination / path.name)
    assert not failures, failures
    print(f"PASS: {len(books)} notebooks executed in isolated kernels.")


if __name__ == "__main__":
    main()
