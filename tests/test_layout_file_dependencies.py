"""Layout file reads are inputs even when a parent only asks for a measurement."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("select", [False, True])
def test_layout_dependency_invalidates_cached_parents(
    tmp_path: Path, suffix: str, select: bool
) -> None:
    (tmp_path / "measure.py").write_text(
        """
import gdsfactory as gf

calls = []

@gf.cell
def leaf(path: str, select: bool):
    calls.append("leaf")
    name = "sample" if select else None
    if path.endswith(".oas"):
        return gf.import_oas(path, cellname=name)
    return gf.import_gds(path, cellname=name)

@gf.cell
def parent(path: str, select: bool):
    calls.append("parent")
    child = leaf(path, select)
    c = gf.Component()
    c.add_rectangle((2, 0), 0, 0, child.xsize, 1)
    return c

@gf.cell
def grandparent(path: str, select: bool):
    calls.append("grandparent")
    c = gf.Component()
    c << parent(path, select)
    return c
"""
    )
    script = """
import os
import sys
from pathlib import Path
import gdsfactory as gf

gf.open_store("store")
from measure import calls, grandparent

path = Path("source." + sys.argv[1])
select = bool(int(sys.argv[2]))

def replace(width):
    c = gf.Component("sample")
    c.add_rectangle((1, 0), 0, 0, width, 1)
    c.write(path)

def check(width, expected):
    calls.clear()
    cell = grandparent(str(path), select)
    assert cell.xsize == width, (cell.xsize, width, calls)
    assert calls == expected, calls
    return cell.key

all_calls = ["grandparent", "parent", "leaf"]
if sys.argv[3] == "create":
    replace(6)
    first = check(6, all_calls)
    assert check(6, []) == first
    stat = path.stat()
    replace(9)
    assert stat.st_size == path.stat().st_size
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = check(9, all_calls)
    assert first != second
    assert check(9, []) == second
    Path("saved").write_text(str(second))
else:
    assert check(9, []) == int(Path("saved").read_text())
    replace(12)
    assert check(12, all_calls) != int(Path("saved").read_text())
    path.unlink()
    calls.clear()
    try:
        grandparent(str(path), select)
    except (RuntimeError, OSError):
        assert calls == all_calls
    else:
        raise AssertionError("missing input served a stale cached result")
"""
    for mode in ("create", "reopen"):
        subprocess.run(
            [sys.executable, "-c", script, suffix, str(int(select)), mode],
            cwd=tmp_path,
            check=True,
        )
