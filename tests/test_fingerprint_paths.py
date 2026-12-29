"""Source lookups across different spellings of a module path."""

import sys
from types import ModuleType

import pytest
from gdsfactory import _fingerprints as fp


def test_live_runs_prefer_the_exact_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fp, "_executed", {})
    monkeypatch.setattr(fp, "_executed_paths", {})
    monkeypatch.setattr(fp, "_path_key", str.casefold)
    for name, path, digest in [("first", "Cells.py", 1), ("second", "cells.py", 2)]:
        module = ModuleType(name)
        module.__file__ = path
        monkeypatch.setitem(sys.modules, name, module)
        fp._record_run(path, name, digest)

    assert fp._live_runs("cells.py") == (2,)
    assert fp._live_runs("CELLS.PY") == (1,)
    fp._record_run("Cells.py", "first", 3)
    assert fp._live_runs("CELLS.PY") == (3,)
    monkeypatch.delitem(sys.modules, "first")
    assert fp._live_runs("CELLS.PY") == ()
