"""Give each pytest-xdist worker its own gdsfactory10 store.

The suite runs under pytest-xdist (`pytest -n <workers>`). The gdsfactory10 store
admits one writer at a time across processes, so a store shared by the workers
makes the parallel run race:
a worker's concurrent registration or clear becomes visible to another and a
cross-section can read back as unknown. Each worker opens a temporary store of
its own. `PYTEST_XDIST_WORKER` names the worker and is **absent** for a
single-process run, which keeps the default store.

"""

import os
import pathlib
import tempfile
from collections.abc import Iterator
from typing import Any

import gdsfactory as gf
import pytest
from hypothesis import settings

# gdsfactory10's first build (opening the store, scanning the project) can take longer
# than hypothesis's 200 ms deadline while a later build is sub-millisecond.
settings.register_profile("default", max_examples=200, deadline=None)
settings.load_profile("default")

_TESTS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_DIR = _TESTS_DIR.parent

_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _WORKER:
    gf.open_store(
        os.path.join(tempfile.mkdtemp(prefix=f"gdsf-sdk-{_WORKER}-"), "store.gdsf")
    )


@pytest.fixture(autouse=True)
def _restore_store() -> Iterator[Any]:
    """Restore the active store when a test opens a temporary or project store.

    Tests that call `gf.open_store(...)` inside a temporary directory with a
    `pyproject.toml` otherwise leave `_PROJECT_ROOT`, the declared grid, and
    the `write_gds` project prefix pointing at that fixture for later tests in
    the same worker process.
    """
    from gdsfactory import _gdsf, _session

    prev_session = _gdsf.current_session()
    prev_store_path = _session._STORE_PATH
    prev_project_root = _session._PROJECT_ROOT
    prev_pinned = _session._PINNED_STORE
    prev_library = _session._ACTIVE_LIBRARY
    yield
    changed = (
        _session._PINNED_STORE != prev_pinned
        or _session._PROJECT_ROOT != prev_project_root
        or _session._ACTIVE_LIBRARY != prev_library
        or (prev_session is not None and _gdsf.current_session() is not prev_session)
    )
    if changed:
        _session._flush()
        _session._STORE_PATH = prev_store_path
        _session._PROJECT_ROOT = prev_project_root
        _session._PINNED_STORE = prev_pinned
        _session._ACTIVE_LIBRARY = prev_library
        _session._install_declared_dbu(prev_project_root)
        if prev_session is not None:
            _gdsf.set_current_session(prev_session, prev_project_root)
        else:
            _gdsf.open_pooled_session(
                _session._store_path(), prev_project_root, replace=True
            )


@pytest.fixture(scope="session")
def datadir() -> pathlib.Path:
    return _TESTS_DIR / "test-data-regression"


@pytest.fixture(scope="session")
def original_datadir() -> pathlib.Path:
    return _TESTS_DIR / "test-data-regression"


@pytest.fixture(scope="session")
def gds_ref() -> pathlib.Path:
    return _REPO_DIR / "vendor" / "gdsfactory-test-data" / "gds"
