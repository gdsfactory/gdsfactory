import os
import pathlib
import platform
import tempfile
import warnings
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any, Literal

import kfactory as kf
import pytest
from hypothesis import settings
from pytest_regressions.file_regression import FileRegressionFixture

import gdsfactory as gf
import gdsfactory.config as gdsf_config

# gdsfactory10's first build (opening the store, scanning the project) can take longer
# than hypothesis's 200 ms deadline while a later build is sub-millisecond, so a
# timing check reports a flake rather than a wrong value. These tests assert
# values, not timings.
settings.register_profile("default", max_examples=200, deadline=None)
settings.load_profile("default")

# The ported gdsfactory tests resolve fixtures through the process-global
# `PATH` / `GDSDIR_TEMP` that gdsfactory10 deliberately removed. They
# still `from gdsfactory.config import PATH` / `GDSDIR_TEMP`, so the harness installs a
# test-local mapping here, before any test module imports it. The reference GDS
# come from the vendored `vendor/gdsfactory-test-data` submodule — the same repo
# as gdsfactory's `test-data-gds` (`just init`).
_SUITE = pathlib.Path(__file__).resolve().parent
_REPO = _SUITE.parent.parent
_MODULE = pathlib.Path(gf.__file__).resolve().parent


def _klayout_lyp():
    """The KLayout layer-properties file the ported tech tests load.

    gdsfactory10 ships no `.lyp` (its generic tech is `gdsfactory.gpdk`), so the harness uses
    gdsfactory's, which the mirror target provides.
    """
    local = _MODULE / "generic_tech" / "klayout" / "layers.lyp"
    if local.exists():
        return local
    try:
        import sys

        sys.path.insert(0, str(_REPO / "upstream"))
        import upstream  # noqa: PLC0415

        return upstream.root() / "generic_tech" / "klayout" / "layers.lyp"
    except Exception:
        return local


PATH = SimpleNamespace(
    module=_MODULE,
    repo=_REPO,
    netlists=_SUITE / "netlists",
    gdsdir=_SUITE / "gds",
    gds_ref=_REPO / "vendor" / "gdsfactory-test-data" / "gds",
    klayout_lyp=_klayout_lyp(),
    schema_netlist=_SUITE / "schemas" / "netlist.json",
)
# Under pytest-xdist each worker gets its own gdsfactory10 store and temp directory: the
# store admits one writer at a time across processes, and a
# shared one makes the parallel status run race — a worker's concurrent
# registration or clear is visible to another. `PYTEST_XDIST_WORKER` names the
# worker and is **absent** for a single-process run, which keeps the store and
# temp directory it always had (so `just ported` stays warm).
_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _worker:
    GDSDIR_TEMP = pathlib.Path(tempfile.mkdtemp(prefix=f"gdsf-tests-{_worker}-"))
    gf.open_store(str(GDSDIR_TEMP / "store.gdsf"))
else:
    GDSDIR_TEMP = pathlib.Path(tempfile.gettempdir()) / "gdsf-tests"

gdsf_config.PATH = PATH
gdsf_config.GDSDIR_TEMP = GDSDIR_TEMP


@pytest.fixture(scope="session", autouse=True)
def activate_generic_pdk() -> None:
    """Make the generic PDK active for all tests.

    gdsfactory10 has no ``Pdk.activate()``: `get_active_pdk` falls back
    to the generic PDK, so there is nothing to activate. Keep kfactory's
    version/context info out of GDS files so binary comparisons stay stable.
    """
    kf.config.write_kfactory_settings = False

    return


@pytest.fixture
def kcl(request: pytest.FixtureRequest) -> kf.KCLayout:
    """Create a per-test KCLayout namespace for parallel test isolation."""
    from kfactory.kcell import clean_name

    return kf.KCLayout(name=clean_name(request.node.name))


def _layout_xor(
    obtained_filename: pathlib.Path,
    expected_filename: pathlib.Path,
    tolerance: int = 0,
    raises: Literal["error", "warning"] = "error",
) -> None:
    """Compare two GDS/OAS files using KLayout's LayoutDiff.

    Compares the entire GDS (not just shapes), including metadata.
    """
    diff = kf.kdb.LayoutDiff()
    ly_a = kf.kdb.Layout()
    ly_a.read(str(obtained_filename))
    ly_b = kf.kdb.Layout()
    ly_b.read(str(expected_filename))

    flags = (
        kf.kdb.LayoutDiff.Verbose
        | kf.kdb.LayoutDiff.WithMetaInfo
        | kf.kdb.LayoutDiff.NoLayerNames
    )

    if not diff.compare(ly_a, ly_b, flags=flags, tolerance=tolerance):
        match raises:
            case "error":
                raise AssertionError(
                    f"Layouts {str(obtained_filename)!r} and {str(expected_filename)!r} differ!"
                )
            case "warning":
                warnings.warn(
                    f"Layouts {str(obtained_filename)!r} and {str(expected_filename)!r} differ!",
                    stacklevel=3,
                )


@pytest.fixture
def gds_regression(
    file_regression: FileRegressionFixture,
) -> Callable[[kf.ProtoTKCell[Any]], None]:
    """Regression test fixture that compares the entire GDS file, not just shapes.

    Uses file_regression to store/compare raw GDS bytes, with XOR-based
    comparison on failure to detect geometry differences.
    """
    saveopts = kf.save_layout_options()

    # Stricter on Linux (CI), warn on other platforms
    raises: Literal["error", "warning"] = (
        "error" if platform.system() == "Linux" else "warning"
    )

    def _check(
        c: kf.ProtoTKCell[Any],
        tolerance: int = 0,
    ) -> None:
        c.kcl.layout.clear_meta_info()

        file_regression.check(
            c.write_bytes(saveopts, convert_external_cells=True),
            binary=True,
            extension=".gds",
            check_fn=partial(_layout_xor, tolerance=tolerance, raises=raises),
        )

    return _check


@pytest.fixture(scope="session")
def datadir() -> pathlib.Path:
    return _REPO / "tests" / "test-data-regression"


@pytest.fixture(scope="session")
def original_datadir() -> pathlib.Path:
    return _REPO / "tests" / "test-data-regression"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "decided(reason): a decision says this will not be built, as opposed to "
        "a capability that is simply not built yet. The ledger separates the two.",
    )
    config.addinivalue_line(
        "markers",
        "accepted_divergence(reason): gdsfactory10 **deliberately** produces a different "
        "result from gdsfactory here and we keep gdsfactory10's — a matter of behaviour, "
        "not a missing capability (e.g. a route's `length`). The ported test "
        "asserts gdsfactory's value, so it cannot pass, and no work follows.",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Turns `@pytest.mark.decided` / `@pytest.mark.accepted_divergence` into the
    skips they are.

    Every kind of skip is a skip, so the difference has to live in the reason:
    the ledger splits on the `decided: ` and `accepted-divergence: ` tags (an
    in-body `pytest.skip` spells its own tag). A capability that is simply not
    built yet keeps a plain `pytest.mark.skip`.
    """
    for item in items:
        for marker_name, tag in (
            ("decided", "decided"),
            ("accepted_divergence", "accepted-divergence"),
        ):
            marker = item.get_closest_marker(marker_name)
            if marker is None:
                continue
            reason = marker.args[0] if marker.args else marker.kwargs.get("reason", "")
            item.add_marker(pytest.mark.skip(reason=f"{tag}: {reason}"))
