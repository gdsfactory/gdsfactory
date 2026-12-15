from pathlib import Path
from typing import Any

import pytest

import gdsfactory as gf
from gdsfactory.difftest import DiffResult, diff, difftest


def assert_xor_fails(
    ref_gds: Path,
    run_gds: Path,
    test_name: str,
    capsys: pytest.CaptureFixture[Any],
    layers_with_xor: list[str],
) -> None:
    assert diff(ref_gds, run_gds, xor=True, test_name=test_name)
    captured = capsys.readouterr()
    for layer in layers_with_xor:
        assert "XOR difference on layer" in captured.out, captured.out
        assert f"{layer}" in captured.out, captured.out


_gds_dir = Path(__file__).parent / "gds"



@pytest.mark.decided(
    reason="asserts through `gf.kcl.cells()`, a name gdsfactory10 removed with the global config"
)
def test_difftest_does_not_modify_cached_components(tmp_path: Path) -> None:
    """A geometry comparison does not copy reference cells into the active layout."""

    def comparison_cell(length: float) -> gf.Component:
        c = gf.Component(name="comparison_cell")
        straight = c << gf.components.straight(length=length)
        c.add_port(port=straight.ports["o1"])
        return c

    comparison_cell(length=10).write_gds(tmp_path / "comparison_cell.gds")
    gf.clear_cache()

    component = comparison_cell(length=10.002)
    cells_before = gf.kcl.cells()

    difftest(
        component=component,
        test_name="comparison_cell",
        dirpath=tmp_path,
        dirpath_run=tmp_path / "run",
        ignore_sliver_differences=True,
    )

    assert gf.kcl.cells() == cells_before
    assert gf.components.straight().ports["o1"].name == "o1"

    gf.clear_cache()

