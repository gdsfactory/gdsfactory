"""A host's opt-in build progress stream."""

import pathlib

import gdsfactory as gf
import pytest
from gdsfactory import _progress


def test_cell_progress(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def progress_leaf() -> gf.Component:
        return gf.Component()

    @gf.cell
    def progress_parent() -> gf.Component:
        c = gf.Component()
        c.add_ref(progress_leaf())
        c.add_ref(progress_leaf())
        return c

    monkeypatch.setattr(_progress, "enabled", True)
    progress_parent()
    progress_parent()
    assert capfd.readouterr().err == (
        "\x1egdsf-cell:built:1:progress_leaf\n"
        "\x1egdsf-cell:hit:1:progress_leaf\n"
        "\x1egdsf-cell:built:0:progress_parent\n"
        "\x1egdsf-cell:hit:0:progress_parent\n"
    )
    monkeypatch.setattr(_progress, "enabled", False)
    progress_parent()
    assert not capfd.readouterr().err


def test_fill_reports_a_balanced_phase_even_on_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    parent = gf.Component()
    tile = gf.Component()
    parent.add_rectangle((1, 0), 0, 0, 10, 10)
    tile.add_rectangle((2, 0), 0, 0, 1, 1)
    monkeypatch.setattr(_progress, "enabled", True)
    parent.fill(tile, fill_layers=[((1, 0), 0)])
    assert (
        capfd.readouterr().err == "\x1egdsf-cell:fill:start\n\x1egdsf-cell:fill:end\n"
    )
    with pytest.raises(ValueError, match="positive"):
        parent.fill(tile, fill_layers=[], row_step=(-1, 0))
    assert (
        capfd.readouterr().err
        == "\x1egdsf-cell:fill:start\n\x1egdsf-cell:fill:failed\n"
    )
    monkeypatch.setattr(_progress, "enabled", False)
    parent.fill(tile, fill_layers=[])
    assert not capfd.readouterr().err
