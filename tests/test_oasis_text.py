"""OASIS text labels must be a-strings; GDS accepts any label text."""

from __future__ import annotations

import pathlib

import pytest

import gdsfactory as gf


@pytest.mark.parametrize("text", ["\u00e9\u65e5", "tab\there", "new\nline"])
def test_oasis_text_rejects_non_a_strings(tmp_path: pathlib.Path, text: str) -> None:
    """Refuse to write an OASIS label standard GDSII/OASIS software cannot read back."""
    component = gf.Component("LBL")
    component.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=(1, 0))
    component.add_label((66, 0), 1, 1, text)
    with pytest.raises(ValueError, match="a-string") as caught:
        component.write(tmp_path / "lbl.oas", with_metadata=False)
    message = str(caught.value)
    assert "LBL" in message, message
    assert "(66, 0)" in message, message
    component.write(tmp_path / "lbl.gds", with_metadata=False)


@pytest.mark.parametrize("text", ["A", "hello world", "a/b:c", "", "x" * 200])
def test_oasis_text_accepts_a_strings(tmp_path: pathlib.Path, text: str) -> None:
    component = gf.Component("LBL")
    component.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=(1, 0))
    component.add_label((66, 0), 1, 1, text)
    component.write(tmp_path / "lbl.oas", with_metadata=False)
