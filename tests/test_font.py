from __future__ import annotations

from pathlib import Path
from typing import Any

import freetype
import pytest

import gdsfactory as gf
from gdsfactory.config import PATH
from gdsfactory.font import _cached_fonts, _get_font_by_file


def test_text_freetype_renders_geometry() -> None:
    """FreeType glyph extraction must not crash or return empty text."""
    component = gf.components.text_freetype("abc")

    assert component.dbbox().width() > 0
    assert component.dbbox().height() > 0
    assert component.get_polygons()


@pytest.mark.parametrize("justify", ["left", "center", "right"])
def test_text_freetype_justification(justify: str) -> None:
    component = gf.components.text_freetype("qwerty", justify=justify)

    if justify == "left":
        assert component.dxmax == pytest.approx(0)
    elif justify == "center":
        assert component.dx == pytest.approx(0)
    else:
        assert component.dxmin == pytest.approx(0)


def test_text_freetype_rejects_invalid_justification() -> None:
    with pytest.raises(ValueError, match="not in"):
        gf.components.text_freetype("abc", justify="invalid")


@pytest.mark.parametrize(
    ("subdir", "filename", "as_str"),
    [
        ("", "шрифт.ttf", False),
        ("", "шрифт.ttf", True),
        ("шрифт_dir", "font.ttf", False),
        ("字型目錄", "測試.TTF", True),
    ],
)
def test_text_freetype_non_ascii_font_paths(
    tmp_path: Path, subdir: str, filename: str, as_str: bool
) -> None:
    target_dir = tmp_path / subdir if subdir else tmp_path
    target_dir.mkdir(parents=True, exist_ok=True)
    font_path = target_dir / filename
    font_path.write_bytes(PATH.font_ocr.read_bytes())

    font_arg: Path | str = str(font_path) if as_str else font_path
    component = gf.components.text_freetype("abc", font=font_arg)

    assert component.dbbox().width() > 0
    assert component.dbbox().height() > 0
    assert component.get_polygons()


def test_get_font_by_file_passes_binary_stream_to_freetype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    font_path = tmp_path / "шрифт.ttf"
    font_path.write_bytes(PATH.font_ocr.read_bytes())
    seen: list[Any] = []
    real_face = freetype.Face

    def recording_face(path_or_stream: Any, index: int = 0) -> freetype.Face:
        seen.append(path_or_stream)
        assert hasattr(path_or_stream, "read"), (
            "freetype.Face must receive a binary stream to support non-ASCII Windows paths"
        )
        return real_face(path_or_stream, index=index)

    monkeypatch.setattr(freetype, "Face", recording_face)
    _cached_fonts.pop(str(font_path), None)
    try:
        face = _get_font_by_file(font_path)
        assert isinstance(face, real_face)
        assert len(seen) == 1
    finally:
        _cached_fonts.pop(str(font_path), None)
