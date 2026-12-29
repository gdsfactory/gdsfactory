import pytest
from gdsfactory.component_functions.texts import text_rectangular_font as font


def test_rectangular_font_returns_independent_rows() -> None:
    table = font.rectangular_font()
    table["A"].clear()
    del table["B"]
    assert font.rectangular_font() == font.CHARACTERS
    assert len(font.CHARACTERS["A"]) == 5


def test_rectangular_font_reads_the_current_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(font, "FONT", "Z\n1\n0\n1\n0\n1\n")
    assert font.rectangular_font() == {"Z": ["1", "0", "1", "0", "1"]}
