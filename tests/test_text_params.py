import pytest
from gdsfactory import _gdsf


class Text(str):
    pass


@pytest.mark.parametrize("text", ["\ud800", Text("\udfff")])
def test_invalid_text_parameter_is_rejected(text: str) -> None:
    with pytest.raises((TypeError, UnicodeError)):
        _gdsf.content_key("test.cell", 43, [("value", text)], [])
