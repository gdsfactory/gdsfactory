"""gdsfactory10's mirror of gdsfactory9's ``technology/color_utils.py``."""

from __future__ import annotations

from gdsfactory._migration import mirrors

__all__ = ["Color", "ensure_six_digit_hex_color"]


class Color:
    """A color as a `#rrggbb` string, the stand-in for gdsfactory9's pydantic
    `Color` (gdsfactory10 has no pydantic-extra-types dependency)."""

    def __init__(self, value: str | int = "#000000") -> None:
        self.value = ensure_six_digit_hex_color(str(value))

    def as_hex(self) -> str:
        """The color as a `#rrggbb` string."""
        return self.value

    def as_named(self, fallback: bool = True) -> str:
        """The named color when known, else the hex string."""
        return self.value

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"Color({self.value!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Color) and other.value == self.value

    def __hash__(self) -> int:
        return hash(self.value)


@mirrors("gdsfactory.technology.color_utils.ensure_six_digit_hex_color")
def ensure_six_digit_hex_color(color: str | int) -> str:
    """A `#rrggbb` color string, as gdsfactory9's.

    An int becomes `#rrggbb`, a `0x` prefix becomes `#`, and a four-character
    `#rgb` form expands to six digits.

    Args:
        color: Color.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.technology.color_utils import ensure_six_digit_hex_color

        ensure_six_digit_hex_color("#f0a")
        ```
    """
    if isinstance(color, int):
        color = f"#{color:06x}"
    color = color.replace("0x", "#")
    if color[0] == "#" and len(color) == 4:
        color = "#" + "".join([2 * str(c) for c in color[1:]])
    return color
