"""Texts component factories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._lazy import _lazy_getattr, _lazy_package

if TYPE_CHECKING:
    from .text import text as text
    from .text import text_lines as text_lines
    from .text_freetype import text_freetype as text_freetype
    from .text_rectangular import text_rectangular as text_rectangular
    from .text_rectangular import (
        text_rectangular_multi_layer as text_rectangular_multi_layer,
    )
    from .text_rectangular_font import pixel_array as pixel_array

    def __getattr__(name: str) -> object: ...


_MODULES = ()

# fmt: off
_EXPORTS = {
    "pixel_array": "text_rectangular_font",
    "text": "text",
    "text_freetype": "text_freetype",
    "text_lines": "text",
    "text_rectangular": "text_rectangular",
    "text_rectangular_multi_layer": "text_rectangular",
}
# fmt: on

if not TYPE_CHECKING:

    @_lazy_package
    def __getattr__(name: str) -> object:
        return _lazy_getattr(__name__, globals(), _EXPORTS, _MODULES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))


__all__ = [*_EXPORTS]
