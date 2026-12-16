"""Computing a call key must not invoke an arbitrary callback."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import gdsfactory as gf
import pytest

_calls: list[float] = []


def _measure(*, width: float = 2.0) -> float:
    _calls.append(width)
    return width


@gf.cell
def _bar(measure: Callable[[], float] = _measure) -> gf.Component:
    c = gf.Component()
    c.add_rectangle((5, 1), 0, 0, measure(), 1)
    return c


def test_callbacks_run_only_when_the_body_calls_them(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "layout"))
    _calls.clear()
    for width in [2.0, 3.0]:
        callback = partial(_measure, width=width)
        assert _bar(callback).xsize == width
        assert _bar(callback).xsize == width
    assert _calls == [2.0, 3.0]


def test_callback_captures_and_defaults_participate_in_identity() -> None:
    def capture(width: float) -> Callable[[], float]:
        return lambda: width

    def default(width: float) -> Callable[[], float]:
        return lambda w=width: w

    for make in (capture, default):
        first = _bar(make(4.0))
        second = _bar(make(6.0))
        assert first.xsize == 4.0
        assert second.xsize == 6.0
        assert first.key != second.key
        assert _bar(make(4.0)).key == first.key


def _nullable(width: float | None = 8.0) -> float:
    return 2.0 if width is None else width


def test_partial_cannot_drop_a_positional_none() -> None:
    assert _bar(_nullable).xsize == 8
    with pytest.raises(TypeError, match="keyword"):
        _bar(partial(_nullable, None))
    assert _bar(partial(_nullable, width=None)).xsize == 2


def test_mutable_capture_and_bound_receiver_are_not_silently_ignored() -> None:
    widths = [2.0]
    with pytest.raises(TypeError, match="callback"):
        _bar(lambda: widths[0])

    class Rule:
        def measure(self) -> float:
            return 8.0

    with pytest.raises(TypeError, match="callback"):
        _bar(Rule().measure)
