"""Computing a call key must not invoke an arbitrary callback."""

import subprocess
import sys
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


def test_callback_imports_are_inputs_even_outside_the_callers_module(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="demo"\n')
    (tmp_path / "device.py").write_text(
        "from collections.abc import Callable\n"
        "import gdsfactory as gf\n"
        "@gf.cell\n"
        "def panel(rule: Callable[[], float]) -> gf.Component:\n"
        "    print('build')\n"
        "    c = gf.Component()\n"
        "    c.add_rectangle((1, 0), 0, 0, rule(), 1)\n"
        "    return c\n"
    )
    (tmp_path / "rules.py").write_text(
        "from limits import width\ndef measure(): return width\n"
    )
    # Save the encoded arguments. A store reader has these and the scanned
    # factory revision, not the live callback or a way to run it.
    reader = """
import ast
from pathlib import Path
import gdsfactory as gf
from gdsfactory._session import _store
gf.open_store("disk")
from device import panel
params = ast.literal_eval(Path("params.txt").read_text())
[(context, owner, _)] = _store().contexts()
assert owner == "gdsfactory"
hit = _store().lookup(panel.cell_name, panel.code_hash, params, context)
print(hit.xsize if hit is not None else "stale")
"""
    driver = (
        "import gdsfactory as gf; gf.open_store('disk'); "
        "from gdsfactory._params import _param; from pathlib import Path; "
        "from device import panel; from rules import measure; "
        "print(panel(measure).xsize); "
        "Path('params.txt').write_text(repr([('rule', _param(measure))]))"
    )
    previous = None
    for width, build in [(3, True), (3, False), (12, True), (12, False), (3, False)]:
        (tmp_path / "limits.py").write_text(f"width = {width}\n")
        if (tmp_path / "params.txt").exists():
            stored = subprocess.check_output(
                [sys.executable, "-B", "-c", reader], cwd=tmp_path, text=True
            )
            assert stored.strip() == (
                str(float(width)) if previous == width else "stale"
            )
        previous = width
        result = subprocess.run(
            [sys.executable, "-B", "-c", driver],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=True,
        )
        assert result.stdout.splitlines() == (["build"] if build else []) + [
            str(float(width))
        ]

    stale = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            driver
            + "; open('limits.py', 'w').write('width = 25\\n'); print(panel(measure).xsize)",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert stale.returncode != 0
    assert "reload" in stale.stderr
