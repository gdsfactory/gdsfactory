"""An omitted route factory is not a request for a project name."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("optical", [False, True])
def test_project_names_do_not_capture_implicit_runs_and_bends(
    tmp_path: Path, bundle: bool, optical: bool
) -> None:
    # Isolate the project registry: these names shadow two common SDK cells.
    (tmp_path / "chip.py").write_text(
        """\
import gdsfactory as gf

@gf.cell
def straight(length: float = 10):
    return gf.c.straight(length=length)

@gf.cell
def bend_euler(radius: float = 10):
    raise AssertionError("unexpected project bend")

@gf.cell
def link(bundle: bool = False, optical: bool = False, explicit: bool = False):
    c = gf.Component()
    xs = "strip" if optical else "metal_routing"
    segment = gf.c.straight(length=10, cross_section=xs)
    a, b = c << segment, c << segment
    b.move((90, 60 if optical else 0))
    p, q = a.ports[1], b.ports[0]
    bend = "bend_euler" if explicit and optical else None
    run = "straight" if explicit and not optical else None
    if bundle:
        gf.routing.route_bundle(c, [p], [q], cross_section=xs, bend=bend, straight=run)
    else:
        gf.routing.route_single(c, p, q, cross_section=xs, bend=bend, straight=run)
    return c
""",
        encoding="utf-8",
    )
    script = f"""
import gdsfactory as gf
gf.open_store("store")
import chip

c = chip.link(bundle={bundle}, optical={optical})
if {optical}:
    assert c.area((1, 0)) > 10
    try:
        chip.link(bundle={bundle}, optical=True, explicit=True)
    except AssertionError as exc:
        assert str(exc) == "unexpected project bend"
    else:
        raise AssertionError("explicit project bend was ignored")
else:
    assert c.area((49, 0)) == 1000, c.area((49, 0))
    assert c.area((1, 0)) == 0
    # An explicit short name still requests the project's optical straight.
    named = chip.link(bundle={bundle}, optical=False, explicit=True)
    assert named.area((1, 0)) == 40
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)
