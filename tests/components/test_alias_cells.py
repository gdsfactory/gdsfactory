"""Cells that gdsfactory9 makes aliases of another cell.

In gdsfactory9 these names are the same object as the cell they alias. Here each
is its own `@cell`, so the factory scan and the name lookup find
it. The two differences from gdsfactory9 are the cell name and the cell
identity; the drawing and the ports must stay those of the target, and the
docstring says it is gdsfactory9's alias, as the other aliases do.
"""

from __future__ import annotations

import inspect

import gdsfactory as gf
import pytest

ALIASES = {
    "grating_coupler_elliptical_te": "grating_coupler_elliptical",
    "via_stack_heater_m3": "via_stack_heater_mtop",
    "via_stack_m1_m3": "via_stack_m1_mtop",
}


def _drawn(
    c: gf.Component,
) -> tuple[
    dict[tuple[int, int], list[tuple[tuple[float, float], ...]]],
    list[tuple[str, tuple[float, ...], float, float]],
]:
    polygons = {
        layer: sorted(tuple(map(tuple, points)) for points in shapes)
        for layer, shapes in c.get_polygons_points(by="tuple").items()
    }
    ports = sorted(
        (
            port.name,
            tuple(round(v, 4) for v in port.center),
            port.orientation,
            port.width,
        )
        for port in c.ports
    )
    return polygons, ports


@pytest.mark.parametrize(("alias", "target"), ALIASES.items())
def test_alias_draws_what_its_target_draws(alias: str, target: str) -> None:
    drawn_alias = getattr(gf.components, alias)()
    drawn_target = getattr(gf.components, target)()
    # Separate cells, so a netlist or a GDS names the one that was asked for.
    assert drawn_alias.name != drawn_target.name
    polygons, ports = _drawn(drawn_alias)
    assert polygons, f"{alias} draws nothing"
    assert (polygons, ports) == _drawn(drawn_target)


@pytest.mark.parametrize(("alias", "target"), ALIASES.items())
def test_alias_is_documented_as_gdsfactory9_alias(alias: str, target: str) -> None:
    doc = inspect.getdoc(getattr(gf.components, alias))
    assert doc is not None
    first = doc.splitlines()[0]
    assert f"`{target}`" in first, first
    assert "gdsfactory9's alias" in first, first
