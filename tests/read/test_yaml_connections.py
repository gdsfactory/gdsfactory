"""A yaml connection places its instance as gdsfactory 9.51 does."""

from __future__ import annotations

import gdsfactory as gf
import pytest

STRAIGHT_BEND_MMI = """
instances:
  a: {component: straight, settings: {length: 10}}
  b: {component: bend_euler}
  c: {component: mmi1x2}
"""


def _ports(placements: str, connections: str) -> dict[str, gf.typings.Ports]:
    c = gf.read.from_yaml(f"""{STRAIGHT_BEND_MMI}
placements: {{a: {{x: 0, y: 0}}, {placements}}}
connections: {{{connections}}}
""")
    return {instance.name: instance.ports for instance in c.insts}


@pytest.mark.parametrize(
    ("placement", "outward"),
    [
        ("{x: 5, y: 9}", (20, 10)),
        ("{x: 5, y: 9, rotation: 90}", (20, 10)),
        ("{x: 5, y: 9, mirror: true}", (20, -10)),
        ("{mirror: true}", (20, -10)),
        ("{x: 'a,o2', y: 'a,o2', dx: 5}", (20, 10)),
    ],
)
def test_a_connection_wins_over_the_position_but_keeps_the_mirror(
    placement: str, outward: tuple[float, float]
) -> None:
    ports = _ports(f"b: {placement}", "'b,o1': 'a,o2'")
    assert ports["b"]["o1"].center == (10, 0)
    assert ports["b"]["o2"].center == pytest.approx(outward)


@pytest.mark.parametrize(
    "connections",
    ["'b,o1': 'a,o2', 'c,o1': 'b,o2'", "'c,o1': 'b,o2', 'b,o1': 'a,o2'"],
)
@pytest.mark.parametrize("placements", ["", "b: {x: 7}, c: {x: 3, mirror: true}"])
def test_every_link_of_a_chain_is_closed(connections: str, placements: str) -> None:
    ports = _ports(placements, connections)
    assert ports["b"]["o1"].center == ports["a"]["o2"].center == (10, 0)
    assert ports["c"]["o1"].center == ports["b"]["o2"].center


def test_an_instance_follows_a_relatively_placed_one() -> None:
    ports = _ports("b: {x: 'a,o2', y: 'a,o2', dx: 5}", "'c,o1': 'b,o2'")
    assert ports["b"]["o1"].center == (15, 0)
    assert ports["c"]["o1"].center == ports["b"]["o2"].center
