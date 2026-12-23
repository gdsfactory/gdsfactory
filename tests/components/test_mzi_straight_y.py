"""`mzi(straight_y=...)` builds all four vertical sections from that factory."""

import gdsfactory as gf
import pytest
from gdsfactory.typings import CrossSectionSpec


@gf.cell
def _padded_straight(
    length: float = 10.0, cross_section: CrossSectionSpec = "strip"
) -> gf.Component:
    """A straight that comes out 8 um longer than asked, like one with tapers."""
    c = gf.Component()
    ref = c << gf.c.straight(length=length + 8, cross_section=cross_section)
    c.add_ports(ref.ports)
    c.info["requested_length"] = length
    c.info["width"] = gf.get_cross_section(cross_section).width
    return c


@pytest.mark.parametrize("delta_length", [10.0, -10.0, 0.0])
def test_both_arms_reach_the_combiner(delta_length: float) -> None:
    c = gf.c.mzi(delta_length=delta_length, straight_y=_padded_straight)
    insts = list(c.insts)
    combiner = max(
        (k for k, i in enumerate(insts) if i.cell.name.startswith("mmi1x2")),
        key=lambda k: insts[k].x,
    )
    others = [p for k, i in enumerate(insts) if k != combiner for p in i.ports]
    for name in ("o2", "o3"):
        port = insts[combiner][name]
        assert any(
            abs(p.x - port.x) < 2e-3 and abs(p.y - port.y) < 2e-3 for p in others
        ), f"nothing meets {name} of the combiner"


@pytest.mark.parametrize("delta_length", [10.0, -10.0, 0.0])
def test_straight_y_is_used_for_every_vertical_section(
    delta_length: float,
) -> None:
    c = gf.c.mzi(delta_length=delta_length, straight_y=_padded_straight)
    used = [i for i in c.insts if i.cell.name.startswith("_padded_straight")]
    assert len(used) == 4
    long_arm = abs(delta_length) / 2 + 2.0
    expected = sorted([long_arm, 2.0, 2.0, long_arm])
    assert sorted(i.cell.info["requested_length"] for i in used) == expected


def test_vertical_sections_receive_the_cross_section() -> None:
    cross_section = gf.cross_section.strip(width=0.45)
    mmi = gf.c.mmi1x2(cross_section=cross_section)
    c = gf.c.mzi(
        cross_section=cross_section,
        splitter=mmi,
        combiner=mmi,
        straight_y=_padded_straight,
    )
    used = [i for i in c.insts if i.cell.name.startswith("_padded_straight")]
    assert len(used) == 4
    assert all(i.cell.info["width"] == 0.45 for i in used)
