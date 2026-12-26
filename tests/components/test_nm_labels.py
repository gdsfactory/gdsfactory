"""The nanometre labels printed next to linewidth and gap structures."""

from __future__ import annotations

import gdsfactory as gf
import pytest

# 0.32999999999999996 and 0.33999999999999997: a sweep computed in steps of 10 nm.
SWEEP = tuple(0.3 + 0.01 * i for i in range(3, 5))
LABELS = ["330", "340"]


def _texts(c: gf.Component) -> list[str]:
    settings = [dict(inst.cell.settings) for inst in c.insts]
    return [s["text"] for s in settings if "text" in s]


def test_sweep_is_just_below_whole_nanometres() -> None:
    assert [int(x * 1e3) for x in SWEEP] == [329, 339]


@pytest.mark.parametrize(
    ("cell", "settings", "expected"),
    [
        ("cdsem_straight", {"widths": SWEEP}, LABELS),
        ("cdsem_coupler", {"gaps": SWEEP}, LABELS),
        ("cdsem_straight_density", {"widths": SWEEP, "gaps": SWEEP}, ["330 330"]),
    ],
)
def test_text_labels(
    cell: str, settings: dict[str, tuple[float, ...]], expected: list[str]
) -> None:
    assert _texts(gf.get_component(cell, **settings)) == expected


def test_bend180_label() -> None:
    """The cell is flattened, so compare its geometry with a 330 nm bend."""
    computed = gf.components.cdsem_bend180(width=SWEEP[0])
    exact = gf.components.cdsem_bend180(width=0.33)
    assert computed.area((1, 0)) == pytest.approx(exact.area((1, 0)))


def test_verniers_labels() -> None:
    labels = gf.components.verniers(widths=SWEEP).labels()
    assert [label[0] for label in labels] == LABELS
