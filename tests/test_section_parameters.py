"""A `gf.Section` can be an argument or a default of a stored factory."""

from __future__ import annotations

import json
from functools import partial

import gdsfactory as gf
import pytest

CLAD = gf.Section(width=9, offset=1, layer=(111, 0))
BANDS = [((1, 0), -0.25, 0.25), ((111, 0), -3.5, 5.5)]


@gf.xsection
def _clad(
    width: float = 0.5, sections: gf.cross_section.Sections = (CLAD,)
) -> gf.CrossSection:
    return gf.cross_section.cross_section(
        width=width, layer=(1, 0), sections=sections, domain="optical"
    )


@pytest.mark.parametrize(
    "spec",
    [
        lambda: gf.cross_section.strip(sections=(CLAD,)),
        lambda: gf.cross_section.strip(sections=[CLAD]),
        lambda: partial(gf.cross_section.strip, sections=(CLAD,)),
        lambda: {"cross_section": "strip", "settings": {"sections": [CLAD]}},
        _clad,
        lambda: _clad(sections=(CLAD,)),
    ],
)
def test_a_section_reaches_the_profile(spec: gf.typings.CrossSectionFactory) -> None:
    assert gf.get_cross_section(spec()).bands() == BANDS


def test_a_profile_is_rebuilt_from_its_stored_sections() -> None:
    section = gf.Section(width=9, layer=(111, 0), simplify=0.01, name="clad")
    profile = gf.cross_section.strip(sections=(section,))
    stored = json.loads(json.dumps(profile.reference))
    rebuilt = gf.get_cross_section(stored)
    assert rebuilt.bands() == profile.bands()
    assert rebuilt.reference == profile.reference
    assert rebuilt == profile


def test_sections_that_differ_are_other_profiles() -> None:
    profiles = {
        json.dumps(
            gf.cross_section.strip(
                sections=(gf.Section(width=width, offset=offset, layer=layer),)
            ).reference
        )
        for width in (9, 9.5)
        for offset in (0, 1)
        for layer in ((111, 0), (111, 1), "WGCLAD")
    }
    assert len(profiles) == 12


@gf.cell
def _bars(
    sections: gf.cross_section.Sections = (CLAD, gf.Section(width=2, layer=(2, 0))),
) -> gf.Component:
    c = gf.Component()
    for index, section in enumerate(sections):
        assert isinstance(section, gf.Section)
        bar = c << gf.components.rectangle(
            size=(10, section.width), layer=section.layer
        )
        bar.movey(20 * index)
    return c


def test_the_body_of_a_cell_gets_the_sections() -> None:
    assert _bars().area((2, 0)) == pytest.approx(20)
    assert _bars(sections=(CLAD,)).area((111, 0)) == pytest.approx(90)
    assert _bars(sections=[gf.Section(width=3, layer=(2, 0))]).area(
        (2, 0)
    ) == pytest.approx(30)
