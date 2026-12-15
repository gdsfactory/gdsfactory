"""gdsfactory 9's `CrossSection`/`Section` constructor still reads.

The legacy carriers are accepted on the class itself and through
`cross_section(...)`, warned per situation, and reduced to bands. Runs under
`just python-test`.

"""

import pathlib

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDeprecationWarning, GdsfDivergenceWarning
from gdsfactory._session import _store


def test_top_level_carriers(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    assert gf.cross_section.Section is gf.Section
    assert gf.cross_section.ComponentAlongPath is gf.ComponentAlongPath


def test_legacy_section_constructor(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    section = gf.Section(width=0.5, offset=0.0, layer="WG")
    with pytest.warns(GdsfDeprecationWarning):
        xs = gf.CrossSection(sections=(section,))
    assert xs.width == 0.5
    assert xs.layer == gf.get_layer_tuple("WG")

    # the pin's own band-tuple form passes through without a warning
    xs2 = gf.CrossSection(sections=(((1, 0), -0.25, 0.25),))
    assert xs2.width == 0.5

    # `cross_section()` forwards into the same reduction (width=None keeps the
    # section as the main band, exactly as the 9 constructor does)
    with pytest.warns(GdsfDeprecationWarning):
        xs3 = gf.cross_section.cross_section(width=None, sections=(section,))
    assert xs3.bands() == xs.bands()


def test_legacy_section_relocations_warn(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    section = gf.Section(width=0.5, layer="WG", port_names=("o1", "o2"), simplify=1e-3)
    with pytest.warns(GdsfDeprecationWarning) as caught:
        xs = gf.cross_section.cross_section(width=None, sections=(section,))
    messages = " ".join(str(warning.message) for warning in caught)
    assert "port_names" in messages
    # cross_section() keeps `Section.simplify` on the profile's own band.
    assert "Section.simplify" not in messages
    assert xs.simplify == [(0, 0.001)]
    with pytest.warns(GdsfDeprecationWarning) as caught:
        gf.CrossSection(sections=(section,), domain="optical")
    assert "Section.simplify" in " ".join(str(w.message) for w in caught)


def test_cladding_simplify_lands_on_the_cladding_bands(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    xs = gf.cross_section.cross_section(
        width=0.5,
        cladding_layers=("SLAB90", "DEEP_ETCH"),
        cladding_offsets=(3, 1),
        cladding_simplify=(0.05, None),
        domain="optical",
    )
    assert xs.simplify == [(1, 0.05)]
    assert gf.cross_section.rib().simplify == [(1, 0.05)]
    assert gf.cross_section.strip().simplify == []
    with pytest.raises(ValueError, match="cladding_simplify"):
        gf.cross_section.cross_section(
            cladding_layers=("SLAB90",),
            cladding_simplify=(0.05, 0.1),
            domain="optical",
        )


def test_simplify_slab_lands_on_the_slab(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    xs = gf.cross_section.rib_with_trenches(simplify_slab=0.02)
    ((band, tolerance),) = xs.simplify
    assert xs.bands()[band][0] == gf.get_layer_tuple("WG")
    assert tolerance == 0.02
    assert gf.cross_section.rib_with_trenches().simplify == []
    assert gf.cross_section.rib2().simplify == [(1, 0.05)]


def test_simplify_survives_with_width(tmp_path: pathlib.Path) -> None:
    from gdsfactory.cross_section.utils import with_width

    gf.open_store(str(tmp_path / "store.gdsf"))
    assert with_width(gf.cross_section.rib(), 0.8).simplify == [(1, 0.05)]


def test_simplify_names_a_real_band() -> None:
    with pytest.raises(ValueError, match="simplify names band 3"):
        gf.CrossSection(
            "x", [((1, 0), -0.25, 0.25)], domain="optical", simplify=[(3, 0.01)]
        )


def test_legacy_ignored_arguments_warn(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with pytest.warns(GdsfDivergenceWarning):
        gf.cross_section.cross_section(
            components_along_path=(
                gf.ComponentAlongPath(component="straight", spacing=5.0),
            ),
        )
    with pytest.warns(GdsfDivergenceWarning):
        gf.CrossSection(sections=(((1, 0), -0.25, 0.25),), radius=10.0)


def test_bbox_and_insets_point_at_their_alternatives(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with pytest.warns(GdsfDivergenceWarning, match="add_padding"):
        gf.cross_section.strip(bbox_layers=((68, 0),), bbox_offsets=(1.0,))
    with pytest.warns(GdsfDivergenceWarning, match=r"extrude\(insets=\)"):
        gf.cross_section.strip_heater_metal(insets=(1.0, 1.0))
    with pytest.warns(GdsfDivergenceWarning, match=r"extrude\(insets=\)"):
        gf.cross_section.pn(slab_inset=1.0)


def test_one_xsection_decorator_declares_in_the_store(tmp_path: pathlib.Path) -> None:
    """`gf.cross_section.xsection` is `gf.xsection`, as in gdsfactory: one
    decorator, store-declaring, and `cross_sections` reads what it registered."""
    gf.open_store(str(tmp_path / "store.gdsf"))
    assert gf.cross_section.xsection is gf.xsection
    assert gf.cross_section.utils.xsection is gf.xsection

    @gf.cross_section.xsection(name="dedupe.strip_via_utils")
    def strip_via_utils(width: float = 0.5) -> gf.CrossSection:
        return gf.CrossSection("s", [((1, 0), -width / 2, width / 2)])

    assert ("dedupe.strip_via_utils", "xsection") in _store().definitions()
    assert gf.cross_section.cross_sections["dedupe.strip_via_utils"] is strip_via_utils
    assert gf.cross_section.cross_sections["strip_via_utils"] is strip_via_utils
    assert strip_via_utils(width=0.3).name == "dedupe.strip_via_utils"
    assert strip_via_utils.cross_section_name in gf.cross_section.cross_sections


def test_library_presets_are_store_factories(tmp_path: pathlib.Path) -> None:
    """The presets are `@xsection` factories: registered, store-declared on use,
    and still screened by `@mirrors`."""
    gf.open_store(str(tmp_path / "store.gdsf"))
    strip = gf.cross_section.strip
    cross_sections = gf.cross_section.cross_sections
    assert cross_sections["gdsfactory.cross_section.presets.strip"] is strip
    # gdsfactory10's component library re-exports the presets rather than declaring a
    # second `strip`; the leaf resolves to the preset unless a project declared
    # its own `strip`.
    import gdsfactory.component_functions.xsections  # noqa: F401

    leaf = cross_sections["strip"]
    assert leaf is strip or not leaf.cross_section_name.startswith("gdsfactory.")
    assert strip.cross_section_name == "gdsfactory.cross_section.presets.strip"
    # Named as gdsfactory names it; the qualified name is the store key.
    assert strip().name == "strip"
    reference = strip().reference
    assert reference is not None
    assert reference["definition"] == "gdsfactory.cross_section.presets.strip"
    assert (
        "gdsfactory.cross_section.presets.strip",
        "xsection",
    ) in _store().definitions()
    assert (
        gf.get_active_pdk().cross_sections["metal_routing"] is gf.cross_section.metal3
    )
