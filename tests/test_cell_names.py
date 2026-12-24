"""Generated cell names are structure names: encoded, and capped.

gdsfactory9 encoded a setting's value and capped a name at
`CONF.max_cellname_length`. gdsfactory10 echoed parameters verbatim (a `-` from
a negative setting, the `@<16 hex>` code fingerprint of a fingerprinted
callback) and capped nothing, so a structure name could carry characters a
reader does not expect and run to hundreds of characters — while GDSII structure
names are limited to 32 characters (gdsfactory/gdsfactory#5202).
"""

from __future__ import annotations

import pathlib
import re

import gdsfactory as gf
import pytest

# The structure names dataprep, DRC decks and netlisters assume, inside the
# GDSII structure-name limit.
STRUCTURE_NAME = re.compile(r"[A-Za-z0-9_]{1,32}")
HASH_SUFFIX = re.compile(r".*_[0-9a-f]{8}")


def _neff_w(w: float) -> float:
    """A module-level callback, so it can be a factory argument."""
    return 2.4 + 0.0 * w


def test_a_generated_name_is_a_structure_name() -> None:
    """Every factory-built name is inside the structure-name limit and set."""
    built = [
        gf.components.rectangle(
            size=(2, 10), layer=(1, 0), port_orientations=(180, 90, 0, -90)
        ),
        gf.components.die_frame_phix(),
        gf.components.pad(),
        gf.components.litho_ruler(),
        gf.components.grating_coupler_rectangular_arbitrary(),
    ]
    for component in built:
        assert STRUCTURE_NAME.fullmatch(component.name), component.name
        assert "@" not in component.name
        assert "-" not in component.name


def test_a_negative_setting_reads_m() -> None:
    """A minus becomes `m`, as gdsfactory9's `clean_name` spelled it."""
    component = gf.components.bend_circular(angle=-10)
    assert "Am10" in component.name, component.name
    assert "-" not in component.name


def test_a_fingerprinted_callback_does_not_reach_the_name(
    tmp_path: pathlib.Path,
) -> None:
    """The `@<16 hex>` code fingerprint of a callback stays out of the name.

    The callback reads as its own name; the fingerprint is only in the
    metadata. A wider budget shows the whole parameter, uncapped.
    """
    component = gf.components.taper_adiabatic(neff_w=_neff_w)
    assert "@" not in component.name
    assert STRUCTURE_NAME.fullmatch(component.name), component.name
    path = component.write(tmp_path / "taper_wide.gds", max_name_length=64)
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert any("_neff_w_" in name for name in names), names
    assert not any("@" in name for name in names), names


def test_a_long_parameter_list_is_capped_with_a_digest() -> None:
    """A name over the cap keeps a prefix and eight hex digits of a digest."""
    # 276 characters before the fix.
    component = gf.components.die_frame_phix()
    assert len(component.name) == 32, component.name
    assert HASH_SUFFIX.fullmatch(component.name), component.name


def test_two_parameter_sets_over_the_cap_stay_distinct() -> None:
    """Two calls whose names share a truncated prefix do not collide."""
    first = gf.components.grating_coupler_rectangular_arbitrary(
        width_grating=11.0, length_taper=150.0
    )
    second = gf.components.grating_coupler_rectangular_arbitrary(
        width_grating=11.0, length_taper=151.0
    )
    assert first.name != second.name
    assert len(first.name) == len(second.name) == 32


def test_the_store_name_keeps_the_definition() -> None:
    """Only the display name is capped: the store name still names the factory."""
    component = gf.components.taper_adiabatic(neff_w=_neff_w)
    parsed = gf.parse_cell_name(component.cell_name())
    assert parsed is not None
    factory, key = parsed
    assert factory.endswith("taper_adiabatic"), factory
    assert isinstance(key, int)


def test_a_written_file_reads_back_with_its_names(tmp_path: pathlib.Path) -> None:
    """Names survive a GDS round trip, and the file carries only safe ones."""
    component = gf.components.mzi(delta_length=17)
    path = component.write(tmp_path / "mzi.gds")
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert component.name in names, names
    for name in names:
        assert STRUCTURE_NAME.fullmatch(name), name


def test_the_settings_still_carry_the_parameter_definition(
    tmp_path: pathlib.Path,
) -> None:
    """The fingerprint leaves the name, and the settings keep the definition."""
    component = gf.components.taper_adiabatic(neff_w=_neff_w)
    assert component.settings["neff_w"]["kind"] == "cell"
    assert "neff_w" in component.settings["neff_w"]["definition"]
    path = component.write(tmp_path / "taper.gds")
    # The setting is written as KLayout metadata, fingerprint or not, and the
    # structure name is free of `@`.
    assert b"kfactory:settings" in path.read_bytes()
    assert "@" not in component.name


def test_a_collision_is_still_a_structure_name(tmp_path: pathlib.Path) -> None:
    """A cell named by hand after a generated name collides on export.

    The second structure must stay inside `[A-Za-z0-9_]{1,32}` too: a `$<i>`
    suffix would break both the set and the length.
    """
    generated = gf.components.straight(length=10)
    hand_named = gf.Component(generated.name)
    hand_named.add_rectangle((1, 0), 0, 0, 5, 1)
    path = tmp_path / "collision.gds"
    gf.write_gds([generated, hand_named], str(path))
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert len(names) == 2, names
    for name in names:
        assert STRUCTURE_NAME.fullmatch(name), name
    assert generated.name in names, names


@pytest.mark.parametrize("limit", [16, 64])
def test_a_write_may_ask_for_another_budget(tmp_path: pathlib.Path, limit: int) -> None:
    """`max_name_length` replaces the default cap, for every structure name."""
    component = gf.components.mzi(delta_length=17)
    path = component.write(tmp_path / f"mzi_{limit}.gds", max_name_length=limit)
    for cell in gf.read_gds(str(path)):
        assert len(cell.cell_name()) <= limit, cell.cell_name()
        assert re.fullmatch(r"[A-Za-z0-9_]+", cell.cell_name()), cell.cell_name()


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_kept_names_are_oasis_n_strings(tmp_path: pathlib.Path, suffix: str) -> None:
    """Whitespace, control and non-ASCII characters in a kept name become `_`.

    OASIS cell names are n-strings (printable ASCII without spaces), and
    standard GDSII/OASIS software enforces the same set when it reads a GDS
    structure name or turns one into OASIS. Printable punctuation is kept.
    """
    cells = []
    for index, name in enumerate(("A B", "tab\tname", "caf\u00e9", "tile$0")):
        cell = gf.Component(name)
        cell.add_rectangle((1, 0), 0, 0, index + 1, 1)
        cells.append(cell)
    path = tmp_path / f"names.{suffix}"
    write = gf.write_gds if suffix == "gds" else gf.write_oas
    write(cells, str(path))
    names = sorted(cell.cell_name() for cell in gf.read_gds(str(path)))
    assert names == ["A_B", "caf_", "tab_name", "tile$0"]
    assert all(re.fullmatch(r"[\x21-\x7e]+", name) for name in names)


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_a_sanitized_name_collision_is_resolved(
    tmp_path: pathlib.Path, suffix: str
) -> None:
    """Sanitizing names resolves collisions deterministically, in either order."""
    first = gf.Component("A B")
    first.add_rectangle((1, 0), 0, 0, 1, 1)
    second = gf.Component("A_B")
    second.add_rectangle((1, 0), 0, 0, 2, 2)
    write = gf.write_gds if suffix == "gds" else gf.write_oas
    results = []
    for order in ([first, second], [second, first]):
        path = tmp_path / f"collision_{len(results)}.{suffix}"
        write(order, str(path))
        results.append(
            {cell.cell_name(): cell.area((1, 0)) for cell in gf.read_gds(str(path))}
        )
    assert results[0] == results[1] == {"A_B": 4.0, "A_B$0": 1.0}
    with pytest.raises(ValueError, match="collision.*A_B"):
        write(
            [first, second],
            str(tmp_path / f"error.{suffix}"),
            on_name_collision="error",
        )


def test_a_limited_name_spells_minus_as_m(tmp_path: pathlib.Path) -> None:
    component = gf.Component("A-B")
    component.add_rectangle((1, 0), 0, 0, 1, 1)
    default = component.write(tmp_path / "default.gds")
    limited = component.write(tmp_path / "limited.gds", max_name_length=64)
    assert [cell.cell_name() for cell in gf.read_gds(str(default))] == ["A-B"]
    assert [cell.cell_name() for cell in gf.read_gds(str(limited))] == ["AmB"]
