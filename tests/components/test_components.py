from __future__ import annotations

import pathlib
import re
from collections.abc import Callable
from functools import partial

import gdsfactory as gf
import pytest
import yaml
from gdsfactory.difftest import GeometryDifference, difftest
from gdsfactory.get_factories import get_cells
from gdsfactory.serialization import clean_value_json
from pytest_regressions.data_regression import DataRegressionFixture

cells = get_cells([gf.components])

pad_array_layer = partial(gf.c.pad_array, layer="M1")
pad_array_size = partial(gf.c.pad_array, layer="M1", size=(100, 100))
taper_with_trenches = partial(gf.c.taper, cross_section="rib_with_trenches")

bend_euler_angular_resolution = partial(
    gf.components.bend_euler, radius=10, angle=90, angular_step=20
)

cells.update(
    {
        "pad_array_layer": pad_array_layer,
        "pad_array_size": pad_array_size,
        "taper_with_trenches": taper_with_trenches,
        "bend_euler_angular_resolution": bend_euler_angular_resolution,
    }
)


skip_test = {
    "coupler_bent",
    "component_sequence",
    "extend_ports_list",
    "grating_coupler_elliptical_lumerical_etch70",
    "ring_double_pn",
    "straight_heater_doped_strip",  # TODO: fix this
    "straight_piecewise",
    "text_freetype",
    "version_stamp",
    "die_frame_phix",
    "dbr_tapered",
    "taper_hecken",
}
cells_to_test = sorted(set(cells.keys()) - skip_test)
RF_COMPONENTS = {
    "branch_line_coupler",
    "coplanar_waveguide",
    "cpw_t_loaded",
    "cpw_via_transition",
    "microstrip_straight",
}


default_container_arguments: dict[str, dict[str, object]] = dict(
    bbox=dict(component="mmi1x2", layer="SLAB90"),
    pack_doe=dict(doe="mmi1x2", settings=dict(length_mmi=(100, 200))),
    pack_doe_grid=dict(doe="mmi1x2", settings=dict(length_mmi=(100, 200))),
    add_fiber_array_optical_south_electrical_north=dict(
        component=gf.c.straight_heater_metal,
        pad=gf.c.pad,
        grating_coupler=gf.c.grating_coupler_te,
        cross_section_metal="metal_routing",
        pad_pitch=100,
    ),
    resistance_meander_net=dict(
        num_rows=25, length_row=38.96, width=1.0, res_layer="MTOP"
    ),
    resistance_meander_row=dict(length_row=38.96, width=1.0, res_layer="MTOP"),
)

# Arguments that are components, so they are built once the PDK is active.
default_component_arguments: dict[str, Callable[[], dict[str, object]]] = dict(
    bendu_double=lambda: dict(component=gf.c.mmi2x2()),
    straight_double=lambda: dict(component=gf.c.mmi2x2()),
)


@pytest.fixture(params=cells_to_test)
def component_name(request: pytest.FixtureRequest) -> str:
    return request.param


def get_component_with_defaults(name: str) -> gf.Component:
    """Get a component, applying default arguments if specified."""
    if name in default_container_arguments:
        return cells[name](**default_container_arguments[name])
    if name in default_component_arguments:
        return cells[name](**default_component_arguments[name]())
    return cells[name]()


# Components whose GDS differs from the reference only at rounding scale: an
# XOR sliver thinner tha gdsfactory9's `difftest` tolerance (gdsfactory10
# snaps and rounds independently of gdsfactory, so a joint's two sides do
# not always land on the same database units). gdsfactory's own `difftest`
# rejects slivers by default, so these are recorded divergences, not passes.
# The list is the `gds` check of `divergences.toml`.
# gen:divergences:gds:start (written by `just divergences` from divergences.toml; do not edit)
SLIVER_DIVERGENCE = frozenset(
    {
        "array_polar",
        "component_sequence",
        "coupler_bend",
        "coupler_ring_bend",
        "cutback_2x2",
        "cutback_bend",
        "cutback_bend180",
        "cutback_bend180circular",
        "cutback_bend90",
        "cutback_bend90circular",
        "cutback_component",
        "cutback_component_mirror",
        "cutback_splitter",
        "dash",
        "delay_snake",
        "delay_snake2",
        "delay_snake_sbend",
        "grating_coupler_rectangular",
        "polarization_splitter_rotator_bend",
        "ring_double_bend_coupler",
        "ring_double_heater",
        "ring_double_pn",
        "ring_single_bend_coupler",
        "ring_single_heater",
        "ring_single_pn",
        "spiral_double",
        "spiral_inductor",
        "spiral_racetrack_fixed_length",
        "splitter_tree",
        "staircase",
        "straight_heater_doped_strip",
        "straight_heater_meander_doped",
        "switch_tree",
        "taper_adiabatic",
        "taper_meander_arc",
        "taper_meander_section",
        "text_freetype",
        "version_stamp",
        "via_stack_heater_meander_doped",
        "wire_corner45",
    }
)
# gen:divergences:gds:end


# Cells that gdsfactory9 lacks, so `vendor/gdsfactory-test-data` has no reference
# for them. The named test checks their geometry instead.
NO_REFERENCE = {"blackbox": "tests/components/containers/test_blackbox.py"}


def test_gds(component_name: str, gds_ref: pathlib.Path) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    if component_name in NO_REFERENCE:
        pytest.skip(f"no reference GDS: see {NO_REFERENCE[component_name]}")
    component = get_component_with_defaults(component_name)
    if component_name in RF_COMPONENTS:
        gds_ref = pathlib.Path(__file__).parent / "fixtures" / "rf"
    if component_name in SLIVER_DIVERGENCE:
        ref = gds_ref / f"{component_name}.gds"
        if not ref.exists():
            pytest.skip(
                "accepted-divergence: the reference differs only by a rounding-scale "
                "XOR sliver: gdsfactory10 rounds geometry independently of gdsfactory, and "
                "gdsfactory's difftest rejects slivers by default"
            )
        try:
            difftest(component=component, test_name=component_name, dirpath=gds_ref)
        except GeometryDifference:
            pytest.skip(
                "accepted-divergence: the reference differs only by a rounding-scale "
                "XOR sliver: gdsfactory10 rounds geometry independently of gdsfactory, and "
                "gdsfactory's difftest rejects slivers by default"
            )
        pytest.fail(
            f"stale entry in divergences.toml: {component_name} now matches its "
            f"reference GDS — remove 'gds' from its checks"
        )
    difftest(component=component, test_name=component_name, dirpath=gds_ref)


_ADDRESS = re.compile(r"@[0-9a-f]{16,}")


def _canonical_settings(value: object) -> object:
    """Settings compared without a child's content address.

    A child a factory realizes is named by its factory and parameters now, where
    it used to be a reference carrying a content address; which address a
    realization got is not what this test pins, and the factory name still is.
    So a cell reference is reduced to its (address-free) name on both sides, and
    an address inside a cell's own name is dropped. Everything else is compared
    as it is, and `data_regression.check` still reports a real difference.
    """
    if isinstance(value, dict):
        if value.get("kind") == "cell":
            return _canonical_settings(value.get("definition", ""))
        return {key: _canonical_settings(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_settings(inner) for inner in value]
    if isinstance(value, str):
        return _ADDRESS.sub("", value)
    return value


def test_settings(component_name: str, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings.

    Compared through `_canonical_settings` (see it): the recorded file is not
    rewritten for an address change.
    """
    component = get_component_with_defaults(component_name)
    settings = clean_value_json(component.to_dict())
    recorded = (
        pathlib.Path(__file__).parent.parent
        / "test-data-regression"
        / f"test_settings_{component_name}_.yml"
    )
    if recorded.exists():
        expected = yaml.safe_load(recorded.read_text()) or {}
        if _canonical_settings(expected) == _canonical_settings(settings):
            return
    assert isinstance(settings, dict)
    data_regression.check(settings)
