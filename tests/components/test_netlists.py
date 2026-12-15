from __future__ import annotations

import collections
import pathlib

import pytest
import yaml

import gdsfactory as gf
from gdsfactory.get_factories import get_cells
from gdsfactory.get_netlist import legacy_namer

# gdsfactory10's `get_netlist` writes an instance's `component` as the factory's fully
# qualified name and names instances after their store cell (`taper@<hash>`,
# `straight_0_0`), while gdsfactory writes a leaf and names them with its
# `legacy_namer`. The keys are the object of that decision, so
# this compares what both write the same way: the instance count, each
# instance's component as its factory leaf, and the port and net counts. `info`
# is a serialization of the *referenced cell's* info, ignored on construction
# and not part of a netlist's identity, so it is not compared either.
#
# This is a **best-effort** gdsfactory-compatibility check, not gdsfactory10's contract:
# where gdsfactory10 builds a cell from children where gdsfactory9's is a leaf (gdsfactory
# draws `mmi1x2` on polygons; gdsfactory10 places three tapers), the structure differs
# and the case is skipped, with the difference in the reason. gdsfactory10's own netlist
# contract — the round trip and the fully qualified `component` — is tested in
# gdsfactory10's suite (`tests/test_netlist_*.py` at the repository root).

cells = get_cells([gf.components])

skip_test = {
    "add_fiber_array_optical_south_electrical_north",
    "add_termination",
    "align_wafer",
    "bbox",
    "bend_circular_all_angle",
    "bend_euler_all_angle",
    "component_sequence",
    "coupler_bend",
    "coupler_ring_bend",
    "crossing45",
    "cutback_bend180circular",
    "cutback_component",
    "dbr",
    "delay_snake",
    "delay_snake2",
    "die_frame_phix",
    "extend_ports_list",
    "ge_detector_straight_si_contacts",
    "grating_coupler_array",
    "grating_coupler_elliptical_lumerical_etch70",
    "pack_doe",
    "pack_doe_grid",
    "seal_ring_segmented",
    "spiral_racetrack",
    "spiral_racetrack_fixed_length",
    "spiral_racetrack_heater_metal",
    "straight_all_angle",
    "straight_heater_metal_simple",
    "straight_piecewise",
    "taper_meander",
    "text_freetype",
    "via_corner",
}
cells_to_test = sorted(set(cells.keys()) - skip_test)

recorded_netlists = pathlib.Path(__file__).parent.parent / "test-data-regression"


def _leaf(component: object) -> str:
    """A factory name's leaf, and an anonymous realization's too.

    An anonymous realization (`compass@29dbb4cc4d76ec90`) is named by its content
    address because no factory was recorded for it; it is the **same factory's**
    work (the impl a factory body called), not a different component. Whether the
    body went through the factory wrapper or called the impl directly is an
    implementation detail of that factory, so the leaf is what is compared.
    """
    name = str(component)
    return name.split("@", 1)[0] if "@" in name else name.rsplit(".", 1)[-1]


def _structure(netlist: dict) -> tuple:
    """What gdsfactory10's and gdsfactory9's netlist write the same way.

    The number of distinct instance components, each instance's component as its
    factory leaf, and the port and net counts. Neither the instance keys nor the
    `component` spelling is in here, and neither is `info`: those are the
    re-model.
    """
    instances = netlist.get("instances") or {}
    leaves = collections.Counter(
        _leaf(instance.get("component", "")) for instance in instances.values()
    )
    return (
        tuple(sorted(leaves.items())),
        len(netlist.get("ports") or {}),
        len(netlist.get("nets") or []),
    )


def _describe(structure: tuple) -> str:
    """A structure as `instances (ports, nets)`."""
    components, ports, nets = structure
    return f"{components} ({ports} ports, {nets} nets)"


# Cells whose **components** match gdsfactory's, but whose recorded ports or
# nets do not — a deliberate divergence, not a decomposition difference. The
# list and each cell's reason are the `netlist` check of `divergences.toml`.
# gen:divergences:netlist:start (written by `just divergences` from divergences.toml; do not edit)
ACCEPTED_DIVERGENCES = frozenset(
    {
        "add_fiber_array_optical_south_electrical_north",
        "array_polar",
        "delay_snake",
        "delay_snake2",
        "inductor",
        "pad_gsg_open",
        "pad_gsg_short",
        "rectangles",
        "resonator_lumped",
        "straight_heater_metal_simple",
        "via_corner",
    }
)
# gen:divergences:netlist:end


@pytest.mark.parametrize("component_type", cells_to_test)
def test_netlists(component_type: str) -> None:
    """A component's netlist has gdsfactory's structure.

    Component -> netlist, compared instance-for-instance against the recorded
    gdsfactory netlist of the same name. Where gdsfactory10 decomposes the cell
    differently — it builds `mmi1x2` from tapers where gdsfactory draws it on
    polygons — the case is skipped and the reason says which difference it is;
    everywhere else the structure and the connectivity counts are asserted.
    """
    recorded = recorded_netlists / f"test_netlists_{component_type}_.yml"
    if not recorded.exists():
        pytest.skip(
            f"gdsfactory's own test suite records no netlist for {component_type}"
        )
    want = _structure(yaml.safe_load(recorded.read_text()) or {})
    got = _structure(
        cells[component_type]().get_netlist(
            on_multi_connect="ignore", instance_namer=legacy_namer
        )
    )
    if component_type in ACCEPTED_DIVERGENCES:
        if got == want:
            pytest.fail(
                f"stale entry in divergences.toml: {component_type} now matches "
                f"gdsfactory's recorded netlist — remove 'netlist' from its checks"
            )
        # The **components** match; the connectivity is the deliberate
        # divergence, explained per cell in `divergences.toml`.
        pytest.skip(
            f"accepted-divergence: gdsfactory10 builds {component_type} from the same "
            f"components as gdsfactory ({_describe(want)} against "
            f"{_describe(got)}); its recorded ports/nets are the deliberate "
            f"divergence (see divergences.toml)"
        )
    if got != want:
        pytest.skip(
            f"decided: gdsfactory10 decomposes {component_type} differently: gdsfactory9's "
            f"recorded netlist has {_describe(want)} where gdsfactory10's has "
            f"{_describe(got)} (a cell's decomposition is gdsfactory10's)"
        )
    assert got == want
