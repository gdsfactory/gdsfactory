"""Randomized parity: the local gdsfactory vs the pinned gdsfactory9 reference.

`ported/tests/components/test_components.py` diffs each cell at its **default**
arguments against frozen reference GDS. This test complements it: Hypothesis
draws a **cell at random from the whole library**, perturbs a few of its numeric
arguments away from their defaults, builds the local SDK and the pinned gdsfactory9
reference with the same settings, and compares them.

The local SDK *is* `gdsfactory`, so gdsfactory9 cannot be imported
beside it. gdsfactory9 is built by the subprocess oracle in `upstream/`
(`upstream/upstream.py`), which returns a bundle — GDS bytes, ports, bbox,
netlist, info — and the two bundles are compared. Geometry is XOR-compared
exactly as before; ports move from live objects to serialized data.

Divergences are bucketed, not hidden:

- **identical** — pass;
- **diverged** — a sliver (IoU >= 0.99; the SDK rounds independently of
  gdsfactory9, the class the ported suite records as `SLIVER_DIVERGENCE`) — a
  warning, not a failure;
- **different** geometry, a **port** difference beyond 2 dbu, or a cell that
  **fails to build locally where gdsfactory9 builds** — a failure.

Needs the gdsfactory9 environment (`just upstream-venv`) and the ported `test` group, so
it runs under

    just parity                 # renewed random examples each run
    just parity 5000            # a bigger budget
    just parity 5000 --hypothesis-seed=12345   # reproduce one run

A run is random by default. The report names each divergent cell and the exact
kwargs that drew it; pass the same `--hypothesis-seed` to replay a run.

The cells allowed to differ are listed in `divergences.toml`; the model-level
divergences are the pages under `docs/migration/divergences/`, and the ported
suite's dispositions are in `ported/tests/LEDGER.md`.
"""

import inspect
import os
import pathlib
import sys
import tempfile
import warnings

import pytest

pytest.importorskip("hypothesis")

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "upstream"))
import upstream

if not upstream.available():
    pytest.skip(
        "the gdsfactory9 oracle is not installed; run `just upstream-venv`",
        allow_module_level=True,
    )

from collections.abc import Mapping
from typing import TypedDict

import gdsfactory as gf
import hypothesis.strategies as st
import kfactory as kf
from hypothesis import HealthCheck, given, settings
from hypothesis.strategies import DataObject, SearchStrategy

kf.config.write_kfactory_settings = False
from gdsfactory.difftest import classify
from gdsfactory.get_factories import get_cells

TMP = pathlib.Path(tempfile.mkdtemp(prefix="gdsf-parity-"))
PORT_TOL = 2.0001e-3  # 2 dbu

_LOCAL_NAMES = set(get_cells([gf.components]))
_UPSTREAM_NAMES = set(upstream.components())

# A cell whose geometry is the **live clock** cannot be compared at all:
# `version_stamp` stamps `datetime.now()` down to the second
# (`component_functions/pcms/version_stamp.py`), so the local and the gdsfactory9
# build differ whenever they straddle a second — a red that says nothing about
# either. It is left out of the sweep rather than tolerated, so its draws never
# masquerade as a divergence. The list is the `parity` check of
# `divergences.toml`.
# gen:divergences:parity:start (written by `just divergences` from divergences.toml; do not edit)
_TIME_DEPENDENT = frozenset(
    {
        "add_fiber_array_optical_south_electrical_north",
        "array_polar",
        "awg",
        "bend_modified_hermite",
        "bend_modified_hermite_all_angle",
        "coupler_adiabatic",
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
        "grating_coupler_loss",
        "mzi_pads_center",
        "polarization_splitter_rotator",
        "ring_double_pn",
        "ring_single_pn",
        "spiral_double",
        "spiral_racetrack_fixed_length",
        "splitter_tree",
        "staircase",
        "straight_heater_doped_strip",
        "straight_heater_meander_doped",
        "switch_tree",
        "taper_adiabatic",
        "text_freetype",
        "torus_wave",
        "version_stamp",
        "via_stack_heater_meander_doped",
        "wire_corner45",
    }
)
# gen:divergences:parity:end

_all_cells = tuple(sorted((_LOCAL_NAMES & _UPSTREAM_NAMES) - _TIME_DEPENDENT))

# `GDSF_PARITY_CELLS=cutback_component,ring_asymmetric` restricts the sweep to
# those cells (`just parity-cell cutback_component 500`).
SELECTED = tuple(
    name
    for name in os.environ.get("GDSF_PARITY_CELLS", "").replace(",", " ").split()
    if name
)
if SELECTED:
    unknown = [name for name in SELECTED if name not in _all_cells]
    if unknown:
        raise ValueError(f"GDSF_PARITY_CELLS names unknown cells: {unknown}")
    ALL_CELLS = tuple(name for name in _all_cells if name in SELECTED)
else:
    ALL_CELLS = _all_cells

# `GDSF_PARITY_EXAMPLES` (the `just parity` argument) is the sweep budget; unset
# means a couple of draws per cell, or many for a selected cell.
SWEEP_DEFAULT = 500 * len(ALL_CELLS) if SELECTED else 2 * len(_all_cells)
SWEEP_EXAMPLES = int(os.environ.get("GDSF_PARITY_EXAMPLES") or SWEEP_DEFAULT)
TABLE_EXAMPLES = int(os.environ.get("GDSF_PARITY_TABLE_EXAMPLES") or "10")

SLIVERS: set[str] = set()
ADVISORY: dict[str, str] = {}
DIVERGENCES: dict[str, str] = {}


def _floats(lo: float, hi: float, places: int = 3) -> SearchStrategy[float]:
    return st.floats(
        min_value=lo, max_value=hi, allow_nan=False, allow_infinity=False
    ).map(lambda v: round(v, places))


def _specs[T](*names: T) -> SearchStrategy[T]:
    return st.sampled_from(list(names))


# Argument shapes a numeric perturbation cannot reach: swapping a
# `bend`/`bend180`/`straight`/`s_bend` spec, the `layer`/`width` ->
# `cross_section` translation, and a `None` default, which `_numeric_params`
# skips (so `_draw_kwargs` never probes it).
_CASES = {
    "bend_circular180": dict(radius=_floats(4.0, 30.0), width=_floats(0.3, 2.0)),
    "bend_euler180": dict(radius=_floats(4.0, 30.0), width=_floats(0.3, 2.0)),
    "taper_terminator": dict(length=_floats(2.0, 30.0), width1=_floats(0.3, 2.0)),
    "compass": dict(port_inclusion=_floats(0.0, 1.0)),
    "pad": dict(port_inclusion=_floats(0.0, 20.0)),
    "wire_straight": dict(length=_floats(5.0, 100.0), width=_floats(1.0, 20.0)),
    "litho_ruler": dict(
        height=_floats(1.0, 5.0), width=_floats(0.2, 2.0), spacing=_floats(1.0, 8.0)
    ),
    "ring": dict(
        radius=_floats(5.0, 40.0), width=_floats(0.3, 3.0), angle=_floats(20.0, 360.0)
    ),
    "mmi1x2": dict(
        width_taper=_floats(0.5, 2.0),
        length_taper=_floats(2.0, 20.0),
        width_mmi=_floats(1.5, 6.0),
        gap_mmi=_floats(0.15, 1.0),
    ),
    "ring_asymmetric": dict(
        radius=_floats(5.0, 30.0),
        length_x=_floats(0.0, 10.0),
        length_y=_floats(0.0, 10.0),
        bend=_specs("bend_circular", "bend_euler"),
    ),
    "spiral": dict(
        length=_floats(20.0, 200.0),
        spacing=_floats(1.0, 8.0),
        n_loops=st.integers(2, 8),
        bend=_specs("bend_euler", "bend_circular"),
    ),
    "delay_snake": dict(
        length=_floats(200.0, 1000.0),
        n=st.integers(2, 8),
        bend180=_specs("bend_euler180", "bend_circular180"),
    ),
    "taper_electrical": dict(width2=_floats(0.3, 2.0)),
    "straight_pin_slot": dict(via_stack_slab_width=_floats(2.0, 20.0)),
    "straight_pn_slot": dict(via_stack_slab_width=_floats(2.0, 20.0)),
    "mzi_lattice_mmi": dict(mzi=_specs("mzi", "mzi2x2_2x2", "mzi_coupler")),
    "via_stack": dict(layer_offsets=_specs((1.0, 1.0), (1.0, 1.0, 1.0))),
    "bend_modified_hermite": dict(
        width1=st.sampled_from([None, 0.0, 1.0]),
        width2=st.sampled_from([None, 0.0, 1.0]),
    ),
    "coupler_adiabatic": dict(
        length2=st.just(30.0),
        dw=st.just(0.06),
        output_wg_sep=st.just(1.8),
    ),
    "flux_qubit_asymmetric": dict(alpha_junction_width=st.just(0.175)),
    "inductor": {},
    "snspd": dict(wire_pitch=st.just(0.405)),
}


def _params(name: str) -> Mapping[str, inspect.Parameter]:
    """The local factory's signature (the mirror guarantees it is gdsfactory9's)."""
    return inspect.signature(getattr(gf.components, name)).parameters


def _numeric_params(name: str) -> list[tuple[str, float, str]]:
    """The numeric parameters with a nonzero default.

    A zero default is a sentinel (``npoints=0`` means "sample the path"), not a
    value to nudge: doubling it would draw 1-2 points, which builds a degenerate
    bend (a huge or empty path) that gdsfactory9 and gdsfactory10 round differently.
    """
    out: list[tuple[str, float, str]] = []
    for param_name, param in _params(name).items():
        default = param.default
        if isinstance(default, bool):
            continue
        if isinstance(default, int) and default != 0:
            out.append((param_name, int(default), "int"))
        elif isinstance(default, float) and default != 0.0:
            out.append((param_name, float(default), "float"))
    return out


def _draw_kwargs(name: str, data: DataObject) -> dict[str, object]:
    """A few numeric defaults nudged: 0.6x-1.5x for a float, half-to-double for
    an int. Nothing is drawn for a cell with no such parameter."""
    params = _numeric_params(name)
    if not params:
        return {}
    count = data.draw(st.integers(0, min(3, len(params))))
    if count == 0:
        return {}
    picked = data.draw(
        st.lists(
            st.sampled_from(params),
            min_size=count,
            max_size=count,
            unique_by=lambda p: p[0],
        )
    )
    kwargs = {}
    for param_name, default, kind in picked:
        if kind == "int" and isinstance(default, int):
            low, high = max(1, default // 2), max(2, default * 2)
            kwargs[param_name] = data.draw(st.integers(low, high))
        else:
            low, high = sorted((default * 0.6, default * 1.5))
            kwargs[param_name] = round(
                data.draw(st.floats(low, high, allow_nan=False, allow_infinity=False)),
                3,
            )
    return kwargs


class _OraclePort(TypedDict):
    name: str
    center: tuple[float, float]
    orientation: float
    width: float


_Port = tuple[str, float, float, float, float]


def _ports_up(ports: list[_OraclePort]) -> list[_Port]:
    out = []
    for port in ports:
        center = port["center"]
        out.append(
            (
                port["name"],
                center[0],
                center[1],
                float(port["orientation"]),
                float(port["width"]),
            )
        )
    return sorted(out)


def _ports_local(component: gf.Component) -> list[_Port]:
    return sorted(
        (p.name, p.x, p.y, float(p.orientation), float(p.width))
        for p in component.ports
    )


def _ports_close(up: list[_Port], local: list[_Port]) -> bool:
    if [p[0] for p in up] != [p[0] for p in local]:
        return False
    for a, b in zip(up, local):
        if abs(a[1] - b[1]) > PORT_TOL or abs(a[2] - b[2]) > PORT_TOL:
            return False
        if abs(a[3] - b[3]) > 1e-6 or abs(a[4] - b[4]) > PORT_TOL:
            return False
    return True


def _write_gdsf(component: gf.Component, path: str | pathlib.Path) -> None:
    from gdsfactory import _store
    from gdsfactory._gdsf import write_gds

    write_gds(_store(), [component], str(path))


def _translate(name: str, up_kwargs: dict[str, object]) -> dict[str, object]:
    """gdsfactory9 kwargs -> local kwargs, mapping `layer`/`width` to `cross_section`."""
    params = _params(name)
    translated = {k: v for k, v in up_kwargs.items() if k in params}
    missing_layer = "layer" in up_kwargs and "layer" not in params
    missing_width = "width" in up_kwargs and "width" not in params
    if "cross_section" in params and (missing_layer or missing_width):
        override = {}
        if missing_width and up_kwargs.get("width") is not None:
            override["width"] = up_kwargs["width"]
        if missing_layer and up_kwargs.get("layer") is not None:
            override["layer"] = up_kwargs["layer"]
        translated["cross_section"] = gf.get_cross_section(
            params["cross_section"].default, **override
        )
    return translated


def _compare(name: str, up_kwargs: dict[str, object]) -> str:
    local_kwargs = _translate(name, up_kwargs)
    try:
        up = upstream.build(
            f"gdsfactory.components.{name}", up_kwargs, name=name, out_dir=TMP
        )
    except RuntimeError:
        try:
            getattr(gf.components, name)(**local_kwargs)
        except Exception:
            return "both-reject"
        return "upstream-reject"
    try:
        component = getattr(gf.components, name)(**local_kwargs)
    except Exception as exc:
        return f"local-build-failure ({type(exc).__name__})"
    if not _ports_close(_ports_up(up["ports"]), _ports_local(component)):
        return "port-difference"

    local_path = TMP / f"gdsf_{name}.gds"
    _write_gdsf(component, local_path)
    bucket, _ = classify(pathlib.Path(up["gds"]), local_path)
    return bucket


@settings(
    max_examples=SWEEP_EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck)
)
@given(data=st.data())
def test_upstream_parity(data: DataObject) -> None:
    """A random cell from the whole library, a few arguments nudged."""
    name = data.draw(st.sampled_from(ALL_CELLS), label="cell")
    up_kwargs = _draw_kwargs(name, data)
    _record(name, up_kwargs, _compare(name, up_kwargs))


# `_CASES` swaps a spec on cells whose numeric draws are muted; a cell with an
# accepted parity divergence (`_TIME_DEPENDENT`) is left out here too, as it is
# out of `ALL_CELLS` above.
_SPEC_CELLS = tuple(name for name in _CASES if name not in _TIME_DEPENDENT)


@pytest.mark.parametrize("name", _SPEC_CELLS)
@settings(
    max_examples=TABLE_EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck)
)
@given(data=st.data())
def test_upstream_parity_specs(name: str, data: DataObject) -> None:
    """The spec swaps (`bend`, `bend180`, `s_bend`) a numeric draw cannot reach."""
    if SELECTED:
        pytest.skip("GDSF_PARITY_CELLS: only the selected cells are swept")
    up_kwargs = {
        key: data.draw(strategy, label=key) for key, strategy in _CASES[name].items()
    }
    _record(name, up_kwargs, _compare(name, up_kwargs))


def _record(name: str, up_kwargs: dict[str, object], outcome: str) -> None:
    if outcome == "diverged":
        SLIVERS.add(name)
    elif outcome in ("both-reject", "upstream-reject"):
        ADVISORY[name] = outcome
    elif outcome != "identical":
        DIVERGENCES.setdefault(name, f"{up_kwargs}: {outcome}")


def test_parity_warnings() -> None:
    """Slivers and gdsfactory9-only rejections are reported, not failed."""
    if SLIVERS:
        warnings.warn(
            f"sliver-scale geometry divergence (tolerated) in {len(SLIVERS)} cell(s): "
            + ", ".join(sorted(SLIVERS)),
            UserWarning,
            stacklevel=1,
        )
    for name, outcome in sorted(ADVISORY.items()):
        warnings.warn(f"{name}: {outcome} (tolerated)", UserWarning, stacklevel=1)


def test_parity_divergences() -> None:
    """Every real divergence the run drew, reported at once."""
    assert not DIVERGENCES, "parity divergences:\n" + "\n".join(
        f"  {name}: {detail}" for name, detail in sorted(DIVERGENCES.items())
    )
