from __future__ import annotations

import pytest
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.difftest import difftest


@gf.cell
def sample_fiber_array() -> Component:
    component = gf.components.coupler(gap=0.2, length=5.0)
    return gf.routing.add_fiber_array(component=component)


@gf.cell
def sample_excluded_ports() -> Component:
    component = gf.components.crossing()
    return gf.routing.add_fiber_array(component=component, excluded_ports=["o1"])


@gf.cell
def sample_fiber_single() -> Component:
    c = gf.components.coupler(gap=0.244, length=5.67)
    return gf.routing.add_fiber_single(component=c)


components = [sample_fiber_array, sample_fiber_single, sample_excluded_ports]


@pytest.fixture(params=components)
def component(request: pytest.FixtureRequest) -> Component:
    return request.param()  # type: ignore[no-any-return]


def test_gds(component: Component) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    settings = component.to_dict()
    data_regression.check(settings)


def _routed_device_port(c: Component, device: Component, port: gf.Port) -> str:
    """Follow the waveguide from a fiber port's grating to the device port."""
    insts = list(c.insts)

    def key(p: gf.Port) -> tuple[float, float]:
        return round(p.x, 3), round(p.y, 3)

    at: dict[tuple[float, float], list[tuple[int, str]]] = {}
    for i, inst in enumerate(insts):
        for p in inst.ports:
            at.setdefault(key(p), []).append((i, p.name or ""))
    target = next(i for i, inst in enumerate(insts) if inst.cell.name == device.name)
    current = next(
        i
        for i, inst in enumerate(insts)
        if i != target and any(key(p) == key(port) for p in inst.ports)
    )
    name = "o1"
    for _ in range(len(insts)):
        current, name = next(
            (i, p) for i, p in at[key(insts[current].ports[name])] if i != current
        )
        if current == target:
            return name
        name = next(p.name for p in insts[current].ports if p.name != name) or ""
    raise AssertionError(f"No route from {port.name} to {device.name}")


DEVICES = {
    "spiral": {"length": 80, "n_loops": 3, "spacing": 8},
    "mmi2x2": {},
    "ring_double": {},
    "coupler": {},
    "crossing": {},
}


@pytest.mark.parametrize("name", list(DEVICES))
@pytest.mark.parametrize("auto_taper", [False, True])
def test_fiber_port_names_follow_routes(name: str, auto_taper: bool) -> None:
    """Each fiber port is named after the device port that its route reaches."""
    device = gf.get_component(name, **DEVICES[name])
    xs = gf.cross_section.strip(width=0.8) if auto_taper else "strip"
    c = gf.routing.add_fiber_array(device, with_loopback=False, cross_section=xs)
    names = [p.name for p in c.ports]
    assert sorted(names) == sorted(p.name for p in device.ports)
    for port in c.ports:
        assert _routed_device_port(c, device, port) == port.name


def test_fiber_port_names_skip_excluded_ports() -> None:
    device = gf.components.crossing()
    c = gf.routing.add_fiber_array(device, with_loopback=False, excluded_ports=["o1"])
    fiber_ports = [p for p in c.ports if p.port_type.startswith("vertical")]
    assert sorted(p.name for p in fiber_ports) == ["o2", "o3", "o4"]
    for port in fiber_ports:
        assert _routed_device_port(c, device, port) == port.name
