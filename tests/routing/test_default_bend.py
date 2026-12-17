"""One declared bend, used by every router that names none."""

from __future__ import annotations

import pathlib
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import gdsfactory as gf
import pytest
from gdsfactory import _context
from gdsfactory.routing.utils import (
    BendPortTypeError,
    get_default_bend,
    set_default_bend,
)


@pytest.fixture(autouse=True)
def _clear_declared_bends() -> object:
    """Every test starts and ends with nothing declared."""
    for domain in ("optical", "electrical", "unspecified"):
        set_default_bend(None, domain=domain)
    yield
    for domain in ("optical", "electrical", "unspecified"):
        set_default_bend(None, domain=domain)


def _route_single() -> tuple[object, list[str]]:
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], cross_section=xs
    )
    return route, [inst.cell.name for inst in route.instances]


def _route_bundle() -> list[str]:
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    (route,) = gf.routing.route_bundle(
        c, [source.ports["o2"]], [target.ports["o1"]], cross_section=xs
    )
    return [inst.cell.name for inst in route.instances]


def _bends(names: list[str]) -> list[str]:
    return [name for name in names if "bend" in name or "wire_corner" in name]


def test_nothing_declared_keeps_the_rule() -> None:
    """With nothing declared the router places gdsfactory's default."""
    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_euler"
    assert get_default_bend("electrical", None) == "wire_corner"
    _, names = _route_single()
    assert all("bend_euler" in name for name in _bends(names))


def test_a_declared_bend_is_what_route_single_places() -> None:
    """One call changes the bend `route_single` places."""
    set_default_bend("bend_circular")
    _, names = _route_single()
    assert _bends(names)
    assert all("bend_circular" in name for name in _bends(names))


def test_a_declared_bend_is_what_route_bundle_places() -> None:
    """The same call changes the bend `route_bundle` places."""
    set_default_bend("bend_circular")
    names = _bends(_route_bundle())
    assert names
    assert all("bend_circular" in name for name in names)


def test_a_built_cell_can_be_declared() -> None:
    """The declared value may be a fixed cell, not only a factory name."""
    bend = gf.components.bend_circular(radius=10.0)
    set_default_bend(bend)
    _, names = _route_single()
    assert _bends(names)


def test_an_explicit_bend_still_wins() -> None:
    """A call site's `bend=` overrides the declaration."""
    set_default_bend("bend_euler")
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    route = gf.routing.route_single(
        c,
        source.ports["o2"],
        target.ports["o1"],
        bend=gf.components.bend_circular(radius=10.0),
        cross_section=xs,
    )
    assert all(
        "bend_circular" in name
        for name in _bends([i.cell.name for i in route.instances])
    )


def test_domains_are_independent() -> None:
    """An optical declaration leaves an electrical route's wire corner alone."""
    set_default_bend("bend_circular")
    assert get_default_bend("electrical", gf.get_cross_section("metal_routing")) in (
        "wire_corner",
        "wire_corner_sections",
    )

    c = gf.Component()
    metal = gf.get_cross_section("metal_routing", width=10)
    source = c << gf.components.straight(length=20, cross_section=metal)
    target = c << gf.components.straight(length=20, cross_section=metal)
    target.move((120, 80))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], cross_section=metal
    )
    assert all(
        "wire_corner" in name for name in _bends([i.cell.name for i in route.instances])
    )


def test_unspecified_covers_a_domain_that_declares_nothing() -> None:
    """`domain="unspecified"` is the fallback for any undeclared domain."""
    set_default_bend("bend_circular", domain="unspecified")
    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_circular"


def test_setting_none_restores_the_rule() -> None:
    """A project can hand the decision back to gdsfactory."""
    set_default_bend("bend_circular")
    set_default_bend(None)
    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_euler"
    _, names = _route_single()
    assert all("bend_euler" in name for name in _bends(names))


def _module(name: str, file: pathlib.Path) -> types.ModuleType:
    """A module bound to `file`, so a project's walk can place it."""
    module = types.ModuleType(name)
    module.__file__ = str(file)
    return module


def _project_declares(
    monkeypatch: pytest.MonkeyPatch,
    root: pathlib.Path,
    declarations: dict[str, object],
    *,
    module: str = "pkg.cells.mzi",
) -> None:
    """A temp project binding `DEFAULT_BEND` in `declarations`, as the build's.

    `declarations` maps a package module to the value it declares, so a flavor
    can declare its own next to the project's.
    """
    (root / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    for name, declared in declarations.items():
        directory = root.joinpath(*name.split("."))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("")
        bound = _module(name, directory / "__init__.py")
        setattr(bound, "DEFAULT_BEND", declared)
        monkeypatch.setitem(sys.modules, name, bound)
    # Every package between the project's and the declaring module's, so the
    # ancestry walk has the modules a real import would have loaded.
    for depth in range(1, module.count(".") + 1):
        name = ".".join(module.split(".")[:depth])
        if name in declarations:
            continue
        directory = root.joinpath(*name.split("."))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("")
        monkeypatch.setitem(sys.modules, name, _module(name, directory / "__init__.py"))
    file = root.joinpath(*module.split(".")).with_suffix(".py")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("")
    monkeypatch.setitem(sys.modules, module, _module(module, file))
    monkeypatch.setattr(_context, "current_module", lambda: module)
    monkeypatch.setattr(_context, "current_project", lambda: str(root))


def test_a_project_declaration_is_what_the_router_places(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`DEFAULT_BEND` in the project's package is read at build time."""
    _project_declares(monkeypatch, tmp_path, {"pkg": "bend_circular"})

    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_circular"
    _, names = _route_single()
    assert _bends(names)
    assert all("bend_circular" in name for name in _bends(names))


def test_a_project_declaration_is_seen_from_a_worker_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A build on another thread sees it: the declaration is the project's."""
    _project_declares(monkeypatch, tmp_path, {"pkg": "bend_circular"})

    with ThreadPoolExecutor(max_workers=1) as pool:
        names = pool.submit(_route_bundle).result()
    assert _bends(names)
    assert all("bend_circular" in name for name in _bends(names))


def test_the_flavor_that_declares_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A flavor's own declaration beats its project's, as its layer map does."""
    _project_declares(
        monkeypatch,
        tmp_path,
        {"pkg": "bend_circular", "pkg.si220": "bend_euler"},
        module="pkg.si220.cells.mzi",
    )

    assert get_default_bend("optical", gf.get_cross_section("strip")) == "bend_euler"
    _, names = _route_single()
    assert all("bend_euler" in name for name in _bends(names))


def test_a_project_declaration_beats_the_setter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`set_default_bend` is the fallback below the project's declaration."""
    set_default_bend("bend_s")
    _project_declares(monkeypatch, tmp_path, {"pkg": "bend_circular"})

    _, names = _route_single()
    assert all("bend_circular" in name for name in _bends(names))


def test_a_project_declaration_leaves_an_electrical_route_its_corner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """It takes the Euler bend's place, not the profile's wire corner."""
    _project_declares(monkeypatch, tmp_path, {"pkg": "bend_circular"})

    assert get_default_bend("electrical", gf.get_cross_section("metal_routing")) in (
        "wire_corner",
        "wire_corner_sections",
    )


def test_the_setter_is_not_seen_from_a_thread_started_afterwards() -> None:
    """Why it is only the fallback: a worker starts with an empty context."""
    set_default_bend("bend_circular")
    xs = gf.get_cross_section("strip")
    assert get_default_bend("optical", xs) == "bend_circular"

    with ThreadPoolExecutor(max_workers=1) as pool:
        seen = pool.submit(get_default_bend, "optical", xs).result()
    assert seen == "bend_euler"


def test_add_fiber_array_places_the_new_bend_after_a_declaration() -> None:
    """`bend=None` still records which bend was placed: a rebuild follows it."""

    def placed() -> list[str]:
        component = gf.routing.add_fiber_array(gf.components.straight(length=20))
        return _bends([instance.cell.name for instance in component.insts])

    first = placed()
    set_default_bend("bend_circular")
    second = placed()
    assert first and len(set(first)) == 1
    assert set(first) != set(second)
    assert all("bend_circular" in name for name in second)


def test_route_south_places_a_declared_fixed_cell() -> None:
    """A declared built `Component` is a bend `route_south` can use."""
    set_default_bend(gf.components.bend_circular(radius=10.0))
    c = gf.Component()
    cr = c << gf.components.straight(length=10)

    routes = gf.routing.route_south(c, cr)
    assert len(routes) == 1
    assert any("bend_circular" in instance.cell.name for instance in c.insts)


def test_route_south_suggests_a_declared_fixed_cell_by_its_name() -> None:
    """A fixed cell has no factory name; the hint names the cell it is."""
    declared = gf.Component("bend_fixed_W0p5")
    for name, center, orientation in (
        ("o1", (0, 0), 180),
        ("o2", (10, 10), 90),
    ):
        declared.add_port(
            name=name,
            center=center,
            width=0.5,
            orientation=orientation,
            port_type="optical",
            layer=(1, 0),
        )
    set_default_bend(declared)
    c = gf.Component()
    cr = c << gf.components.mmi1x2()

    with pytest.raises(BendPortTypeError, match=declared.name):
        gf.routing.route_south(c, cr, bend=gf.components.mmi1x2())


def test_a_declared_bend_is_part_of_the_project_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Editing it moves the process, so the cells a store cached rebuild."""
    from gdsfactory.technology.layer_map import LayerMap

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pkgbend"\n')
    package = tmp_path / "pkgbend"
    package.mkdir()
    (package / "__init__.py").write_text("")
    bound = _module("pkgbend", package / "__init__.py")
    setattr(bound, "DEFAULT_BEND", "bend_circular")
    monkeypatch.setitem(sys.modules, "pkgbend", bound)
    layers_module = _module("pkgbend.layers", package / "layers.py")
    setattr(layers_module, "LAYER", LayerMap("pkgbend", WG=(1, 0)))
    monkeypatch.setitem(sys.modules, "pkgbend.layers", layers_module)
    cells = package / "cells"
    cells.mkdir()
    (cells / "__init__.py").write_text("")
    monkeypatch.setitem(
        sys.modules, "pkgbend.cells", _module("pkgbend.cells", cells / "__init__.py")
    )
    monkeypatch.setitem(
        sys.modules,
        "pkgbend.cells.mzi",
        _module("pkgbend.cells.mzi", cells / "mzi.py"),
    )

    def routing_bend() -> str:
        _context._process_entries.cache_clear()
        return dict(_context._process_entries("pkgbend.cells.mzi", "pkgbend.layers"))[
            "routing_bend"
        ]

    declared = routing_bend()
    setattr(bound, "DEFAULT_BEND", "bend_euler")
    assert declared != routing_bend()
