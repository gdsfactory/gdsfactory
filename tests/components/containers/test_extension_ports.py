"""Extension terminal selection is independent of source terminal selection."""

import gdsfactory as gf
import pytest


def _device() -> gf.Component:
    c = gf.Component()
    c.add_port(
        "beam",
        center=(3, 4),
        orientation=90,
        width=0.5,
        layer=(1, 0),
        port_type="optical",
    )
    return c


def _extension() -> gf.Component:
    c = gf.Component()
    c.add_port(
        "start",
        center=(0, 0),
        orientation=180,
        width=0.5,
        layer=(1, 0),
        port_type="optical",
    )
    c.add_port(
        "end",
        center=(5, 0),
        orientation=0,
        width=0.5,
        layer=(1, 0),
        port_type="optical",
    )
    c.add_port(
        "probe",
        center=(2, 1),
        orientation=90,
        width=2,
        layer=(8, 2),
        port_type="electrical",
        mirror=True,
        info={"contact": "sense"},
    )
    return c


@pytest.mark.parametrize("selected", [None, ["beam"]])
def test_promote_the_placed_extension_terminal(selected: list[str] | None) -> None:
    c = gf.c.extend_ports(
        component=_device(),
        extension=_extension(),
        port1="start",
        port2="end",
        port_names=selected,
        extension_port_names=["probe"],
    )
    assert c.ports["beam"].center == (3, 9)
    probe = c.ports["probe"]
    assert probe.center == (2, 6)
    assert probe.orientation == 180
    assert probe.domain == "electrical"
    assert probe.width == 2
    assert probe.layer == (8, 2)
    assert probe.mirror
    assert probe.info["contact"] == "sense"


def test_empty_extra_list_still_extends_the_device() -> None:
    c = gf.c.extend_ports(component=_device(), length=5, extension_port_names=[])
    assert c.ports["beam"].center == (3, 9)


@pytest.mark.parametrize("extra", [["missing"], ["probe", "probe"], ["beam"]])
def test_missing_or_colliding_extra_names_are_not_ignored(extra: list[str]) -> None:
    with pytest.raises(ValueError, match=extra[0]):
        gf.c.extend_ports(
            component=_device(),
            extension=_extension(),
            port1="start",
            port2="end",
            extension_port_names=extra,
        )


def test_repeated_extensions_cannot_promote_the_same_name() -> None:
    with pytest.raises(ValueError, match="probe"):
        gf.c.extend_ports(
            component=gf.c.straight(),
            extension=_extension(),
            port1="start",
            port2="end",
            extension_port_names=["probe"],
        )
