import gdsfactory as gf
import pytest


def test_length_delay_snake() -> None:
    length = 200.0
    c = gf.c.delay_snake(n=2, length=length, length0=50, cross_section="strip")
    length_computed = c.area(layer=(1, 0)) / 0.5
    assert length_computed == pytest.approx(length, abs=0.01)


def test_length_delay_snake2() -> None:
    length = 200.0
    c = gf.c.delay_snake2(length=length, cross_section="strip")
    length_computed = c.area("WG") / 0.5
    assert length_computed == pytest.approx(length, abs=0.01)


@pytest.mark.parametrize(
    ("length", "settings"),
    [
        (200.0, {}),
        (400.0, {"length1": 30.0, "length4": 20.0}),
        (250.0, {"radius": 10.0, "sbend_xsize": 50.0}),
    ],
)
def test_delay_snake_sbend_length(length: float, settings: dict[str, float]) -> None:
    c = gf.c.delay_snake_sbend(length=length, cross_section="strip", **settings)
    length_computed = c.area(layer=(1, 0)) / 0.5
    assert length_computed == pytest.approx(length, abs=0.05)
    assert c.info["length"] == pytest.approx(length)


def test_delay_snake_sbend_too_short() -> None:
    with pytest.raises(ValueError, match="increase length"):
        gf.c.delay_snake_sbend(length=100.0)


def test_delay_snake_sbend_shortest_length() -> None:
    bend = gf.c.bend_euler(radius=5.0, angle=180.0, cross_section="strip")
    sbend = gf.c.bend_s(size=(100.0, 5.0), cross_section="strip")
    length = 2 * bend.info["length"] + sbend.info["length"]
    c = gf.c.delay_snake_sbend(length=length)
    assert c.info["length"] == pytest.approx(length)
    assert c.area(layer=(1, 0)) / 0.5 == pytest.approx(length, abs=0.05)


@pytest.mark.parametrize("name", ["length1", "length4"])
def test_delay_snake_sbend_rejects_a_negative_straight(name: str) -> None:
    with pytest.raises(ValueError, match=f"{name} = -10"):
        gf.c.delay_snake_sbend(length=300.0, **{name: -10.0})
