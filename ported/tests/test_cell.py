import gdsfactory as gf
import pytest


@pytest.mark.decided(
    reason="the schematic-cell model and `gf.kcl.factories` are kfactory's; "
    "gdsfactory10 records a circuit in the store instead"
)
def test_schematic_cell() -> None:
    def my_straight_schematic(width: float = 1.1, length: float = 3.5) -> gf.Schematic:
        s = gf.Schematic()
        assert hasattr(s, "info") and isinstance(s.info, dict)
        assert hasattr(s, "create_port") and callable(s.create_port)
        s.info["c"] = 5
        s.create_port("o1", "strip", x=0, y=0, orientation=180)
        s.create_port("o2", "strip", x=length, y=0, orientation=0)
        return s

    @gf.cell(schematic_function=my_straight_schematic)
    def my_straight(width: float, length: float) -> gf.Component:
        return gf.Path(points=[(0, 0), (length, 0)]).extrude(
            cross_section="strip", width=1.1
        )

    assert gf.kcl.layout.cell("my_straight_W1p1_L5") is None
    factory = gf.kcl.factories["my_straight"]
    schematic = factory.get_schematic(width=1.1, length=5)
    assert schematic == my_straight_schematic(width=1.1, length=5)
    assert gf.kcl.layout.cell("my_straight_W1p1_L5") is None
    c = my_straight(1.1, 5)
    # bug in kfactory
    # assert schematic == c.schematic
    assert hasattr(c, "cell_index") and callable(c.cell_index)
    assert c.cell_index() == gf.kcl.layout.cell("my_straight_W1p1_L5").cell_index()


@pytest.mark.decided(
    reason="asserts through `gf.kcl.factories`/`gf.kcl.virtual_factories`, names gdsfactory10 removed with the global config"
)
def test_clear_cache_empties_factory_caches() -> None:
    """clear_cache drops the layout cells and every factory's memoized result."""
    gf.components.straight(length=13.7)
    gf.components.straight_all_angle(length=13.7)
    assert any(f.cache for f in gf.kcl.factories.all())
    assert any(f.cache for f in gf.kcl.virtual_factories.all())

    gf.clear_cache()

    assert len(gf.kcl.kcells) == 0
    assert not any(f.cache for f in gf.kcl.factories.all())
    assert not any(f.cache for f in gf.kcl.virtual_factories.all())
