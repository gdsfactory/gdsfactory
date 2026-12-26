import gdsfactory as gf


def test_a_side_of_none_is_as_wide_as_the_trench() -> None:
    none = gf.components.add_trenches(
        "straight", width_trench=3, top=None, bot=None, left=None, right=None
    )
    assert none.bbox == ((-3, -3.25), (13, 3.25))
    one = gf.components.add_trenches("straight", width_trench=3, right=None)
    assert one.bbox == ((0, -3.25), (13, 3.25))
