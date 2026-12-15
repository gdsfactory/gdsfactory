import gdsfactory as gf
import numpy as np


def test_pack() -> None:
    """Test packing function."""
    component_list = [
        gf.components.ellipse(radii=tuple(np.random.rand(2) * n + 2)) for n in range(2)
    ]
    component_list += [
        gf.components.rectangle(size=tuple(np.random.rand(2) * n + 2)) for n in range(2)
    ]

    components_packed_list = gf.pack(
        component_list,  # Must be a list or tuple of Components
        spacing=1.25,  # Minimum distance between adjacent shapes
        aspect_ratio=(2, 1),  # (width, height) ratio of the rectangular bin
        max_size=(None, None),  # Limits the size into which the shapes will be packed
        density=1.05,  # Values closer to 1 pack tighter but require more computation
        sort_by_area=True,  # Pre-sorts the shapes by area
    )
    c = components_packed_list[0]  # Only one bin was created, so we plot that
    assert isinstance(c, gf.Component)


def test_pack_square_aspect_ratio() -> None:
    """The default 1:1 pack fills a square.

    The shelf used to size its row from one axis of the normalized aspect, so
    equal squares fell into a column.
    """
    squares = [
        gf.components.rectangle(size=(10, 10), port_type=None) for _ in range(16)
    ]
    packed = gf.pack(squares)[0]
    ratio = packed.xsize / packed.ysize
    assert 0.9 <= ratio <= 1.1


def test_pack_respects_aspect_ratio() -> None:
    """`aspect_ratio` is the bounding box's width:height."""
    squares = [
        gf.components.rectangle(size=(10, 10), port_type=None) for _ in range(16)
    ]
    wide = gf.pack(squares, spacing=1.25, aspect_ratio=(2, 1))[0]
    tall = gf.pack(squares, spacing=1.25, aspect_ratio=(1, 2))[0]
    assert 1.8 <= wide.xsize / wide.ysize <= 2.3
    assert 0.4 <= tall.xsize / tall.ysize <= 0.6


def test_pack_with_settings() -> None:
    """Test packing function with custom settings."""
    component_list = [
        gf.components.rectangle(size=(i, i), port_type=None) for i in range(1, 10)
    ]
    component_list += [
        gf.components.rectangle(size=(i, i), port_type=None) for i in range(1, 10)
    ]

    components_packed_list = gf.pack(
        component_list,  # Must be a list or tuple of Components
        spacing=1.25,  # Minimum distance between adjacent shapes
        aspect_ratio=(2, 1),  # (width, height) ratio of the rectangular bin
        # max_size=(None, None),  # Limits the size into which the shapes will be packed
        max_size=(100, 100),  # Limits the size into which the shapes will be packed
        density=1.05,  # Values closer to 1 pack tighter but require more computation
        sort_by_area=True,  # Pre-sorts the shapes by area
        precision=1e-3,
    )
    assert isinstance(components_packed_list[0], gf.Component)
