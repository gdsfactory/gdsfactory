import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def triangle(x=10.0, xtop=0.0, y=20.0, ybot=0.0, layer="WG"):
    r"""Return triangle.

    Args:
        x: base xsize.
        xtop: top xsize.
        y: ysize.
        ybot: bottom ysize.
        layer: layer.

    ```text
        xtop
           _
          | \
          |  \
          |   \
         y|    \
          |     \
          |      \
          |______|ybot
              x
    ```

    Notes:
        A right triangle (or trapezoid): base `x`, height `y`, top width `xtop`,
        right-edge height `ybot`.
    """
    return cf.triangle(x=x, xtop=xtop, y=y, ybot=ybot, layer=layer)


@gf.cell
def triangle2(spacing=3.0, x=10.0, xtop=0.0, y=20.0, ybot=0.0, layer="WG"):
    r"""Return 2 triangles (bot, top).

    Args:
        spacing: between top and bottom.
        x:
        xtop:
        y:
        ybot:
        layer:

    Keyword Args:
        x: base xsize.
        xtop: top xsize.
        y: ysize.
        ybot: bottom ysize.
        layer: layer.

          _
         | \
         |  \
         |   \
         |    \
         |     \
         |      \
         |       \
         |       |  spacing
         |      /
         |     /
         |    /
         |   /
         |  /
         |_/

    Notes:
        Two `triangle`s, the second mirrored below the first, `spacing` apart.
    """
    return cf.triangle2(
        spacing=spacing,
        x=x,
        xtop=xtop,
        y=y,
        ybot=ybot,
        layer=layer,
        triangle="triangle",
    )


@gf.cell
def triangle4(spacing=3.0, x=10.0, xtop=0.0, y=20.0, ybot=0.0, layer="WG"):
    r"""Return 4 triangles.

    Args:
        spacing:
        x:
        xtop:
        y:
        ybot:
        layer:

    Keyword Args:
        x: base xsize.
        xtop: top xsize.
        y: ysize.
        ybot: bottom ysize.
        layer: layer.

                  / | \
                 /  |  \
                /   |   \
               /    |    \
              /     |     \
             /      |      \
            /       |       \
            |       |       |
            \       |      /
             \      |     /
              \     |    /
               \    |   /
                \   |  /
                 \  |_/

    Notes:
        Two `triangle2`s, the second mirrored to the left of the first.
    """
    return cf.triangle4(
        spacing=spacing,
        x=x,
        xtop=xtop,
        y=y,
        ybot=ybot,
        layer=layer,
        triangle2="triangle2",
    )


@gf.cell
def triangle_thin(x=2.0, xtop=0.2, y=5.0, ybot=0.0, layer="WG"):
    r"""A thin `triangle`: 2 um wide, 0.2 um at the top, 5 um high.

    Args:
        x: base xsize.
        xtop: top xsize.
        y: ysize.
        ybot: bottom ysize.
        layer: layer.

    ```text
        xtop
           _
          | \
          |  \
          |   \
         y|    \
          |     \
          |      \
          |______|ybot
              x
    ```
    """
    return cf.triangle_thin(
        x=x, xtop=xtop, y=y, ybot=ybot, layer=layer, triangle="triangle"
    )


@gf.cell
def triangle2_thin(spacing=3.0, x=2.0, xtop=0.2, y=5.0, ybot=0.0, layer="WG"):
    r"""`triangle2` of thin triangles.

    Args:
        spacing: between top and bottom.
        x:
        xtop:
        y:
        ybot:
        layer:

    Keyword Args:
        x: base xsize.
        xtop: top xsize.
        y: ysize.
        ybot: bottom ysize.
        layer: layer.

          _
         | \
         |  \
         |   \
         |    \
         |     \
         |      \
         |       \
         |       |  spacing
         |      /
         |     /
         |    /
         |   /
         |  /
         |_/
    """
    return cf.triangle2_thin(
        spacing=spacing,
        x=x,
        xtop=xtop,
        y=y,
        ybot=ybot,
        layer=layer,
        triangle2="triangle2",
    )


@gf.cell
def triangle4_thin(spacing=3.0, x=2.0, xtop=0.2, y=5.0, ybot=0.0, layer="WG"):
    r"""`triangle4` of thin triangles.

    Args:
        spacing: spacing.
        x:
        xtop:
        y:
        ybot:
        layer:

    Keyword Args:
        x: base xsize.
        xtop: top xsize.
        y: ysize.
        ybot: bottom ysize.
        layer: layer.

                  / | \
                 /  |  \
                /   |   \
               /    |    \
              /     |     \
             /      |      \
            /       |       \
            |       |       |
            \       |      /
             \      |     /
              \     |    /
               \    |   /
                \   |  /
                 \  |_/
    """
    return cf.triangle4_thin(
        spacing=spacing,
        x=x,
        xtop=xtop,
        y=y,
        ybot=ybot,
        layer=layer,
        triangle4="triangle4",
    )
