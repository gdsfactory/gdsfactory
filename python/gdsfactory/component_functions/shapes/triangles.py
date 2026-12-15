"""shapes.triangles: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.layers import get_layer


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
    c = gf.Component("triangle")
    c.add_polygon([(0, 0), (x, 0), (x, ybot), (xtop, y), (0, y)], get_layer(layer))
    return c


def triangle2(spacing=3.0, x=10.0, xtop=0.0, y=20.0, ybot=0.0, layer="WG", *, triangle):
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
    c = gf.Component("triangle2")
    t = gf.get_cell(triangle)(x=x, xtop=xtop, y=y, ybot=ybot, layer=layer)
    top = c << t
    bottom = c << t
    # Mirrored and turned half round (a mirror about the x axis), then lowered
    # until its top sits `spacing` below the first triangle's bottom.
    bottom.mirror()
    bottom.rotate(180)
    bottom.ymax = top.ymin - spacing
    return c


def triangle4(
    spacing=3.0, x=10.0, xtop=0.0, y=20.0, ybot=0.0, layer="WG", *, triangle2
):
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
    c = gf.Component("triangle4")
    t = gf.get_cell(triangle2)(
        spacing=spacing, x=x, xtop=xtop, y=y, ybot=ybot, layer=layer
    )
    right = c << t
    left = c << t
    left.mirror()
    left.xmax = right.xmin
    return c


def triangle_thin(x=2.0, xtop=0.2, y=5.0, ybot=0.0, layer="WG", *, triangle):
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
    c = gf.Component("triangle_thin")
    c << gf.get_cell(triangle)(x=x, xtop=xtop, y=y, ybot=ybot, layer=layer)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def triangle2_thin(
    spacing=3.0, x=2.0, xtop=0.2, y=5.0, ybot=0.0, layer="WG", *, triangle2
):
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
    c = gf.Component("triangle2_thin")
    c << gf.get_cell(triangle2)(
        spacing=spacing, x=x, xtop=xtop, y=y, ybot=ybot, layer=layer
    )
    return c


def triangle4_thin(
    spacing=3.0, x=2.0, xtop=0.2, y=5.0, ybot=0.0, layer="WG", *, triangle4
):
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
    c = gf.Component("triangle4_thin")
    c << gf.get_cell(triangle4)(
        spacing=spacing, x=x, xtop=xtop, y=y, ybot=ybot, layer=layer
    )
    return c
