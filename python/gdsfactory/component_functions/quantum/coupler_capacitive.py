"""quantum.coupler_capacitive: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.quantum._helpers import _place

__all__ = ["coupler_capacitive", "coupler_interdigital", "coupler_tunable"]


def _pads_and_feeds(
    c: gf.Component,
    pad_width: float,
    pad_height: float,
    gap: float,
    feed_width: float,
    feed_length: float,
    layer: gt.LayerSpec,
    port_type: str = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> None:
    """Two pads `gap` apart about the origin, each fed from outside; ports
    `left` and `right` at the feeds' ends."""
    _place(
        c,
        pad_width,
        pad_height,
        layer,
        -pad_width - gap / 2,
        -pad_height / 2,
        rectangle=rectangle,
    )
    _place(
        c, pad_width, pad_height, layer, gap / 2, -pad_height / 2, rectangle=rectangle
    )
    feed_left = _place(
        c,
        feed_length,
        feed_width,
        layer,
        -pad_width - gap / 2 - feed_length,
        -feed_width / 2,
        rectangle=rectangle,
    )
    feed_right = _place(
        c,
        feed_length,
        feed_width,
        layer,
        gap / 2 + pad_width,
        -feed_width / 2,
        rectangle=rectangle,
    )
    lay = get_layer(layer)
    # Each port is linked to the outer end of its feed (the feed rectangle's
    # west `e1` and east `e3`), as gdsfactory's ports are.
    electrical_port(
        c,
        "left",
        -pad_width - gap / 2 - feed_length,
        0,
        180,
        feed_width,
        lay,
        port_type,
        link=feed_left["e1"],
    )
    electrical_port(
        c,
        "right",
        gap / 2 + pad_width + feed_length,
        0,
        0,
        feed_width,
        lay,
        port_type,
        link=feed_right["e3"],
    )
    c.add_pin("left", ["left"])
    c.add_pin("right", ["right"])


def coupler_capacitive(
    pad_width: float = 20.0,
    pad_height: float = 50.0,
    gap: float = 2.0,
    feed_width: float = 10.0,
    feed_length: float = 30.0,
    layer_metal: gt.LayerSpec = "WG",
    port_type: str = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a capacitive coupler for quantum circuits.

    A capacitive coupler consists of two metal pads separated by a small gap,
    providing capacitive coupling between circuit elements like qubits and resonators.

    ```text
                    ______               ______
          _______  |      |             |      | _______
         |       | |      |             |      ||       |
         | feed1 | | pad1 | ====gap==== | pad2 || feed2 |
         |       | |      |             |      ||       |
         |_______| |      |             |      ||_______|
                   |______|             |______|
    ```

    Args:
        pad_width: Width of each coupling pad in μm.
        pad_height: Height of each coupling pad in μm.
        gap: Gap between the coupling pads in μm.
        feed_width: Width of the feed lines in μm.
        feed_length: Length of the feed lines in μm.
        layer_metal: Layer for the metal structures.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the capacitive coupler geometry.

    Notes:
        A parallel-plate coupler: two pads `gap` apart, each fed by a line.
    """
    c = gf.Component("coupler_capacitive")
    _pads_and_feeds(
        c,
        pad_width,
        pad_height,
        gap,
        feed_width,
        feed_length,
        layer_metal,
        port_type,
        rectangle=rectangle,
    )
    return c


def coupler_tunable(
    pad_width: float = 30.0,
    pad_height: float = 40.0,
    gap: float = 3.0,
    tuning_pad_width: float = 15.0,
    tuning_pad_height: float = 20.0,
    tuning_gap: float = 1.0,
    feed_width: float = 10.0,
    feed_length: float = 30.0,
    layer_metal: gt.LayerSpec = "WG",
    layer_tuning: gt.LayerSpec = "SLAB90",
    port_type: str = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a tunable capacitive coupler with voltage control.

    A tunable coupler includes additional electrodes that can be voltage-biased
    to change the coupling strength dynamically.

    Args:
        pad_width: Width of main coupling pads in μm.
        pad_height: Height of main coupling pads in μm.
        gap: Gap between main coupling pads in μm.
        tuning_pad_width: Width of tuning pads in μm.
        tuning_pad_height: Height of tuning pads in μm.
        tuning_gap: Gap to tuning pads in μm.
        feed_width: Width of feed lines in μm.
        feed_length: Length of feed lines in μm.
        layer_metal: Layer for main metal structures.
        layer_tuning: Layer for tuning electrodes.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the tunable coupler geometry.

    ```text
                    (connected to feed)
                         _______
                        |       |
                        | tpad1 |
                        |       |
                        |_______|
                        tuning gap
                   ______        ______
         _______  |      |      |      | _______
        |       | |      |      |      ||       |
        | feed1 | | pad1 | gap  | pad2 || feed2 |
        |       | |      |      |      ||       |
        |_______| |      |      |      ||_______|
                  |______|      |______|
                        tuning gap
                         _______
                        |       |
                        | tpad2 |
                        |       |
                        |_______|
                    (connected to feed)
    ```

    Notes:
        A `coupler_capacitive` with a tuning pad above and below the gap, each
        fed (`tuning_top`, `tuning_bottom`).
    """
    c = gf.Component("coupler_tunable")
    _pads_and_feeds(
        c,
        pad_width,
        pad_height,
        gap,
        feed_width,
        feed_length,
        layer_metal,
        rectangle=rectangle,
    )
    top = pad_height / 2 + tuning_gap
    _place(
        c,
        tuning_pad_width,
        tuning_pad_height,
        layer_tuning,
        -tuning_pad_width / 2,
        top,
        rectangle=rectangle,
    )
    _place(
        c,
        tuning_pad_width,
        tuning_pad_height,
        layer_tuning,
        -tuning_pad_width / 2,
        -top - tuning_pad_height,
        rectangle=rectangle,
    )
    feed_top = _place(
        c,
        feed_width,
        feed_length,
        layer_tuning,
        -feed_width / 2,
        top + tuning_pad_height,
        rectangle=rectangle,
    )
    feed_bottom = _place(
        c,
        feed_width,
        feed_length,
        layer_tuning,
        -feed_width / 2,
        -top - tuning_pad_height - feed_length,
        rectangle=rectangle,
    )
    lay = get_layer(layer_tuning)
    end = top + tuning_pad_height + feed_length
    electrical_port(
        c, "tuning_top", 0, end, 90, feed_width, lay, port_type, link=feed_top["e2"]
    )
    electrical_port(
        c,
        "tuning_bottom",
        0,
        -end,
        270,
        feed_width,
        lay,
        port_type,
        link=feed_bottom["e4"],
    )
    c.add_pin("tuning_top", ["tuning_top"])
    c.add_pin("tuning_bottom", ["tuning_bottom"])
    return c


def coupler_interdigital(
    fingers: int = 6,
    finger_length: float = 30.0,
    finger_width: float = 2.0,
    finger_gap_vertical: float = 2.0,
    finger_gap_horizontal: float = 3.0,
    feed_width: float = 10.0,
    feed_length: float = 30.0,
    layer_metal: gt.LayerSpec = "WG",
    port_type: str = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates an interdigital capacitive coupler.

    Each side includes a base column (a vertical metal block) to which the fingers are attached.

    - The width of the base column is equal to the height of the fingers.
    - The finger_length parameter refers only to the length of the fingers *extending from the base*,
      and does NOT include the base column width

    Args:
        fingers: Number of fingers per side.
        finger_length: Length of each finger in μm (see note above).
        finger_width: Width of each finger in μm.
        finger_gap_vertical: Vertical gap between fingers in μm (g1).
        finger_gap_horizontal: Horizontal gap between fingers in μm (g2).
        feed_width: Width of the feed lines in μm.
        feed_length: Length of the feed lines in μm.
        layer_metal: Layer for the metal structures.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the interdigital coupler geometry.

    ```text
                    ┌────────┐
                   base columns
                   ↓                    ↓
         ┌────────┐                      ┌────────┐
         │        │█████████████        █│        │
         │        │█        g1          █│        │
         │        │█ <─g2─> █████████████│        │
         │        │█                    █│        │
         │ feed1  │█████████████        █│ feed2  │
         │        │█                    █│        │
         │        │█        █████████████│        │
         │        │█                    █│        │
         │        │█████████████        █│        │
         └────────┘█                    █└────────┘
    ```

    Notes:
        An interdigital coupler: `fingers` fingers alternately offset between
        two bars, each bar fed by a line.
    """
    c = gf.Component("coupler_interdigital")
    total_width = finger_length + finger_gap_horizontal
    total_height = fingers * finger_width + (fingers - 1) * finger_gap_vertical
    _place(
        c,
        finger_width,
        total_height,
        layer_metal,
        -total_width / 2 - finger_width,
        -total_height / 2,
        rectangle=rectangle,
    )
    _place(
        c,
        finger_width,
        total_height,
        layer_metal,
        total_width / 2,
        -total_height / 2,
        rectangle=rectangle,
    )
    for i in range(fingers):
        x = -finger_length / 2 + (-1) ** (i + 1) * finger_gap_horizontal / 2
        y = total_height / 2 - finger_width - i * (finger_width + finger_gap_vertical)
        _place(c, finger_length, finger_width, layer_metal, x, y, rectangle=rectangle)
    feed_left = _place(
        c,
        feed_length,
        feed_width,
        layer_metal,
        -total_width / 2 - finger_width - feed_length,
        -feed_width / 2,
        rectangle=rectangle,
    )
    feed_right = _place(
        c,
        feed_length,
        feed_width,
        layer_metal,
        total_width / 2 + finger_width,
        -feed_width / 2,
        rectangle=rectangle,
    )
    lay = get_layer(layer_metal)
    electrical_port(
        c,
        "left",
        -total_width / 2 - finger_width - feed_length,
        0,
        180,
        feed_width,
        lay,
        port_type,
        link=feed_left["e1"],
    )
    electrical_port(
        c,
        "right",
        total_width / 2 + finger_width + feed_length,
        0,
        0,
        feed_width,
        lay,
        port_type,
        link=feed_right["e3"],
    )
    c.add_pin("left", ["left"])
    c.add_pin("right", ["right"])
    return c
