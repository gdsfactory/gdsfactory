"""gdsfactory10's mirror of gdsfactory9's ``routing/validation.py``.

`is_invalid_bundle_topology` and its segment-intersection helpers are pure port
geometry. `make_error_traces` stays a stub: it needs a layer/width extrude gdsfactory10
does not expose.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory._migration import mirrors
from gdsfactory.routing.utils import RouteWarning

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gdsfactory._gdsf import Component
    from gdsfactory.typings import Port


__all__ = ["is_invalid_bundle_topology", "make_error_traces"]


def _segment_intersects_fast(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Fast segment intersection test (colinear cases excluded)."""

    def ccw(
        p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]
    ) -> bool:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])

    return ccw(a1, b1, b2) != ccw(a2, b1, b2) and ccw(a1, a2, b1) != ccw(a1, a2, b2)


def _any_intersection(
    center_pairs: Sequence[tuple[tuple[float, float], tuple[float, float]]],
) -> bool:
    """Whether any of the centre-to-centre lines intersect (O(n^2))."""
    n = len(center_pairs)
    for i in range(n):
        a1, a2 = center_pairs[i]
        for j in range(i + 1, n):
            b1, b2 = center_pairs[j]
            if _segment_intersects_fast(a1, a2, b1, b2):
                return True
    return False


@mirrors("gdsfactory.routing.validation.is_invalid_bundle_topology")
def is_invalid_bundle_topology(ports1: list[Port], ports2: list[Port]) -> bool:
    """Whether a bundle is topologically unroutable without crossings, as gdsfactory9's.

    Args:
        ports1: the starting ports of the bundle.
        ports2: the ending ports of the bundle.

    Returns:
        True if the bundle is unroutable. False otherwise.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.validation import is_invalid_bundle_topology

        c = gf.Component()
        a = c << gf.components.mmi1x2()
        b = c << gf.components.mmi1x2()
        b.move((40, 0))
        b.mirror()
        is_invalid_bundle_topology([a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]])
        ```
    """
    angle_tolerance = 1e-10

    if len(ports1) < 2:
        return False
    if any(getattr(port, "orientation", None) is None for port in ports1 + ports2):
        return False

    ports_facing = []
    center_pairs = []
    for p1, p2 in zip(ports1, ports2):
        c1 = p1.center
        c2 = p2.center
        dx = c2[0] - c1[0]
        dy = c2[1] - c1[1]
        o1 = math.radians(p1.orientation)
        o2 = math.radians(p2.orientation)
        dot1 = dx * math.cos(o1) + dy * math.sin(o1)
        dot2 = -(dx * math.cos(o2) + dy * math.sin(o2))
        ports_facing.append(dot1 * dot2)
        center_pairs.append((c1, c2))

    has_intersections = _any_intersection(center_pairs)

    if not has_intersections and all(s < -angle_tolerance for s in ports_facing):
        return True
    return bool(has_intersections and all(s > angle_tolerance for s in ports_facing))


@mirrors("gdsfactory.routing.validation.make_error_traces")
def make_error_traces(
    component: Component,
    ports1: list[Port],
    ports2: list[Port],
    message: str,
) -> None:
    """Warn and draw error traces between port pairs, as gdsfactory9's.

    Re-modeled: the error layer is `(1, 0)` (gdsfactory9 uses
    `CONF.layer_error_path`).

    Args:
        component: the Component to add the error traces to.
        ports1: the list of starting ports.
        ports2: the list of ending ports.
        message: a message to include in the RouteWarning that is raised.

    Returns:
        A list of Routes (the error traces).

    Example:
        ```gdsf
        import warnings
        import gdsfactory as gf
        from gdsfactory.routing.validation import make_error_traces

        c = gf.Component("error_trace_demo")
        a = c << gf.components.straight(length=5)
        b = c << gf.components.straight(length=5)
        b.move((20, 10))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make_error_traces(c, [a.ports["o2"]], [b.ports["o1"]], "demo error")
        c.flatten()
        c.plot()
        ```
    """
    from gdsfactory import CrossSection
    from gdsfactory.path import Path, extrude

    warnings.warn(message, RouteWarning, stacklevel=3)
    cross_section = CrossSection("error", [((1, 0), -0.5, 0.5)], domain="unspecified")
    for port1, port2 in zip(ports1, ports2):
        path = Path(np.array([port1.center, port2.center]))
        component << extrude(path, cross_section)
