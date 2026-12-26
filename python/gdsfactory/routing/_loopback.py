"""`route_loopback`: a loopback between two parallel ports.

Ported from kfactory's `route_loopback`: it splices a `route_manhattan` between
two ports turned back on themselves. The result is a spine, materialized by the
caller.

"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gdsfactory import _gdsf
from gdsfactory._planning import NoRoute

from ._manhattan import _route_manhattan_dbu
from ._trans import _dbu, _Trans, _trans_of, _um

__all__ = ["route_loopback"]


def route_loopback(
    port1: _gdsf.Port,
    port2: _gdsf.Port,
    radius: float,
    bend180_radius: float | None = None,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    d_loop: float = 200.0,
    inside: bool = False,
) -> NDArray[np.float64]:
    """kfactory's `route_loopback` backbone, in microns.

    `port1`/`port2` are parallel ports pointing the same way; `radius`,
    `start_straight`, `end_straight`, `d_loop` are microns.
    """
    t1, t2 = _trans_of(port1), _trans_of(port2)
    original = t1.dup()
    (t1, port1_), (t2, _) = sorted(
        [(t1, port1), (t2, port2)],
        key=lambda item: -(original.inverted() * item[0]).disp()[1],
    )
    if (t1.angle != t2.angle) and ((t1.x == t2.x) or (t1.y == t2.y)):
        raise NoRoute(
            "for a standard loopback the ports must point the same way and be parallel"
        )

    r = _dbu(radius)
    r180 = None if bend180_radius is None else _dbu(bend180_radius)
    ss, es, dl = _dbu(start_straight), _dbu(end_straight), _dbu(d_loop)
    pz = (0, 0)

    if r180 is None:
        pts_start = [t1 * pz, (t1 * _Trans(ss + r, 0, 0)) * pz]
    elif ss > 0:
        pts_start = [t1 * pz, (t1 * _Trans(ss, 0, 0)) * pz]
    else:
        pts_start = [t1 * pz]
    if r180 is None:
        pts_end = [(t2 * _Trans(es + r, 0, 0)) * pz, t2 * pz]
    elif es > 0:
        pts_end = [(t2 * _Trans(es, 0, 0)) * pz, t2 * pz]
    else:
        pts_end = [t2 * pz]

    if inside:
        if r180 is not None:
            t1 = t1 * _Trans(ss, -r180, 2)
            t2 = t2 * _Trans(es, r180, 2)
        else:
            t1 = t1 * _Trans(ss + r, -2 * r, 2)
            t2 = t2 * _Trans(es + r, 2 * r, 2)
    elif r180 is not None:
        t1 = t1 * _Trans(ss, r180, 2)
        t2 = t2 * _Trans(es, -r180, 2)
    else:
        t1 = t1 * _Trans(ss + r, 2 * r, 2)
        t2 = t2 * _Trans(es + r, -2 * r, 2)

    pts = pts_start + _route_manhattan_dbu(t1, t2, r, ss + dl) + pts_end
    if port1_ is not port1:
        pts = list(reversed(pts))
    return np.asarray([(_um(x), _um(y)) for x, y in pts], dtype=np.float64)
