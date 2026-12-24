"""superconductors.optimal_step: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions.layers import get_layer

__all__ = ["optimal_step"]


def optimal_step(
    start_width: float = 10,
    end_width: float = 22,
    num_pts: int = 50,
    width_tol: float = 1e-3,
    anticrowding_factor: float = 1.2,
    symmetric: bool = False,
    layer: gt.LayerSpec = (1, 0),
) -> gf.Component:
    """Returns an optimally-rounded step geometry.

    Args:
        start_width: Width of the connector on the left end of the step.
        end_width: Width of the connector on the right end of the step.
        num_pts: number of points comprising the entire step geometry.
        width_tol: Point at which to terminate the calculation of the optimal step
        anticrowding_factor: Factor to reduce current crowding by elongating the structure and reducing the curvature
        symmetric: If True, adds a mirrored copy of the step across the x-axis to the geometry and adjusts the width of the ports.
        layer: layer spec to put polygon geometry on.

    based on phidl.geometry
    Optimal structure from <https://doi.org/10.1103/PhysRevB.84.174510>
    Clem, J., & Berggren, K. (2011). Geometry-dependent critical currents in
    superconducting nanocircuits. Physical Review B, 84(17), 1-27.

    Notes:
        An optimally-rounded step from `start_width` to `end_width` (Clem &
        Berggren): the parametric curve of the current-crowding-free transition,
        with its endpoints found by inverting the curve.
    """

    def step_points(eta: float, width: complex, a: complex) -> tuple[float, float]:
        gamma = (a**2 + width**2) / (a**2 - width**2)
        w = np.exp(1j * eta)
        zeta = (
            4j
            / np.pi
            * (
                width * np.arctan(np.sqrt((w - gamma) / (gamma + 1)))
                + a * np.arctan(np.sqrt((gamma - 1) / (w - gamma)))
            )
        )
        return np.real(zeta), np.imag(zeta)

    def invert_step_point(
        x_desired: float = -10,
        y_desired: float | None = None,
        width: float = 1,
        a: float = 2,
    ) -> tuple[float, float]:
        def error(eta: float) -> float:
            guessed_x, guessed_y = step_points(eta, width + 0j, a + 0j)
            if y_desired is None:
                return (guessed_x - x_desired) ** 2
            return (guessed_y - y_desired) ** 2

        eta, _ = _numerics.minimize_scalar_bounded(error, (0.0, np.pi))
        return step_points(eta, width + 0j, a + 0j)

    if start_width > end_width:
        reverse = True
        start_width, end_width = end_width, start_width
    else:
        reverse = False

    lay = get_layer(layer)
    xpts, ypts = [], []
    num_squares = 1.0
    if start_width == end_width:
        if symmetric:
            ypts = [
                -start_width / 2,
                start_width / 2,
                start_width / 2,
                -start_width / 2,
            ]
            xpts = [0, 0, start_width, start_width]
        else:
            ypts = [0, start_width, start_width, 0]
            xpts = [0, 0, start_width, start_width]
    else:
        xmin, _ = invert_step_point(
            y_desired=start_width * (1 + width_tol), width=start_width, a=end_width
        )
        xmax, _ = invert_step_point(
            y_desired=end_width * (1 - width_tol), width=start_width, a=end_width
        )
        xpts = list(np.linspace(xmin, xmax, num_pts))
        for x in xpts:
            _, y = invert_step_point(x_desired=x, width=start_width, a=end_width)
            ypts.append(float(y))
        ypts[-1] = end_width
        ypts[0] = start_width
        y_num_sq = np.array(ypts)
        x_num_sq = np.array(xpts)
        if not symmetric:
            xpts += [xpts[-1], xpts[0]]
            ypts += [0.0, 0.0]
        else:
            xpts += list(xpts[::-1])
            ypts += [-y for y in ypts[::-1]]
            xpts = [x / 2 for x in xpts]
            ypts = [y / 2 for y in ypts]
        xpts = [x * anticrowding_factor for x in xpts]
        if reverse:
            xpts = [-x for x in xpts]
            start_width, end_width = end_width, start_width
        num_squares = float(
            np.round(
                np.sum(np.diff(x_num_sq) / ((y_num_sq[:-1] + y_num_sq[1:]) / 2)), 3
            )
        )

    c = gf.Component("optimal_step")
    c.add_polygon(list(zip(xpts, ypts)), lay)
    if not symmetric:
        c.add_port(
            "e1",
            min(xpts),
            start_width / 2,
            180,
            gf.rect(lay, start_width),
            port_type="electrical",
        )
        c.add_port(
            "e2",
            max(xpts),
            end_width / 2,
            0,
            gf.rect(lay, end_width),
            port_type="electrical",
        )
    else:
        c.add_port(
            "e1", min(xpts), 0, 180, gf.rect(lay, start_width), port_type="electrical"
        )
        c.add_port(
            "e2", max(xpts), 0, 0, gf.rect(lay, end_width), port_type="electrical"
        )
    c.info["num_squares"] = num_squares
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
