"""Standard numeric routines the demo needs, in pure Python and numpy.

gdsfactory9 reaches for scipy for these — Brent root-finding and bounded
minimization, Gauss–Legendre quadrature, Nelder–Mead, the modified Bessel
function I0 — and the demo depends only on gdsfactory10 and numpy, so
they live here, following scipy's algorithms and tolerances. The paths are
smooth, so the quadrature and ODE errors are far below a database unit; the
minimizers reproduce scipy's own early stopping so a ported cell's geometry
matches gdsfactory9's rather than merely approaching it.
"""

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

_GAUSS_LEGENDRE = {}


def gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """`n`-point Gauss–Legendre nodes and weights on [-1, 1], cached."""
    if n not in _GAUSS_LEGENDRE:
        _GAUSS_LEGENDRE[n] = np.polynomial.legendre.leggauss(n)
    return _GAUSS_LEGENDRE[n]


def quad(
    func: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int = 64,
) -> float:
    """`∫_a^b func` by `n`-point Gauss–Legendre quadrature.

    `func` takes an array of abscissae. The integrands the demo integrates are
    analytic, so with 64 nodes this is accurate to machine precision.
    """
    x, w = gauss_legendre(n)
    middle = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return float(half * np.sum(w * func(middle + half * x)))


def cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """`scipy.integrate.cumulative_trapezoid(y, x, initial=0)`: the running
    integral of `y` over `x`, starting at zero."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.empty_like(y)
    out[0] = 0.0
    np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x), out=out[1:])
    return out


def bessel_i0(x: npt.ArrayLike) -> np.ndarray:
    """The modified Bessel function of the first kind, order zero, by its
    power series Σ (x²/4)^k / (k!)² (scipy.special.iv(0, x))."""
    x = np.asarray(x, dtype=float)
    quarter_square = (x / 2) ** 2
    term = np.ones_like(quarter_square)
    total = np.ones_like(quarter_square)
    for k in range(1, 80):
        term = term * quarter_square / (k * k)
        total = total + term
        if (np.abs(term) <= 1e-18 * np.abs(total)).all():
            break
    return total


def brentq(
    f: Callable[..., float],
    a: float,
    b: float,
    xtol: float = 1e-9,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 500,
) -> float:
    """A root of `f` in [`a`, `b`] by Brent's method (scipy.optimize.brentq).

    `f(a)` and `f(b)` must have opposite signs; otherwise a `ValueError`.
    """
    a, b = float(a), float(b)
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        raise ValueError("brentq: f(a) and f(b) must have different signs")
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if fa * fc > 0.0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tolerance = 2.0 * rtol * abs(b) + xtol
        middle = 0.5 * (c - b)
        if abs(middle) <= tolerance or fb == 0.0:
            return b
        if abs(e) < tolerance or abs(fa) <= abs(fb):
            d = e = middle
        else:
            s = fb / fa
            if a == c:
                p = 2.0 * middle * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * middle * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if 2.0 * p < min(3.0 * middle * q - abs(tolerance * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = e = middle
        a, fa = b, fb
        b += d if abs(d) > tolerance else (tolerance if middle > 0.0 else -tolerance)
        fb = f(b)
    return b


def minimize_scalar_bounded(
    func: Callable[[float], float],
    bounds: tuple[float, float],
    xatol: float = 1e-5,
    maxiter: int = 500,
) -> tuple[float, float]:
    """`(x, f(x))` minimizing scalar `func` on [`bounds[0]`, `bounds[1]`] by
    Brent's method (scipy.optimize.minimize_scalar, method="bounded").

    This follows scipy's control flow and `xatol`, so a cell that inverts a
    curve with it lands on the same point gdsfactory9's scipy call does rather
    than on a tighter minimum."""
    x1, x2 = bounds
    sqrt_eps = math.sqrt(2.2e-16)
    golden_mean = 0.5 * (3.0 - math.sqrt(5.0))
    a, b = x1, x2
    fulc = a + golden_mean * (b - a)
    nfc = xf = fulc
    rat = e = 0.0
    x = xf
    fx = func(x)
    calls = 1
    ffulc = fnfc = fx
    xm = 0.5 * (a + b)
    tol1 = sqrt_eps * abs(xf) + xatol / 3.0
    tol2 = 2.0 * tol1
    while abs(xf - xm) > (tol2 - 0.5 * (b - a)):
        golden = True
        if abs(e) > tol1:
            golden = False
            r = (xf - nfc) * (fx - ffulc)
            q = (xf - fulc) * (fx - fnfc)
            p = (xf - fulc) * q - (xf - nfc) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            r = e
            e = rat
            if abs(p) < abs(0.5 * q * r) and p > q * (a - xf) and p < q * (b - xf):
                rat = p / q
                x = xf + rat
                if (x - a) < tol2 or (b - x) < tol2:
                    rat = tol1 * (math.copysign(1.0, xm - xf) if xm != xf else 1.0)
            else:
                golden = True
        if golden:
            e = (a - xf) if xf >= xm else (b - xf)
            rat = golden_mean * e
        sign = 1.0 if rat >= 0.0 else -1.0
        x = xf + sign * max(abs(rat), tol1)
        fu = func(x)
        calls += 1
        if fu <= fx:
            if x >= xf:
                a = xf
            else:
                b = xf
            fulc, ffulc = nfc, fnfc
            nfc, fnfc = xf, fx
            xf, fx = x, fu
        else:
            if x < xf:
                a = x
            else:
                b = x
            if fu <= fnfc or nfc == xf:
                fulc, ffulc = nfc, fnfc
                nfc, fnfc = x, fu
            elif fu <= ffulc or fulc == xf or fulc == nfc:
                fulc, ffulc = x, fu
        xm = 0.5 * (a + b)
        tol1 = sqrt_eps * abs(xf) + xatol / 3.0
        tol2 = 2.0 * tol1
        if calls >= maxiter:
            break
    return xf, fx


def _nelder_mead_scalar(
    evaluate: Callable[[float], float],
    first: float,
    xatol: float,
    fatol: float,
    maxiter: int,
) -> tuple[float, float]:
    """The one-dimensional Nelder–Mead simplex on a scalar evaluator, keeping
    the two vertices in scalars instead of one-element lists."""
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    nonzdelt, zdelt = 0.05, 0.00025

    second = (1.0 + nonzdelt) * first if first != 0.0 else zdelt
    f0 = evaluate(first)
    f1 = evaluate(second)
    if not f0 <= f1:
        first, second = second, first
        f0, f1 = f1, f0
    iterations = 1
    while iterations < maxiter:
        if abs(second - first) <= xatol and abs(f0 - f1) <= fatol:
            break
        centroid = first
        reflected = (1.0 + rho) * centroid - rho * second
        f_reflected = evaluate(reflected)
        shrink = False
        if f_reflected < f0:
            expanded = (1.0 + rho * chi) * centroid - rho * chi * second
            f_expanded = evaluate(expanded)
            if f_expanded < f_reflected:
                second, f1 = expanded, f_expanded
            else:
                second, f1 = reflected, f_reflected
        elif f_reflected < f1:
            contracted = (1.0 + psi * rho) * centroid - psi * rho * second
            f_contracted = evaluate(contracted)
            if f_contracted <= f_reflected:
                second, f1 = contracted, f_contracted
            else:
                shrink = True
        else:
            contracted = (1.0 - psi) * centroid + psi * second
            f_contracted = evaluate(contracted)
            if f_contracted < f1:
                second, f1 = contracted, f_contracted
            else:
                shrink = True
        if shrink:
            second = first + sigma * (second - first)
            f1 = evaluate(second)
        iterations += 1
        if not f0 <= f1:
            first, second = second, first
            f0, f1 = f1, f0
    return first, float(f0)


def _nelder_mead_1d(
    func: Callable[[np.ndarray], float],
    first: float,
    xatol: float,
    fatol: float,
    maxiter: int,
) -> tuple[np.ndarray, float]:
    """`nelder_mead` for one dimension, keeping the two simplex vertices in
    scalars instead of one-element lists."""
    position, value = _nelder_mead_scalar(
        lambda value: float(func(np.asarray([value]))),
        first,
        xatol,
        fatol,
        maxiter,
    )
    return np.asarray([position]), value


def nelder_mead_scalar(
    func: Callable[[float], float],
    first: float,
    xatol: float = 1e-4,
    fatol: float = 1e-4,
    maxiter: int | None = None,
) -> float:
    """The minimizing point of `nelder_mead(func, [first])` for a scalar
    `func`, without the array wrapper on each evaluation."""
    if maxiter is None:
        maxiter = 200
    position, _ = _nelder_mead_scalar(func, float(first), xatol, fatol, maxiter)
    return position


def nelder_mead(
    func: Callable[[np.ndarray], float],
    x0: npt.ArrayLike,
    xatol: float = 1e-4,
    fatol: float = 1e-4,
    maxiter: int | None = None,
) -> tuple[np.ndarray, float]:
    """`(x, f(x))` minimizing `func` from `x0` by the Nelder–Mead simplex
    (scipy.optimize.fmin), matching its defaults and stopping rule."""
    x0 = np.atleast_1d(np.asarray(x0, dtype=float))
    n = x0.size
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    nonzdelt, zdelt = 0.05, 0.00025
    if maxiter is None:
        maxiter = n * 200
    if n == 1:
        return _nelder_mead_1d(func, float(x0[0]), xatol, fatol, maxiter)
    # Plain lists avoid numpy overhead on the tiny simplexes the cells use.
    first = [float(value) for value in x0]
    sim = [first]
    for k in range(n):
        y = list(first)
        y[k] = (1.0 + nonzdelt) * y[k] if y[k] != 0.0 else zdelt
        sim.append(y)

    def evaluate(vertex: list[float]) -> float:
        return float(func(np.asarray(vertex)))

    def sorted_order(values: list[float]) -> list[int]:
        if len(values) == 2:
            return [0, 1] if values[0] <= values[1] else [1, 0]
        if len(values) == 3:
            a, b, c = values
            if a <= b:
                if b <= c:
                    return [0, 1, 2]
                return [0, 2, 1] if a <= c else [2, 0, 1]
            if a <= c:
                return [1, 0, 2]
            return [1, 2, 0] if b <= c else [2, 1, 0]
        return np.argsort(values).tolist()

    fsim = [evaluate(vertex) for vertex in sim]
    order = sorted_order(fsim)
    sim = [sim[i] for i in order]
    fsim = [fsim[i] for i in order]
    iterations = 1
    while iterations < maxiter:
        if (
            max(abs(sim[i][k] - sim[0][k]) for i in range(1, n + 1) for k in range(n))
            <= xatol
            and max(abs(fsim[0] - fsim[i]) for i in range(1, n + 1)) <= fatol
        ):
            break
        centroid = []
        for k in range(n):
            total = sim[0][k]
            for i in range(1, n):
                total += sim[i][k]
            centroid.append(total / n)
        reflected = [(1.0 + rho) * centroid[k] - rho * sim[-1][k] for k in range(n)]
        f_reflected = evaluate(reflected)
        shrink = False
        if f_reflected < fsim[0]:
            expanded = [
                (1.0 + rho * chi) * centroid[k] - rho * chi * sim[-1][k]
                for k in range(n)
            ]
            f_expanded = evaluate(expanded)
            if f_expanded < f_reflected:
                sim[-1], fsim[-1] = expanded, f_expanded
            else:
                sim[-1], fsim[-1] = reflected, f_reflected
        elif f_reflected < fsim[-2]:
            sim[-1], fsim[-1] = reflected, f_reflected
        elif f_reflected < fsim[-1]:
            contracted = [
                (1.0 + psi * rho) * centroid[k] - psi * rho * sim[-1][k]
                for k in range(n)
            ]
            f_contracted = evaluate(contracted)
            if f_contracted <= f_reflected:
                sim[-1], fsim[-1] = contracted, f_contracted
            else:
                shrink = True
        else:
            contracted = [
                (1.0 - psi) * centroid[k] + psi * sim[-1][k] for k in range(n)
            ]
            f_contracted = evaluate(contracted)
            if f_contracted < fsim[-1]:
                sim[-1], fsim[-1] = contracted, f_contracted
            else:
                shrink = True
        if shrink:
            for j in range(1, n + 1):
                sim[j] = [sim[0][k] + sigma * (sim[j][k] - sim[0][k]) for k in range(n)]
                fsim[j] = evaluate(sim[j])
        iterations += 1
        order = sorted_order(fsim)
        sim = [sim[i] for i in order]
        fsim = [fsim[i] for i in order]
    return np.asarray(sim[0]), float(fsim[0])


def cubic_spline(x: np.ndarray, y: np.ndarray, xnew: np.ndarray) -> np.ndarray:
    """`scipy.interpolate.CubicSpline(x, y)` (not-a-knot), evaluated at `xnew`."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xnew = np.asarray(xnew, dtype=float)
    n = len(x) - 1
    h = np.diff(x)
    a = np.zeros((n + 1, n + 1))
    b = np.zeros(n + 1)
    a[0, 0], a[0, 1], a[0, 2] = h[1], -(h[0] + h[1]), h[0]
    for i in range(1, n):
        a[i, i - 1], a[i, i], a[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    a[n, n - 2], a[n, n - 1], a[n, n] = h[n - 1], -(h[n - 2] + h[n - 1]), h[n - 2]
    m = np.linalg.solve(a, b)
    result = np.empty_like(xnew)
    for k, value in enumerate(xnew):
        i = min(max(int(np.searchsorted(x, value, side="right")) - 1, 0), n - 1)
        before, after = (x[i + 1] - value) / h[i], (value - x[i]) / h[i]
        result[k] = (
            before * y[i]
            + after * y[i + 1]
            + ((before**3 - before) * m[i] + (after**3 - after) * m[i + 1])
            * h[i] ** 2
            / 6
        )
    return result


def _centered_diff(values: np.ndarray) -> np.ndarray:
    return (values[2:] - values[:-2]) / 2


def _centered_diff2(values: np.ndarray) -> np.ndarray:
    middle = values[1:-1]
    return (values[2:] - middle) - (middle - values[:-2])


def curvature(
    points: npt.ArrayLike, t: npt.ArrayLike, dt: npt.ArrayLike | None = None
) -> np.ndarray:
    """The planar curvature at each interior point (gdsfactory9's `curvature`).
    `dt` may carry the centered step of a fixed `t` grid, reused across calls."""
    points = np.asarray(points, dtype=float)
    if dt is None:
        dt = _centered_diff(np.asarray(t, dtype=float))
    dp = _centered_diff(points)
    dp2 = _centered_diff2(points)
    dx, dy = dp[:, 0] / dt, dp[:, 1] / dt
    dx2, dy2 = dp2[:, 0] / dt**2, dp2[:, 1] / dt**2
    return (dx * dy2 - dx2 * dy) / (dx**2 + dy**2) ** 1.5


def angles_deg(points: np.ndarray) -> np.ndarray:
    """The direction of each segment of `points`, in degrees (gdsfactory9's)."""
    points = np.asarray(points, dtype=float)
    if not len(points):
        return np.empty(0)
    deltas = np.empty_like(points)
    deltas[:-1] = points[1:] - points[:-1]
    deltas[-1] = points[0] - points[-1]
    return np.degrees(np.arctan2(deltas[:, 1], deltas[:, 0]))
