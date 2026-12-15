# component_layout

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

5 mirrored callable(s) · 5 with runnable examples.

## `gdsfactory.component_layout.parse_coordinate`

```python
def parse_coordinate(c: Coordinate | Port | NDArray[np.floating[Any]]) -> Coordinate
```

*Source: [`python/gdsfactory/component_layout.py:21`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component_layout.py#L21)*

Translate a list, tuple or `Port` to an `(x, y)` coordinate, as gdsfactory9's.

Args:
    c: array-like[N] or Port Input to translate into a coordinate.

Returns:
    c : array-like[2] Parsed coordinate.

```gdsf
import gdsfactory as gf
from gdsfactory.component_layout import parse_coordinate

c = gf.components.straight(length=10)
parse_coordinate(c.ports["o2"])
```

## `gdsfactory.component_layout.parse_move`

```python
def parse_move(origin: Coordinate | NDArray[np.floating[Any]], destination: Coordinate | NDArray[np.floating[Any]] | None, axis: Axis | None = None) -> tuple[float, float]
```

*Source: [`python/gdsfactory/component_layout.py:49`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component_layout.py#L49)*

A move's `(dx, dy)`, as gdsfactory9's.

Args:
    origin: Origin.
    destination: Destination.
    axis: Axis.

Returns:
    dx : int or float Change in position in the x-direction. dy : int or float Change in position in the y-direction.

```gdsf
from gdsfactory.component_layout import parse_move

tuple(float(v) for v in parse_move((1.0, 2.0), (4.0, 6.0)))
```

## `gdsfactory.component_layout.pprint_ports`

```python
def pprint_ports(ports: Sequence[Port]) -> None
```

*Source: [`python/gdsfactory/component_layout.py:85`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component_layout.py#L85)*

Print the ports as a table, as gdsfactory9's.

Re-modeled: gdsfactory9 prints a rich table; gdsfactory10 prints the plain text
table from `gdsfactory.port.pprint_ports` and takes no rich dependency.

Args:
    ports: Ports to process.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.component_layout import pprint_ports

pprint_ports(gf.components.straight(length=10).ports)
```

## `gdsfactory.component_layout.reflect_points`

```python
def reflect_points(points: NDArray[np.floating[Any]], p1: Coordinate = (0, 0), p2: Coordinate = (1, 0)) -> NDArray[np.floating[Any]]
```

*Source: [`python/gdsfactory/component_layout.py:111`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component_layout.py#L111)*

Reflect points across the line `p1`-`p2`, as
`gf.component_layout.reflect_points`.

`points` may be a single point `[1, 2]` or array-like `[N][2]`, and comes
back in kind.

Args:
    points: Sequence of (x, y) coordinates in um.
    p1: P1.
    p2: P2.

Returns:
    A new set of points that are reflected across ``p1`` and ``p2``.

```gdsf
from gdsfactory.component_layout import reflect_points

reflect_points([[1.0, 2.0], [3.0, 4.0]], p1=(0, 0), p2=(1, 0)).round(3).tolist()
```

## `gdsfactory.component_layout.rotate_points`

```python
def rotate_points(points: NDArray[np.floating[Any]], angle: float = 45, center: Coordinate = (0, 0)) -> NDArray[np.floating[Any]]
```

*Source: [`python/gdsfactory/component_layout.py:151`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component_layout.py#L151)*

Rotate points around `center`, as `gf.component_layout.rotate_points`.

`points` may be a single point `[1, 2]` or array-like `[N][2]`, and comes
back in kind.

Args:
    points: Sequence of (x, y) coordinates in um.
    angle: Angle in degrees.
    center: Center.

Returns:
    A new set of points that are rotated around ``center``.

```gdsf
from gdsfactory.component_layout import rotate_points

rotate_points([[1.0, 0.0], [0.0, 1.0]], angle=90).round(3).tolist()
```
