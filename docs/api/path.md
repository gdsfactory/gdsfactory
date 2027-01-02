# path

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

14 mirrored callable(s) · 14 with runnable examples.

## `gdsfactory.path.along_path`

```python
def along_path(p: Path, component: ComponentSpec, spacing: float, padding: float) -> Component
```

*Source: [`python/gdsfactory/path.py:707`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L707)*

A component with copies of `component` along the path `p`, as gdsfactory9's.

Args:
    p: Path to place components along.
    component: Component to repeat along the path. The unrotated version of this object should be oriented for placement on a horizontal line.
    spacing: distance between component placements.
    padding: minimum distance from the path start to the first component.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf

p = gf.path.straight(length=20)
gf.path.along_path(p, gf.components.rectangle(size=(1, 1)), spacing=4, padding=2).plot()
```

## `gdsfactory.path.arc`

```python
def arc(radius: float | None = 10.0, angle: float = 90, npoints: int | None = None, start_angle: float = -90, angular_step: float | None = None) -> Path
```

*Source: [`python/gdsfactory/path.py:773`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L773)*

A radial arc, as gdsfactory9's ``arc``.

Re-modeled: the default point count uses a fixed bend resolution, since
gdsfactory9 reads it from the active PDK.

Args:
    radius: minimum radius of curvature.
    angle: total angle of the curve.
    npoints: Number of points used per 360 degrees. Defaults to pdk.bend_points_distance.
    start_angle: initial angle of the curve for drawing, default -90 degrees.
    angular_step: If provided, determines the angular step (in degrees) between points. This overrides npoints calculation.

Returns:
    Constructed path.

```gdsf
import gdsfactory as gf

p = gf.path.arc(radius=10, angle=90)
p.extrude(gf.cross_section.strip()).plot()
```

## `gdsfactory.path.euler`

```python
def euler(radius: float = 10, angle: float = 90, p: float = 0.5, use_eff: bool = False, npoints: int | None = None, angular_step: float | None = None) -> Path
```

*Source: [`python/gdsfactory/path.py:888`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L888)*

An Euler bend that transitions from straight to curved, as gdsfactory9's.

Re-modeled: the Fresnel integrals are a numpy trapezoid rule (gdsfactory10 has no
scipy), and the default point count uses a fixed bend resolution (no PDK).

Args:
    radius: minimum radius of curvature.
    angle: total angle of the curve.
    p: Proportion of the curve that is an Euler curve.
    use_eff: If False: `radius` is the minimum radius of curvature of the bend. If True: The curve will be scaled such that the endpoints match an arc with parameters `radius` and `angle`.
    npoints: Number of points used per 360 degrees.
    angular_step: If provided, determines the angular step (in degrees) between points. This overrides npoints calculation.

Returns:
    Constructed path.

```gdsf
import gdsfactory as gf

p = gf.path.euler(radius=10, angle=90, p=0.5)
p.extrude(gf.cross_section.strip()).plot()
```

## `gdsfactory.path.extrude`

```python
def extrude(p: Path, cross_section: CrossSectionSpec | None = None, width: Annotated[float | None, MirrorAlternative('cross_section')] = None, simplify: float | None = None, ports: dict[int, tuple[str, str] | tuple[str, str, str]] | None = None, all_angle: Annotated[bool, MirrorRemoved('gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return')] = False, register_cross_section: Annotated[bool, MirrorRemoved('a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register')] = False, add_bbox: Annotated[bool, MirrorAdded] = False, width_function: Annotated[Callable[[float], float] | dict[int, Callable[[float], float]] | None, MirrorAdded] = None, offset_function: Annotated[Callable[[float], float] | None, MirrorAdded] = None, insets: Annotated[dict[int, tuple[float, float]] | None, MirrorAdded] = None, hidden: Annotated[bool | Sequence[int], MirrorAdded] = False) -> Annotated[Component, MirrorTypeDivergence("gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)")]
```

*Source: [`python/gdsfactory/path.py:514`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L514)*

Extrude a `Path` into a component, as gdsfactory9's ``path.extrude``.

Re-modeled over gdsfactory10's Rust ``extrude``; `all_angle`, `add_bbox`,
`width_function`, `offset_function` and `hidden` are accepted for
compatibility but not honored. An **inset** moves a port that far along the
path, so its tangent is the one there.

Args:
    p: a path is a list of points (arc, straight, euler).
    cross_section: to extrude.
    width: [alternative -> cross_section] optional width to extrude.
    simplify: Tolerance value for the simplification algorithm. All points that can be removed without changing the resulting polygon by more than the value listed here will be removed.
    ports: Ports to process.
    all_angle: [removed: gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return] if True, returns a ComponentAllAngle.
    register_cross_section: [removed: a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register] if True, registers the cross-section factory used for extrusion in the global cross-section registry.
    add_bbox: [review -> removed: gdsfactory10 extrude builds exact band polygons; bbox layers belong to cross-section bbox_layers] Add bbox.
    width_function: [review -> removed: dynamic section widths are owned by a materializer in gdsfactory10] Width function.
    offset_function: [review -> removed: dynamic section offsets are owned by a materializer in gdsfactory10] Offset function.
    insets: [review -> keep: gdsfactory10 honors insets on extrude to shift ports along the path] Insets.
    hidden: [review -> removed: gdsfactory10 Section.hidden has no equivalent and is ignored] Hidden.

gdsfactory9 Args:
    layer: [alternative -> cross_section] Use `cross_section` instead (optional layer to extrude.).

Returns:
    [type_divergence: gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)] Resulting component.

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`, `width` → `cross_section`
    - **Removed:** `all_angle` (gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return); `register_cross_section` (a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register)
    - **Type divergence (review):** `return` (gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle))
    - **gdsfactory10 additions:** `add_bbox`, `hidden`, `insets`, `offset_function`, `ports`, `width_function`

```gdsf
import gdsfactory as gf

p = gf.path.euler(radius=10, angle=90)
gf.path.extrude(p, cross_section=gf.cross_section.strip()).plot()
```

## `gdsfactory.path.extrude_transition`

```python
def extrude_transition(p: Path, transition: Transition | TransitionAsymmetric, all_angle: Annotated[bool, MirrorRemoved('gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return')] = False, *, ports: dict[int, tuple[str, str, str]] | None = None, section_pairs: Sequence[tuple[int | None, int | None]] | None = None, skip_transition: Sequence[int] = (), hidden: Sequence[int] = (), simplify: Annotated[float | None, MirrorAdded] = None) -> Annotated[Component, MirrorTypeDivergence("gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)")]
```

*Source: [`python/gdsfactory/path.py:1190`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1190)*

Extrude paired strips between two cross-sections, as gdsfactory9's.

Re-modeled: `simplify` and `all_angle` are not honored. Each core port
carries the endpoint profile relative to that port, including auxiliary
bands. Auxiliary ports describe only their own strip.

Args:
    p: Path to extrude.
    transition: Transition or TransitionAsymmetric object describing the cross-sections and default transition types.
    all_angle: [removed: gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return] if True, returns a ComponentAllAngle.
    ports: Map original input band indices to port names and type. Default
        names count input cores first, then auxiliary bands, then output bands
        that start from a tip. A strip has no port at its tip.
    section_pairs: Explicit pairs of original input and output band indices.
        None in a pair is a tip, `transition.tip_width` wide, and bands that
        no pair names are skipped. By default, cores pair in profile order and
        auxiliary bands pair by layer and occurrence, and
        `transition.unpaired` says what happens to the others.
    skip_transition: Skip transition.
    hidden: Hidden.
    simplify: [review -> pending: polygon simplification tolerance can be forwarded to Rust extrusion] Simplify.

Returns:
    [type_divergence: gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)] Resulting component.

!!! note "Argument dispositions"
    - **Removed:** `all_angle` (gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return)
    - **Type divergence (review):** `return` (gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle))
    - **gdsfactory10 additions:** `hidden`, `ports`, `section_pairs`, `simplify`, `skip_transition`

```gdsf
import gdsfactory as gf

xs1 = gf.cross_section.strip(width=0.5)
xs2 = gf.cross_section.strip(width=1.5)
t = gf.path.transition(xs1, xs2)
gf.path.extrude_transition(gf.path.straight(length=10), t).plot()
```

## `gdsfactory.path.reflect_points`

```python
def reflect_points(points: NDArray[np.float64], p1: tuple[float, float] = (0, 0), p2: tuple[float, float] = (1, 0)) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/path.py:1384`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1384)*

Reflect points across the line `p1`-`p2`, as gdsfactory9's.

Args:
    points: array-like[N][2].
    p1: Coordinates of the start of the reflecting line.
    p2: Coordinates of the end of the reflecting line.

Returns:
    A new set of points that are reflected across ``p1`` and ``p2``.

```gdsf
from gdsfactory.path import reflect_points

reflect_points([[1.0, 2.0], [3.0, 4.0]], p1=(0, 0), p2=(1, 0)).round(3).tolist()
```

## `gdsfactory.path.smooth`

```python
def smooth(points: NDArray[np.float64] | Path, radius: float = 4.0, bend: PathFactory | None = None) -> Path
```

*Source: [`python/gdsfactory/path.py:1443`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1443)*

A smooth `Path` from a series of waypoints, as gdsfactory9's.

Args:
    points: array-like[N][2] List of waypoints for the path to follow.
    radius: radius of curvature, passed to `bend`.
    bend: bend function that returns a path that round corners.

Returns:
    Constructed path.

```gdsf
import gdsfactory as gf

p = gf.path.smooth([(0, 0), (15, 0), (15, 15), (30, 15)], radius=4.0)
p.extrude(gf.cross_section.strip()).plot()
```

## `gdsfactory.path.spiral_archimedean`

```python
def spiral_archimedean(min_bend_radius: float, separation: float, number_of_loops: float, npoints: int) -> Path
```

*Source: [`python/gdsfactory/path.py:1509`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1509)*

An Archimedean spiral path, as gdsfactory9's.

Args:
    min_bend_radius: Inner radius of the spiral.
    separation: Half the radial separation between loops in um. The current formula is retained for compatibility with existing layouts, so adjacent turns are separated by ``2 * separation``.
    number_of_loops: number of loops.
    npoints: number of Points.

Returns:
    Constructed path.

```gdsf
import gdsfactory as gf

p = gf.path.spiral_archimedean(min_bend_radius=5, separation=2, number_of_loops=2, npoints=400)
p.extrude(gf.cross_section.strip()).plot()
```

## `gdsfactory.path.straight`

```python
def straight(length: float = 10.0, npoints: int = 2) -> Path
```

*Source: [`python/gdsfactory/path.py:1542`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1542)*

A straight path, as gdsfactory9's ``straight``.

Args:
    length: of straight.
    npoints: number of points.

Returns:
    Constructed path.

```gdsf
import gdsfactory as gf

p = gf.path.straight(length=15)
p.extrude(gf.cross_section.strip()).plot()
```

## `gdsfactory.path.topic`

```python
def topic(radius: float = 10.0, angle: float = 90.0, p: float = 0.1, npoints: int = 100) -> Path
```

*Source: [`python/gdsfactory/path.py:1637`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1637)*

A Third Order Polynomial Interconnected Circular bend, as gdsfactory9's.

Re-modeled: the integrals are trapezoids and the root find is bisection
(gdsfactory10 has no scipy).

Args:
    radius: radius at the start and end of bend.
    angle: total angle of the curve in degrees.
    p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
    npoints: Number of points used per 360 degrees.

Returns:
    Constructed path.

```gdsf
import gdsfactory as gf

p = gf.path.topic(radius=10, angle=90, p=0.1)
p.extrude(gf.cross_section.strip()).plot()
```

## `gdsfactory.path.transition`

```python
def transition(cross_section1: CrossSectionSpec, cross_section2: CrossSectionSpec, width_type: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = 'sine', offset_type: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = 'sine', *, unpaired: Literal['drop', 'tip', 'error'] | None = None, tip_width: float | Mapping[str, float] | Mapping[LayerSpec, float] | None = None) -> Transition
```

*Source: [`python/gdsfactory/path.py:1722`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1722)*

A smoothly-transitioning `Transition` between two cross-sections.

Re-modeled: the common-layer check uses the cross-sections' bands.

Args:
    cross_section1: First CrossSection.
    cross_section2: Second CrossSection.
    width_type: 'sine', 'parabolic', 'linear' or Callable. type of width transition used if any widths are different between the two input CrossSections.
    offset_type: 'sine', 'parabolic', 'linear' or Callable. type of width transition used if any widths are different between the two input CrossSections.
    unpaired: what happens to a strip that has no partner on its layer in the
        other cross-section. "tip" tapers it to `tip_width` at the end it is
        missing from, around its own centre. "drop" leaves it out, "error"
        raises, and None leaves it out with a warning.
    tip_width: width of the tips in um, for every layer or by layer.

Returns:
    Result of type `Transition`.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `tip_width`, `unpaired`

```gdsf
import gdsfactory as gf

t = gf.path.transition(gf.cross_section.strip(width=0.5), gf.cross_section.strip(width=2.0))
gf.path.straight(length=10).extrude_transition(t).plot()
```

## `gdsfactory.path.transition_adiabatic`

```python
def transition_adiabatic(w1: float, w2: float, neff_w: Callable[[float], float], wavelength: float = 1.55, alpha: float = 1, max_length: float = 200, num_points_ODE: int = 2000) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

*Source: [`python/gdsfactory/path.py:1773`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1773)*

The points of an optimal adiabatic transition, as gdsfactory9's.

Integrates `dx/dW = neff(W)*W/(alpha*wavelength)` between the requested
widths, then samples the full length including both endpoints. Raises
`ValueError` if the required length exceeds `max_length`.

Args:
    w1: start width in um.
    w2: end width in um.
    neff_w: effective index as a function of a scalar width.
    wavelength: wavelength, in same units as widths.
    alpha: parameter that scales the rate of width change - closer to 0 means longer and more adiabatic; - 1 is the intuitive limit beyond which higher order modes are excited; - [2] reports good performance up to 1.4 for fundamental TE in SOI (for multiple core thicknesses).
    max_length: maximum length in um.
    num_points_ODE: number of samplings points for the ODE solve. References: [1] Burns, W. K., et al. "Optical waveguide parabolic coupling horns." Appl. Phys. Lett., vol. 30, no. 1, 1 Jan. 1977, pp. 28-30, doi:10.1063/1.89199. [2] Fu, Yunfei, et al. "Efficient adiabatic silicon-on-insulator waveguide taper." Photonics Res., vol. 2, no. 3, 1 June 2014, pp. A41-A44, doi:10.1364/PRJ.2.000A41.

Returns:
    Result of type `tuple[NDArray[np.float64], NDArray[np.float64]]`.

```gdsf
from gdsfactory.path import transition_adiabatic

x, w = transition_adiabatic(0.5, 2.0, neff_w=lambda width: 2.4 + 0.2 * width)
(len(x), round(float(x[-1]), 2))
```

## `gdsfactory.path.transition_asymmetric`

```python
def transition_asymmetric(cross_section1: CrossSectionSpec, cross_section2: CrossSectionSpec, width_type1: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = 'sine', width_type2: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = 'sine', offset_type1: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = 'sine', offset_type2: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = 'sine', *, unpaired: Literal['drop', 'tip', 'error'] | None = None, tip_width: float | Mapping[str, float] | Mapping[LayerSpec, float] | None = None) -> TransitionAsymmetric
```

*Source: [`python/gdsfactory/path.py:1825`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1825)*

A `TransitionAsymmetric` between two cross-sections, as gdsfactory9's.

Args:
    cross_section1: First CrossSection.
    cross_section2: Second CrossSection.
    width_type1: transition type for lower edge width.
    width_type2: transition type for upper edge width.
    offset_type1: transition type for lower edge offset.
    offset_type2: transition type for upper edge offset.
    unpaired: what happens to a strip that has no partner on its layer in the
        other cross-section. "tip" tapers it to `tip_width` at the end it is
        missing from, around its own centre. "drop" leaves it out, "error"
        raises, and None leaves it out with a warning.
    tip_width: width of the tips in um, for every layer or by layer.

Returns:
    Result of type `TransitionAsymmetric`.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `tip_width`, `unpaired`

```gdsf
import gdsfactory as gf
from gdsfactory.path import transition_asymmetric

t = transition_asymmetric(gf.cross_section.strip(width=0.5), gf.cross_section.strip(width=1.5))
gf.path.straight(length=10).extrude_transition(t).plot()
```

## `gdsfactory.path.transition_exponential`

```python
def transition_exponential(y1: float, y2: float, exp: float = 0.5) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]
```

*Source: [`python/gdsfactory/path.py:1890`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/path.py#L1890)*

The function for an exponential width transition, as gdsfactory9's.

Args:
    y1: start width in um.
    y2: end width in um.
    exp: exponent.

Returns:
    Result of type `Callable[[NDArray[np.float64]], NDArray[np.float64]]`.

```gdsf
from gdsfactory.path import transition_exponential

fn = transition_exponential(0.5, 2.0, exp=0.5)
round(float(fn(0.5)), 3)
```
