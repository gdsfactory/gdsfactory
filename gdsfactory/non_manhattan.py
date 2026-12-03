"""Find instances placed at non-Manhattan angles.

A regular instance stores its geometry on the database grid. Rotating it by
an angle that is not a multiple of 90 degrees (for example by connecting it to
a 30 degree port) snaps every vertex and every port independently, which
leaves sub-nm notches and gaps at the connection.

All-angle cells (``gf.vcell`` / ``gf.ComponentAllAngle``) placed with
``Component.add_ref_off_grid`` keep the geometry in floating point and snap
only once, so they do not have this problem.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import kfactory as kf
from kfactory import kdb

if TYPE_CHECKING:
    from gdsfactory.component import Component, ComponentAllAngle

type NonManhattanBehavior = Literal["ignore", "warn", "error"]

_MAX_REPORTED = 10


class NonManhattanInstanceError(ValueError):
    """Raised when a component contains non-Manhattan instances."""


@dataclass(frozen=True)
class NonManhattanInstance:
    """A regular instance with a non-Manhattan rotation or a magnification.

    Both are stored as a complex transformation, which places the vertices and
    ports of the instance off the grid.

    Attributes:
        parent: name of the cell that contains the instance.
        name: instance name.
        cell: name of the instantiated cell.
        orientation: instance rotation in degrees.
        magnification: instance magnification.
        notches: number of notches or gaps narrower than the threshold found
            around the instance ports. None if they were not measured.
            A notch between two non-Manhattan instances is counted on both.
    """

    parent: str
    name: str | None
    cell: str
    orientation: float
    magnification: float
    notches: int | None = None

    def __str__(self) -> str:
        """Returns a one line description."""
        magnification = (
            "" if self.magnification == 1 else f", magnification {self.magnification:g}"
        )
        notches = "" if self.notches is None else f", {self.notches} notch(es)"
        return (
            f"{self.name!r} ({self.cell!r}) in {self.parent!r} "
            f"at {self.orientation:g} deg{magnification}{notches}"
        )


def _count_notches(cell: Any, inst: Any, threshold: int) -> int:
    """Returns the number of narrow gaps around the ports of an instance.

    Args:
        cell: cell that contains the instance.
        inst: instance to inspect.
        threshold: gaps narrower than this are counted, in DBU.
    """
    kcl = cell.kcl
    count = 0
    for port in inst.ports:
        iport = port.to_itype()
        center = port.dcplx_trans.disp
        x, y = kcl.to_dbu(center.x), kcl.to_dbu(center.y)
        half = max(int(iport.width), 2 * threshold)
        box = kdb.Box(x - half, y - half, x + half, y + half)
        region = kdb.Region(
            cell.kdb_cell.begin_shapes_rec_touching(iport.layer, box)
        ).merged()
        count += sum(
            1
            for edge_pair in region.space_check(threshold).each()
            if edge_pair.bbox().touches(box)
        )
    return count


def _is_cell_function_output(cell: Any) -> bool:
    """Returns True if the cell was built by a ``gf.cell`` decorated function.

    Those cells are already checked when they are created (``check_instances``),
    so a non-Manhattan instance in them is a deliberate opt-out.
    """
    return getattr(cell, "function_name", None) is not None


def _regular_cells(
    component: Any, recursive: bool, skip_cell_functions: bool = False
) -> list[Any]:
    """Returns the regular (non-virtual) cells to inspect.

    All-angle cells and virtual instances are allowed, so they are only
    traversed to reach the regular cells below them.

    Args:
        component: component to inspect.
        recursive: also return the cells below the component.
        skip_cell_functions: skip the cells built by a ``gf.cell`` decorated
            function and everything below them, unless a cell is also reached
            through a cell that is not skipped.
    """
    if skip_cell_functions and _is_cell_function_output(component):
        return []
    if not recursive:
        return [] if isinstance(component, kf.VKCell) else [component]

    kcl = component.kcl
    cells: dict[int, Any] = {}
    seen_virtual: set[int] = set()
    stack = [component]
    while stack:
        cell = stack.pop()
        if isinstance(cell, kf.VKCell):
            if id(cell) not in seen_virtual:
                seen_virtual.add(id(cell))
                stack.extend(inst.cell for inst in cell.insts)
            continue
        index = cell.cell_index()
        if index in cells:
            continue
        if skip_cell_functions and _is_cell_function_output(cell):
            continue
        cells[index] = cell
        if skip_cell_functions:
            # Walk one level at a time, so that the subtree of a skipped cell
            # is skipped with it.
            stack.extend(kcl[child] for child in cell.kdb_cell.each_child_cell())
        else:
            for child in cell.called_cells():
                cells.setdefault(child, kcl[child])
        stack.extend(inst.cell for inst in cell.vinsts)
    return list(cells.values())


def find_non_manhattan_instances(
    component: Component | ComponentAllAngle,
    recursive: bool = True,
    notch_threshold: float | None = 0.02,
    skip_cell_functions: bool = False,
) -> list[NonManhattanInstance]:
    """Returns the regular instances with a non-Manhattan rotation or a magnification.

    Virtual instances (``Component.add_ref_off_grid``) are not reported, as they
    are resolved in floating point.

    Args:
        component: component to inspect.
        recursive: also inspect the cells below the component.
        notch_threshold: count the notches and gaps narrower than this around
            each instance port, in um. None skips the measurement.
        skip_cell_functions: skip the cells built by a ``gf.cell`` decorated
            function and the cells below them, for example an imported GDS.
            Those cells are already checked when they are created, so a
            non-Manhattan instance in them was allowed on purpose with
            ``gf.cell(check_instances=...)``. A cell that is also placed
            outside a cell function is still inspected.

    .. code::

        import gdsfactory as gf

        c = gf.Component()
        b = c << gf.components.bend_circular(angle=30)
        s = c << gf.components.straight(length=5)
        s.connect("o1", b.ports["o2"])

        for inst in gf.non_manhattan.find_non_manhattan_instances(c):
            print(inst)
    """
    kcl = component.kcl
    cells = _regular_cells(
        component, recursive=recursive, skip_cell_functions=skip_cell_functions
    )

    threshold = None if notch_threshold is None else kcl.to_dbu(notch_threshold)

    found: list[NonManhattanInstance] = []
    for cell in cells:
        # Iterate the KLayout instances directly, which is much faster than
        # wrapping every instance, and wrap only the offending ones.
        for kdb_inst in cell.kdb_cell.each_inst():
            if not kdb_inst.is_complex():
                continue
            inst = kf.DInstance(kcl=kcl, instance=kdb_inst)
            trans = inst.dcplx_trans
            found.append(
                NonManhattanInstance(
                    parent=cell.name,
                    name=inst.name,
                    cell=inst.cell.name,
                    orientation=trans.angle,
                    magnification=trans.mag,
                    notches=None
                    if threshold is None
                    else _count_notches(cell, inst, threshold),
                )
            )
    return found


def check_non_manhattan_instances(
    component: Component | ComponentAllAngle,
    on_non_manhattan: NonManhattanBehavior | None = None,
    recursive: bool = True,
    notch_threshold: float | None = None,
    skip_cell_functions: bool = False,
    stacklevel: int = 2,
) -> list[NonManhattanInstance]:
    """Warns or raises if the component has non-Manhattan instances.

    Args:
        component: component to check.
        on_non_manhattan: "ignore", "warn" or "error".
            Defaults to ``gf.CONF.on_non_manhattan_instance``.
        recursive: also check the cells below the component.
        notch_threshold: count the notches narrower than this, in um.
            None skips the measurement, which is faster.
        skip_cell_functions: skip the cells built by a ``gf.cell`` decorated
            function and the cells below them, which are already checked
            when they are created.
        stacklevel: stack level of the warning.
    """
    from gdsfactory.config import CONF

    behavior = on_non_manhattan or CONF.on_non_manhattan_instance
    if behavior == "ignore":
        return []

    found = find_non_manhattan_instances(
        component,
        recursive=recursive,
        notch_threshold=notch_threshold,
        skip_cell_functions=skip_cell_functions,
    )
    if not found:
        return found

    lines = [f"  {inst}" for inst in found[:_MAX_REPORTED]]
    if len(found) > _MAX_REPORTED:
        lines.append(f"  ... and {len(found) - _MAX_REPORTED} more")
    message = (
        f"{component.name!r} has {len(found)} instance(s) that are not placed at a "
        "multiple of 90 degrees or that are magnified:\n" + "\n".join(lines) + "\n"
        "Their vertices and ports snap to the grid independently, which can leave "
        "sub-nm notches and gaps at the connections. Build them as all-angle cells "
        "(gf.vcell, gf.ComponentAllAngle, bend_euler_all_angle, straight_all_angle) "
        "and place them with Component.add_ref_off_grid. "
        "Use gf.non_manhattan.find_non_manhattan_instances to measure the notches, "
        "or set gf.CONF.on_non_manhattan_instance = 'ignore' to silence this."
    )
    if behavior == "error":
        raise NonManhattanInstanceError(message)
    warnings.warn(message, stacklevel=stacklevel)
    return found


__all__ = [
    "NonManhattanInstance",
    "NonManhattanInstanceError",
    "check_non_manhattan_instances",
    "find_non_manhattan_instances",
]
