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

import os
import warnings
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import kfactory as kf
from kfactory import kdb

if TYPE_CHECKING:
    from kfactory.kcell import ProtoKCell

type NonManhattanBehavior = Literal["ignore", "warn", "error"]

_MAX_REPORTED = 10

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
"""Frames in this directory are skipped when a warning points at the caller."""

_CHECKED_INSTANCES = {
    kf.conf.CheckInstances.RAISE,
    kf.conf.CheckInstances.FLATTEN,
    kf.conf.CheckInstances.VINSTANCES,
}
"""``check_instances`` values that leave no complex direct instance in a cell."""

_unchecked_cells: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
"""Cells built by a cell function with the instance check turned off.

Keyed by ``id`` of the cell base, which is also stored as the value, so that a
reused ``id`` of a deleted cell does not match.
"""


class NonManhattanInstanceError(ValueError):
    """Raised when a component contains non-Manhattan instances."""


class NonManhattanInstanceWarning(UserWarning):
    """Warns that a component contains non-Manhattan instances.

    Filter it by category, for example
    ``warnings.filterwarnings("error", category=NonManhattanInstanceWarning)``.
    The warning points at the first caller outside gdsfactory, so a ``module``
    filter does not match it.
    """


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


def instances_are_checked(check_instances: Any) -> bool:
    """Returns True if ``check_instances`` removes or rejects complex instances.

    Args:
        check_instances: ``check_instances`` value of a cell function.
            None means the kfactory default.
    """
    if check_instances is None:
        check_instances = kf.config.check_instances
    return check_instances in _CHECKED_INSTANCES


def mark_instances_unchecked(cell: Any) -> None:
    """Records that a cell was built with the instance check turned off.

    Used as a post process by ``gf.cell``, so that the cells below it, for
    example an imported GDS, are not reported on write either.

    Args:
        cell: cell built by a cell function.
    """
    _unchecked_cells[id(cell.base)] = cell.base


def _is_cell_function_output(cell: Any) -> bool:
    """Returns True if the cell was built by a cell function."""
    return getattr(cell, "function_name", None) is not None


def _instances_unchecked(cell: Any) -> bool:
    """Returns True if a cell function turned the instance check off.

    The flag is set by ``gf.cell``. A cell function cell that still has
    complex instances can only come from a turned off check, which also covers
    cells built with ``kf.cell``.
    """
    base = cell.base
    if _unchecked_cells.get(id(base)) is base:
        return True
    return any(inst.is_complex() for inst in cell.kdb_cell.each_inst())


def _regular_cells(
    component: Any, recursive: bool, skip_checked_cells: bool = False
) -> list[Any]:
    """Returns the regular (non-virtual) cells whose instances are inspected.

    All-angle cells and virtual instances are allowed, so they are only
    traversed to reach the regular cells below them.

    Args:
        component: component to inspect.
        recursive: also return the cells below the component.
        skip_checked_cells: skip the cells whose instances were checked when
            they were created. See ``find_non_manhattan_instances``.
    """
    if not recursive:
        if isinstance(component, kf.VKCell):
            return []
        if skip_checked_cells and _is_cell_function_output(component):
            return []
        return [component]

    kcl = component.kcl
    cells: dict[int, Any] = {}
    visited: set[int] = set()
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
        if index in visited:
            continue
        visited.add(index)
        stack.extend(inst.cell for inst in cell.vinsts)
        if not skip_checked_cells:
            cells[index] = cell
            for child in cell.called_cells():
                if child not in visited:
                    visited.add(child)
                    cells[child] = kcl[child]
            continue
        # Each cell is classified on its own, so a cell is visited once even
        # when it is reached through several parents.
        if _is_cell_function_output(cell):
            if _instances_unchecked(cell):
                continue  # opted out, together with everything below it
        else:
            cells[index] = cell
        stack.extend(
            kcl[child]
            for child in cell.kdb_cell.each_child_cell()
            if child not in visited
        )
    return list(cells.values())


def find_non_manhattan_instances(
    component: ProtoKCell[Any, Any],
    recursive: bool = True,
    notch_threshold: float | None = 0.02,
    skip_checked_cells: bool = False,
) -> list[NonManhattanInstance]:
    """Returns the regular instances with a non-Manhattan rotation or a magnification.

    Virtual instances (``Component.add_ref_off_grid``) are not reported, as they
    are resolved in floating point.

    Args:
        component: component to inspect.
        recursive: also inspect the cells below the component.
        notch_threshold: count the notches and gaps narrower than this around
            each instance port, in um. None skips the measurement.
        skip_checked_cells: skip the instances that were already checked
            when their cell was created. Those are the direct instances of the
            cells built by a cell function, which raise on a non-Manhattan
            instance by default. If the cell function turned that check off
            (``gf.cell(check_instances=False)``), everything below it is
            skipped too, for example an imported GDS. The cells below a cell
            function that kept the check are still inspected, because the
            check only covers the direct instances.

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
        component, recursive=recursive, skip_checked_cells=skip_checked_cells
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
    component: ProtoKCell[Any, Any],
    on_non_manhattan: NonManhattanBehavior | None = None,
    recursive: bool = True,
    notch_threshold: float | None = None,
    skip_checked_cells: bool = False,
) -> list[NonManhattanInstance]:
    """Warns or raises if the component has non-Manhattan instances.

    Args:
        component: component to check.
        on_non_manhattan: "ignore", "warn" or "error".
            Defaults to ``gf.CONF.on_non_manhattan_instance``.
        recursive: also check the cells below the component.
        notch_threshold: count the notches narrower than this, in um.
            None skips the measurement, which is faster.
        skip_checked_cells: skip the instances that were already checked
            when their cell was created. See ``find_non_manhattan_instances``.

    The warning is a ``NonManhattanInstanceWarning`` and points at the first
    caller outside gdsfactory.
    """
    from gdsfactory.config import CONF

    behavior = on_non_manhattan or CONF.on_non_manhattan_instance
    if behavior == "ignore":
        return []

    found = find_non_manhattan_instances(
        component,
        recursive=recursive,
        notch_threshold=notch_threshold,
        skip_checked_cells=skip_checked_cells,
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
    warnings.warn(
        message,
        NonManhattanInstanceWarning,
        stacklevel=2,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return found


__all__ = [
    "NonManhattanInstance",
    "NonManhattanInstanceError",
    "NonManhattanInstanceWarning",
    "check_non_manhattan_instances",
    "find_non_manhattan_instances",
    "instances_are_checked",
    "mark_instances_unchecked",
]
