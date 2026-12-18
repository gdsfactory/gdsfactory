"""gdsfactory10's mirror of gdsfactory9's ``install.py``.

gdsfactory9's installer copies KLayout packages and plugin files onto the
machine. gdsfactory10 does not install KLayout, so those names are removed and raise
``MigrationError``. The plain filesystem helpers stay: ``copy``, ``make_link``
and ``remove_path_or_dir``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


import os
import pathlib
import shutil

from gdsfactory._migration import mirrors
from gdsfactory._removed import module_getattr, removed

__all__ = ["copy", "make_link", "remove_path_or_dir"]

removed(
    "gdsfactory.install",
    "clone_or_update_repository",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "convert_py_to_ipynb",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "get_klayout_path",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "home",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "install_gdsdiff",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "install_klayout_package",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "install_klayout_technology",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)
removed(
    "gdsfactory.install",
    "py_files",
    "gdsfactory10 does not install KLayout or its plugins; install them yourself and "
    "point the project at them",
)


@mirrors("gdsfactory.install.copy")
def copy(src: Path, dest: Path) -> None:
    """Copy `src` to `dest`, overwriting, as gdsfactory9's.

    Args:
        src: Src.
        dest: Dest.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.install import copy

        src = pathlib.Path("a.txt")
        src.write_text("hello", encoding="utf-8")
        dst = pathlib.Path("b.txt")
        copy(src, dst)
        dst.read_text(encoding="utf-8")
        ```
    """
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() or dest.is_symlink():
        remove_path_or_dir(dest)
    if src.is_dir():
        shutil.copytree(src, dest)
    else:
        shutil.copy(src, dest)


@mirrors("gdsfactory.install.make_link")
def make_link(
    src: Path,
    dest: Path,
    overwrite: bool = True,
) -> None:
    """Symlink `dest` to `src`, as gdsfactory9's.

    Args:
        src: Src.
        dest: Dest.
        overwrite: Overwrite.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.install import make_link

        src = pathlib.Path("target.txt")
        src.write_text("ok", encoding="utf-8")
        link = pathlib.Path("link.txt")
        make_link(src, link)
        link.is_symlink()
        ```
    """
    dest = pathlib.Path(dest)
    if dest.exists() and not overwrite:
        return
    if dest.exists() or dest.is_symlink():
        remove_path_or_dir(dest)
    os.symlink(src, dest, target_is_directory=src.is_dir())


@mirrors("gdsfactory.install.remove_path_or_dir")
def remove_path_or_dir(dest: Path) -> None:
    """Remove a file, directory or symlink, as gdsfactory9's.

    Args:
        dest: Dest.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.install import remove_path_or_dir

        p = pathlib.Path("temp.txt")
        p.write_text("bye", encoding="utf-8")
        remove_path_or_dir(p)
        p.exists()
        ```
    """
    if dest.is_symlink():
        os.unlink(dest)
    elif dest.is_dir():
        shutil.rmtree(dest)
    else:
        os.remove(dest)


def __getattr__(name: str) -> object:
    return module_getattr(__name__, name)
