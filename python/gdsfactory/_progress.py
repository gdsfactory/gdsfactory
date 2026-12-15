"""Opt-in progress records for a host's realize subprocess."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

enabled = os.environ.get("GDSF_CELL_PROGRESS") == "1"


def emit(record: str) -> None:
    # One short write, even after a partial diagnostic. No parameters or geometry.
    try:
        os.write(2, f"\x1egdsf-cell:{record}\n".encode("utf-8", "replace"))
    except OSError:
        pass  # A closed progress pipe cannot fail a build.


@contextmanager
def fill() -> Iterator[Any]:
    if not enabled:
        yield
        return
    emit("fill:start")
    try:
        yield
    except BaseException:
        emit("fill:failed")
        raise
    else:
        emit("fill:end")
