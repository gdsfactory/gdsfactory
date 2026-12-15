#!/usr/bin/env python3
"""The SDK-side client of the gdsfactory9 reference oracle.

Runs in the SDK environment (the local `gdsfactory10`, imported as `gdsfactory`) and
launches `upstream/worker.py` in `upstream/.venv` as a subprocess, because the
two SDKs share the top-level import name `gdsfactory` and cannot share one
interpreter. Returns the worker's bundle as a dict.

    from upstream import build, available
    result = build("gdsfactory.components.straight", {"length": 10})

`available()` is False until `just upstream-venv` has created the environment, so a
caller can skip rather than fail.
"""

from __future__ import annotations

import atexit
import json
import pathlib
import select
import subprocess
import sys
import threading
import typing

ROOT = pathlib.Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "upstream"
WORKER = UPSTREAM / "worker.py"


def _python() -> pathlib.Path | None:
    for candidate in (
        UPSTREAM / ".venv" / "bin" / "python",
        UPSTREAM / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.exists():
            return candidate
    return None


def _last_json(stdout: str) -> str:
    """The worker's JSON is its last stdout line, after any user prints."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("the gdsfactory9 worker produced no output")
    return lines[-1]


def available() -> bool:
    """Whether the gdsfactory9 environment exists (`just upstream-venv`)."""
    return _python() is not None and WORKER.exists()


def python() -> pathlib.Path | None:
    """The gdsfactory9 interpreter, or `None`."""
    return _python()


def version() -> str:
    """The pinned gdsfactory9 version, from its metadata."""
    python = _python()
    if python is None:
        return "unknown"
    completed = subprocess.run(
        [
            str(python),
            "-c",
            "from importlib.metadata import version; print(version('gdsfactory'))",
        ],
        capture_output=True,
        text=True,
        timeout=120.0,
    )
    if completed.returncode != 0:
        return "unknown"
    return completed.stdout.strip()


def root() -> pathlib.Path:
    """The gdsfactory9 `gdsfactory` package directory, for source-only tooling.

    Read by path, never imported: the mirror checker, the surface ledger and the
    docstring generator want gdsfactory9's *tree*, not a live module beside the
    local one.
    """
    base = UPSTREAM / ".venv"
    candidates = list(base.glob("lib/python*/site-packages/gdsfactory"))
    candidates += list(base.glob("Lib/site-packages/gdsfactory"))
    if not candidates:
        raise RuntimeError(
            "the gdsfactory9 package tree was not found; run `just upstream-venv`"
        )
    return sorted(candidates)[-1]


_WORKER_LOCK = threading.Lock()
_WORKER_PROC: subprocess.Popen[str] | None = None
_WORKER_CALLS = 0
_WORKER_MAX_CALLS = 500


def _close_worker() -> None:
    global _WORKER_PROC, _WORKER_CALLS
    proc = _WORKER_PROC
    _WORKER_PROC = None
    _WORKER_CALLS = 0
    if proc is None:
        return
    try:
        if proc.stdin:
            proc.stdin.close()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass


atexit.register(_close_worker)


def _get_worker(python: pathlib.Path) -> subprocess.Popen[str]:
    global _WORKER_PROC, _WORKER_CALLS
    if _WORKER_PROC is not None and (
        _WORKER_PROC.poll() is not None or _WORKER_CALLS >= _WORKER_MAX_CALLS
    ):
        _close_worker()
    if _WORKER_PROC is None:
        _WORKER_PROC = subprocess.Popen(
            [str(python), str(WORKER), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=str(ROOT),
        )
        _WORKER_CALLS = 0
    return _WORKER_PROC


def _read_line_timeout(stream: typing.IO[str], timeout: float) -> str:
    if sys.platform != "win32":
        ready, _, _ = select.select([stream], [], [], timeout)
        if not ready:
            raise TimeoutError(f"gdsfactory9 worker timed out after {timeout}s")
    return stream.readline()


def build(
    factory: str,
    params: dict | None = None,
    *,
    name: str = "cell",
    out_dir: str | pathlib.Path | None = None,
    timeout: float = 300.0,
) -> dict:
    """Build `factory` with gdsfactory9 and return its bundle.

    Uses a persistent `upstream/worker.py --serve` subprocess so gdsfactory9
    is imported once across many calls (recycled every 500 builds).
    Raises `RuntimeError` when the gdsfactory9 environment is missing or the worker
    fails (its message carries the traceback).
    """
    global _WORKER_CALLS
    python = _python()
    if python is None:
        raise RuntimeError(
            "the gdsfactory9 oracle is not installed; run `just upstream-venv`"
        )
    request = {
        "factory": factory,
        "params": dict(params or {}),
        "name": name,
        "out_dir": str(out_dir) if out_dir is not None else None,
    }
    line = json.dumps(request) + "\n"
    with _WORKER_LOCK:
        for attempt in range(2):
            proc = _get_worker(python)
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
                raw = _read_line_timeout(proc.stdout, timeout)
            except TimeoutError:
                _close_worker()
                raise RuntimeError(
                    f"gdsfactory9 build of {factory!r} timed out after {timeout}s"
                ) from None
            except OSError:
                _close_worker()
                if attempt == 0:
                    continue
                raise RuntimeError(
                    f"gdsfactory9 worker died while building {factory!r}"
                ) from None
            if not raw:
                _close_worker()
                if attempt == 0:
                    continue
                raise RuntimeError(
                    f"gdsfactory9 worker exited while building {factory!r}"
                )
            _WORKER_CALLS += 1
            reply = json.loads(raw)
            if "error" in reply:
                raise RuntimeError(
                    f"gdsfactory9 build of {factory!r} failed:\n{reply['error'].strip()}"
                )
            return reply["ok"]
    raise RuntimeError(f"gdsfactory9 build of {factory!r} failed")


def run_remote(
    code: str, work: str | pathlib.Path | None = None, *, timeout: float = 300.0
) -> object:
    """Run one notebook cell's gdsfactory9 half and return its last expression.

    The comparison notebooks were written for a single kernel; with both SDKs
    now `gdsfactory`, their gdsfactory9 cells run here, in `upstream/.venv`, with
    `gf` (gdsfactory9) and `WORK` in scope, sharing the filesystem so any GDS they
    write is visible to the local kernel.
    """
    python = _python()
    if python is None:
        raise RuntimeError(
            "the gdsfactory9 oracle is not installed; run `just upstream-venv`"
        )
    request = {"exec": code, "work": str(work) if work is not None else None}
    completed = subprocess.run(
        [str(python), str(WORKER)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )
    if completed.returncode != 0:
        raise RuntimeError(f"gdsfactory9 cell failed:\n{completed.stderr.strip()}")
    return json.loads(_last_json(completed.stdout))["result"]


def components() -> list[str]:
    """The gdsfactory9 `gdsfactory.components` names, from the oracle."""
    python = _python()
    if python is None:
        raise RuntimeError(
            "the gdsfactory9 oracle is not installed; run `just upstream-venv`"
        )
    completed = subprocess.run(
        [str(python), str(WORKER)],
        input=json.dumps({"list": True}),
        capture_output=True,
        text=True,
        timeout=300.0,
        cwd=str(ROOT),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"gdsfactory9 component list failed:\n{completed.stderr.strip()}"
        )
    return json.loads(_last_json(completed.stdout))["components"]


def signatures() -> dict[str, list[str]]:
    """Each gdsfactory9 cell and the parameters it requires (no default), from the
    oracle. A name missing here is a cell the pinned gdsfactory does not have."""
    return _cells()["signatures"]


def factories() -> dict[str, str]:
    """Each gdsfactory9 cell's dotted factory path: `gdsfactory.components.<name>`
    for an export, its module for a cell gdsfactory9 defines but does not export."""
    return _cells()["factories"]


_CELLS: dict | None = None


def _cells() -> dict:
    global _CELLS
    if _CELLS is not None:
        return _CELLS
    python = _python()
    if python is None:
        raise RuntimeError(
            "the gdsfactory9 oracle is not installed; run `just upstream-venv`"
        )
    completed = subprocess.run(
        [str(python), str(WORKER)],
        input=json.dumps({"signatures": True}),
        capture_output=True,
        text=True,
        timeout=300.0,
        cwd=str(ROOT),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"gdsfactory9 signature list failed:\n{completed.stderr.strip()}"
        )
    _CELLS = json.loads(_last_json(completed.stdout))
    return _CELLS


def main() -> int:
    """`python upstream/upstream.py <factory> [params-json]` for a quick probe."""
    if len(sys.argv) < 2:
        print("usage: upstream/upstream.py <factory> [params-json]", file=sys.stderr)
        return 2
    if not available():
        print(
            "the gdsfactory9 oracle is not installed; run `just upstream-venv`",
            file=sys.stderr,
        )
        return 1
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    result = build(sys.argv[1], params)
    summary = {key: value for key, value in result.items() if key != "netlist"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
