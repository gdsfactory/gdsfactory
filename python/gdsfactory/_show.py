"""Showing a component: a host application, the standalone viewer, KLayout or matplotlib."""

from __future__ import annotations

import os
import typing
from typing import TYPE_CHECKING, Annotated, Literal, overload

from gdsfactory import _gdsf, _session
from gdsfactory._gdsf import klayout_sync as _klayout_sync
from gdsfactory._gdsf import render_component as _render_png
from gdsfactory._migration import (
    GdsfDivergenceWarning,
    MirrorAdded,
    MirrorTypeDivergence,
    mirrors,
)
from gdsfactory._session import _store
from gdsfactory._version import __version__
from gdsfactory._write import _write_layout, write_gds

if TYPE_CHECKING:
    import collections.abc
    import socket

    import gdsfactory.typings as gt
    from gdsfactory.pdk import Technology
    from gdsfactory.technology import LayerStack, LayerViews


_KLAYOUT_ONLY = ("lyrdb", "l2n", "technology", "file_format")


@mirrors(
    "gdsfactory.show",
    alternative={"layout": "component"},
    removed={
        "library_save_options": "a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options",
        "markers": "KLayout marker shapes and lay.Marker configs; gdsfactory10 has no kdb shapes or KLayout session to draw them in",
        "save_options": "a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options",
        "use_libraries": "saves other KCLayouts as KLayout libraries; gdsfactory10 has no KCLayout registry, so every placed cell is written into the one file",
    },
    type_divergence={
        "file_format": "default 'gds', a deliberate divergence: gdsfactory10's GDS writer is its reference stream; gdsfactory9 defaults to 'oas', still available as file_format='oas'",
        "l2n": "a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save",
        "lyrdb": "a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save",
    },
    adds=("connectivity", "layer_stack", "target", "wait"),
)
def show(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    target: Annotated[Literal["gdsf", "klayout", "matplotlib"], MirrorAdded] = "gdsf",
    layer_stack: Annotated[str | os.PathLike[str] | None, MirrorAdded] = None,
    wait: Annotated[bool, MirrorAdded] = False,
    connectivity: Annotated[bool | None, MirrorAdded] = None,
    lyrdb: Annotated[
        str | os.PathLike | None,
        MirrorTypeDivergence(
            "a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save"
        ),
    ] = None,
    l2n: Annotated[
        str | os.PathLike | None,
        MirrorTypeDivergence(
            "a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save"
        ),
    ] = None,
    technology: str | None = None,
    keep_position: bool = True,
    set_technology: bool = True,
    file_format: Annotated[
        Literal["gds", "oas"],
        MirrorTypeDivergence(
            "default 'gds', a deliberate divergence: gdsfactory10's GDS writer is its reference stream; gdsfactory9 defaults to 'oas', still available as file_format='oas'"
        ),
    ] = "gds",
) -> str | bytes:
    """Show a component (or a `.gds` path).

    `target` picks where. `"gdsf"` (the default) shows a store-backed component
    in a running host application on the same store when one answers,
    and otherwise opens the standalone `gdsf-viewer` on a temporary layout;
    `"klayout"` streams to KLayout through `gdsfactory.klayout_sync`; `"matplotlib"`
    renders the layout and shows it in a matplotlib window, importing
    matplotlib only then (it is never a gdsfactory10 dependency).

    `layer_stack` is a path to a layer-stack JSON for the viewer and
    matplotlib; `wait=True` blocks until the standalone viewer exits;
    `connectivity=None` inherits the active PDK's rules for the standalone
    viewer (supply two-layer direct or three-layer via rules to override them,
    or `{}` for same-layer tracing only, or an explicit `symbols`/`rules`
    mapping). The KLayout options apply to the `"klayout"` target only and
    warn with a `GdsfDivergenceWarning` elsewhere: `lyrdb` and `l2n` open a
    report or netlist database file with the layout, `technology` (sent when
    `set_technology`) picks the KLayout technology, `keep_position` keeps
    KLayout's current view, and `file_format` is the format of the streamed
    file. A `.gds` path always opens in the standalone viewer. Returns the
    layout path, or the store cell name when a host application showed it.

    Args:
        component: Component to operate on.
        target: [adds] Target.
        layer_stack: [adds] Layer stack.
        wait: [adds] Wait.
        connectivity: [adds] Connectivity.
        lyrdb: [type_divergence: a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save] A KLayout report database file (.lyrdb/.rdb) to show with the layout.
        l2n: [type_divergence: a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save] A KLayout netlist database file (.l2n) to show with the layout.
        technology: KLayout technology name to show the layout with.
        keep_position: Keep the current KLayout position if a view is already open.
        set_technology: Send `technology` to KLayout.
        file_format: [type_divergence: default 'gds', a deliberate divergence: gdsfactory10's GDS writer is its reference stream; gdsfactory9 defaults to 'oas', still available as file_format='oas'] Format of the streamed file, `"gds"` or `"oas"`.

    gdsfactory9 Args:
        layout: [alternative -> component] Use `component` instead.
        library_save_options: [removed] a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options.
        markers: [removed] KLayout marker shapes and lay.Marker configs; gdsfactory10 has no kdb shapes or KLayout session to draw them in.
        save_options: [removed] a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options.
        use_libraries: [removed] saves other KCLayouts as KLayout libraries; gdsfactory10 has no KCLayout registry, so every placed cell is written into the one file.

    Returns:
        The displayed cell name or layout path, or PNG bytes for matplotlib.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.components.straight(length=10)
        # gf.show(c) opens the desktop viewer; in headless/browser docs use plot():
        gf.plot(c)
        ```
    """
    if target not in ("gdsf", "klayout", "matplotlib"):
        raise ValueError(
            f"unknown show target {target!r}; choose 'gdsfactory10', 'klayout' or 'matplotlib'"
        )
    if target == "klayout":
        return klayout_sync(
            component,
            keep_position=keep_position,
            lyrdb=lyrdb,
            l2n=l2n,
            technology=technology if set_technology else None,
            file_format=file_format,
        )
    given = {
        "lyrdb": lyrdb is not None,
        "l2n": l2n is not None,
        "technology": technology is not None,
        "file_format": file_format != "gds",
    }
    ignored = [name for name in _KLAYOUT_ONLY if given[name]]
    if ignored:
        import warnings

        warnings.warn(
            f"show(target={target!r}) ignores {', '.join(ignored)}: "
            "the KLayout options apply to target='klayout' only",
            GdsfDivergenceWarning,
            stacklevel=3,
        )
    if target == "matplotlib":
        return _show_matplotlib(component)
    return _show_gdsf(
        component,
        layer_stack=layer_stack,
        wait=wait,
        connectivity=connectivity,
    )


def _show_gdsf(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    layer_stack: str | os.PathLike[str] | None = None,
    wait: bool = False,
    connectivity: bool | dict[str, object] | None = None,
) -> str:
    """The `"gdsf"` target: a running host on the same project, else the viewer."""
    cell = _stored_cell_name(component)
    comp_store = getattr(component, "store_path", None)
    if cell is not None and _app_show_realization(cell, store_path=comp_store):
        return cell
    return _show_standalone(
        component,
        layer_stack=layer_stack,
        wait=wait,
        connectivity=connectivity,
    )


def _stored_cell_name(
    component: _gdsf.Component | str | os.PathLike[str],
) -> str | None:
    """`component`'s store cell name when the store holds it, else `None`."""
    if isinstance(component, (str, os.PathLike)):
        return None
    key = getattr(component, "key", None)
    if key is None:
        return None
    # `Component.key` is a property (an int); a gdsfactory-shaped component may
    # expose it as a method, so accept either.
    if callable(key):
        try:
            key = key()
        except Exception:
            return None
    if not key:
        return None
    try:
        if not _store_holds(key, getattr(component, "store_path", None)):
            return None
    except Exception:
        return None
    return component.cell_name()


def _store_holds(key: int, store_path: str | None = None) -> bool:
    """Whether the store `store_path` (the current store when `None`) holds `key`.

    A component built from another library (`gf.c.*` in a project whose
    default library is its own) is realized into that library's store under
    `.gdsf/stores/<library-id>`, not the current one, so the
    check reads the component's own store and then restores the current one.
    """
    current = _store()
    if store_path is None or os.path.realpath(current.path) == os.path.realpath(
        store_path
    ):
        return current.artifact(key) is not None
    library = _session._library_id_from_store_path(store_path)
    if library is None:
        return current.artifact(key) is not None
    root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(store_path)))
    )
    token = _session._activate_library_store(library, root, force=True)
    try:
        return _store().artifact(key) is not None
    finally:
        _session._restore_library_store(token)


def _show_standalone(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    layer_stack: str | os.PathLike[str] | None = None,
    wait: bool = False,
    connectivity: bool | dict[str, object] | None = None,
) -> str:
    """Open `component` in the `gdsf-viewer` binary."""
    import json
    import tempfile

    from ._viewer_connectivity import viewer_connectivity

    environment = os.environ.copy()
    environment["GDSF_VIEWER_CONNECTIVITY"] = json.dumps(
        viewer_connectivity(connectivity)
    )
    if isinstance(component, (str, os.PathLike)):
        layout = os.fspath(component)
    else:
        layout = os.path.join(tempfile.gettempdir(), f"gdsf-show-{os.getpid()}.gds")
        write_gds([component], layout)
    command = [_viewer_binary(), layout]
    if layer_stack is not None:
        command.append(os.fspath(layer_stack))
    import subprocess

    viewer = subprocess.Popen(command, env=environment)
    if wait:
        viewer.wait()
    return layout


def _app_discovery_path(store_path: str | None = None) -> tuple[str, str | None]:
    """Path to the running host's `app.json` and the active library id, if the
    store lives under `<root>/.gdsf/stores/<library-id>`."""
    store_path = os.path.abspath(store_path or _session._store_path())
    library = _session._library_id_from_store_path(store_path)
    if library is not None:
        gdsf_dir = os.path.dirname(os.path.dirname(store_path))
        candidate = os.path.join(gdsf_dir, "app.json")
        if os.path.isfile(candidate):
            return candidate, library
    return os.path.join(store_path, "app.json"), library


def _app_show_realization(cell: str, *, store_path: str | None = None) -> bool:
    """Ask a running host application on this project to show a stored realization.

    A host publishes its loopback port in `<project>/.gdsf/app.json`
    (which also carries the library store);
    a missing or unreachable file is not an error — the caller falls back to
    the standalone viewer. Returns whether the host accepted it.
    """
    import json

    try:
        import socket
    except ImportError:
        return False
    discovery, library = _app_discovery_path(store_path)
    try:
        with open(discovery, encoding="utf-8") as handle:
            app = json.load(handle)
    except (OSError, ValueError):
        return False
    port = app.get("port")
    if not isinstance(port, int):
        return False
    args: dict[str, object] = {"realization": cell}
    if library:
        args["library"] = library
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as stream:
            _mcp_tool_call(stream, "show_realization", args)
    except (OSError, ValueError):
        return False
    return True


class _ToolResult(typing.TypedDict, total=False):
    content: list[dict[str, str]]
    isError: bool


class _Reply(typing.TypedDict, total=False):
    result: _ToolResult
    error: dict[str, str]


def _mcp_tool_call(
    stream: socket.socket, name: str, arguments: dict[str, object]
) -> _ToolResult | None:
    """One MCP `tools/call` over a newline-delimited JSON-RPC stream.

    The host serves an MCP server on the socket;
    the handshake is `initialize`, `notifications/initialized`, then the call.
    """
    import json

    buffer = b""

    def send(message: dict[str, object]) -> None:
        stream.sendall((json.dumps(message) + "\n").encode("utf-8"))

    def receive() -> _Reply:
        nonlocal buffer
        while b"\n" not in buffer:
            chunk = stream.recv(65536)
            if not chunk:
                raise OSError("the host closed the show channel")
            buffer += chunk
        line, _, buffer = buffer.partition(b"\n")
        return json.loads(line)

    send(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "gdsf", "version": __version__},
            },
        }
    )
    handshake = receive()
    if "error" in handshake:
        raise OSError(
            handshake["error"].get("message", "the host refused the handshake")
        )
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    send(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    reply = receive()
    if "error" in reply:
        raise OSError(reply["error"].get("message", "the host refused the call"))
    result = reply.get("result")
    # A refused command is an MCP *tool error* (`isError` on the result), not a
    # JSON-RPC error, so it must be raised here or `show` would report success
    # and skip the standalone fallback.
    if isinstance(result, dict) and result.get("isError"):
        raise OSError(_tool_error_message(result))
    return result


def _tool_error_message(result: _ToolResult) -> str:
    """The text of an MCP tool-error result, else a generic refusal."""
    for block in result.get("content") or ():
        if (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ):
            return block["text"]
    return "the host refused the call"


def _show_matplotlib(component: _gdsf.Component | str | os.PathLike[str]) -> bytes:
    """The `"matplotlib"` target: render and show in a matplotlib window."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib import image as mpimg
    except ImportError as error:
        raise ImportError(
            "the 'matplotlib' show target needs matplotlib installed "
            "(pip install matplotlib)"
        ) from error
    import io

    png = plot(component, show=False)
    image = mpimg.imread(io.BytesIO(png), format="png")
    figure, axes = plt.subplots()
    axes.imshow(image)
    axes.set_axis_off()
    figure.tight_layout()
    plt.show()
    return png


def _viewer_binary() -> str:
    """The `gdsf-viewer` binary: `$GDSF_VIEWER`, beside the package, or `PATH`."""
    configured = os.environ.get("GDSF_VIEWER")
    if configured:
        return configured
    package = os.path.dirname(os.path.abspath(__file__))
    # Windows puts the binary beside the package as `gdsf-viewer.exe`.
    names = (
        ("gdsf-viewer.exe", "bin/gdsf-viewer.exe")
        if os.name == "nt"
        else ("gdsf-viewer", "bin/gdsf-viewer")
    )
    for candidate in names:
        path = os.path.join(package, candidate)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    import shutil

    # `shutil.which` appends `PATHEXT` on Windows, so `gdsf-viewer` finds the
    # `.exe` there.
    found = shutil.which("gdsf-viewer")
    if found is not None:
        return found
    raise FileNotFoundError(
        "gdsf-viewer was not found; set $GDSF_VIEWER to the binary or build it "
        "with `just viewer`"
    )


def klayout_sync(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    keep_position: bool = True,
    lyrdb: str | os.PathLike[str] | None = None,
    l2n: str | os.PathLike[str] | None = None,
    technology: str | None = None,
    file_format: str = "gds",
) -> str:
    """Stream a component (or a layout path) to KLayout via Klive.

    Writes a `Component` to a temporary layout and sends the Klive message to
    KLayout's live-sync listener on `127.0.0.1:8082`, so KLayout opens (or
    reloads) it in place.
    `keep_position` keeps KLayout's current view when the file is already
    open. `lyrdb` and `l2n` are report and netlist database files KLayout
    opens with the layout (a missing file is a `ValueError`), `technology` a
    KLayout technology name, and `file_format` (`"gds"` or `"oas"`) the format
    of the temporary layout. Returns the layout path. KLayout must be running
    with the Klive plugin; without it the call raises naming the listener.
    Native only: the browser has no socket.
    """
    import json
    import tempfile

    if file_format not in ("gds", "oas"):
        raise ValueError(f"file_format expects 'gds' or 'oas', got {file_format!r}")
    extra: dict[str, str] = {}
    for key, value in (("lyrdb", lyrdb), ("l2n", l2n)):
        if value is None:
            continue
        path = os.path.realpath(os.path.expanduser(os.fspath(value)))
        if not os.path.isfile(path):
            raise ValueError(f"{path} is not a File")
        extra[key] = path
    if technology is not None:
        extra["technology"] = str(technology)
    if isinstance(component, (str, os.PathLike)):
        layout = os.fspath(component)
    else:
        layout = os.path.join(
            tempfile.gettempdir(), f"gdsf-klive-{os.getpid()}.{file_format}"
        )
        _write_layout([component], layout, format=file_format)
    if extra:
        _klayout_sync(layout, keep_position, json.dumps(extra))
    else:
        _klayout_sync(layout, keep_position)
    return layout


class _Png(bytes):
    """Rendered PNG bytes with a **compact** `repr`.

    `gdsfactory.plot`/`Component.plot` return the image as ordinary `bytes` — slice,
    compare and write them as before — but the `repr` is the image's size, not
    its pixels, so a plain REPL prints `<PNG widthxheight>`.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        if len(self) >= 24 and self[:8] == b"\x89PNG\r\n\x1a\n":
            width = int.from_bytes(self[16:20], "big")
            height = int.from_bytes(self[20:24], "big")
            return f"<PNG {width}x{height}>"
        return f"<PNG {len(self)} bytes>"


#: The MIME type of a plot's layout, which the gdsfactory10 notebook pane draws with
#: a layer selector.
_LAYOUT_MIME = "application/vnd.gdsf.layout+json"

#: A layout larger than this rides as a picture only.
_LAYOUT_LIMIT = 4 * 1024 * 1024


class _Layout(typing.TypedDict):
    gds: str
    options: dict[str, str | float]


class _DisplayPng(_Png):
    """A `_Png` that renders itself as a notebook's rich output.

    Returning this from `plot` makes `Component.plot()` the default notebook
    visualizer: IPython shows the picture through `_repr_png_`, and a renderer
    that prefers HTML gets an `<img>` through `_repr_html_`.
    `plot(show=False)` returns the plain `_Png`, which does not display.

    The bundle also carries the drawn layout and its render options as
    `application/vnd.gdsf.layout+json`, which the gdsfactory10 notebook pane draws with
    a layer selector; other front ends ignore it.
    """

    _layout: _Layout | None

    def _repr_png_(self) -> bytes:
        return bytes(self)

    def _repr_html_(self) -> str:
        import base64

        encoded = base64.b64encode(self).decode("ascii")
        return f'<img src="data:image/png;base64,{encoded}" alt="layout" />'

    def _repr_mimebundle_(
        self,
        include: collections.abc.Iterable[str] | None = None,
        exclude: collections.abc.Iterable[str] | None = None,
    ) -> dict[str, _Layout] | None:
        layout = getattr(self, "_layout", None)
        if layout is None:
            return None
        return {_LAYOUT_MIME: layout}

    def _bundle(self) -> dict:
        """The whole rich bundle, for an object that displays as this plot."""
        import base64

        bundle: dict[str, str | _Layout] = {
            "image/png": base64.b64encode(self).decode("ascii"),
            "text/html": self._repr_html_(),
        }
        bundle.update(self._repr_mimebundle_() or {})
        return bundle


def _layout_payload(layout: str, options: dict[str, str | float]) -> _Layout | None:
    """The `application/vnd.gdsf.layout+json` entry for a drawn layout, or
    `None` when the file is too large to ride in a notebook."""
    import base64

    try:
        if os.path.getsize(layout) > _LAYOUT_LIMIT:
            return None
        with open(layout, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    return {"gds": base64.b64encode(data).decode("ascii"), "options": dict(options)}


@overload
def plot(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    out: None = None,
    layer_views: LayerViews | None = None,
    layer_stack: LayerStack | None = None,
    width: float | None = None,
    height: float | None = None,
    pixel_size: float | None = None,
    margin: float | None = None,
    theme: str = "dark",
    depth: int | None = None,
    show: Literal[True] | None = None,
) -> _DisplayPng: ...


@overload
def plot(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    out: str | os.PathLike[str] | None = None,
    layer_views: LayerViews | None = None,
    layer_stack: LayerStack | None = None,
    width: float | None = None,
    height: float | None = None,
    pixel_size: float | None = None,
    margin: float | None = None,
    theme: str = "dark",
    depth: int | None = None,
    show: bool | None = None,
) -> _Png: ...


def plot(
    component: _gdsf.Component | str | os.PathLike[str],
    *,
    out: str | os.PathLike[str] | None = None,
    layer_views: LayerViews | None = None,
    layer_stack: LayerStack | None = None,
    width: float | None = None,
    height: float | None = None,
    pixel_size: float | None = None,
    margin: float | None = None,
    theme: str = "dark",
    depth: int | None = None,
    show: bool | None = None,
) -> _Png:
    """Render a component (or a `.gds` path) to PNG bytes.

    `gdsfactory.plot` is the headless half of viewing: it draws the layout in-process
    and returns the PNG, where `gdsfactory.show` opens the interactive viewer. It
    works native and under Pyodide, with no viewer binary and no subprocess.

    `out` writes the PNG to a path. `layer_views` takes a JSON document, a path
    to one, or an object with `to_json()`, and defaults to the active
    technology's; a layer its layer map names but no view styles is named
    after the map, so the notebook's layer chips show names, not numbers.
    `width`/`height` default to 800×600, and `pixel_size` (screen pixels per
    micrometre) overrides fitting. The layout is drawn flat; an extruded
    layer-stack view is left to downstream extensions.

    Unless `show=False` (or `out` given), it returns a rich `_Png` that a
    notebook shows inline through `_repr_png_`/`_repr_html_`, so a cell ending
    in `plot(...)` — or `c.plot()` — shows the picture with no eager display.
    With `show=False` (or `out=`), it returns the PNG as ordinary `bytes` whose
    `repr` is a short `<PNG widthxheight>` label rather than the pixels.
    """
    import json
    import tempfile

    options: dict[str, str | float] = {"theme": theme}
    for key, value in (
        ("width", width),
        ("height", height),
        ("pixel_size", pixel_size),
        ("margin", margin),
        ("depth", depth),
    ):
        if value is not None:
            options[key] = value
    try:
        from gdsfactory.pdk import get_technology

        technology = get_technology()
    except Exception:
        technology = None
    if layer_views is None:
        layer_views = getattr(technology, "layer_views", None)
    named = _named_layer_views(layer_views, getattr(technology, "layers", None))
    if named is not None:
        options["layer_views"] = named
    if layer_stack is None:
        layer_stack = getattr(technology, "layer_stack", None)
    if layer_stack is not None:
        options["layer_stack"] = _layer_stack_json(layer_stack, technology)
    if isinstance(component, (str, os.PathLike)):
        png = _gdsf.render_png(os.fspath(component), json.dumps(options))
    else:
        png = _render_png(_store(), component, json.dumps(options))
    if out is not None:
        with open(out, "wb") as handle:
            handle.write(png)
    if show is None:
        show = out is None
    if show:
        # A rich `_Png`: IPython renders it as the cell's output, so returning
        # it (rather than eagerly displaying and returning `None`) makes
        # `Component.plot()` the notebook's default visualizer.
        display = _DisplayPng(png)
        # The optional notebook layer selector needs interchange bytes.
        # The image itself never needs to project a native polygon.
        if isinstance(component, (str, os.PathLike)):
            display._layout = _layout_payload(os.fspath(component), options)
        else:
            with tempfile.TemporaryDirectory() as directory:
                layout = os.path.join(directory, "plot.gds")
                write_gds([component], layout)
                display._layout = _layout_payload(layout, options)
        return display
    return _Png(png)


def _json_document(value: object) -> str:
    """A `LayerViews`/`LayerStack` value as a JSON document string."""
    import json
    import tempfile

    if isinstance(value, (str, os.PathLike)):
        text = os.fspath(value)
        if text.lstrip().startswith("{"):
            return text
        with open(text, encoding="utf-8") as handle:
            return handle.read()
    to_json = getattr(value, "to_json", None)
    if to_json is not None:
        try:
            res = to_json()
            if isinstance(res, str):
                return res
        except TypeError:
            with tempfile.TemporaryDirectory(prefix="gdsf-json-") as tmp:
                path = os.path.join(tmp, "doc.json")
                to_json(path)
                with open(path, encoding="utf-8") as handle:
                    return handle.read()
    return json.dumps(value)


def _named_layer_views(layer_views: object, layers: object) -> str | None:
    """The `layer_views` document `plot` renders with, naming every layer.

    The views (the caller's, else the active technology's) come first; a layer
    the technology's layer map names but no view styles gets a bare view under
    that name, so the notebook's layer chips read `WG` rather than `L1/0`. The
    first name the map gives a layer wins over its aliases. `None` when neither
    source names anything.
    """
    import json

    doc: dict[str, object] = {}
    if layer_views is not None:
        raw = _json_document(layer_views)
        try:
            doc = json.loads(raw)
        except Exception:
            return raw
        if not isinstance(doc, dict):
            return raw
    views = doc.get("layer_views")
    if not isinstance(views, dict):
        views = {}
    styled: set[tuple[int, int]] = set()

    def collect(view: object) -> None:
        if not isinstance(view, dict):
            return
        layer = view.get("layer")
        if isinstance(layer, (list, tuple)) and len(layer) == 2:
            styled.add((int(layer[0]), int(layer[1])))
        members = view.get("group_members")
        if isinstance(members, dict):
            for member in members.values():
                collect(member)

    for view in views.values():
        collect(view)
    items = getattr(layers, "items", None)
    try:
        entries = list(items()) if callable(items) else []
    except Exception:
        entries = []
    for name, key in entries:
        try:
            pair = (int(key[0]), int(key[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if pair in styled or name in views:
            continue
        styled.add(pair)
        views[name] = {"layer": list(pair)}
    if not views and layer_views is None:
        return None
    doc["layer_views"] = views
    return json.dumps(doc)


def _resolve_stack_layer(
    spec: gt.LayerSpec,
    technology: Technology | None,
) -> gt.LayerSpec | list[int] | dict[str, object]:
    """Use the plot's technology throughout the stack, including derived layers."""
    if isinstance(spec, str) and technology is not None:
        try:
            layer, datatype = technology.get_layer(spec)
            return [int(layer), int(datatype)]
        except Exception:
            return spec
    if isinstance(spec, dict):
        return {
            key: _resolve_stack_layer(val, technology)
            if key in ("layer", "derived_layer", "layer1", "layer2")
            else val
            for key, val in spec.items()
        }
    return spec


def _layer_stack_json(value: object, technology: Technology | None) -> str:
    """Serialize a `LayerStack` as JSON with named layers resolved to `[layer, datatype]`."""
    import json

    raw = _json_document(value)
    try:
        doc = json.loads(raw)
    except Exception:
        return raw
    if isinstance(doc, dict) and isinstance(doc.get("layers"), dict):
        doc["layers"] = {
            name: _resolve_stack_layer(level, technology)
            if isinstance(level, dict)
            else level
            for name, level in doc["layers"].items()
        }
        return json.dumps(doc)
    return raw
