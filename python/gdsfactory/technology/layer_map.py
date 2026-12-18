"""gdsfactory10's mirror of gdsfactory9's ``technology/layer_map.py``.

gdsfactory9's ``LayerMap`` is a kfactory ``LayerEnum``; gdsfactory10 has no kfactory, so
it is a dict-backed map from a layer name to a ``(layer, datatype)`` pair. The
map is a **Rust** type now: ``gdsfactory._gdsf.LayerMap``, exposed
with its gdsfactory9 read surface, so there is one model and the process
fingerprint is its encoding.

gdsfactory9 declares a map in one of two spellings. The value form,
``LAYER = LayerMap("demo", WG=(1, 0))``, is what gdsfactory10 writes; the class form,
``class LAYER(LayerMap): WG = (1, 0)``, is what the PDKs use and what
``lyp_to_dataclass`` emits. The facade below reads the class form too: its
metaclass turns a class body into the Rust value it stands for, the kfactory ``LayerEnum`` trick — a metaclass ``__new__`` may return
any object, so a class statement yields a map.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._gdsf import LayerMap as _LayerMap
from gdsfactory._gdsf import LayerValue
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from pathlib import Path


__all__ = ["Layer", "LayerMap", "LayerValue", "lyp_to_dataclass"]

Layer = tuple[int, int]


def _layer_pairs(namespace: dict[str, object]) -> dict[str, object]:
    """A class body's layer entries: its non-dunder, non-callable bindings.

    ``__doc__``/``__annotations__``/``__module__``/``__qualname__`` are the
    class machinery, not layers, and a callable is a method or a nested class,
    not a pair — both are left out.

    """
    return {
        name: value
        for name, value in namespace.items()
        if not (name.startswith("__") and name.endswith("__")) and not callable(value)
    }


class _LayerMapMeta(type):
    """The metaclass that makes a class body a `LayerMap` value.

    A subclass declaration returns the Rust value it stands for, named for the
    class and carrying the body's pairs in declaration order; the facade itself
    is built as an ordinary class. `LayerMap(...)` forwards to the value, and
    `isinstance(x, LayerMap)` delegates to it, so neither surface changes.

    """

    def __new__(
        mcls: type[_LayerMapMeta],
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, object],
        **kwargs: object,
    ) -> type | _LayerMap:
        if bases:
            return _LayerMap(name, **_layer_pairs(namespace))
        # The facade has no bases and is an ordinary class; keep `type.__new__`'s
        # default `__init__` path for it.
        return super().__new__(mcls, name, bases, namespace, **kwargs)

    def __call__(cls, *args: str, **kwargs: Layer) -> _LayerMap:
        return _LayerMap(*args, **kwargs)

    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, _LayerMap)


class LayerMap(metaclass=_LayerMapMeta):
    """A foundry's named layers, `name -> (layer, datatype)`.

    Built as a value,

        LAYER = LayerMap("demo", WG=(1, 0))

    or as gdsfactory9's class body,

        class LAYER(LayerMap):
            WG = (1, 0)

    — both yield the same Rust value.

    """


@mirrors("gdsfactory.technology.layer_map.lyp_to_dataclass")
def lyp_to_dataclass(
    lyp_filepath: str | Path,
    overwrite: bool = True,
    sort_by_name: bool = True,
    map_name: str = "LayerMapFab",
    output_filepath: Path | str | None = None,
) -> str:
    """A Python `LayerMap` script from a KLayout `.lyp` file, as gdsfactory9's.

    Args:
        lyp_filepath: Lyp filepath.
        overwrite: Overwrite.
        sort_by_name: Sort by name.
        map_name: Map name.
        output_filepath: Output filepath.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.technology.layer_map import lyp_to_dataclass

        lyp = pathlib.Path("demo.lyp")
        lyp.write_text("<layer-properties><properties><name>WG</name><source>1/0@1</source></properties></layer-properties>", encoding="utf-8")
        "WG" in lyp_to_dataclass(lyp)
        ```
    """
    import pathlib

    from gdsfactory.technology.layer_views import LayerViews

    filepathin = pathlib.Path(lyp_filepath)
    filepathout = (
        pathlib.Path(output_filepath)
        if output_filepath
        else filepathin.with_suffix(".py")
    )
    filepathout.parent.mkdir(parents=True, exist_ok=True)
    if filepathout.exists() and not overwrite:
        raise FileExistsError(f"You can delete {filepathout}")
    if not map_name.isidentifier():
        raise ValueError(
            f"Argument 'map_name' must be a valid python identifier, but {map_name} is not."
        )

    script = (
        "from gdsfactory.technology.layer_map import Layer, LayerMap\n\n\n"
        f"class {map_name}(LayerMap):\n"
    )
    lys = LayerViews.from_lyp(filepathin)
    items = lys.get_layer_views().items()
    for layer_name, layer in sorted(items) if sort_by_name else items:
        if layer.layer is not None:
            script += (
                f"    {layer_name}: Layer = ({layer.layer[0]}, {layer.layer[1]})\n"
            )
    script += f"\n\nLAYER = {map_name}\n"
    filepathout.write_text(script, encoding="utf-8")
    return script
