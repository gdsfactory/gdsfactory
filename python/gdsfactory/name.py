"""gdsfactory10's mirror of gdsfactory9's ``name.py``."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Container
from typing import TYPE_CHECKING, Annotated, Protocol

from gdsfactory._migration import MirrorTypeDivergence, mirrors
from gdsfactory.serialization import clean_value_json

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import LayerSpec


__all__ = [
    "assert_first_letters_are_different",
    "clean_name",
    "clean_value",
    "component_type_to_name",
    "dict2hash",
    "dict2name",
    "get_component_name",
    "get_instance_name_from_alias",
    "get_instance_name_from_label",
    "get_name_short",
    "join_first_letters",
    "print_first_letters_warning",
    "test_clean_name",
]


def assert_first_letters_are_different(**kwargs: object) -> None:
    """Raise if two kwargs share a first-letters shortening, as gdsfactory9's.

    Avoids different args that start with the same first letter getting the
    same hash. It inspects `kwargs`, so it takes no `@mirrors` (an accepted
    keyword set would be empty).
    """
    first_letters = [join_first_letters(key) for key in kwargs]
    if len(set(first_letters)) != len(first_letters):
        raise ValueError(
            f"Possible name collision! {kwargs.keys()} repeats first letters {first_letters}",
            "you can separate your arguments with underscores",
            " (delta_length -> DL, delta_width -> DW",
        )


@mirrors("gdsfactory.name.clean_name")
def clean_name(
    name: str,
    remove_dots: bool = False,
    allowed_characters: list[str] | None = None,
) -> str:
    """Return a cell-name-safe string, as `gf.name.clean_name`.

    This is the map `gdsfactory10`'s naming path applies to a generated name:
    the Rust encoder (`crates/gdsf-types/src/export.rs`) spells a value the same
    way, so a name this function would clean is the name a factory-built cell
    carries. A minus reads `m`, a dot `p`, `@` reads `_`, and other punctuation
    reads `_` or is dropped.

    Args:
        name: The name to clean.
        remove_dots: Whether to remove dots from the name. Defaults to False.
        allowed_characters: List of additional allowed characters. Defaults to an empty list.

    Returns:
        str: The cleaned name.

    Example:
        ```gdsf
        from gdsfactory.name import clean_name

        clean_name("wg-1.5um (test)")
        ```
    """
    allowed = r"a-zA-Z0-9_"
    for char in allowed_characters or []:
        allowed += re.escape(char)
    replace_map = {
        " ": "_",
        "!": "",
        "?": "",
        "#": "_",
        "%": "_",
        "(": "",
        ")": "",
        "*": "_",
        ",": "_",
        "-": "m",
        ".": "p",
        "/": "_",
        ":": "_",
        "=": "",
        "@": "_",
        "[": "",
        "]": "",
        "{": "",
        "}": "",
        "$": "",
    }
    if remove_dots:
        replace_map["."] = ""
    return re.sub(
        f"[^{allowed}]", lambda match: replace_map.get(match.group(0), ""), name
    )


def clean_value(value: object) -> str:
    """A value's cleaned, string form, as gdsfactory9's."""
    return str(clean_value_json(value))


component_type_to_name = {"phidl": "phidl"}


def dict2hash(**kwargs: object) -> str:
    """A hash of the kwargs' names and cleaned values, as gdsfactory9's."""
    ignore_from_name = kwargs.pop("ignore_from_name", [])
    if not isinstance(ignore_from_name, Container):
        raise TypeError("ignore_from_name must contain parameter names")
    digest = hashlib.sha256()
    for key in sorted(kwargs):
        if key not in ignore_from_name:
            digest.update(f"{key}{clean_value(kwargs[key])}".encode())
    return digest.hexdigest()


def dict2name(prefix: str = "", **kwargs: object) -> str:
    """A name from a dict, as gdsfactory9's."""
    ignore_from_name = kwargs.pop("ignore_from_name", [])
    if not isinstance(ignore_from_name, Container):
        raise TypeError("ignore_from_name must contain parameter names")
    kv = []
    kwargs = kwargs.copy()
    kwargs.pop("layer_to_inclusion", "")
    for key in sorted(kwargs):
        if key not in ignore_from_name and isinstance(key, str):
            value = kwargs[key]
            if value is not None:
                kv += [f"{key}{clean_value(value)}"]
    return clean_name(prefix + "_".join(kv))


def get_component_name(
    component_type: str, *args: object, prefix: str | None = None, **kwargs: object
) -> str:
    """A concatenated `Key_Value` name, as gdsfactory9's."""
    name = component_type + "_".join([clean_value(a) for a in args])
    for key, value in component_type_to_name.items():
        name = name.replace(key, value)
    if kwargs or prefix is not None:
        name += "_" + dict2name(prefix or "", **kwargs)
    return name


@mirrors(
    "gdsfactory.name.get_instance_name_from_alias",
    type_divergence={
        "reference": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def get_instance_name_from_alias(
    reference: Annotated[
        Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
) -> str:
    """The instance name from a reference's name or a hash, as gdsfactory9's.

    Args:
        reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] reference that needs naming.

    Returns:
        instance name.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.name import get_instance_name_from_alias

        c = gf.Component()
        ref = c << gf.components.straight(length=5)
        get_instance_name_from_alias(ref)
        ```
    """
    name = reference.name or hashlib.md5(str(reference).encode()).hexdigest()[:8]
    return clean_name(name)


@mirrors(
    "gdsfactory.name.get_instance_name_from_label",
    type_divergence={
        "reference": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def get_instance_name_from_label(
    component: Component,
    reference: Annotated[
        Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    layer_label: LayerSpec = "LABEL_INSTANCE",
) -> str:
    """The instance name from a label at the reference, as gdsfactory9's.

    Re-modeled: `layer_label` is a `(layer, datatype)` pair or a name in
    `gdsfactory.gpdk.LAYER` (no PDK), read through the Rust `Component.labels()`.

    Args:
        component: with labels.
        reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] reference that needs naming.
        layer_label: ignores layer_label[1].

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.name import get_instance_name_from_label

        c = gf.Component()
        ref = c << gf.components.straight(length=5)
        get_instance_name_from_label(c, ref)
        ```
    """
    from gdsfactory.pdk import get_layer_tuple

    layer = tuple(get_layer_tuple(layer_label))
    x = reference.x
    y = reference.y
    name = getattr(reference, "name", None) or reference.cell.name
    text = clean_name(f"{name}_{x}_{y}")

    class Label(Protocol):
        text: str
        dposition: tuple[float, float]
        layer: tuple[int, int]

    def parts(
        label: Label | tuple[str, float, float, int, int],
    ) -> tuple[str, tuple[float, float], tuple[int, int]]:
        if isinstance(label, tuple):
            label_text, lx, ly, label_layer, datatype = label
            return str(label_text), (lx, ly), (label_layer, datatype)
        return str(label.text), tuple(label.dposition), tuple(label.layer)

    labels = component.labels
    labels = labels() if callable(labels) else labels
    for label in labels:
        label_text, position, label_layer = parts(label)
        if label_layer == layer and position == (x, y):
            return label_text
    return text


@mirrors("gdsfactory.name.get_name_short")
def get_name_short(name: str, max_cellname_length: int = 64) -> str:
    """Shorten a name over `max_cellname_length` with a hash suffix, as gdsfactory9's.

    gdsfactory9's default is the PDK's `max_cellname_length`; gdsfactory10 has no PDK, so
    it is 64.

    Args:
        name: Optional component or cell name.
        max_cellname_length: Max cellname length.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.name import get_name_short

        get_name_short("a_very_long_component_name_" * 4, max_cellname_length=32)
        ```
    """
    if len(name) > max_cellname_length:
        name_hash = hashlib.md5(name.encode()).hexdigest()[:8]
        name = f"{name[: (max_cellname_length - 9)]}_{name_hash}"
    return name


@mirrors("gdsfactory.name.join_first_letters")
def join_first_letters(name: str) -> str:
    """Join the first letter of each underscore-separated word, as gdsfactory9's.

    `taper_length` -> `TL`.

    Args:
        name: Optional component or cell name.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.name import join_first_letters

        join_first_letters("taper_length")
        ```
    """
    return "".join([word[0] for word in name.split("_") if word])


def print_first_letters_warning(**kwargs: object) -> None:
    """Print kwargs that share a first-letters shortening, as gdsfactory9's.

    It inspects `kwargs`, so it takes no `@mirrors`.
    """
    first_letters = [join_first_letters(key) for key in kwargs]
    if len(set(first_letters)) != len(first_letters):
        print(
            f"Possible name collision! {kwargs.keys()} "
            f"repeats first letters {first_letters}"
            "you can separate your arguments with underscores"
            " (delta_length -> DL, delta_width -> DW"
        )


@mirrors("gdsfactory.name.test_clean_name")
def test_clean_name() -> None:
    """Assert `clean_name` strips unsafe characters, as gdsfactory9's.

    Returns:
        None.

    Example:
        ```gdsf
        from gdsfactory.name import test_clean_name

        test_clean_name()
        ```
    """
    assert clean_name("wg(:_=_2852") == "wg___2852"
