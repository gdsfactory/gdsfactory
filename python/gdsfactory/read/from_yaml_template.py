"""gdsfactory10's mirror of gdsfactory9's ``read/from_yaml_template.py``."""

from __future__ import annotations

import typing

from gdsfactory._migration import mirrors
from gdsfactory._removed import module_getattr, removed

__all__ = ["get_default_settings_dict", "split_default_settings_from_yaml"]

removed(
    "gdsfactory.read.from_yaml_template",
    "cell_from_yaml_template",
    "YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust "
    "`.pic.yml` importer",
)
removed(
    "gdsfactory.read.from_yaml_template",
    "yaml_cell",
    "YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust "
    "`.pic.yml` importer",
)


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)


@mirrors("gdsfactory.read.from_yaml_template.get_default_settings_dict")
def get_default_settings_dict(
    default_settings: dict[str, dict[str, object]],
) -> dict[str, object]:
    """The `value` of each default setting, as gdsfactory9's.

    Args:
        default_settings: Default settings.

    Returns:
        Default values keyed by setting name, with lists converted to tuples.

    Example:
        ```gdsf
        from gdsfactory.read.from_yaml_template import get_default_settings_dict

        get_default_settings_dict({"length": {"value": 10, "description": "wg length"}})
        ```
    """
    settings = {}
    for key, value in default_settings.items():
        try:
            value = value["value"]
            settings[key] = tuple(value) if isinstance(value, list) else value
        except TypeError as error:
            raise TypeError(
                f'Default setting "{key}" should be a dictionary with "value" defined.'
            ) from error
        except KeyError as error:
            raise KeyError(
                f'Required key "value" not supplied for default setting "{key}"'
            ) from error
    return settings


@mirrors("gdsfactory.read.from_yaml_template.split_default_settings_from_yaml")
def split_default_settings_from_yaml(yaml_lines: list[str]) -> tuple[str, str]:
    """Split the `default_settings` block from the file body, as gdsfactory9's.

    Pure string parsing (no PyYAML): returns `(main contents, setting block)`.

    Args:
        yaml_lines: the lines of text in the yaml file.

    Returns:
        a tuple of (main file contents), (setting block), both as multi-line strings.

    Example:
        ```gdsf
        from gdsfactory.read.from_yaml_template import split_default_settings_from_yaml

        lines = ["default_settings:", "  length:", "    value: 10", "instances:", "  s1:", "    component: straight"]
        main, settings = split_default_settings_from_yaml(lines)
        (len(main), len(settings))
        ```
    """
    yaml_lines = list(yaml_lines)
    settings_lines = []
    other_lines = []
    while yaml_lines:
        line = yaml_lines.pop(0)
        if line.startswith("default_settings"):
            settings_lines.append(line)
            while yaml_lines:
                next_line = yaml_lines.pop(0)
                if next_line and next_line[0].isspace():
                    settings_lines.append(next_line)
                else:
                    other_lines.append(next_line)
                    break
        else:
            other_lines.append(line)
    return "\n".join(other_lines), "\n".join(settings_lines)
