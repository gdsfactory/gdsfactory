# technology

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

5 mirrored callable(s) · 5 with runnable examples.

## `gdsfactory.technology.color_utils.ensure_six_digit_hex_color`

```python
def ensure_six_digit_hex_color(color: str | int) -> str
```

*Source: [`python/gdsfactory/technology/color_utils.py:38`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/technology/color_utils.py#L38)*

A `#rrggbb` color string, as gdsfactory9's.

An int becomes `#rrggbb`, a `0x` prefix becomes `#`, and a four-character
`#rgb` form expands to six digits.

Args:
    color: Color.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.technology.color_utils import ensure_six_digit_hex_color

ensure_six_digit_hex_color("#f0a")
```

## `gdsfactory.technology.layer_map.lyp_to_dataclass`

```python
def lyp_to_dataclass(lyp_filepath: str | Path, overwrite: bool = True, sort_by_name: bool = True, map_name: str = 'LayerMapFab', output_filepath: Path | str | None = None) -> str
```

*Source: [`python/gdsfactory/technology/layer_map.py:97`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/technology/layer_map.py#L97)*

A Python `LayerMap` script from a KLayout `.lyp` file, as gdsfactory9's.

Args:
    lyp_filepath: Lyp filepath.
    overwrite: Overwrite.
    sort_by_name: Sort by name.
    map_name: Map name.
    output_filepath: Output filepath.

Returns:
    Formatted string result.

```gdsf
import pathlib
from gdsfactory.technology.layer_map import lyp_to_dataclass

lyp = pathlib.Path("demo.lyp")
lyp.write_text("<layer-properties><properties><name>WG</name><source>1/0@1</source></properties></layer-properties>", encoding="utf-8")
"WG" in lyp_to_dataclass(lyp)
```

## `gdsfactory.technology.layer_views.test_load_lyp`

```python
def test_load_lyp() -> None
```

*Source: [`python/gdsfactory/technology/layer_views.py:42`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/technology/layer_views.py#L42)*

Load a minimal `.lyp` and assert it has layer views, as gdsfactory9's.

Returns:
    None.

```gdsf
from gdsfactory.technology.layer_views import test_load_lyp

test_load_lyp()
```

## `gdsfactory.technology.xml_utils.make_pretty_xml`

```python
def make_pretty_xml(root: ET.Element) -> bytes
```

*Source: [`python/gdsfactory/technology/xml_utils.py:42`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/technology/xml_utils.py#L42)*

Pretty-print an ElementTree element as bytes, as gdsfactory9's.

Args:
    root: Root.

Returns:
    Result of type `bytes`.

```gdsf
import xml.etree.ElementTree as ET
from gdsfactory.technology.xml_utils import make_pretty_xml

root = ET.Element("root")
ET.SubElement(root, "layer", name="WG")
make_pretty_xml(root).decode()
```

## `gdsfactory.technology.xml_utils.strip_xml`

```python
def strip_xml(node: Node) -> None
```

*Source: [`python/gdsfactory/technology/xml_utils.py:14`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/technology/xml_utils.py#L14)*

Strip excess whitespace text nodes from an XML DOM, as gdsfactory9's.

Args:
    node: Node.

Returns:
    None.

```gdsf
from xml.dom.minidom import parseString
from gdsfactory.technology.xml_utils import strip_xml

doc = parseString("<root>  <a/>  </root>")
strip_xml(doc)
doc.documentElement.toxml()
```
