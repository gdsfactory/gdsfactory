"""gdsfactory10's mirror of gdsfactory9's ``technology/xml_utils.py``."""

from __future__ import annotations

import xml.dom.minidom
import xml.etree.ElementTree as ET
from xml.dom.minidom import Node

from gdsfactory._migration import mirrors

__all__ = ["make_pretty_xml", "strip_xml"]


@mirrors("gdsfactory.technology.xml_utils.strip_xml")
def strip_xml(node: Node) -> None:
    """Strip excess whitespace text nodes from an XML DOM, as gdsfactory9's.

    Args:
        node: Node.

    Returns:
        None.

    Example:
        ```gdsf
        from xml.dom.minidom import parseString
        from gdsfactory.technology.xml_utils import strip_xml

        doc = parseString("<root>  <a/>  </root>")
        strip_xml(doc)
        doc.documentElement.toxml()
        ```
    """
    for child in node.childNodes:
        if child.nodeType == Node.TEXT_NODE:
            if child.nodeValue:
                child.nodeValue = child.nodeValue.strip()
        elif child.nodeType == Node.ELEMENT_NODE:
            strip_xml(child)


@mirrors("gdsfactory.technology.xml_utils.make_pretty_xml")
def make_pretty_xml(root: ET.Element) -> bytes:
    """Pretty-print an ElementTree element as bytes, as gdsfactory9's.

    Args:
        root: Root.

    Returns:
        Result of type `bytes`.

    Example:
        ```gdsf
        import xml.etree.ElementTree as ET
        from gdsfactory.technology.xml_utils import make_pretty_xml

        root = ET.Element("root")
        ET.SubElement(root, "layer", name="WG")
        make_pretty_xml(root).decode()
        ```
    """
    xml_doc = xml.dom.minidom.parseString(ET.tostring(root))
    strip_xml(xml_doc)
    xml_doc.normalize()
    return xml_doc.toprettyxml(indent=" ", newl="\n", encoding="utf-8")
