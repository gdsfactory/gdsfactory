"""Tests for the ``gf.CONF`` compatibility namespace (``gdsfactory.config``).

``CONF`` stores what gdsfactory code sets and hands it back, warning once per
name, while gdsfactory10 itself never reads it. Runs under
``just python-test``.
"""

import warnings

import gdsfactory as gf
import gdsfactory.config
import pytest
from gdsfactory._migration import GdsfDivergenceWarning


def test_conf_is_one_object_at_both_paths() -> None:
    assert gf.CONF is gf.config.CONF


def test_a_set_value_reads_back_and_warns_on_the_set() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gf.CONF.port_types = ["optical"]
        assert gf.CONF.port_types == ["optical"]
    assert len(caught) == 1
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "port_types" in str(caught[0].message)


def test_a_set_warns_once_per_name() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gf.CONF.max_cellname_length = 64
        gf.CONF.max_cellname_length = 128
    assert len(caught) == 1
    assert gf.CONF.max_cellname_length == 128


def test_an_unset_name_reads_as_none_and_warns() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert gf.CONF.some_unset_setting is None
        assert gf.CONF.some_unset_setting is None
    assert len(caught) == 1
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "some_unset_setting" in str(caught[0].message)


def test_getattr_default_is_not_used_and_the_warning_says_so() -> None:
    """An unset name reads as None, so a `getattr` fallback never applies (gdsfactory10#1062)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert getattr(gf.CONF, "metal_stack_never_set", 2) is None
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "getattr(gf.CONF, 'metal_stack_never_set', default) returns None" in message


def test_contains_and_as_dict_see_only_what_was_set() -> None:
    gf.CONF.process_variant = "mci"
    assert "process_variant" in gf.CONF
    assert "never_set_setting" not in gf.CONF
    assert gf.CONF.as_dict()["process_variant"] == "mci"
    assert "never_set_setting" not in gf.CONF.as_dict()


def test_a_dunder_raises_rather_than_reading_as_none() -> None:
    with pytest.raises(AttributeError):
        gf.CONF.__wrapped__


def test_conf_does_not_back_gdsf_behaviour() -> None:
    """gdsfactory10 must not read `CONF`: it is a compatibility namespace, not config.

    `CONF` is seeded and read by the *host* (project settings applied before a
    PDK imports) and by the PDK itself, never by gdsfactory10's own code.
    """
    import ast
    import pathlib

    package = pathlib.Path(gf.config.__file__).parent
    offenders = []
    for path in package.rglob("*.py"):
        if path.name == "config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "CONF":
                offenders.append(f"{path.relative_to(package)}:{node.lineno}")
    assert not offenders, f"gdsfactory10 reads CONF in: {offenders}"
