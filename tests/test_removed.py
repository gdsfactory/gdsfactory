"""Tests for removed names, `gdsfactory._removed`.

Runs under `just python-test`.
"""

import gdsfactory as gf
import gdsfactory.config
import pytest
from gdsfactory._removed import MigrationError, registry


def test_the_removed_registry_records_the_global_paths() -> None:
    assert registry()[("gdsfactory", "PATH")]
    assert registry()[("gdsfactory.config", "PATH")]


def test_the_global_paths_are_removed() -> None:
    with pytest.raises(MigrationError, match=r"gdsfactory\.PATH was removed"):
        gf.PATH
    with pytest.raises(MigrationError, match=r"gdsfactory\.gpdk\.PATH was removed"):
        gf.gpdk.PATH


def test_a_removed_name_is_an_import_error() -> None:
    assert issubclass(MigrationError, ImportError)
    with pytest.raises(ImportError):
        gf.config.PathType


def test_importing_a_removed_name_shows_the_message() -> None:
    with pytest.raises(MigrationError, match="has no global path set"):
        from gdsfactory.config import PATH  # noqa: F401


def test_an_unknown_name_is_a_plain_attribute_error() -> None:
    with pytest.raises(AttributeError):
        getattr(gf.config, "no_such_name")
    with pytest.raises(AttributeError):
        getattr(gf, "no_such_name")


def test_adopted_names_are_not_stubbed() -> None:
    """`show` is gdsfactory10's own; `gdsfactory.kf.show` is a namespace migration."""
    assert callable(gf.show)
    with pytest.raises(MigrationError, match=r"gdsfactory\.kf\.show"):
        gf.kf.show
