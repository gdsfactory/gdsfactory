from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
from xml.etree import ElementTree

import pytest

from gdsfactory.config import PATH

SET_MENUS = PATH.module / "generic_tech" / "klayout" / "pymacros" / "set_menus.lym"


def _run_set_menus(
    monkeypatch: pytest.MonkeyPatch, main_window: MagicMock | None
) -> None:
    application = SimpleNamespace(main_window=lambda: main_window)
    pya = SimpleNamespace(Application=SimpleNamespace(instance=lambda: application))
    monkeypatch.setitem(sys.modules, "pya", pya)
    code = ElementTree.parse(SET_MENUS).findtext("text")
    assert code is not None
    exec(compile(code, str(SET_MENUS), "exec"), {})


def test_set_menus_without_main_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """In batch mode (klayout -b) there is no main window."""
    _run_set_menus(monkeypatch, None)


@pytest.mark.parametrize("exists", [False, True])
def test_set_menus_adds_menu_once(
    monkeypatch: pytest.MonkeyPatch, exists: bool
) -> None:
    main_window = MagicMock()
    menu = main_window.menu.return_value
    menu.is_menu.return_value = exists
    _run_set_menus(monkeypatch, main_window)
    assert menu.insert_menu.call_count == (0 if exists else 1)
