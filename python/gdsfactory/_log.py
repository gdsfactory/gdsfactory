"""gdsfactory10's logger: gdsfactory9's `logger` is a kfactory logger, and gdsfactory10 logs
through the standard library."""

from __future__ import annotations

import logging

__all__ = ["logger"]

logger = logging.getLogger("gdsf")
