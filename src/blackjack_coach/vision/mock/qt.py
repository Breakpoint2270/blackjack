"""Starts Qt where something is drawn without a window."""

from __future__ import annotations

import os
import sys

from PySide6.QtGui import QGuiApplication


def ensure_qt() -> QGuiApplication:
    """Fonts and painting need a running Qt, but no window and, on Linux, no screen."""
    running = QGuiApplication.instance()
    if running is not None:
        return running  # type: ignore[return-value]
    if sys.platform.startswith("linux"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QGuiApplication([sys.argv[0]])
