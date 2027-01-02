"""Test-wide setup: never touch the user's real files, never need a screen unless a test says so."""

import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# Before blackjack_coach is imported anywhere. The compiled-maths cache is shared between runs, because
# compiling takes far longer than the tests; everything else goes to a throwaway folder.
os.environ.setdefault("NUMBA_CACHE_DIR", str(REPO / ".numba_cache"))
os.environ["BLACKJACK_COACH_HOME"] = tempfile.mkdtemp(prefix="bjc-test-")
# Also if there is a screen. On that, tests running side by side would take the keyboard from each other, and where the
# system itself moves windows, it follows the real mouse and not the one of a test. To try one of them on the screen,
# start it alone with QT_QPA_PLATFORM=xcb or windows. Tests about real screens bring their own.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":  # the practice tables are drawn with the fonts of the computer
    os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"))

# Windows need this kind of application. Tests that only draw would start a smaller one, and there can be only one.
from PySide6.QtCore import QEvent  # noqa: E402  (Qt reads the settings above)
from PySide6.QtWidgets import QApplication  # noqa: E402

from blackjack_coach import paths  # noqa: E402

from .held import Held  # noqa: E402

application = QApplication.instance() or QApplication(sys.argv[:1])

if os.environ.get("PYTEST_XDIST_WORKER"):
    # Several test processes share the cores already. If each of them had one thread per core as well, the tests
    # that measure time would measure that crowd.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2

    cv2.setNumThreads(1)


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> Held:
    """Give it the ``names`` of files. The app does not wait for them as long as it usually does."""
    monkeypatch.setattr(paths, "_PATIENCE", 0.1)
    return Held(monkeypatch)


@pytest.fixture(scope="module", autouse=True)
def no_windows_left_behind() -> Iterator[None]:
    """The app has one panel and one pad, which make room for each other, even while they are hidden."""
    yield
    for window in application.topLevelWidgets():
        window.close()
        window.deleteLater()
    application.sendPostedEvents(None, QEvent.Type.DeferredDelete)
