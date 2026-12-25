"""Test-wide setup: never touch the user's real files, never need a screen unless a test says so."""

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Before blackjack_coach is imported anywhere. The compiled-maths cache is shared between runs, because
# compiling takes far longer than the tests; everything else goes to a throwaway folder.
os.environ.setdefault("NUMBA_CACHE_DIR", str(REPO / ".numba_cache"))
os.environ["BLACKJACK_COACH_HOME"] = tempfile.mkdtemp(prefix="bjc-test-")
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Windows need this kind of application. Tests that only draw would start a smaller one, and there can be only one.
from PySide6.QtWidgets import QApplication  # noqa: E402  (it reads the settings above)

application = QApplication.instance() or QApplication(sys.argv[:1])

if os.environ.get("PYTEST_XDIST_WORKER"):
    # Several test processes share the cores already. If each of them had one thread per core as well, the tests
    # that measure time would measure that crowd.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2

    cv2.setNumThreads(1)
