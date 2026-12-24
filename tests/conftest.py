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
