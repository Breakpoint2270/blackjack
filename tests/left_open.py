"""Files that nobody has closed. On Windows such a file cannot be moved or deleted."""

import gc
import io
from pathlib import Path


def left_open(path: Path) -> list[io.BufferedReader]:
    found = [o for o in gc.get_objects() if isinstance(o, io.BufferedReader)]
    return [file for file in found if not file.closed and getattr(file, "name", None) == str(path)]
