"""Files that another program holds: one that looks for viruses, makes copies, or keeps a folder online."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest


class Held:
    """As Windows does it: nobody else can read such a file, give it another name, delete it, or put another in its
    place."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.names: set[str] = set()
        self.tries = 0
        #: It is let go after so many tries of others.
        self.patience = float("inf")
        for module, name in ((io, "open"), (os, "replace"), (os, "rename"), (os, "unlink")):
            monkeypatch.setattr(module, name, self._refusing(getattr(module, name)))

    def _refusing(self, real):
        def refusing(*args, **kwargs):
            for thing in args[:2]:
                if isinstance(thing, str | os.PathLike) and Path(thing).name in self.names:
                    self.tries += 1
                    if self.tries > self.patience:
                        self.names.clear()
                    else:
                        raise PermissionError(13, "Permission denied", str(thing))
            return real(*args, **kwargs)

        return refusing
