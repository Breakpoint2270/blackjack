"""Where the app keeps its files. Set BLACKJACK_COACH_HOME to keep everything in one folder of your own."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import platformdirs

#: So long, in seconds, a file may be held by another program before that is a problem, and so often it is tried.
_PATIENCE, _AGAIN = 1.0, 0.05


def home() -> Path:
    """The app's data folder. Created on first use."""
    root = where_home_is()
    root.mkdir(parents=True, exist_ok=True)
    return root


def where_home_is() -> Path:
    """The same, even if it cannot be created."""
    override = os.environ.get("BLACKJACK_COACH_HOME")
    return Path(override) if override else Path(platformdirs.user_data_dir("BlackjackCoach", appauthor=False))


def config_file() -> Path:
    return home() / "settings.json"


def _folder(name: str) -> Path:
    folder = home() / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def models_dir() -> Path:
    """Retrained card recognisers and the strategy challenger."""
    return _folder("models")


def corrections_dir() -> Path:
    """Card pictures the user has labelled."""
    return _folder("corrections")


def shuffle_cues_dir() -> Path:
    """What "the shoe is being shuffled" looks like in the user's simulator, once taught."""
    return _folder("shuffle_cues")


def bankroll_file() -> Path:
    """The balance as the game has left it."""
    return home() / "bankroll.json"


def table_file() -> Path:
    """What the user's table looks like without cards, so that it can be found on another day."""
    return home() / "table.png"


def decision_log() -> Path:
    return home() / "decisions.sqlite"


def log_file() -> Path:
    return _folder("logs") / "app.log"


def numba_cache_dir() -> Path:
    """Compiled maths, so that only the very first start is slow."""
    return _folder("compiled")


def sessions_dir() -> Path:
    """The rounds of every session, for the report. Created with the first one."""
    return home() / "sessions"


def problems_dir() -> Path:
    """Files about something that went wrong, for the user to hand on, if they have no ``desktop``."""
    return _folder("problems")


def desktop() -> Path | None:
    """For what the user is to hand on: there they see it. None if there is no such folder, or if the app is to keep
    everything in a folder of its own.
    """
    if os.environ.get("BLACKJACK_COACH_HOME"):
        return None
    try:
        place = platformdirs.user_desktop_path()
        return place if place.is_dir() else None
    except OSError:
        return None


def patiently[T](job: Callable[[], T]) -> T:
    """Do something with a file, and give what it gives. Windows refuses it with a ``PermissionError`` as long as another
    program holds the file: one that looks for viruses, makes copies, or keeps a folder online.
    """
    until = time.monotonic() + _PATIENCE
    while True:
        try:
            return job()
        except PermissionError:
            if time.monotonic() > until:
                raise
        time.sleep(_AGAIN)


def read_file(path: Path) -> bytes:
    return patiently(path.read_bytes)


def replace_file(path: Path, content: str | bytes) -> None:
    """All of it or nothing, also when the computer goes off in the middle."""
    fresh = path.with_suffix(".new")
    if isinstance(content, bytes):
        fresh.write_bytes(content)
    else:
        fresh.write_text(content, encoding="utf-8")
    patiently(lambda: fresh.replace(path))
