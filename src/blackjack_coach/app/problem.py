"""Puts all that is needed to find out why something went wrong into one file.

It holds the last pictures of the table and what was read in them, what the panel showed, all that has happened in this
shoe, the settings, the end of the log, and the cards that the user has put right. The app sends it nowhere. The user
can look into it, and decides who gets it.

``save`` takes a moment, so it is for the thread for files. What it needs is collected before, in an ``Evidence``.
"""

from __future__ import annotations

import io
import json
import logging
import platform
import re
import time
import unicodedata
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2

from .. import __version__, paths
from ..config import AppConfig, to_dict
from ..interfaces import PanelState
from .eyes import Snapshot
from .story import Told, as_line, plain

log = logging.getLogger(__name__)

#: So many letters of the log are enough, and so many bytes of corrections.
_LOG, _CORRECTIONS = 300_000, 5_000_000
#: So many bytes of pictures. With the rest, the file can still be attached to a message.
_PICTURES_ROOM = 16_000_000
#: The libraries that see and show things.
_LIBRARIES = ("PySide6-Essentials", "opencv-python-headless", "numpy", "mss")


@dataclass(frozen=True, slots=True, eq=False)
class Evidence:
    """How things stood when the user said that something was wrong."""

    taken: float  # time.time()
    clock: float  # time.monotonic(), which the pictures go by
    config: AppConfig
    state: PanelState
    panel: bytes  # what it looked like, as PNG
    shots: tuple[Snapshot, ...]
    story: tuple[Told, ...]  # all that was put into the game
    journal: tuple[str, ...]  # what the game has made of it
    screens: tuple[str, ...]  # one line for each


def save(evidence: Evidence, note: str) -> Path:
    """Write the file and say where it is. ``note`` is what the user has to say about it."""
    parts: dict[str, str | bytes] = {}
    missing: list[str] = []
    for name, collect in (
        ("panel.png", lambda: {"panel.png": evidence.panel}),
        ("panel.json", lambda: {"panel.json": _json(plain(evidence.state))}),
        ("table.json", lambda: _table(evidence)),
        ("story.jsonl", lambda: {"story.jsonl": _lines(map(as_line, evidence.story))}),
        ("journal.txt", lambda: {"journal.txt": _lines(evidence.journal)}),
        ("settings.json", lambda: {"settings.json": _json(to_dict(evidence.config))}),
        ("app.log", lambda: _log(paths.log_file())),
        ("corrections", lambda: dict(_corrections(paths.corrections_dir()))),
        ("the retrained model", lambda: _model(paths.models_dir())),
    ):
        try:
            parts |= collect()
        except Exception as problem:  # the rest is of use all the same
            log.exception("Not in the file about a problem: %s", name)
            missing.append(f"{name}: {problem}")
    whole, nameless = io.BytesIO(), _without_the_name()
    with zipfile.ZipFile(whole, "w") as file:
        for name, content in ({"problem.txt": _summary(evidence, note, missing)} | parts).items():
            packed = zipfile.ZIP_STORED if name.endswith((".png", ".npz")) else zipfile.ZIP_DEFLATED
            file.writestr(name, content if isinstance(content, bytes) else nameless(content), packed)
    when = time.localtime(evidence.taken)
    if (desktop := paths.desktop()) is not None:
        try:
            return _put(whole.getvalue(), desktop, when)
        except OSError:  # not every program may write there, and what the user has written must not be lost
            log.exception("Nothing can be put on the desktop")
    return _put(whole.getvalue(), paths.problems_dir(), when)


def place() -> Path:
    """The folder that it goes to, if that can be written to."""
    return paths.desktop() or paths.problems_dir()


def _put(content: bytes, folder: Path, when: time.struct_time) -> Path:
    """There all at once or not at all."""
    name = time.strftime("problem-%Y-%m-%d-%H%M%S", when)
    path, n = folder / f"{name}.zip", 1
    while path.exists():
        n += 1
        path = folder / f"{name}-{n}.zip"
    unfinished = path.with_suffix(".part")
    try:
        unfinished.write_bytes(content)
        return unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)


def _summary(evidence: Evidence, note: str, missing: list[str]) -> str:
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(evidence.taken))
    words = (note.strip() or "(nothing)").splitlines()
    lines = [when, "", "What was wrong, in the words of the user:", *words, ""]
    lines += [f"Blackjack Coach {__version__}", f"Python {platform.python_version()}, {platform.platform()}"]
    lines += [f"{library} {_version(library)}" for library in _LIBRARIES]
    lines += [*evidence.screens, f"The clock showed {evidence.clock:.1f}. The times in story.jsonl go by it."]
    if missing:
        lines += ["", "This could not be added:", *missing]
    return _lines(lines)


def _lines(texts: Iterable[str]) -> str:
    return "".join(f"{text}\n" for text in texts)


def _version(library: str) -> str:
    try:
        return metadata.version(library)
    except metadata.PackageNotFoundError:
        return "(version not known)"


def _table(evidence: Evidence) -> dict[str, str | bytes]:
    """What was read in each of the last pictures, and the pictures, as far as there is room for them."""
    pictures: dict[str, bytes] = {}
    read: list[dict[str, Any]] = []
    room = _PICTURES_ROOM
    for n, shot in reversed([*enumerate(evidence.shots, 1)]):
        name = None
        if room > 0 or not read:
            # Little effort: a large table takes seconds otherwise.
            picture = cv2.imencode(".png", shot.picture, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
            room -= len(picture)
            if room >= 0 or not read:
                name = f"table-{n:02}.png"
                pictures[name] = picture
        read.append(
            {
                "file": name,
                "seconds_before": round(evidence.clock - shot.t, 2),
                "region": plain(shot.region),
                "failed": shot.failed,
                "cards": plain(shot.cards),
                "events": plain(shot.events),
            }
        )
    return {**dict(reversed(pictures.items())), "table.json": _json(read[::-1])} if read else {}


def _log(path: Path) -> dict[str, str]:
    """The end of it, and of the one before if it was begun anew a moment ago."""
    text = ""
    for file in (path, path.with_name(f"{path.name}.1")):
        if len(text) < _LOG and file.exists():
            text = file.read_text(encoding="utf-8", errors="replace") + text
    if len(text) > _LOG:
        text = text[-_LOG:].partition("\n")[2]  # from the next whole line on
    return {path.name: text} if text else {}


def _corrections(folder: Path) -> Iterator[tuple[str, bytes]]:
    """What the user called them, and the pictures: the latest ones, if there are very many."""
    room = _CORRECTIONS
    files = [file for file in folder.iterdir() if file.is_file()]
    for file in sorted(files, key=lambda f: (f.suffix != ".jsonl", -f.stat().st_mtime)):
        content = file.read_bytes()
        room -= len(content)
        if room < 0:
            return
        yield f"corrections/{file.name}", content


def _model(folder: Path) -> dict[str, bytes]:
    """The one that reads the cards, if it was retrained on this computer."""
    found = [
        (int(name[1]), f) for f in folder.iterdir() if (name := re.fullmatch(r"ranks-(\d+)\.npz", f.name))
    ]
    return {file.name: file.read_bytes() for _, file in sorted(found)[-1:]}


def _without_the_name() -> Callable[[str], str]:
    """Takes the folder of the user out of a text, because it has their name in it: in whatever way it is written."""

    def ways(letter: str) -> str:
        if letter in "\\/":
            return r"[\\/]+"
        if letter.isascii():
            return r"\\*" + re.escape(letter) if letter in "'\"" else re.escape(letter)
        pairs = letter.encode("utf-16-be").hex()
        as_numbers = "".join(rf"\\+u{pairs[n : n + 4]}" for n in range(0, len(pairs), 4))  # JSON does that
        return f"(?:{letter}|{as_numbers})"

    home = str(Path.home())
    # A Mac may write an é as an e and an accent.
    homes = {unicodedata.normalize(form, home) for form in ("NFC", "NFD")}
    anywhere = re.compile("|".join("".join(map(ways, one)) for one in homes), re.IGNORECASE)
    return lambda text: anywhere.sub("~", text)


def _json(thing: Any) -> str:
    return json.dumps(thing, indent=1)
