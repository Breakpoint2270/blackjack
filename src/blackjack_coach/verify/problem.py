"""What does a file made by "Report a problem" show, and does this version of the app do the same?

``python -m blackjack_coach.verify.problem FILE.zip`` prints what the user has written, reads the pictures of the table
again and plays the game again, step by step: what was put in, and the cards and the count that came of it. It ends with
exit code 1 if something comes out otherwise now. That is good news after a repair.

The file comes from somebody else. It is not unpacked, and a story can do nothing but what cards and clicks do.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import cache
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, get_args, get_origin, get_type_hints

import cv2
import numpy as np

from .. import engine
from ..app.session import AnswerIsDone, GameSession
from ..app.story import Told
from ..config import AppConfig, from_dict
from ..interfaces import (
    Advice,
    AppCommand,
    CardView,
    HandQuery,
    RankModel,
    Rect,
    Rules,
    TableEvent,
    UserCommand,
    Zone,
)
from ..vision.ranks import built_in, load
from ..vision.reader import CardReader

#: So many bytes may be in such a file, unpacked.
_LARGEST = 300_000_000
#: What a story may hold, by its name.
_KINDS = {
    kind.__name__: kind
    for kind in (*get_args(TableEvent.__value__), *get_args(UserCommand.__value__), AnswerIsDone, Rules)
    if kind is not AppCommand
}
#: And how it may be put into a game.
_WAYS: Mapping[str, Callable[[GameSession, Any], None]] = {
    "handle": GameSession.handle,
    "first_look": GameSession.first_look,
    "set_manual": GameSession.set_manual,
    "set_rules": GameSession.set_rules,
    "auto_target": lambda session, value: setattr(session, "auto_target", value),
}


@dataclass(frozen=True, slots=True, eq=False)
class Picture:
    name: str
    seconds_before: float
    region: Rect
    pixels: np.ndarray
    cards: str  # that were read in it then


@dataclass(frozen=True, slots=True, eq=False)
class Problem:
    summary: str
    config: AppConfig
    panel: dict[str, Any]
    story: tuple[Told, ...]
    pictures: tuple[Picture, ...]
    model: RankModel  # that the cards were read with


def open_file(path: Path) -> Problem:
    """Raises ValueError if it is something else."""
    try:
        with zipfile.ZipFile(path) as file:
            if sum(entry.file_size for entry in file.infolist()) > _LARGEST:
                raise ValueError("there is far too much in it")
            names = file.namelist()
            read = json.loads(file.read("table.json")) if "table.json" in names else []
            models = [name for name in names if name.startswith("ranks-")]
            return Problem(
                summary=file.read("problem.txt").decode(),
                config=from_dict(json.loads(file.read("settings.json"))),
                panel=json.loads(file.read("panel.json")),
                story=tuple(map(as_told, file.read("story.jsonl").decode().splitlines())),
                pictures=tuple(_picture(one, file.read(one["file"])) for one in read if one["file"]),
                model=load(io.BytesIO(file.read(models[0]))) if models else built_in(),
            )
    except (OSError, zipfile.BadZipFile, KeyError, TypeError, AttributeError, UnicodeDecodeError) as problem:
        raise ValueError(f"{type(problem).__name__}: {problem}") from problem


def _picture(read: dict[str, Any], png: bytes) -> Picture:
    pixels = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"{read['file']} is not a picture")
    region = Rect(*(int(read["region"][side]) for side in ("x", "y", "w", "h")))
    cards = [(Zone(card["zone"]), card["box"]["x"], card["label"]) for card in read["cards"]]
    return Picture(read["file"], read["seconds_before"], region, pixels, _by_place(cards))


def _by_place(cards: Iterable[tuple[Zone, int, str]]) -> str:
    """Mine, the dealer's and, if there are any, the others', from left to right."""
    cards = sorted(cards, key=lambda card: card[1])
    mine, dealers, others = (
        " ".join(label for zone, _, label in cards if zone is place)
        for place in (Zone.PLAYER, Zone.DEALER, Zone.OTHER)
    )
    return f"{mine or '-'} : {dealers or '-'}" + (f" : {others}" if others else "")


# -- the story --


def as_told(line: str) -> Told:
    """Back from ``story.as_line``. Raises ValueError if it says something that is not put into a game."""
    entry = json.loads(line)
    how, what = entry["how"], entry["what"]
    if how == "begins":
        what = {"manual": False, "auto_target": True, "right_first": False} | {
            name: _made(value) for name, value in what.items()
        }
    elif how in _WAYS:
        what = _made(what)
    else:
        raise ValueError(f"nothing is put into a game by {how!r}")
    return Told(float(entry["t"]), how, what)


def _made(value: Any) -> Any:
    """What ``story.plain`` has made this of."""
    if isinstance(value, list):
        return tuple(map(_made, value))
    if not isinstance(value, dict):
        return value
    kind = _KINDS.get(value.get("is"))
    if kind is None:
        raise ValueError(f"there is no {value.get('is')!r} in a game")
    hints = _hints(kind)
    try:
        return kind(**{name: _fitting(hints[name], part) for name, part in value.items() if name != "is"})
    except (KeyError, TypeError) as problem:
        raise ValueError(f"this is no {kind.__name__}: {problem}") from problem


@cache
def _hints(kind: type) -> dict[str, Any]:
    return get_type_hints(kind)


def _fitting(hint: Any, value: Any) -> Any:
    """The value as its field has it: with tuples and words of ours, where JSON has lists and letters."""
    if isinstance(hint, UnionType):
        if value is None:
            return None
        (hint,) = (one for one in get_args(hint) if one is not NoneType)
    if get_origin(hint) is tuple:
        parts = get_args(hint)
        endless = parts[-1] is Ellipsis
        return tuple(_fitting(parts[0] if endless else parts[n], one) for n, one in enumerate(value))
    return hint(value) if issubclass(hint, Enum) else value


def play_again(story: Iterable[Told]) -> Iterator[tuple[Told, GameSession]]:
    """Each step, and the game after it. It is one and the same game all the time.

    The engine's advice was on the panel, and what it says tells a double from a hit, so it is worked out again.
    """
    session = None
    for told in story:
        if told.how == "begins":
            session = GameSession(**told.what)
        else:
            session = session or GameSession(
                Rules(), manual=False
            )  # the beginning was too long ago to be kept
            _WAYS[told.how](session, told.what)
            session.hand_views(lambda query, rules=session.rules: _advice(query, rules))
        yield told, session


@cache
def _advice(query: HandQuery, rules: Rules) -> Advice | None:
    try:
        return engine.advise(query, rules)
    except ValueError:  # there cannot be such a hand
        return None


# -- what comes out --


def _labels(cards: Iterable[CardView]) -> str:
    return " ".join(card.label for card in cards)


def _table(session: GameSession) -> str:
    mine = " / ".join(_labels(hand.cards) for hand in session.hand_views(lambda query: None))
    others = _labels(session.other_cards)
    shown = f"{mine or '-'} : {_labels(session.dealer_cards) or '-'}" + (f" : {others}" if others else "")
    questions = "".join(f" | asks: {type(question).__name__}" for question in session.questions())
    return f"{shown} | {session.cards_seen} cards, count {session.running_count:+}{questions}"


def _differences(panel: Mapping[str, Any], session: GameSession | None) -> Iterator[str]:
    """What the panel showed, and what the game says now."""
    if session is None:
        return
    now = {"cards_seen": session.cards_seen, "running_count": session.running_count}
    if panel.get("hands"):
        now["my hands"] = ", ".join(str(hand.total) for hand in session.hand_views(lambda query: None))
        now["the dealer"] = _labels(session.dealer_cards)
    then = {name: panel.get(name) for name in now}
    if panel.get("hands"):
        then["my hands"] = ", ".join(str(hand["total"]) for hand in panel["hands"])
        then["the dealer"] = " ".join(card["label"] for card in panel.get("dealer", ()))
    for name, value in now.items():
        if then[name] != value:
            yield f"{name}: {then[name] or '-'} on the panel, {value or '-'} when played again"


def _read_again(problem: Problem) -> Iterator[tuple[str, bool]]:
    """A line about each picture, and whether it is read otherwise now."""
    chosen = problem.config.vision.calibration
    for picture in problem.pictures if chosen is not None else ():
        reader = CardReader(replace(chosen, region=picture.region), problem.model)
        cards = reader.observe(picture.pixels, 0.0).cards
        now = _by_place((card.zone, card.box.x, card.label) for card in cards)
        line = f"{picture.name}, {picture.seconds_before:.1f} s before: {picture.cards}"
        yield (line, False) if now == picture.cards else (f"{line}, now read as {now}", True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.verify.problem", description=__doc__)
    parser.add_argument("file", type=Path)
    path = parser.parse_args(argv).file
    try:
        problem = open_file(path)
    except ValueError as refusal:
        print(f"This is not a file that can be looked into: {refusal}", file=sys.stderr)
        return 2
    print(problem.summary)
    other = False
    for line, otherwise in _read_again(problem):
        other |= otherwise
        print(line)
    session = None
    for told, session in play_again(problem.story):
        what = told.what if not isinstance(told.what, tuple) else ", ".join(map(repr, told.what))
        print(f"{told.t:10.2f}  {told.how} {what} | {_table(session)}")
    different = [*_differences(problem.panel, session)]
    print("\n".join(different) or "The panel showed the same.")
    return int(other or bool(different))


if __name__ == "__main__":
    raise SystemExit(main())
