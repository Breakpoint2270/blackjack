"""Everything that was put into a game, so that it can be played again when something went wrong.

The cards on the table say what should have happened. This says what came instead, and what the user has said to it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np

from ..interfaces import CardSeen

#: So many things are remembered. An evening has fewer.
_LENGTH = 8000
#: What the recogniser was given and shown. Too much to keep of every card.
_PICTURES = frozenset({"patch", "picture"})


@dataclass(frozen=True, slots=True)
class Told:
    """One thing that was put in."""

    t: float  # time.monotonic()
    how: str  # the name of the method or the property of the ``GameSession``, or "begins"
    what: Any  # its argument


class Story:
    def __init__(self) -> None:
        self._told: deque[Told] = deque(maxlen=_LENGTH)

    def tell(self, how: str, what: Any) -> None:
        if isinstance(what, tuple):
            what = tuple(map(_without_pictures, what))
        self._told.append(Told(time.monotonic(), how, _without_pictures(what)))

    @property
    def told(self) -> tuple[Told, ...]:
        """The oldest first."""
        return tuple(self._told)


def _without_pictures(thing: Any) -> Any:
    if isinstance(thing, CardSeen) and (thing.patch is not None or thing.picture is not None):
        return replace(thing, patch=None, picture=None)
    return thing


def as_line(told: Told) -> str:
    return json.dumps({"t": round(told.t, 3), "how": told.how, "what": plain(told.what)})


def plain(thing: Any) -> Any:
    """Made of what JSON knows. Pictures are left out."""
    match thing:
        case Enum():
            return thing.value
        case None | bool() | int() | str():
            return thing
        case np.generic():
            return plain(thing.item())
        case float():
            return thing if math.isfinite(thing) else str(thing)
        case dict():
            return {str(plain(key)): plain(value) for key, value in thing.items()}
        case list() | tuple():
            return [plain(one) for one in thing]
    if dataclasses.is_dataclass(thing):
        names = [field.name for field in dataclasses.fields(thing) if field.name not in _PICTURES]
        return {"is": type(thing).__name__} | {name: plain(getattr(thing, name)) for name in names}
    return str(thing)
