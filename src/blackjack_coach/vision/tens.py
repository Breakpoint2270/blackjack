"""A 10 on which the next card lies.

In a tight hand the next card can hide a part of the 0, and what is left looks like no rank at all. But a 0 is the same
on both sides of its middle. So if that can be seen, the hidden part is known, too.
"""

from __future__ import annotations

import math

import numpy as np

from ..interfaces import Rect
from .symbols import thin_places

#: How broad a 1 is at least, and a 0 at least and at most, compared with their height.
_ONE, _ZERO = 0.12, (0.35, 0.95)
#: So many widths are tried for a 0 of which the whole width is not known.
_WIDTHS = 16
_RIM = 2


def made_whole(dark: np.ndarray, rank: Rect, edge: int, paper: float) -> tuple[np.ndarray, list[Rect]]:
    """Takes what is seen of a rank, left of the next card's ``edge``, for the beginning of a 10, and adds the rest.

    Where its 0 begins and ends is not known. The picture shows all possible ones side by side, in the places that
    are given with it.
    """
    seen = dark[rank.y : rank.bottom, rank.x : min(edge, rank.right)]
    high, wide = seen.shape
    zeros = []
    for begin in thin_places(paper - np.minimum(seen, paper), max(2, round(_ONE * high)), 2):
        # The last column may be blurred by the edge.
        least, most = max(wide, begin + math.ceil(_ZERO[0] * high)), begin + math.floor(_ZERO[1] * high)
        most = min(most, 2 * wide - 2 - begin)
        zeros += [(begin, end) for end in range(least, most + 1, max(1, math.ceil((most - least) / _WIDTHS)))]
    picture = np.full((high + 2 * _RIM, _RIM + sum(end + _RIM for _, end in zeros)), round(paper), np.uint8)
    places, x = [], _RIM
    for begin, end in zeros:
        columns = np.arange(end)
        columns = np.where(columns < wide - 1, columns, begin + end - 1 - columns)
        picture[_RIM : _RIM + high, x : x + end] = seen[:, columns]
        places.append(Rect(x, _RIM, end, high))
        x += end + _RIM
    return picture, places
