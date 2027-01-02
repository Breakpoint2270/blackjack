import pathlib
p = pathlib.Path("tests/vision/test_detection.py"); s = p.read_text()
def sub(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
sub('''import numpy as np
import pytest
from PySide6.QtCore import Qt

from blackjack_coach.interfaces import FACE_LABELS, Zone

from .felt import WHITE, Felt

RANKS = list(FACE_LABELS)
''', '''from dataclasses import fields

import numpy as np
import pytest
from PySide6.QtCore import Qt

from blackjack_coach.interfaces import FACE_LABELS, Zone
from blackjack_coach.vision.mock.game import Card
from blackjack_coach.vision.mock.looks import CardStyle, themed_look

from .felt import WHITE, Felt

RANKS = list(FACE_LABELS)
#: How the trainer prints the cards of the other players. The 1 and the 0 of its 10 touch.
TRAINERS = {f.name: getattr(themed_look("trainer").others_card, f.name) for f in fields(CardStyle)}
''')
sub('''# -- Pale, dim, face down. --
''', '''def partly_under_the_next(rank: str, share: float, style: dict, height: int) -> list[str]:
    """What is seen of two cards, if the second one leaves this share of the first one's rank free."""
    table = Felt(**style)
    print_ = table.art(height).face(Card(rank, "s")).rank
    table.card(rank + "s", 200, 400, height)
    return table.card("4c", 200 + round(print_.x() + share * print_.width()), 400, height).labels()


@pytest.mark.parametrize("share", [0.7, 0.75, 0.8, 0.85, 0.9])
@pytest.mark.parametrize(
    "style",
    [TRAINERS, {}, {"font": "DejaVu Serif"}, {"font": "Liberation Sans", "weight": 400}],
    ids=["trainer", "classic", "serif", "thin"],
)
def test_a_ten_whose_0_is_partly_under_the_next_card(style, share):
    """At the trainer's table that is how the first cards of the other players lie."""
    assert partly_under_the_next("10", share, style, 110) == ["10", "4"]


@pytest.mark.parametrize("style", [TRAINERS, {}], ids=["trainer", "classic"])
def test_no_other_rank_looks_like_a_ten_because_it_is_covered(style):
    for rank in ("A", *"23456789"):
        for share in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
            found = partly_under_the_next(rank, share, style, 110)
            assert "10" not in found and "4" in found, (rank, share, found)


# -- Pale, dim, face down. --
''')
p.write_text(s)
