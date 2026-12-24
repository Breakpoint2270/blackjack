"""Published numbers to compare the engine with.

Source: Wizard of Odds, blackjack appendix 9, https://wizardofodds.com/games/blackjack/appendix/9/8ds17r4/
8 decks, dealer stands on soft 17, no double after split, resplit to four hands except aces. Every row is the
EV of that exact two-card hand against that upcard, both taken out of a full shoe.
"""

from blackjack_coach.interfaces import LABEL_TO_VALUE, Action, HandQuery, Rules, full_shoe, remove_cards

RULES = Rules(max_split_hands=4)
OVERALL = -0.005721

_ROWS = """
10,6 v A  | -0.665364 | -0.516139 | -1.032278 |
10,6 v 2  | -0.293417 | -0.470328 | -0.940656 |
10,6 v 7  | -0.476193 | -0.410173 | -0.820345 |
10,6 v 9  | -0.542666 | -0.505749 | -1.011497 |
10,6 v 10 | -0.540827 | -0.535975 | -1.071950 |
7,A v 2   |  0.123432 |  0.063193 |  0.120669 |
7,A v 3   |  0.150405 |  0.090608 |  0.178901 |
7,A v 9   | -0.182777 | -0.099039 | -0.286193 |
7,A v 10  | -0.179245 | -0.143148 | -0.343788 |
7,A v A   | -0.100256 | -0.094736 | -0.362443 |
6,5 v 6   | -0.151531 |  0.339415 |  0.678829 |
6,5 v 10  | -0.541554 |  0.118798 |  0.178769 |
6,5 v A   | -0.663164 |  0.146433 |  0.124504 |
6,4 v 9   | -0.543319 |  0.116689 |  0.146896 |
5,4 v 3   | -0.247244 |  0.106154 |  0.130210 |
10,2 v 4  | -0.211100 | -0.211161 | -0.422322 |
6,A v 2   | -0.150456 |  0.000394 | -0.004736 |
8,8 v A   | -0.664189 | -0.514455 | -1.028909 | -0.366507
8,8 v 2   | -0.290732 | -0.469110 | -0.938221 |  0.005356
8,8 v 7   | -0.478988 | -0.410029 | -0.820058 |  0.264576
8,8 v 10  | -0.537752 | -0.536485 | -1.072970 | -0.487742
A,A v 6   | -0.147712 |  0.187459 |  0.187954 |  0.678612
A,A v 10  | -0.539205 | -0.067249 | -0.508503 |  0.181408
9,9 v 7   |  0.399563 | -0.588176 | -1.176352 |  0.334482
9,9 v 9   | -0.184712 | -0.613927 | -1.227853 | -0.092854
2,2 v 4   | -0.208518 | -0.047417 | -0.417037 | -0.038071
7,7 v 2   | -0.290011 | -0.367475 | -0.734950 | -0.198732
6,6 v 3   | -0.247638 | -0.232403 | -0.464807 | -0.200527
3,3 v 7   | -0.474314 | -0.153324 | -0.891195 | -0.108462
"""


def first_two(cards: tuple[int, ...], up: int, decks: int = 8) -> HandQuery:
    """The first decision of a round dealt from a full shoe."""
    return HandQuery(cards, up, remove_cards(full_shoe(decks), (*cards, up)))


def _parse() -> list[tuple[str, HandQuery, dict[Action, float]]]:
    table = []
    for row in _ROWS.strip().splitlines():
        name, *numbers = (cell.strip() for cell in row.split("|"))
        hand, up = name.split(" v ")
        cards = tuple(LABEL_TO_VALUE[c] for c in hand.split(","))
        actions = (Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT)
        evs = {a: float(n) for a, n in zip(actions, numbers, strict=True) if n}
        table.append((name, first_two(cards, LABEL_TO_VALUE[up]), evs))
    return table


TABLE = _parse()
