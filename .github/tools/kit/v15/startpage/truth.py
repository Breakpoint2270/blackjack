"""What was dealt in start_page.py's game and when each card lay still.   python truth.py SEED SEATS ROUNDS [WIDTH HEIGHT]"""
import sys
from blackjack_coach.interfaces import Rules
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
seed, seats, rounds = map(int, sys.argv[1:4])
s = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(1104, 588), rules=Rules(decks=6), rounds=rounds, decision_delay=1.0)
line = s.timeline; seen = {}; gone = {}
t = 0.0
while t < 60 and (line.finished_at is None or t < line.finished_at + 2):
    line.advance(t)
    now = set()
    for c in s.cards_at(t):
        if c.label and c.face is not None:
            now.add(c.number)
            row = seen.setdefault(c.number, [c.label, c.zone.value, c.hand, c.round, None, None, c.rank])
            if c.resting and c.flat and row[4] is None: row[4] = round(t, 2)
            row[6] = c.rank; row[5] = round(t, 2)
    t += 1 / 30
for n, r in sorted(seen.items(), key=lambda x: x[1][4] or 0): print(n, *r)
