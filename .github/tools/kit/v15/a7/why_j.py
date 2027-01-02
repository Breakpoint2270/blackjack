import sys
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision import tracker as tr
T = tr.Tracker
had = T._had_not_arrived
now = [0.0]
process = mc.TableWatcher.process
def watched(self, frame, t):
    now[0] = t
    if t > 8: raise SystemExit
    return process(self, frame, t)
mc.TableWatcher.process = watched
def told(self, card, reading, still_there, alike):
    r = had(self, card, reading, still_there, alike)
    if card.label == "J" and now[0] > 7:
        others = [(c.label, c.seen_at, c.under, c.gone) for c in self._cards() if c is not card and c.gone]
        print(f"{now[0]:.2f}", r, "gone", card.gone, "under", card.under, "stayed", round(card.seen_at - card.there_since, 2), "best", self._best(reading), "since", reading.since, "seen", card.seen_at,
              "others", others, "still there", still_there(card.latest), "taken", self._is_taken(card), "reading", reading.latest.label, reading.latest.box)
    return r
T._had_not_arrived = told
mc.play(mc.Table(4990020, mc.KINDS[2], 4, True))
