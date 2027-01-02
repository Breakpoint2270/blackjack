"""Why is a card on its way off the table counted? leave.py SEED KIND TRAINERS FROM TO"""
import sys
from blackjack_coach.verify import moving_cards as mc
from blackjack_coach.vision import tracker as tr
T = tr.Tracker
seed, kind, trainers, since, until = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", float(sys.argv[4]), float(sys.argv[5])
now = [0.0]
process = mc.TableWatcher.process
def watched(self, frame, t):
    now[0] = t
    if t > until: raise SystemExit
    return process(self, frame, t)
mc.TableWatcher.process = watched
leaving, with_hand, into = T._is_leaving, T._has_left_with_its_hand, T._has_flown_into_the_row
def told(self, reading, t, still_there, alike):
    r = leaving(self, reading, t, still_there, alike)
    if since <= now[0]:
        card, place = reading.leaving, reading.latest
        hands = (*self._hands, *self._last_round, *self._leftovers)
        hand = next((h.cards for h in hands if any(c is card for c in h.cards)), [])
        print(f"{now[0]:.2f} {place.label}@{place.box.x},{place.box.y} since {reading.since:.2f}:", r, "leaving", card and (card.label, card.id, round(card.seen_at, 2), round(card.left_at, 2)),
              "into row", card and into(self, reading, card), "suit", card and card.label == place.label and tr._is_another_suit(card, place, alike),
              "with hand", card and with_hand(self, card, still_there), [(c.label, c.id, "hidden" if c.hidden else "there", "under" if c.under else "", "still" if still_there and still_there(c.latest) else "", (c.latest.box.x, c.latest.box.y)) for c in hand])
    return r
T._is_leaving = told
mc.play(mc.Table(seed, mc.KINDS[kind], 4, trainers))
