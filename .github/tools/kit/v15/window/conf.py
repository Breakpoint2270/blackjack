"""How sure the reader is of two cards, exactly: conf.py"""
import cv2
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import tracker as tr
cv2.setNumThreads(1)
game = m._Game(m.Table(4800091, "our own window over it", 3, False))
inner = tr.Tracker._second_thoughts
def second(self, card, reading, t):
    label, sure = self._best(reading)
    print(round(game._pictures / m.FPS, 2), card.label, 1 - card.confidence, "->", label, 1 - sure, "since", round(t - reading.since, 2), "hidden", card.hidden, [(c.label, c.gone, c.under) for c in self._cards()], flush=True)
    return inner(self, card, reading, t)
tr.Tracker._second_thoughts = second
take = game.take
class Done(Exception): pass
def taking(timeout):
    if game._pictures / m.FPS > 5.6: raise Done
    return take(timeout)
game.take = taking
try: game.play()
except Done: pass
