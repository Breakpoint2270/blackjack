"""What the reader of totals does with the hands between two times: look_at.py SEED SEATS WxH ROUNDS FACTOR THEME FROM TO"""
import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
from blackjack_coach.vision import printed
seed, seats, size, rounds, factor, theme, first, last = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6], float(sys.argv[7]), float(sys.argv[8])
look, look_at = printed.Totals.look, printed.Totals._look_at
def looked(self, picture, t, hands, covered=(), **k):
    out = look(self, picture, t, hands, covered, **k)
    if first <= t <= last:
        print(f"{t:6.2f} busy {k.get('busy')} playing {k.get('playing')} " + " | ".join(f"{h.zone.value[0]}{h.values} since {h.since:.2f} {(lambda l: l and (l.total, l.right, [n.text for n in l.numbers], l.looks))(self._looks.get(h.cards))}" for h in hands) + "  SAID " + str([o.total for o in out]))
    return out
printed.Totals.look = looked
asliv.play(seed, seats, size, rounds, factor, theme)
