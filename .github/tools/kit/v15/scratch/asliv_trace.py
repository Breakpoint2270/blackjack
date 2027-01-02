"""One game of asliv.py with its events and readings between two times: asliv_trace.py SEED SEATS WxH ROUNDS FACTOR THEME FROM TO [READS(1/0)]
Every card that lies there face up is listed when it has landed."""
import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
seed, seats, size, rounds, factor, theme, first, last = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6], float(sys.argv[7]), float(sys.argv[8])
reads = len(sys.argv) < 10 or sys.argv[9] == "1"
process = asliv.mc.TableWatcher.process
def traced(self, frame, t, *a):
    out = process(self, frame, t, *a)
    if first <= t <= last:
        seen = self.last_observation.cards if self.last_observation else []
        if reads: print(f"{t:7.2f} " + " ".join(f"{c.label}{c.zone.value[0]}{'~' if c.small else ''}@{c.box.x},{c.box.y}h{c.box.h}{'' if c.confidence > .95 else f'({c.confidence:.2f})'}" for c in seen))
        for e in out:
            place = self.places.get(getattr(e, "card_id", -1))
            print(f"{t:7.2f}      {type(e).__name__} {getattr(e, 'label', '')} {getattr(getattr(e, 'zone', None), 'value', '')} #{getattr(e, 'card_id', '')} {getattr(e, 'hands', '')} {getattr(e, 'total', '')} {(place.x, place.y) if place else ''}")
    return out
asliv.mc.TableWatcher.process = traced
dealt, want, got, took = asliv.play(seed, seats, size, rounds, factor, theme)
for n, d in sorted(dealt.items()):
    if first - 1 <= d[4] <= last: print("  lay there", n, d)
print("missed", dict(want - got), "too many", dict(got - want))
