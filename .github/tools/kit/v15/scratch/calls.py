"""How often the tracker asks the picture in the slow pictures, and for how many different cards: calls.py SEED SEATS WxH ROUNDS ABOVE_MS FACTOR"""
import sys, time, collections
sys.path.insert(0, "/tmp/work/v15/scratch")
import numpy as np, asliv
from blackjack_coach.vision import watcher
notes = collections.defaultdict(list)
def noting(owner, name, key):
    do = getattr(owner, name)
    def wrapper(*a, **k):
        s = time.thread_time(); out = do(*a, **k); notes[name].append((key(*a), (time.thread_time() - s) * 1000, out is not None and out is not False)); return out
    setattr(owner, name, wrapper)
noting(watcher, "piece_of", lambda frame, card, place: (id(card), (place.box.x, place.box.y)))
noting(watcher.TableWatcher, "_still_there", lambda self, card: id(card))
noting(watcher.TableWatcher, "_unchanged", lambda self, card, place: (id(card), place.x, place.y))
seed, seats, size, rounds, above = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5])
process = asliv.mc.TableWatcher.process
lines = []
def counted(self, frame, t, *a):
    notes.clear(); s = time.thread_time(); out = process(self, frame, t, *a); d = (time.thread_time() - s) * 1000
    if d > above:
        text = f"{t:6.2f} {d:4.0f} ms"
        for name, calls in notes.items():
            keys = [k for k, _, _ in calls]
            cards = len({k[0] if isinstance(k, tuple) else k for k in keys}); places = len({k[1] for k in keys if isinstance(k, tuple)})
            text += f"   {name} {len(calls)} calls, {len(set(keys))} different, {cards} cards, {places} places, {sum(x[2] for x in calls)} yes, {sum(x[1] for x in calls):.1f} ms"
        lines.append(text)
    return out
asliv.mc.TableWatcher.process = counted
asliv.play(seed, seats, size, rounds, float(sys.argv[6]))
print("\n".join(lines))
