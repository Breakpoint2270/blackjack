"""Which stage takes how long in the slow pictures: stages2.py SEED SEATS WxH ROUNDS ABOVE_MS FACTOR"""
import sys, time, collections
sys.path.insert(0, "/tmp/work/v15/scratch")
import numpy as np
import asliv
from blackjack_coach.vision import recogniser, familiar, tracker, printed, shuffles, sheets, watcher, symbols, corners
stack, now = [], collections.Counter()
def timed(owner, name, label):
    do = getattr(owner, name)
    def wrapper(*a, **k):
        s = time.thread_time(); stack.append(0.0)
        try: return do(*a, **k)
        finally:
            d = time.thread_time() - s; inner = stack.pop()
            now[label] += d; now[label + " (own)"] += d - inner
            if stack: stack[-1] += d
    setattr(owner, name, wrapper)
timed(recogniser.Recogniser, "observe", "observe")
timed(recogniser.Recogniser, "_turned", " turned")
timed(recogniser.Recogniser, "_shapes", "  shapes")
from blackjack_coach.vision import reader, pieces, memory
timed(recogniser.Recogniser, "_left_over", " left_over")
timed(recogniser.Recogniser, "_first_look", " first look")
timed(recogniser.Recogniser, "_read", "   read(net)")
timed(recogniser.Recogniser, "_card", " card")
timed(reader.CardReader, "observe", "READER")
timed(watcher.TableWatcher, "_still_there", "  tr.still_there")
timed(watcher.TableWatcher, "_unchanged", "  tr.unchanged")
timed(watcher, "piece_of", "  tr.piece_of")
timed(memory.TableMemory, "laid_over", "mem.laid_over")
timed(memory.TableMemory, "remember", "mem.remember")
timed(shuffles.ShuffleSpotter, "_read", "  sh.read words")
timed(shuffles.ShuffleSpotter, "_compare", "  sh.compare")
timed(shuffles.Areas, "see", "  sh.see")
timed(shuffles.Areas, "ready", "  sh.ready")
timed(printed.Totals, "_look_at", "  pr.look_at")
timed(recogniser, "find_corners", "  find_corners")
timed(familiar.Familiar, "overlooked", " overlooked")
timed(tracker.CardTracker if hasattr(tracker, "CardTracker") else tracker.Tracker, "update", "tracker")
timed(sheets.Sheets, "show", " sheets.show")
for module in (printed, shuffles):
    for name, c in list(vars(module).items()):
        if isinstance(c, type) and c.__module__ == module.__name__ and hasattr(c, "look") and callable(c.look): timed(c, "look", module.__name__.split(".")[-1] + "." + name)
seed, seats, size, rounds, above = int(sys.argv[1]), int(sys.argv[2]), tuple(map(int, sys.argv[3].split("x"))), int(sys.argv[4]), float(sys.argv[5])
process = asliv.mc.TableWatcher.process
slow, all_, n, times = collections.Counter(), collections.Counter(), [0, 0], []
def counted(self, frame, t, *a):
    now.clear(); s = time.thread_time(); out = process(self, frame, t, *a); d = (time.thread_time() - s) * 1000
    times.append(d); n[0] += 1; all_.update(now)
    if d > above: n[1] += 1; slow.update(now); slow["whole"] += d / 1000
    return out
asliv.mc.TableWatcher.process = counted
asliv.play(seed, seats, size, rounds, float(sys.argv[6]))
print(f"{seed} {seats} {size}: {n[0]} pictures, median {np.median(times):.0f}, 90% {np.percentile(times, 90):.0f}, longest {max(times):.0f}; {n[1]} above {above:.0f} ms; in these, ms per picture:")
for k, v in sorted(slow.items()): print(f"   {k:28} {1000 * v / max(1, n[1]):6.1f}")
