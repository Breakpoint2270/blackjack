"""The live check with notes about every picture and every card: which cards were missed, and what was read while they lay there.
live_diag.py OUT.pkl OPTIONS OF verify.end_to_end"""
import pickle, sys, time, atexit, runpy
from blackjack_coach.app import eyes
from blackjack_coach.vision.capture import ScreenGrabber
from blackjack_coach.vision.watcher import TableWatcher
from blackjack_coach.verify import end_to_end
notes = {"grab": [], "look": [], "follow": [], "events": [], "facts": []}
def timed(owner, name, key, extra=lambda self, args, out: None):
    do = getattr(owner, name)
    def wrapper(self, *args, **kwargs):
        a, c = time.monotonic(), time.thread_time(); out = None
        try:
            out = do(self, *args, **kwargs); return out
        finally:
            notes[key].append((a, time.monotonic() - a, time.thread_time() - c, extra(self, args, out)))
    setattr(owner, name, wrapper)
timed(ScreenGrabber, "grab", "grab")
timed(eyes._Looker, "look", "look", lambda self, args, out: (args[1], [(c.label, (c.box.x, c.box.y, c.box.w, c.box.h), round(c.confidence, 2), c.zone.value, c.small) for c in (self.watcher._observation.cards if self.watcher._observation else [])], [str(e)[:160] for e in self.events]))
timed(eyes._MovingTable, "follow", "follow", lambda self, args, out: out is not None)
close = end_to_end.Table.close
def closing(self):
    notes["facts"] = self.look(); close(self); notes["facts"] = self.look()
    pickle.dump(notes, open(sys.argv[1], "wb"))
end_to_end.Table.close = closing
if __name__ == "__main__":
    out = sys.argv[1]
    sys.exit(end_to_end.main(sys.argv[2:]))
