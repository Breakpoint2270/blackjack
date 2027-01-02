"""One game of the window check, with what the app heard. win.py SEED MISHAP ROUNDS ANIMATED TRAINERS"""
import sys
from blackjack_coach.verify import moved_window as mw
seed, mishap, rounds, animated, trainers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1"
go_on, hear = mw._Game._go_on, mw._Game._hear
def going(self, now):
    before = (self.desktop.shown, self.desktop.note is not None, self.desktop.at, self.desktop.zoom, self.desktop.brightness)
    dealt = len(self.dealt)
    compared, wrong = self.compared, self.wrong
    go_on(self, now)
    after = (self.desktop.shown, self.desktop.note is not None, self.desktop.at, self.desktop.zoom, self.desktop.brightness)
    if (before[0], before[1], before[3], before[4]) != (after[0], after[1], after[3], after[4]):
        note = self.desktop.note
        print(f"{now:7.2f} desktop shown {after[0]} note {after[1]} {(note[1], note[2], note[0].shape[1], note[0].shape[0]) if note else ''} at {after[2]} zoom {after[3]}")
    for label in self.dealt[dealt:]:
        where = [(c.zone.name, c.hand, tuple(round(v) for v in c.rank)) for c in self._scene.cards_at(self._played) if c.label == label][-1:]
        print(f"{now:7.2f}    dealt {label} {where}")
    if self.compared != compared:
        faults = mw.wrongly_shown(self.session, [c for c in self._seen.values() if c.round == max((d.round for d in self._scene.cards_at(self._played)), default=-1)])
        print(f"{now:7.2f} compared: {'WRONG' if self.wrong != wrong else 'right'} dealt {len(self.dealt)} counted {self.session.cards_seen} {faults}")
def heard(self, watch, name, value):
    if isinstance(value, mw.eyes.Sighting):
        for e in value.events:
            what = type(e).__name__
            rest = {k: getattr(e, k) for k in ("card_id", "label", "zone", "joins", "hands", "cards", "twice", "needs_confirmation") if hasattr(e, k)}
            print(f"{self._pictures / mw.FPS:7.2f}        {'FIRST ' if value.first_look else ''}{what} {rest}")
    else:
        print(f"{self._pictures / mw.FPS:7.2f}        {name}: {value!r}"[:200])
    hear(self, watch, name, value)
mw._Game._go_on, mw._Game._hear = going, heard
print(mw.play(mw.Table(seed, mishap, rounds, animated, trainers)))
