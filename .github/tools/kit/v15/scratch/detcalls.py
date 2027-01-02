import sys
sys.path.insert(0, "/tmp/work/v15/scratch")
import asliv
from blackjack_coach.vision import watcher
calls = []; det = watcher._details
watcher._details = lambda c: calls.append((c.ctypes.data, c.shape)) or det(c)
s = sys.argv
still = watcher.TableWatcher._still_there; asked = []
def st(self, card): asked.append((self._frame is not None and id(self._frame), id(card))); return still(self, card)
watcher.TableWatcher._still_there = st
per = []
process = asliv.mc.TableWatcher.process
def p(self, f, t, *a):
    n = len(calls), len(asked); out = process(self, f, t, *a); new = calls[n[0]:]
    if len(asked) > n[1]: per.append((round(t, 2), len(asked) - n[1], len(new), len(set(new))))
    return out
asliv.mc.TableWatcher.process = p
asliv.play(int(s[1]), int(s[2]), tuple(map(int, s[3].split("x"))), int(s[4]), float(s[5]), s[6])
print(len(asked), "asked,", len(calls), "details,", len(set(calls)), "different corners; most in one picture:", sorted(per, key=lambda p: -p[1])[:5])
