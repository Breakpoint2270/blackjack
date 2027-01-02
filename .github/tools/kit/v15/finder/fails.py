"""One game: every search of all screens that finds nothing although the table is there. fails.py SEED KIND ANIMATED"""
import sys
import cv2, numpy as np
from blackjack_coach.app import eyes
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import finder as f

cv2.setNumThreads(1)
seed, kind, animated = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
game = m._Game(m.Table(seed, kind, 3, animated))
find, init, n = f.TableFinder.find, f.TableFinder.__init__, [0]

def begun(self, look):
    self.look = look
    init(self, look)

def tell(self, screen, covered=()):
    shapes = []
    shape, right = self._shape, self._looks_right
    self._shape = lambda *a: shapes.append(shape(*a)) or shapes[-1]
    self._looks_right = lambda *a: shapes.append(right(*a)) or shapes[-1]
    found = find(self, screen, covered)
    self._shape, self._looks_right = shape, right
    there = game.desktop.table
    off = None if found is None else max(abs(found.x - there.x), abs(found.y - there.y), abs(found.w - there.w))
    print(f"{game._pictures / m.FPS:6.2f} look {self._wide}x{self._high} spots {len(self._spots)}, true {there} shown {game.desktop.shown}: found {found} off {off} steps {shapes}", flush=True)
    if game.desktop.shown and (found is None or off > 6):
        name = f"/tmp/work/v15/finder/fails/{seed}_{n[0]}"
        n[0] += 1
        cv2.imwrite(name + "_screen.png", screen)
        open(name + "_look.png", "wb").write(self.look.as_png())
        print("   saved", name)
    return found

f.TableFinder.find, f.TableFinder.__init__ = tell, begun
game.play()
print(seed, len(game.dealt), game.session.cards_seen, game.is_right(), "wrong", game.wrong, "of", game.compared, game.waited)
