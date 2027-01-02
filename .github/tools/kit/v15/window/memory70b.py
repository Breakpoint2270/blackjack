import sys
import cv2, numpy as np
from blackjack_coach.app import eyes
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import memory as mem
cv2.setNumThreads(1)
game = m._Game(m.Table(4800070, "moved", 3, False))
game.watch._say_to = game._hear
find = mem.TableMemory.find
def finding(self, picture, size, covered=()):
    out = find(self, picture, size, covered)
    t = game._pictures / m.FPS
    if t > 16.3:
        known = self._print
        here, there = game.watch.region, game.desktop.table
        corner = (here.x - here.w, here.y - here.h)
        true = (there.x - corner[0], there.y - corner[1])
        grey, hidden = mem._grey(picture), mem._mask(picture, covered)
        was = (here.w, here.h)
        print("true place", true, "was", was)
        for name, place in (("true", true), ("was", was)):
            c = known.details.compare(grey, hidden, *place)
            print(name, "parts", c.parts, "share", round(c.share, 3))
            for part in (5, 18):
                for kind, label in ((c.upright, "upright"), (~c.upright, "level")):
                    k = kind & (c.part == part)
                    print("   part", part, label, k.sum(), "fits", round(float(c.same[k].mean()), 3) if k.any() else None)
        places = list(self._search(known, grey, hidden))
        print("places", places[:8])
        for place in places[:8]:
            print("   ", place, self._is_there(known, picture, grey, hidden, place, was))
        ys, xs = known.details.y, known.details.x
        show = known.table.copy()
        show[~known.known] = 255
        show[ys, xs] = (0, 0, 255)
        cv2.imwrite("/tmp/work/v15/window/known70.png", show)
        raise SystemExit
    return out
mem.TableMemory.find = finding
game.play()
