"""What does the app know about the look of this table, and why does it not find it?"""
import sys
import cv2, numpy as np
from blackjack_coach.app import eyes
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import memory as mem
cv2.setNumThreads(1)
game = m._Game(m.Table(4800070, "moved", 3, False))
game.watch._say_to = game._hear
find = mem.TableMemory.find
n = 0
def finding(self, picture, size, covered=()):
    global n
    out = find(self, picture, size, covered)
    n += 1
    t = game._pictures / m.FPS
    if t > 15:
        d = self._print.details
        print(f"{t:.2f} find -> {out} picture {picture.shape} parts {d.parts} details {len(d.y)} per part {np.bincount(d.part, minlength=24)} cards {len(self._cards)} enough {self._print.enough}")
        if n and t > 16.5:
            cv2.imwrite("/tmp/work/v15/window/known70.png", np.where(self._print.known[:, :, None], self._print.table, 255))
            raise SystemExit
    return out
mem.TableMemory.find = finding
game.play()
