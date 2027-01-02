"""How often is a table taken to have changed its print when nothing happens to it? other_print.py FIRST COUNT"""
import sys
import cv2
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import memory as mem
from blackjack_coach.vision.mock.play import workers

def one(seed):
    cv2.setNumThreads(1)
    calls = []
    usual = mem.TableMemory._is_changed
    def spy(self, known, table, grey, hidden):
        before = known.enough, round(known.details.compare(grey, hidden).share, 2), round(known.coloured(table, hidden), 2), known.details.compare(grey, hidden).parts
        changed = usual(self, known, table, grey, hidden)
        calls.append((round(game._pictures / m.FPS, 2), changed, self._print is None, self._dark, *before))
        return changed
    mem.TableMemory._is_changed = spy
    try:
        game = m._Game(m.Table(seed, "moved", 3, seed % 3 != 1), calm=True)
        game.play()
    finally:
        mem.TableMemory._is_changed = usual
    return seed, game.is_right(), calls

if __name__ == "__main__":
    with workers(4) as pool:
        for seed, right, calls in pool.imap(one, range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2]))):
            if calls or not right:
                print(seed, "right" if right else "WRONG", len(calls), calls[:6], flush=True)
    print("done")
