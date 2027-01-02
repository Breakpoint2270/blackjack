"""What does the memory know at each change of the zoom? why_in_place.py SEED ANIMATED"""
import sys
import cv2
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import memory as mem

cv2.setNumThreads(1)
game = m._Game(m.Table(int(sys.argv[1]), "zoomed", 3, sys.argv[2] == "1"))
take, state, until = game.take, {"zoom": 1.0, "n": 0}, float(sys.argv[3])

def spy(timeout):
    taken = take(timeout)
    if taken is not None and game.desktop.zoom != state["zoom"]:
        state["zoom"], state["n"] = game.desktop.zoom, 0
    if taken is not None and state["n"] in (0, 1, 2, 3) and not taken.screens and taken.region == game.watch.region:
        memory = game.watch._table._memory
        known = memory._print
        if known is not None and known.table.shape == taken.picture.shape:
            grey, hidden = mem._grey(taken.picture), mem._mask(taken.picture, ())
            c = known.details.compare(grey, hidden)
            cards = [round(card.compare(grey, hidden).share, 2) for card in memory._cards]
            print(f"{taken.t:6.2f} zoom {game.desktop.zoom} region {taken.region.w}x{taken.region.h} enough {known.enough} parts {known.details.parts} details {len(known.details.y)} share {c.share:.2f} least {memory._least:.2f} there {c.parts} cards {cards} coloured {known.coloured(taken.picture, hidden):.2f} in place {memory.in_place(taken.picture, ())}", flush=True)
    state["n"] += 1
    if taken is not None and taken.t > until:
        game.watch._over.set(); game._is_over = True
        return None
    return taken

game.take = spy
game.play()
cv2.imwrite(f"/tmp/work/v15/shots/table_{sys.argv[1]}.png", game._table_now)
