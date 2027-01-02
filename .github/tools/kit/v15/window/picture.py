"""The screen at one time of a game: picture.py SEED KIND ANIMATED SECONDS OUT"""
import sys
import cv2
from blackjack_coach.app import eyes
from blackjack_coach.verify import moved_window as m
cv2.setNumThreads(1)
seed, kind, animated, seconds, out = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", float(sys.argv[4]), sys.argv[5]
game = m._Game(m.Table(seed, kind, 3, animated))
game.watch._say_to = game._hear
take = game.take
class Done(Exception): pass
def taking(timeout):
    got = take(timeout)
    if game._pictures / m.FPS >= seconds:
        cv2.imwrite(out, game.desktop.picture(game._table_now, m.Rect(0, 0, *m.SCREEN)))
        raise Done
    return got
game.take = taking
try: game.play()
except Done: print("at", game.desktop.table, "app", game.watch.region)
