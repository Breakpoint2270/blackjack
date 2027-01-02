"""Like trace.py, but the game goes on for some seconds after its end: longer.py SEED KIND ANIMATED SECONDS [FROM]"""
import sys
import cv2
from blackjack_coach.app import eyes
from blackjack_coach.verify import moved_window as m
cv2.setNumThreads(1)
seed, kind, animated, seconds = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", float(sys.argv[4])
begin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
game = m._Game(m.Table(seed, kind, 3, animated))
take = game.take
def taking(timeout):
    rest = m.AT_REST
    finished = game._is_finished
    game._is_finished = lambda: finished() and game._rest > seconds
    out = take(timeout)
    game._is_finished = finished
    return out
game.take = taking
hear = game._hear
def show(watch, name, value):
    t = game._pictures / m.FPS
    hear(watch, name, value)
    if t < begin: return
    if name == "saw":
        what = [(type(e).__name__, getattr(e, "card_id", ""), getattr(e, "label", ""), str(getattr(e, "zone", ""))) for e in value.events]
        print(f"{t:6.2f} {'FIRST' if value.first_look else 'saw'} {what} seen {game.session.cards_seen} dealt {len(game.dealt)}", flush=True)
    else:
        print(f"{t:6.2f} {name}: {value}  (is at {game.desktop.table})", flush=True)
game._hear = show
game.watch._say_to = show
game.play()
