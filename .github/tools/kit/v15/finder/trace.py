"""One game, step by step: trace.py SEED KIND ANIMATED"""
import sys
import cv2
from blackjack_coach.app import eyes
from blackjack_coach.verify import moved_window as m

cv2.setNumThreads(1)
seed, kind, animated = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
game = m._Game(m.Table(seed, kind, 3, animated))
hear, compare = game._hear, game._compare

def show(watch, name, value):
    t = game._pictures / m.FPS
    if name == "saw":
        what = [(type(e).__name__, getattr(e, "card_id", ""), getattr(e, "label", ""), str(getattr(e, "zone", ""))[5:]) for e in value.events]
        before = game.session.cards_seen
        hear(watch, name, value)
        print(f"{t:6.2f} {'FIRST' if value.first_look else 'saw'} {what} seen {before}->{game.session.cards_seen} dealt {len(game.dealt)}", flush=True)
    else:
        hear(watch, name, value)
        print(f"{t:6.2f} {name}: {value}  (is at {game.desktop.table}, zoom {game.desktop.zoom})", flush=True)

def comparing():
    wrong = game.wrong
    compare()
    print(f"{game._pictures / m.FPS:6.2f} compared: {'WRONG' if game.wrong > wrong else 'right'} dealt {len(game.dealt)} {game.dealt[-8:]} seen {game.session.cards_seen}; app {game.watch.region} true {game.desktop.table}", flush=True)

game._hear, game._compare = show, comparing
game.watch._say_to = show
play_on = game._play_on
def deal():
    n = len(game.dealt)
    play_on()
    if len(game.dealt) > n:
        print(f"{game._pictures / m.FPS:6.2f}   dealt {game.dealt[n:]} (game {game._played:.2f})", flush=True)
game._play_on = deal
game.play()
print(m.play.__name__, len(game.dealt), game.session.cards_seen, game.is_right(), game.waited)
