"""How long does the table rest with cards on it? rests.py SEED MISHAP ROUNDS ANIMATED TRAINERS"""
import sys
from blackjack_coach.verify import moved_window as mw
seed, mishap, rounds, animated, trainers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5] == "1"
game = mw._Game(mw.Table(seed, mishap, rounds, animated, trainers), calm=True)
rest, longest = 0.0, []
before = 0.0
while not game._is_finished():
    before = game._played
    game._play_on()
    if game._line.moved(before, game._played):
        cards = len(game._scene.cards_at(before))
        if rest > 0.5: longest.append((round(before, 1), round(rest, 1), cards))
        rest = 0.0
    else:
        rest += 1 / mw.FPS
print(longest)
