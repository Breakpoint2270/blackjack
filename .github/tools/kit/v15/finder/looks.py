"""On how many tables is the look not known after a round? looks.py FIRST COUNT"""
import sys
import cv2
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision.mock.play import workers

def one(seed):
    cv2.setNumThreads(1)
    table = m.Table(seed, "somewhere else on another day", 2, seed % 3 != 1)
    game = m._Game(table, calm=True)
    game.play()
    look = game.watch.look
    memory = game.watch._table._memory
    known = memory._print
    finder = None if look is None else m.TableLook.from_png(look.as_png())
    from blackjack_coach.vision.finder import TableFinder
    return seed, look is not None, game.watch._table._certain, None if known is None else known.details.parts, finder is not None and TableFinder(finder).can_be_found, len(game.dealt), game.session.cards_seen

if __name__ == "__main__":
    with workers(4) as pool:
        for r in pool.imap(one, range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2]))):
            if not (r[1] and r[4]):
                print(r, flush=True)
    print("done")
