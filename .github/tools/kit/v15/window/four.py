"""The tables of the 1.4 check that were wrong, played again with the code of this tree."""
import sys, time
from blackjack_coach.verify.moved_window import Table, play
from blackjack_coach.vision.mock.play import workers
TABLES = [
    Table(4800009, "the simulator started later", 3, True),
    Table(4800028, "another window over it at first", 3, True),
    Table(4800070, "moved", 3, False),
    Table(4800088, "another window over it at first", 3, True),
]
if __name__ == "__main__":
    t = time.time()
    with workers(int(sys.argv[1])) as pool:
        for r in pool.imap(play, TABLES):
            print("right" if r.right and not r.wrong else "WRONG", r, f"{time.time() - t:.0f} s", flush=True)
