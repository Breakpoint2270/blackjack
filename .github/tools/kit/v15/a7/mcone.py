"""mcone.py SEED KIND_INDEX TRAINERS(1/0)...: single tables of the moving-cards check, and what went wrong there."""
import sys
from blackjack_coach.verify.moving_cards import *
from blackjack_coach.vision.mock.play import workers
if __name__ == "__main__":
    a = sys.argv[1:]
    tables = [Table(int(a[n]), KINDS[int(a[n + 1])], 4, a[n + 2] == "1") for n in range(0, len(a), 3)]
    with workers(min(4, len(tables))) as pool:
        for r in pool.imap(play, tables):
            print(r.table.seed, r.table.kind.name, "trainer" if r.table.trainers else "random", "dealt", r.dealt, "missed", r.missed, "too many", r.too_many, "questions", r.questions, *r.wrong[:4], flush=True)
