"""Whole games with a mishap: games.py FIRST COUNT KIND..."""
import sys, time
from blackjack_coach.verify.moved_window import Table, play, report, MISHAPS
from blackjack_coach.vision.mock.play import workers

if __name__ == "__main__":
    first, count, kinds = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:] or list(MISHAPS)
    tables = [Table(first + n, kind, 3, animated=n % 3 != 1) for kind in kinds for n in range(count)]
    began, results = time.time(), []
    with workers(4) as pool:
        for r in pool.imap(play, tables):
            results.append(r)
            if not r.right or r.wrong or r.chosen:
                print(" ", r, flush=True)
    report(results)
    print(f"{time.time() - began:.0f} s")
