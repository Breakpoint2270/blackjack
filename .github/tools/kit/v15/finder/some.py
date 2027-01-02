"""These games: some.py KIND SEED..."""
import sys, time
from blackjack_coach.verify.moved_window import Table, play, report
from blackjack_coach.vision.mock.play import workers

if __name__ == "__main__":
    kind, seeds = sys.argv[1], list(map(int, sys.argv[2:]))
    first = seeds[0] - seeds[0] % 1000
    tables = [Table(seed, kind, 3, animated=(seed - first) % 3 != 1) for seed in seeds]
    began, results = time.time(), []
    with workers(4) as pool:
        for r in pool.imap(play, tables):
            results.append(r)
            print("  " if r.right and not r.wrong else "!!", r.table.seed, "dealt", r.dealt, "counted", r.counted, "right" if r.right else "WRONG", "compared", r.compared, "wrong", r.wrong, "happened", r.happened, "questions", r.questions, "chosen", r.chosen, "waited", round(max(r.waited, default=0), 1), flush=True)
    report(results)
    print(f"{time.time() - began:.0f} s")
