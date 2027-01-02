import sys, cv2
from blackjack_coach.verify.moving_cards import *
from blackjack_coach.vision.mock.play import workers
if __name__ == "__main__":
    first, count, trainers, processes = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4])
    tables = [Table(first + n, KINDS[n % len(KINDS)], 4, trainers) for n in range(count)]
    with workers(processes) as pool:
        for r in pool.imap(play, tables):
            print(r.table.seed, r.table.kind.name, "dealt", r.dealt, "missed", r.missed, "too many", r.too_many, "questions", r.questions, "compared", r.compared, *r.wrong[:4], flush=True)
