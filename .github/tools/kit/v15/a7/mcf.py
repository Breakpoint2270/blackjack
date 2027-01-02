"""Some tables of the check with moving cards at normal speed. mcf.py FIRST COUNT TRAINERS(1/0) KIND_INDEX PROCESSES"""
import sys
sys.path.insert(0, "/tmp/work/v15/a7"); import fonts
from multiprocessing import get_context
from blackjack_coach.verify import moving_cards as mc
def one(job): return mc.play(mc.Table(job[0], mc.KINDS[job[1]], 4, job[2]))
if __name__ == "__main__":
    first, count, trainers, kind, processes = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4]), int(sys.argv[5])
    with get_context("fork").Pool(processes, maxtasksperchild=1) as pool:
        total = [0, 0, 0, 0]
        for r in pool.imap(one, [(first + n, kind, trainers) for n in range(count)]):
            total = [a + b for a, b in zip(total, (r.dealt, r.missed, r.too_many, len(r.wrong)))]
            print(r.table.seed, "dealt", r.dealt, "missed", r.missed, "too many", r.too_many, "questions", r.questions, "wrong", str(r.wrong)[:150], flush=True)
        print("total dealt, missed, too many, wrong", total)
