"""Many games as the app watches them: asliv_many.py FIRST COUNT SEATS WxH ROUNDS FACTOR THEME PROCESSES"""
import sys, multiprocessing as mp
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
def one(job):
    import asliv
    seed, seats, size, rounds, factor, theme = job
    dealt, want, got, took = asliv.play(seed, seats, size, rounds, factor, theme)
    return job, len(dealt), dict(want - got), dict(got - want), [x[1] * 1000 for x in took], [x[2] for x in took]
if __name__ == "__main__":
    first, count, seats, size, rounds, factor, theme, processes = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), tuple(map(int, sys.argv[4].split("x"))), int(sys.argv[5]), float(sys.argv[6]), sys.argv[7], int(sys.argv[8])
    jobs = [(first + n, seats, size, rounds, factor, theme) for n in range(count)]
    total = [0, 0, 0]; times = []; longest = []
    with mp.get_context("spawn").Pool(processes) as pool:
        for job, cards, missed, many, took, lengths in pool.imap(one, jobs):
            total[0] += cards; total[1] += sum(missed.values()); total[2] += sum(many.values()); times += took; longest += lengths
            if missed or many: print(job[0], "missed", missed, "too many", many, flush=True)
    d, l = np.array(times), np.array(longest)
    print(f"seats {seats} {size} factor {factor} {theme}: {count} games, {total[0]} cards, {total[1]} missed, {total[2]} too many; median {np.median(d):.0f} ms, 90% {np.percentile(d, 90):.0f}, 99% {np.percentile(d, 99):.0f}, longest {d.max():.0f}; above 100 ms {100 * (d > 100).mean():.1f}%; by cards in the longest hand:", {int(k): (int(np.percentile(d[l == k], 50)), int(np.percentile(d[l == k], 90)), int((l == k).sum())) for k in sorted(set(l))})
