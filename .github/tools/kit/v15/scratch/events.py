"""All events of whole games, to compare two versions: events.py OUT.pkl PROCESSES JOB...   (TREE from the environment through PYTHONPATH)
JOB: SEED:SEATS:WxH:ROUNDS:FACTOR:THEME   FACTOR 0 = every picture, -3 = every third"""
import sys, pickle, multiprocessing as mp
sys.path.insert(0, "/tmp/work/v15/scratch")
def one(job):
    import asliv
    seed, seats, size, rounds, factor, theme = job.split(":")
    events = []
    process = asliv.mc.TableWatcher.process
    def noting(self, frame, t, *a):
        out = process(self, frame, t, *a); events.extend(f"{t:.3f} {e!r}" for e in out); return out
    asliv.mc.TableWatcher.process = noting
    try: dealt, want, got, took = asliv.play(int(seed), int(seats), tuple(map(int, size.split("x"))), int(rounds), float(factor), theme)
    finally: asliv.mc.TableWatcher.process = process
    return job, events, sorted((want - got).items()), sorted((got - want).items()), [x[1] * 1000 for x in took]
if __name__ == "__main__":
    out, processes, jobs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    with mp.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool: results = list(pool.imap(one, jobs))
    pickle.dump({j: (e, m, x, t) for j, e, m, x, t in results}, open(out, "wb"))
    import statistics as st
    for j, e, m, x, t in results: print(j, len(e), "events, missed", m, "too many", x, f"median {st.median(t):.0f} ms, mean {st.mean(t):.1f}, 90% {sorted(t)[int(.9 * len(t))]:.0f}")
