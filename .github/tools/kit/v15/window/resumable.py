"""The checks of whole games, table by table, so that they can go on after a restart.

resumable.py window|moving FIRST PER_KIND PROCESSES FOLDER [--trainers|--others] [KIND ...]
"""
import contextlib, io, pathlib, pickle, sys, time
from blackjack_coach.vision.mock.play import workers
from blackjack_coach.verify import moved_window, moving_cards


def job(given):
    what, table, folder = given
    place = pathlib.Path(folder) / f"{table.seed}.pkl"
    if place.exists():
        return pickle.loads(place.read_bytes())
    result = (moved_window if what == "window" else moving_cards).play(table)
    place.write_bytes(pickle.dumps(result))
    return result


def tables_of(module, *argv):
    """The very tables that the check plays with these options."""
    got = []

    class Pool:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def imap(self, _, given):
            got.extend(given)
            return []

    real, module.workers = module.workers, lambda count: Pool()
    with contextlib.redirect_stdout(io.StringIO()):
        module.main(argv)
    module.workers = real
    return got


if __name__ == "__main__":
    what, first, per_kind, processes, folder, *rest = sys.argv[1:]
    whose = {"--trainers": True, "--others": False}.get(next((a for a in rest if a.startswith("--")), ""))
    only = [a for a in rest if not a.startswith("--")]
    pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
    module = moved_window if what == "window" else moving_cards
    tables = tables_of(module, "--tables", per_kind, "--seed", first)
    tables = [t for t in tables if (whose is None or t.trainers is whose) and (not only or (t.mishap if what == "window" else t.kind.name) in only)]
    bad = (lambda r: not r.right or r.wrong)
    t0, results = time.time(), []
    with workers(int(processes)) as pool:
        for result in pool.imap(job, [(what, table, folder) for table in tables]):
            results.append(result)
            if bad(result): print(f"  not right all the time: {str(result)[:600]}", flush=True)
    print("PASS" if module.report(results) else "FAIL", f"{time.time() - t0:.0f} s")
