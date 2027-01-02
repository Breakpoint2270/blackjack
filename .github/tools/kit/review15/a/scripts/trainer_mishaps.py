"""What verify.moved_window lets happen, at a table like the one that is really played at, and compared is not only the count
and the place but also whose cards the panel shows and on which hand.

python trainer_mishaps.py FIRST_SEED NUMBER KIND[,KIND...]|all [-v] [--split] [--rounds N] [--small]
"""
import sys
sys.path.insert(0, "/tmp/work/review15/a/scripts")
import table as T
import mishaps
from blackjack_coach.verify import moved_window as mw

args = sys.argv[1:]
first, number = int(args[0]), int(args[1])
known = {k: v for k, v in mw.MISHAPS.items() if k != "mine"}


def resized(desktop, rng):
    """The window is made smaller or larger by its corner, with the page growing and shrinking along, in steps of a picture."""
    old, new = desktop.zoom, rng.choice((0.7, 0.8, 0.9, 1.15, 1.3))
    for share in mw._steps(rng.uniform(0.6, 2.0)):
        desktop.zoom_to(old + share * (new - old))
        yield


extra = {"resized": mw._Kind(resized, zooms=True) if "zooms" in mw._Kind.__dataclass_fields__ else mw._Kind(resized)}
kinds = known | extra
chosen = list(kinds) if args[2] == "all" else args[2].split(",")
rounds = int(args[args.index("--rounds") + 1]) if "--rounds" in args else 3
good = total = 0
for n in range(number):
    for m, name in enumerate(chosen):
        kind = kinds[name]
        how = {f: getattr(kind, f) for f in kind.__dataclass_fields__ if f != "happens"}
        total += 1
        print(f"{name}: ", end="")
        game, ok = T.run(first + 100 * m + n, kind.happens, verbose="-v" in args, rounds=rounds, trainer=True, screen=(2560, 1440),
                         size=(1104, 588) if "--small" in args else (1512, 806), policy=T.splitting if "--split" in args else None, **how)
        good += ok
print(f"{good} of {total} tables right all the time")
