"""The notes of one set of evaluate. phantoms.py FIRST COUNT"""
import sys
from functools import partial
from multiprocessing import Pool
from blackjack_coach.vision import evaluate as ev
if __name__ == "__main__":
    name, share, special = ev._SETS[int(sys.argv[3])]
    with Pool(4) as pool:
        for tally in pool.imap(partial(ev.examine, moments=4, **special), range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])), chunksize=4):
            for note in tally.notes: print(note, flush=True)
