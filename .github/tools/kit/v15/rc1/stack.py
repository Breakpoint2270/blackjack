"""Which rule takes a card back?  stack.py SEED SEATS trainer|random ROUNDS   (environment as for wander.py)"""
import os, sys, traceback
sys.path.insert(0, "/tmp/work/v15/rc1")
import wander
from blackjack_coach.vision import tracker
was = tracker.CardRetracted
def traced(*a, **k):
    print("   TAKEN BACK", a, [f"{f.name}:{f.lineno}" for f in traceback.extract_stack()[-5:-1]], flush=True)
    return was(*a, **k)
tracker.CardRetracted = traced
if __name__ == "__main__":
    seed, seats, kind, rounds = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    print(wander.one((seed, seats, kind == "trainer", rounds)))
