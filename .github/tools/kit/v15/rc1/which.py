import sys; sys.path.insert(0, "/tmp/work/v15/window")
from resumable import tables_of
from blackjack_coach.verify import moved_window
want = set(map(int, sys.argv[3:]))
for t in tables_of(moved_window, "--tables", sys.argv[2], "--seed", sys.argv[1]):
    if t.seed in want: print(t)
