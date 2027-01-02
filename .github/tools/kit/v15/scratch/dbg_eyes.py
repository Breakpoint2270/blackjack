import sys, os
sys.path.insert(0, os.getcwd())
import blackjack_coach.app.eyes as E
old_follow = E._MovingTable.follow
def follow(self, taken):
    r = old_follow(self, taken)
    print(f"{taken.t % 1000:.2f} {taken.region} lost={self.lost} unseen={self._unseen} missing={self._missing and round(self._missing % 1000, 2)} other_print={self._other_print} -> {None if r is None else r.region}", file=sys.stderr)
    return r
E._MovingTable.follow = follow
old_trouble = E._Watch._trouble
def trouble(self, where, text):
    if text: print("trouble", where, text[:30], file=sys.stderr)
    return old_trouble(self, where, text)
E._Watch._trouble = trouble
import pytest
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "tests/app/test_eyes.py", "-k", "known_table_with_a_new_look", "-s"]))
