"""In how many of the pictures with something new are cards on their side looked for? share_turned.py SEED SEATS PRACTICE(1/0) WIDTH"""
import sys
sys.path.insert(0, sys.argv[5] if len(sys.argv) > 5 else "/home/user/blackjack-15c")
from tests.vision import test_sheets as ts
from blackjack_coach.vision import recogniser as rm
from blackjack_coach.vision.ranks import built_in
search, noted = rm.find_corners, []
def noting(part, *more):
    noted[-1].append(part.shape[0] * part.shape[1]); return search(part, *more)
rm.find_corners = noting
reader, lying, seen = None, 0, 0
for zones, t, frame in ts.moments_of(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4]), step=0.07):
    reader = reader or rm.Recogniser(zones, built_in()); noted.append([])
    now = reader.observe(frame, t).cards; lying += sum(c.turned for c in now); seen += len(now)
new = [e for e in noted if e]
print(sys.argv[1:5], len(noted), "pictures,", len(new), "with something new, turned in", sum(len(e) > 1 for e in new), f"= {sum(len(e) > 1 for e in new) / len(new):.2f}; pixels upright {sum(e[0] for e in new) / len(new) / 1000:.0f}k, turned {sum(sum(e[1:]) for e in new) / len(new) / 1000:.0f}k per such picture; lying cards {lying} of {seen}")
