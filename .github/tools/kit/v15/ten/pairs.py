import sys; sys.path.insert(0, ".")
from tests.vision.test_detection import TRAINERS, Card, Felt
from blackjack_coach.vision import recogniser as rc
from blackjack_coach.interfaces import FACE_LABELS
from blackjack_coach.vision.symbols import darkness_image
from blackjack_coach.vision.corners import find_corners
def go(style, rank, share, known, h=110):
    Felt.known = known
    t = Felt(**style); r = t.art(h).face(Card(rank, "s")).rank
    t.card(rank + "s", 200, 400, h, shadow=.4); t.card(rank + "c", 200 + round(r.x() + share * r.width()), 400, h, shadow=.4)
    wr = rc._without_repeats
    def spy(finds):
        out = wr(finds)
        if len(out) < len(finds): print("    dropped", [(f.label, round(f.chance, 2), f.symbol.box, f.symbol.face) for f in finds if f not in out], "because of", [(f.label, round(f.chance, 2), f.symbol.box, f.symbol.face) for f in out])
        return out
    rc._without_repeats = spy
    print(rank, known, [(c.label, round(c.confidence, 2), c.box) for c in t.seen().cards])
    rc._without_repeats = wr
for rank in "2379": go({}, rank, .92, False)
go({"four_corners": True}, "5", .92, False)
go(TRAINERS, "9", .92, True)
