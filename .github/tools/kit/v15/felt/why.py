import numpy as np, cv2
from tests.vision import test_memory as T
from blackjack_coach.vision import memory as M
from blackjack_coach.vision.memory import TableMemory
old = M._has_another_felt
def spy(known, table, visible, cards):
    got = old(known, table, visible, cards)
    if got:
        _, both, strange = M._compare(known, table, visible)
        size = table.shape[1::-1]
        elsewhere = cv2.resize((~strange).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        c = known.details.compare(M._grey(table), elsewhere, faint=True)
        print("another felt: strange", round(strange.sum() / both.sum(), 2), "both", both.sum(), "print share", round(c.share, 2), "of", len(c.same), "upright", c.upright.sum(), "cards", len(list(cards)))
        cv2.imwrite("/tmp/work/v15/felt/why.png", np.hstack([known.table, table]))
    return got
M._has_another_felt = spy
import inspect
f = T.test_a_window_that_is_dragged_over_the_table_is_not_followed
g = inspect.unwrap(f)
params = {m.args[0]: m.args[1] for m in f.pytestmark}
print({k: v for k, v in params.items()})
game = T.round_of(2_900_600)
for size in params["size"][2:]:
    for way in params["way"]:
        print(size, way)
        try: g(game, size, way)
        except AssertionError as e: print("fails")
