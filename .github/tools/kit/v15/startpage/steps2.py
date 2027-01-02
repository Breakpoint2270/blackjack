"""Where does the time of one picture go at the trainer's table in its real size?   python steps2.py SEED SEATS WIDTH"""
import sys, time
from collections import defaultdict
import cv2, numpy as np
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, Rect, Rules
from blackjack_coach.vision import TableWatcher
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene
import blackjack_coach.vision.watcher as W_, blackjack_coach.vision.recogniser as R, blackjack_coach.vision.symbols as S, blackjack_coach.vision.corners as C, blackjack_coach.vision.familiar as F, blackjack_coach.vision.memory as M, blackjack_coach.vision.reader as RD
seed, seats, W = (int(a) for a in sys.argv[1:4]); H = round(W * 806 / 1512); cv2.setNumThreads(1)
s = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=1, decision_delay=1.0)
line = s.timeline
w = TableWatcher(Calibration(Rect(0, 0, W, H), line.dealer_zone, line.player_zone), VisionConfig())
spent, calls, stack, where = defaultdict(float), defaultdict(int), [], ["upright"]
def wrap(owner, name, label, own=False):
    f = getattr(owner, name)
    def g(*a, **k):
        if label == "turned": where.append("turned")
        stack.append(0.0); b = time.perf_counter()
        try: return f(*a, **k)
        finally:
            d = time.perf_counter() - b; inner = stack.pop(); key = (where[-1], label); spent[key] += d - inner; calls[key] += 1
            if stack: stack[-1] += d
            if label == "turned": where.pop()
    setattr(owner, name, g)
wrap(W_.CardReader, "observe", "reader rest"); wrap(R.Recogniser, "observe", "recogniser rest"); wrap(W_.ShuffleSpotter, "look", "shuffles.look"); wrap(W_.Tracker, "update", "tracker.update"); wrap(W_.Totals, "look", "totals.look")
wrap(M.TableMemory, "remember", "memory.remember"); wrap(M.TableMemory, "laid_over", "memory.laid_over"); wrap(R.Recogniser, "_turned", "turned"); wrap(R.Recogniser, "_first_look", "first look rest"); wrap(R.Recogniser, "_shapes", "_shapes rest") if hasattr(R.Recogniser, "_shapes") else None; wrap(F, "_corners", "familiar._corners")
try:
    import blackjack_coach.vision.sheets as SH
    wrap(SH.Sheets, "show", "sheets.show"); wrap(SH.Finds, "on", "finds.on"); wrap(R.Recogniser, "_left_over", "left over"); wrap(SH.Sheets, "together", "sheets.together")
except (ImportError, AttributeError): pass
wrap(R.Recogniser, "_read", "read (network)"); wrap(R, "find_corners", "find_corners rest"); wrap(C, "symbols_on_paper", "symbols_on_paper"); wrap(C, "_corners_in", "_corners_in"); wrap(F.Familiar, "overlooked", "familiar.overlooked"); wrap(F.Familiar, "learn", "familiar.learn")
wrap(W_, "piece_of", "piece_of"); wrap(C, "on_white", "on_white"); wrap(R, "darkness_image", "darkness_image"); wrap(C, "_Canvas", "_Canvas") if False else None
t, last, k, total = 0.0, None, 0, 0.0
while line.finished_at is None or t <= line.finished_at:
    line.advance(t); frame = s.frame(t).copy()
    same = last is not None and np.array_equal(last, frame); last = frame
    if same: save = dict(spent), dict(calls)
    stack.append(0.0); a = time.perf_counter(); w.process(frame, t, ()); d = time.perf_counter() - a; inner = stack.pop()
    if same:
        spent.clear(); spent.update(save[0]); calls.clear(); calls.update(save[1])
    else: k += 1; total += d; spent["upright", "process rest"] += d - inner; calls["upright", "process rest"] += 1
    t += 1 / 15
print(k, "pictures, ms per picture:", round(total / k * 1000, 1))
for key, v in sorted(spent.items(), key=lambda x: -x[1])[:24]: print(f"{v / k * 1000:7.1f} ms  {calls[key] / k:6.1f} calls  {' '.join(key)}")
