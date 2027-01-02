"""What is known about the table at these times: known.py SEED KIND ANIMATED OUTPREFIX T1 T2 ..."""
import sys
import cv2, numpy as np
from blackjack_coach.verify import moved_window as m
from blackjack_coach.vision import memory as mem
cv2.setNumThreads(1)
seed, kind, animated, prefix = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
times = sorted(float(a) for a in sys.argv[5:])
game = m._Game(m.Table(seed, kind, 3, animated))
take = game.take
class Done(Exception): pass
def taking(timeout):
    now = game._pictures / m.FPS
    while times and now >= times[0] - 1e-6:
        t = times.pop(0)
        memory = game.watch._table._memory
        w = next((w for w in game._watchers if w.table is memory), game._watchers[-1])
        known = w.table._print
        frame = w._frame
        print(f"{t:.2f} watchers {len(game._watchers)} known {known is not None} cards {[(c[0], c[1]) for c in w.known_cards]}")
        if known is not None and frame is not None and known.table.shape == frame.shape:
            look = np.where(known.known[:, :, None], known.table, (255, 0, 255)).astype(np.uint8)
            over = w.table.laid_over(frame)
            colours, both, strange = mem._compare(known, frame, np.ones(frame.shape[:2], bool))
            shown = frame.copy()
            for card in w._tracker.hidden_cards:
                e = __import__("blackjack_coach.vision.watcher", fromlist=["_extent"])._extent(card)
                print("   hidden", card.label, e, "over", over(e), "still there", w._still_there(card))
                cv2.rectangle(shown, (e.x, e.y), (e.right, e.bottom), (0, 0, 255), 2)
            cv2.imwrite(f"{prefix}_{t:.2f}.png", np.hstack([look, shown]))
    if not times: raise Done
    return take(timeout)
game.take = taking
try: game.play()
except Done: pass
