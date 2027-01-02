"""How often is the table found beside pages full of text? beside.py FINDER_FILE SCREEN_W SCREEN_H WIDTH... """
import importlib.util, random, sys, time
import cv2, numpy as np
from blackjack_coach.interfaces import Rect
from blackjack_coach.vision.memory import TableMemory
from blackjack_coach.vision.mock.looks import random_look, themed_look
from blackjack_coach.vision.mock.play import mock_scene
cv2.setNumThreads(1)
spec = importlib.util.spec_from_file_location("blackjack_coach.vision.finder_x", sys.argv[1]); mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
W, H = int(sys.argv[2]), int(sys.argv[3]); widths = [int(w) for w in sys.argv[4:]]
def page(seed):
    rng = random.Random(seed); out = np.full((H, W, 3), 250, np.uint8)
    for column in range(0, W, 620):
        for y in range(20, H, 22):
            if rng.random() < 0.9:
                cv2.putText(out, "".join(rng.choice("abcdefghijklmnopqrstuvwxyz     ") for _ in range(60)), (column + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    return out
text = page(1)
for wide in widths:
    line = []
    for n in range(12):
        trainer = n % 2 == 0
        size = (1512, 806) if trainer else (1280, 800)
        look = themed_look("trainer", seed=n, seats=1) if trainer else random_look(n, seats=1)
        times = wide / size[0]
        scene = mock_scene(n, look=look, seats=1, size=size, rounds=3, times=times)
        scene.timeline.advance(5)
        known = scene.frame(5.0).copy()
        memory = TableMemory(); memory.remember(known, 5.0, [Rect(*map(round, c.face)) for c in scene.cards_at(5.0)])
        scene.timeline.advance(9)
        now = scene.frame(9.0)
        zoom = random.Random(n).choice([1.0, 0.8, 1.25])
        now = cv2.resize(now, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR)
        h, w = now.shape[:2]
        if h > H or w > W: line.append("-"); continue
        screen = text.copy(); rng = random.Random(n); x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        screen[y:y + h, x:x + w] = now
        finder = mod.TableFinder(memory.look)
        s = time.perf_counter(); got = finder.find(screen); took = time.perf_counter() - s
        right = got is not None and abs(got.x - x) < 4 and abs(got.y - y) < 4 and abs(got.w - w) < 6
        line.append(("T" if trainer else "r") + ("+" if right else "0" if got is None else "WRONG") + ("" if finder.can_be_found else "(no print)"))
    print(wide, *line, f"last {took:.1f} s", flush=True)
