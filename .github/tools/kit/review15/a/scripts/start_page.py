"""The user chooses the table while the simulator still shows its start page (a dialog on the darkened table, say), and then plays.
The app's own threads look at a made-up screen, in real time.

python start_page.py KIND SEED [--seats N] [--page S] [--rounds N]      KIND: nothing, dialog, dark, picture, betting
"""
import sys, time
from collections import Counter
import numpy as np, cv2
from PySide6.QtCore import QCoreApplication, QTimer
from blackjack_coach.app.eyes import Eyes
from blackjack_coach.config import VisionConfig
from blackjack_coach.interfaces import Calibration, CardRetracted, CardSeen, LABEL_TO_VALUE, NewRound, Rect, Rules
from blackjack_coach.vision.mock.looks import themed_look
from blackjack_coach.vision.mock.play import mock_scene

args = sys.argv[1:]
def option(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default
what, seed = args[0], int(args[1])
seats, page, rounds = option("--seats", 1), option("--page", 7.0), option("--rounds", 2)
W, H = 1104, 588
scene = mock_scene(seed, look=themed_look("trainer", seed=seed, seats=seats), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=rounds, decision_delay=1.0)
line = scene.timeline
cv2.setNumThreads(1)

def covered(frame):
    out = frame.copy()
    if what in ("dialog", "dark"):
        out = (out * 0.45).astype(np.uint8)
    if what in ("dialog", "picture"):
        x, y, w, h = (round(v) for v in ((0.28 * W, 0.2 * H, 0.44 * W, 0.6 * H) if what == "dialog" else (0, 0, W, 0.55 * H)))
        out[y:y + h, x:x + w] = (245, 245, 245) if what == "dialog" else (40, 30, 120)
        for n, text in enumerate(("Welcome to Blackjack!", "6 decks, blackjack pays 3 to 2", "Dealer stands on soft 17", "START GAME")):
            cv2.putText(out, text, (x + 30, y + 50 + 60 * n), 0, 0.9, (30, 30, 30) if what == "dialog" else (240, 240, 240), 2, cv2.LINE_AA)
    if what == "betting":  # chips and a hint where the cards will lie
        for n, colour in enumerate(((40, 40, 200), (40, 160, 40), (30, 30, 30), (160, 60, 140))):
            c = round(W * (0.36 + 0.09 * n)), round(0.72 * H)
            cv2.circle(out, c, 34, colour, -1, cv2.LINE_AA); cv2.circle(out, c, 34, (240, 240, 240), 4, cv2.LINE_AA)
            cv2.putText(out, str((5, 25, 100, 500)[n]), (c[0] - 20, c[1] + 8), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "Place your bet and press DEAL", (round(0.27 * W), round(0.45 * H)), 0, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out

begin = time.monotonic()
now = lambda: time.monotonic() - begin

class Camera:
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def screens(self): return [Rect(0, 0, 1600, 900)]
    def grab(self, region):
        t = now()
        played = max(0.0, t - page)
        line.advance(played)
        table = scene.frame(played)
        if t < page:
            table = covered(table)
        screen = np.full((900, 1600, 3), 60, np.uint8)
        screen[150:150 + H, 200:200 + W] = table
        out = np.zeros((region.h, region.w, 3), np.uint8)
        x, y = max(0, region.x), max(0, region.y); r, b = min(1600, region.right), min(900, region.bottom)
        out[y - region.y:b - region.y, x - region.x:r - region.x] = screen[y:b, x:r]
        return out

seen = {}
def saw(sighting):
    told = []
    for e in sighting.events:
        if isinstance(e, CardSeen):
            seen[e.card_id, len([1 for k in seen if k[0] == e.card_id])] = e.label
            told.append(f"{e.label} {e.zone.value}")
        elif isinstance(e, CardRetracted):
            told.append("taken back")
            for k in [k for k in seen if k[0] == e.card_id][-1:]:
                del seen[k]
        elif isinstance(e, NewRound):
            told.append("new round")
    if told:
        print(f"{now():5.1f} s {'FIRST LOOK ' if sighting.first_look else ''}{told}", flush=True)
app = QCoreApplication.instance() or QCoreApplication([])
eyes = Eyes(camera=Camera)
eyes.saw.connect(saw)
eyes.trouble.connect(lambda text: print(f"{now():5.1f} s the app says {text!r}", flush=True))
known = None
if "--yesterday" in args:  # the app was started with the table.png of a day when the table had other colours
    sys.path.insert(0, "/tmp/work/review15/a/scripts")
    kind = args[args.index("--yesterday") + 1]
    import theme
    from blackjack_coach.vision.memory import TableMemory
    plain = themed_look("trainer", seed=seed, seats=seats)
    change = theme.KINDS.get(kind)
    if change is None:
        before = scene.frame(0.0).copy()
    elif getattr(change, "of_the_picture", False):
        before = change(scene.frame(0.0).copy())
    else:
        before = mock_scene(seed, look=change(plain), seats=seats, size=(W, H), rules=Rules(decks=6), rounds=rounds).frame(0.0).copy()
    learned = TableMemory()
    for n in range(45):
        learned.in_place(before); learned.remember(before, n / 15)
    known = learned.look
begin = time.monotonic()
eyes.start(Calibration(Rect(200, 150, W, H), line.dealer_zone, line.player_zone), VisionConfig(), just_chosen=known is None, look=known)
dealt = {}
def check():
    t = now() - page
    for c in scene.cards_at(max(0.0, t)):
        if c.resting and c.flat and c.label:
            dealt[c.number] = c.label
    if line.finished_at is not None and t > line.finished_at + 2.0 or now() > 110:
        app.quit()
tick = QTimer(); tick.timeout.connect(check); tick.start(100)
print(f"the page {what!r} goes away after {page:.0f} s")
app.exec()
eyes.stop(wait=3)
value = lambda labels: Counter(LABEL_TO_VALUE[x] for x in labels)
there, counted = value(dealt.values()), value(seen.values())
print(f"{what} {seed}: dealt {sum(there.values())}, counted {sum(counted.values())}, missing {dict(there - counted)}, too many {dict(counted - there)}")
