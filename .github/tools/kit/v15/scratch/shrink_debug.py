"""Which hands of the shrinking test go wrong for a seed, and when."""
import random, sys
import importlib
sys.path.insert(0, "/home/user/blackjack-15")
tt = importlib.import_module("tests.vision.test_tracker")
globals().update({k: v for k, v in vars(tt).items() if not k.startswith("__")})

def run(seed, verbose=True):
    rng = random.Random(seed)
    width, step = rng.choice([63, 84, 112]), rng.choice([0.25, 0.4, 1.1])
    smaller, moves = rng.choice([1.0, 1.0, 0.9, 0.8]), rng.choice([1, 3, 5])
    tracker, t = Tracker(VisionConfig()), 0.0
    if verbose:
        print("seed", seed, "width", width, "step", step, "smaller", smaller, "moves", moves)
    state = {"t": 0.0}
    def show(mine, dealers, size=1.0, pictures=1):
        for _ in range(pictures):
            state["t"] += 1 / 15
            cards = hand_of(mine, 400, size * width, size * width * step, Zone.PLAYER)
            cards += hand_of(dealers, 60, width, width * step, Zone.DEALER)
            events = tracker.update(FrameObservation(state["t"], tuple(cards)))
            if verbose:
                print(f"{state['t']:.2f} {size:.3f} mine={mine} dealer={dealers}", [(type(e).__name__, getattr(e, 'label', ''), getattr(e, 'card_id', '')) for e in events])
    for _ in range(4):
        cards = [rng.choice(FACE_LABELS) for _ in range(rng.randrange(4, 12))]
        mine, dealers, size = cards[:1], [], 1.0
        show(mine, dealers, pictures=6)
        dealers = cards[1:2]
        show(mine, dealers, pictures=6)
        enough = rng.randrange(3, len(cards) + 1)
        for label in cards[2:enough]:
            before, size = size, size * (smaller if len(mine) >= 3 else 1.0)
            for n in range(1, moves):
                show(mine, dealers, before + (size - before) * n / moves)
            mine = [*mine, label]
            show(mine, dealers, size, pictures=8)
        for label in cards[enough:]:
            dealers = [*dealers, label]
            show(mine, dealers, size, pictures=8)
        show([], [], pictures=12)

run(int(sys.argv[1]))
