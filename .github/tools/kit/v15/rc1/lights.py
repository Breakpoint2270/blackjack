import os, sys
sys.path.insert(0, os.environ["TREE"])
from tests.vision.test_mock_trainer import *
seeds = [int(a) for a in sys.argv[1].split(",")]; 
for seed in seeds:
    for light in (1.0, 0.75, 0.51, 0.35):
        scene = scene_of(seed, g.basic_strategy, seats=3); cards_ = 0; bad = []
        for t in moments(scene, 60, step=1.7):
            frame, cards = scene.frame(t), scene.cards_at(t)
            seen = reader_of(scene).observe((frame * light + 0.5).astype(np.uint8), t).cards
            for card in cards:
                if card.resting and card.flat and card.clear > 0.8:
                    x, y, w, high = card.rank
                    cards_ += 1
                    near = [c for c in seen if abs(c.box.x - x) < 0.3 * high and abs(c.box.y - y) < 0.3 * high]
                    if [c.label for c in near] != [card.label]: bad.append((round(t, 1), card.label, card.zone, round(x), round(y), round(card.clear, 2), [(c.label, round(c.confidence, 2)) for c in near]))
                    elif not 0.85 < near[0].box.h / high < 1.2: bad.append((round(t, 1), card.label, card.zone, "height", near[0].box.h, round(high), round(card.clear, 2)))
        print(seed, light, "cards", cards_, "bad", len(bad), bad[:6])
