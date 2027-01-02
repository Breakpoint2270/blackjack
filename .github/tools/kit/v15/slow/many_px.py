"""many_px.py ANIMATED(1/0) LOOK PROCESSES SEED...: the games of many_hands.py with real pictures, the whole reader and the count."""
import math, os, random, sys, time
from collections import Counter
from multiprocessing import Pool
import cv2
cv2.setNumThreads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import many_hands as m
from blackjack_coach.verify import moving_cards as mc

def play(job):
    seed, animated, look = job
    rng = random.Random(f"many {seed}")
    ranks = rng.sample("A 2 3 4 5 6 7 8 9 10 J Q K".split(), 3)
    def stacked(self):
        m.PLAIN(self)
        mix = random.Random(f"shoe {seed}")
        for n, card in enumerate(self._shoe):
            if mix.random() < 0.6:
                self._shoe[n] = m.replace(card, label=mix.choice(ranks))
    m.g.Game._new_shoe = stacked
    seats = seed % 4
    size = (1512, 806) if look == "trainer" else (1100, 720)
    how = {} if look == "random" else {"look": m.themed_look(look, seed=seed, seats=seats)}
    rules = m.Rules(decks=6, double_after_split=True, max_split_hands=4)
    scene = m.mock_scene(seed, seats=seats, size=size, rules=rules, rounds=3, animated=animated, policy=m.splitting, decision_delay=0.6, **how)
    line = scene.timeline
    watcher = mc.TableWatcher(mc.Calibration(mc.Rect(0, 0, *scene.pixels), line.dealer_zone, line.player_zone), mc.VisionConfig())
    session = mc.GameSession(rules, manual=False)
    dealt, n, most, asked = {}, 0, 0, 0
    while line.finished_at is None or n / 15 < line.finished_at + 2.0:
        t = n / 15
        line.advance(t)
        cards = scene.cards_at(t)
        for card in cards:
            if card.flat and card.resting and card.number not in dealt:
                dealt[card.number] = mc.LABEL_TO_VALUE[card.label]
        most = max(most, len({c.hand for c in cards if str(c.zone) == "player"}))
        for e in watcher.process(scene.frame(t), t):
            asked += bool(getattr(e, "needs_confirmation", False))
            session.handle(e)
        n += 1
    want, got = Counter(dealt.values()), mc._counted(session, rules)
    return seed, most, len(dealt), dict(want - got), dict(got - want), asked

if __name__ == "__main__":
    animated, look, processes = sys.argv[1] == "1", sys.argv[2], int(sys.argv[3])
    seeds = [s for a in sys.argv[4:] for s in (range(int(a.split("-")[0]), int(a.split("-")[1])) if "-" in a else [int(a)])]
    begin, games, wrong, cards, missed, twice = time.time(), Counter(), Counter(), Counter(), Counter(), Counter()
    with Pool(processes) as pool:
        for seed, most, dealt, less, more, asked in pool.imap_unordered(play, [(s, animated, look) for s in seeds]):
            games[most] += 1; cards[most] += dealt; missed[most] += sum(less.values()); twice[most] += sum(more.values())
            if less or more or asked:
                wrong[most] += bool(less or more)
                print(seed, "hands", most, "cards", dealt, "missed", less, "too many", more, "asked", asked, flush=True)
    for most in sorted(games):
        print(f"most hands {most}: {games[most]} games, {cards[most]} cards, {wrong[most]} games wrong, {missed[most]} missed, {twice[most]} too many")
    print(f"{time.time() - begin:.0f} s")
