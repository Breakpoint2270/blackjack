import sys
sys.path.insert(0, "/home/user/blackjack-15")
from tests.vision.test_printed import Game
game = Game(); game.learn()
print(game.show(("10h", "6s"), "16"))
cards = ("10h", "6s")
def part(text, seconds):
    for _ in range(round(seconds / 0.1)):
        out = game.go_on(cards, text, 0.1)
        look = game.totals._looks.get(game.cards)
        print(f"{game.t:5.1f} print {text!r:5} look.t {look.t:5.1f} n {len(look.numbers)} total {look.total!r} since {look.since:.1f} until {look.until:.1f} before {look.before} {out}")
part("26", 1.0); part("", 0.2); part("16", 1.5)
