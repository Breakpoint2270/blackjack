import sys; sys.path.insert(0, "/home/user/blackjack-15c")
from PySide6.QtWidgets import QApplication
app = QApplication([])
from tests.vision.test_watcher import *
show = Show()
show.show(Felt(), 1)
print(show.show(first_deal(), 1))
w, h = int(sys.argv[1]), int(sys.argv[2])
for n, x in enumerate(range(260, 300, 4)):
    e = show.show(first_deal().panel("Chat", x, 360, w, h), 0.07)
    hidden = show.watcher._tracker.hidden_cards
    is_over = show.watcher.table.laid_over(first_deal().panel("Chat", x, 360, w, h).picture(), (), [c.face for c in show.watcher.last_observation.cards])
    print(n, x, e, len(show.watcher.places), [(c.label, c.zone.value, c.box) for c in show.watcher.last_observation.cards], [(c.label, show.watcher._still_there(c), c.face, is_over(c.face)) for c in hidden])
