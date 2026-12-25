"""The app's eyes: takes pictures of the simulator's window and says which cards are dealt.

* ``ScreenGrabber`` takes a picture of a region of the screen.
* ``TableWatcher`` gets these pictures one after the other and reports cards, rounds and shuffles.
* ``WindowFollower`` notices when the simulator's window is moved, and finds it again.
* ``load_rank_model`` gives the recogniser for the ranks; ``train`` teaches it from corrections.

``mock`` holds a make-believe blackjack table for testing all this. It needs Qt and is not used by the app.
"""

from .capture import NotOnScreen, ScreenGrabber
from .following import WindowFollower
from .ranks import load_rank_model
from .watcher import TableWatcher

__all__ = ["NotOnScreen", "ScreenGrabber", "TableWatcher", "WindowFollower", "load_rank_model"]
