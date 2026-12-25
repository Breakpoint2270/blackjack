"""The app's eyes: takes pictures of the simulator's window and says which cards are dealt.

* ``ScreenGrabber`` takes a picture of a region of the screen.
* ``TableWatcher`` gets these pictures one after the other and reports cards, rounds and shuffles. It also remembers
  what the table looks like, and so can tell when it is out of sight or its window has been moved.
* ``load_rank_model`` gives the recogniser for the ranks; ``train`` teaches it from corrections.

``mock`` holds a make-believe blackjack table for testing all this. It needs Qt and is not used by the app.
"""

from .capture import NotOnScreen, ScreenGrabber
from .ranks import load_rank_model
from .watcher import TableWatcher

__all__ = ["NotOnScreen", "ScreenGrabber", "TableWatcher", "load_rank_model"]
