"""Which network reads the ranks, and where it is kept.

Next to the 13 ranks there is the class "junk" for everything else that lies in the corner of a card or looks
as if it did. A network retrained with the user's corrections takes the place of the one that comes with the
app.
"""

from __future__ import annotations

import logging
import re
from functools import cache
from pathlib import Path

from .. import paths
from ..interfaces import FACE_LABELS
from . import network
from .network import Network
from .patches import PATCH_HEIGHT, PATCH_WIDTH

log = logging.getLogger(__name__)

JUNK = "junk"
LABELS: tuple[str, ...] = (*FACE_LABELS, JUNK)
SIZE = (PATCH_HEIGHT, PATCH_WIDTH)

BUILT_IN = Path(__file__).with_name("data") / "rank_model.npz"
#: Models retrained with the user's corrections, in ``paths.models_dir()``. The highest number is the newest.
_RETRAINED = re.compile(r"ranks-(\d+)\.npz")
_KIND = "blackjack-coach ranks 1"


def save(model: Network, path: Path) -> None:
    """Write a model as plain numbers."""
    network.save(model, path, _KIND)


def load(path: Path) -> Network:
    """Read a model. Raises ValueError if the file holds something else."""
    return network.load(path, _KIND, LABELS, SIZE)


def load_rank_model(
    path: Path | None = None, *, damaged: list[Path] | None = None, held: list[Path] | None = None
) -> Network:
    """The model in ``path``, or else the newest one retrained on this computer, or else the built-in one.

    Retrained ones that cannot be used are added to ``damaged``, or to ``held`` if another program holds them.
    """
    if path is not None:
        return load(Path(path))
    found = [
        (int(name[1]), p) for p in paths.models_dir().iterdir() if (name := _RETRAINED.fullmatch(p.name))
    ]
    for _, retrained in sorted(found, reverse=True):
        try:
            return load(retrained)
        except (ValueError, PermissionError) as error:  # such a file must not stop the app
            log.warning("Ignoring a retrained recogniser: %s", error)
            those = held if isinstance(error, PermissionError) else damaged
            if those is not None:
                those.append(retrained)
    return built_in()


@cache
def built_in() -> Network:
    """The model that comes with the app."""
    return load(BUILT_IN)
