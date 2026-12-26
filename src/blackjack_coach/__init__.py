"""Blackjack Coach: live advice for your own play-money blackjack simulator.

It watches, counts and advises. It never clicks, types or places bets.
"""

import os as _os
from contextlib import suppress as _suppress

__version__ = "1.0.2"

# Numba reads this once, when it is first imported. Setting it here means every process of the app
# (worker processes included) shares one cache in a folder that is always writable.
if "NUMBA_CACHE_DIR" not in _os.environ:
    from . import paths as _paths

    with _suppress(OSError):  # without a data folder the app does not start, and says why
        _os.environ["NUMBA_CACHE_DIR"] = str(_paths.numba_cache_dir())
