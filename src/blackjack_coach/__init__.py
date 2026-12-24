"""Blackjack Coach: live advice for your own play-money blackjack simulator.

It watches, counts and advises. It never clicks, types or places bets.
"""

import os as _os

__version__ = "1.0.0"

# Numba reads this once, when it is first imported. Setting it here means every process of the app
# (worker processes included) shares one cache in a folder that is always writable.
if "NUMBA_CACHE_DIR" not in _os.environ:
    from . import paths as _paths

    _os.environ["NUMBA_CACHE_DIR"] = str(_paths.numba_cache_dir())
