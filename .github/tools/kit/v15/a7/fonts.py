"""Plays made-up tables with the fonts of another computer: import this first. FONTS="A,B" names the only fonts there are,
FONTFILES is a folder with more fonts."""
import os
from pathlib import Path
from blackjack_coach.vision.mock import looks
if os.environ.get("FONTS"):
    only = frozenset(os.environ["FONTS"].split(","))
    added = []
    def installed():
        if os.environ.get("FONTFILES") and not added:
            from PySide6.QtGui import QFontDatabase
            for file in sorted(Path(os.environ["FONTFILES"]).glob("*.?tf")):
                added.append(QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(file))))
        return only
    looks._installed.cache_clear()
    looks._installed = installed
    looks._FAMILIES = tuple(sorted({*looks._FAMILIES, *only}))
