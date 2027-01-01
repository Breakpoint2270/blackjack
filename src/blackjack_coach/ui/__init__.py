"""Everything the user sees and touches.

The windows here know nothing about the game: they show a ``PanelState`` and answer with commands. They never
click, type or send anything to another program.
"""

from .hotkeys import GlobalHotkeys
from .pad import ManualPad
from .panel import SidePanel
from .region import calibrate
from .report import ReportWindow
from .review import ReviewWindow
from .settings import SettingsDialog
from .theme import apply_theme

__all__ = [
    "GlobalHotkeys",
    "ManualPad",
    "ReportWindow",
    "ReviewWindow",
    "SettingsDialog",
    "SidePanel",
    "apply_theme",
    "calibrate",
]
