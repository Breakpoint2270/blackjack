"""All hotkeys, defined once and used three times: on the pad, on the panel, and system-wide.

``BINDINGS`` is the only place where a key is tied to a command. ``install`` makes them work in a window,
whichever button has the focus. ``GlobalHotkeys`` makes the same keys work with Ctrl + Alt while another
program (the simulator) has the keyboard. It only listens: it cannot press a key, and it lets every key
through to the program it was meant for.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QWidget

from ..interfaces import (
    Action,
    AddCard,
    NextHand,
    ReportAction,
    SetTarget,
    Shuffle,
    StartNewRound,
    Undo,
    UserCommand,
    Zone,
)

log = logging.getLogger(__name__)

type Sink = Callable[[UserCommand], None]


@dataclass(frozen=True, slots=True)
class Binding:
    command: UserCommand
    #: The first key is the one shown on the button.
    keys: tuple[str, ...]


BINDINGS: tuple[Binding, ...] = (
    Binding(AddCard(1), ("A", "1")),
    *(Binding(AddCard(value), (str(value),)) for value in range(2, 10)),
    Binding(AddCard(10), ("0", "T", "J", "Q", "K")),
    Binding(SetTarget(Zone.PLAYER), ("P",)),
    Binding(SetTarget(Zone.DEALER), ("D",)),
    Binding(SetTarget(Zone.OTHER), ("O",)),
    Binding(Undo(), ("U", "Backspace")),
    Binding(StartNewRound(), ("N", "Enter")),
    Binding(Shuffle(), ("S",)),
    Binding(ReportAction(Action.HIT), ("F1",)),
    Binding(ReportAction(Action.STAND), ("F2",)),
    Binding(ReportAction(Action.DOUBLE), ("F3",)),
    Binding(ReportAction(Action.SPLIT), ("F4",)),
    Binding(ReportAction(Action.SURRENDER), ("F5",)),
    Binding(ReportAction(Action.INSURANCE), ("F6",)),
    Binding(NextHand(), ("Tab",)),
)


def _keys(command: UserCommand) -> tuple[str, ...]:
    return next(b.keys for b in BINDINGS if b.command == command)


def hint(command: UserCommand) -> str:
    """The key to show on the button for ``command``."""
    return _keys(command)[0]


def all_keys(command: UserCommand) -> str:
    """Every key for ``command``, for a tooltip: "U or Backspace"."""
    *others, last = _keys(command)
    return f"{', '.join(others)} or {last}" if others else last


def install(window: QWidget, sink: Sink) -> None:
    """Make the hotkeys work whenever ``window`` has the keyboard, whatever is focused inside it."""
    for binding in BINDINGS:
        for key in binding.keys:
            # Qt tells the Enter key of the number pad from the big one. We do not.
            for name in ("Return", "Enter") if key == "Enter" else (key,):
                shortcut = QShortcut(QKeySequence(name), window)
                shortcut.setAutoRepeat(False)  # holding "5" down is one five, not ten
                shortcut.activated.connect(lambda command=binding.command: sink(command))


# -- System-wide --

#: Ctrl and Alt are taken as released after this many seconds without a hotkey, see ``ChordReader``.
CHORD_LIFETIME = 10.0

#: The number Windows has for the 0 of the number pad. The other digits follow it.
_VK_NUMPAD0 = 0x60


class ChordReader:
    """Finds Ctrl + Alt + hotkey in a stream of key presses and releases.

    Keys go by lower-case names: "ctrl", "alt", "a", "5", "f1", "enter". Releases can get lost, for example
    when Ctrl + Alt + Del brings up the Windows security screen. Ctrl and Alt would then seem to be held for
    ever and every digit typed into any program would count as a card, so they wear off.
    """

    def __init__(self, platform: str = sys.platform) -> None:
        self._commands = {
            key.lower(): binding.command
            for binding in BINDINGS
            for key in binding.keys
            # On Linux Ctrl + Alt + F1 to F6 switch the whole screen to a text console.
            if not (platform.startswith("linux") and _is_function_key(key))
        }
        self._modifiers: set[str] = set()
        self._down: set[str] = set()
        self._last_use = 0.0

    def press(self, key: str, now: float) -> UserCommand | None:
        if key in ("ctrl", "alt"):
            self._modifiers.add(key)
            self._last_use = now
            return None
        if now - self._last_use > CHORD_LIFETIME:
            self._modifiers.clear()
        repeated = key in self._down
        self._down.add(key)
        if repeated or len(self._modifiers) < 2 or key not in self._commands:
            return None
        self._last_use = now
        return self._commands[key]

    def release(self, key: str) -> None:
        self._modifiers.discard(key)
        self._down.discard(key)


def _is_function_key(key: str) -> bool:
    return key[0] == "F" and key[1:].isdigit()


class GlobalHotkeys(QObject):
    """The hotkeys with Ctrl + Alt, wherever the keyboard is. Off until ``start`` is called.

    ``command_sink`` is always called on the GUI thread. If the system does not play along, ``failed``
    carries one sentence for the user that says why and what to do.
    """

    failed = Signal(str)
    _heard = Signal(object)

    def __init__(self, command_sink: Sink, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sink = command_sink
        self._listener: Any = None
        self._reader = ChordReader()
        self._names: dict[int, str] = {}  # special keys by the number the system gives them
        self._modifiers: dict[Any, str] = {}
        # pynput calls back on its own thread; the queue brings the command over to ours.
        self._heard.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    @property
    def running(self) -> bool:
        return self._listener is not None

    def start(self) -> bool:
        """Start listening. False, and a ``failed`` signal, if that is not possible."""
        if self.running:
            return True
        problem = self._open()
        if problem:
            self.failed.emit(problem)
            return False
        # Some refusals only show once the listener runs.
        QTimer.singleShot(1000, self._check)
        return True

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None and listener.is_alive():
            # Stopping may wait for the listener's thread, and this is the GUI thread.
            threading.Thread(target=listener.stop, daemon=True).start()

    def _open(self) -> str:
        """Start the listener. Returns what went wrong, or an empty string."""
        if sys.platform.startswith("linux") and os.environ.get("XDG_SESSION_TYPE") == "wayland":
            return (
                'Wayland does not let me hear these hotkeys. Use the pad, or sign in with "Ubuntu on Xorg".'
            )
        try:
            from pynput import keyboard
        except ModuleNotFoundError:
            # No command here: each system has its own, and the app is in no package index. Under its name there
            # may be a package of somebody else one day.
            return 'Hotkeys need one more part. The README says how to install it, under "Manual mode".'
        except ImportError as exc:  # pynput looks for the window system while it is imported
            return _refused(exc)
        special = {key.lower() for b in BINDINGS for key in b.keys if len(key) > 1}
        self._names = {getattr(keyboard.Key, name).value.vk: name for name in special}
        if sys.platform == "win32":  # there the digits of the number pad come without their character
            self._names |= {_VK_NUMPAD0 + digit: str(digit) for digit in range(10)}
        # AltGr is left out on purpose. Windows reports it together with Ctrl, so that typing a letter such as
        # "ś" would look like a hotkey.
        self._modifiers = {keyboard.Key.ctrl: "ctrl", keyboard.Key.alt: "alt"}
        self._reader = ChordReader()
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.start()
        return ""

    def _check(self) -> None:
        if not self.running:
            return
        if not getattr(self._listener, "IS_TRUSTED", True):  # only macOS has this
            problem = (
                "For hotkeys, allow the terminal in Privacy & Security: Accessibility and Input Monitoring."
            )
        elif not self._listener.is_alive():
            problem = _refused("the listener stopped")
        else:
            return
        self.stop()
        self.failed.emit(problem)

    # .. on pynput's thread ..

    def _name(self, key: Any) -> str | None:
        listener = self._listener
        if key is None or listener is None:
            return None
        # "Canonical" undoes what Ctrl and Alt do to a key, for example "@" for Q on a German keyboard.
        key = listener.canonical(key)
        if key in self._modifiers:
            return self._modifiers[key]
        char = getattr(key, "char", None)
        return char.lower() if char else self._names.get(getattr(key, "vk", None))

    def _on_press(self, key: Any, injected: bool = False) -> None:
        name = self._name(key)
        if name is not None:
            command = self._reader.press(name, time.monotonic())
            if command is not None:
                self._heard.emit(command)

    def _on_release(self, key: Any, injected: bool = False) -> None:
        name = self._name(key)
        if name is not None:
            self._reader.release(name)

    # .. on the GUI thread ..

    def _deliver(self, command: UserCommand) -> None:
        if self.running:  # a key may still have been on its way when we stopped
            self._sink(command)


def _refused(why: object) -> str:
    log.warning("The system does not let us listen for the hotkeys: %s", why)
    return "The system does not let me hear the hotkeys. The pad and the panel still work."
