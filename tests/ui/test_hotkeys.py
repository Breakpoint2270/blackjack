"""Hotkeys: the ones of a window, and the reader behind the global ones.

The global listener itself is tested against a real X server in ``test_display.py``.
"""

import builtins
import sys
import threading
import types
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton, QWidget

from blackjack_coach.interfaces import Action, AddCard, NextHand, ReportAction, Shuffle, StartNewRound, Undo
from blackjack_coach.ui import hotkeys
from blackjack_coach.ui.hotkeys import ChordReader, GlobalHotkeys

from .spec_keys import KEY_IDS, SPEC_KEYS


class TestInAWindow:
    @pytest.fixture
    def window(self, shown):
        window = QWidget()
        window.got = []
        QPushButton("a button", window)
        hotkeys.install(window, window.got.append)
        return shown(window)

    @pytest.mark.parametrize(("key", "command"), SPEC_KEYS, ids=KEY_IDS)
    def test_each_key_gives_its_command_and_only_that(self, window, key, command):
        QTest.keyClick(window, key)
        assert window.got == [command]

    @pytest.mark.parametrize(("key", "command"), SPEC_KEYS, ids=KEY_IDS)
    def test_also_while_a_button_has_the_focus(self, window, key, command):
        button = window.findChild(QPushButton)
        button.setFocus()
        QTest.keyClick(button, key)
        assert window.got == [command]

    def test_number_pad(self, window):
        for key in (Qt.Key.Key_7, Qt.Key.Key_0, Qt.Key.Key_Enter):
            QTest.keyClick(window, key, Qt.KeyboardModifier.KeypadModifier)
        assert window.got == [AddCard(7), AddCard(10), StartNewRound()]

    @pytest.mark.parametrize("modifier", ["ControlModifier", "AltModifier", "MetaModifier"])
    def test_other_shortcuts_are_left_alone(self, window, modifier):
        for key in (Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_F4):
            QTest.keyClick(window, key, getattr(Qt.KeyboardModifier, modifier))
        assert window.got == []

    def test_holding_a_key_down_counts_one_card(self, window, qapp):
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent

        QTest.keyPress(window, Qt.Key.Key_5)
        for _ in range(5):
            repeat = QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key.Key_5, Qt.KeyboardModifier.NoModifier, "5", autorep=True
            )
            qapp.sendEvent(window.windowHandle(), repeat)
        assert window.got == [AddCard(5)]


def test_hints_name_a_key_that_works():
    """What a button shows as its hotkey must really be its hotkey."""
    by_name = {key.name.removeprefix("Key_"): command for key, command in SPEC_KEYS}
    for command in {id(c): c for _, c in SPEC_KEYS}.values():
        assert by_name[hotkeys.hint(command)] == command
    assert hotkeys.hint(ReportAction(Action.HIT)) == "F1"
    assert hotkeys.all_keys(Undo()) == "U or Backspace"
    assert hotkeys.all_keys(AddCard(10)) == "0, T, J, Q or K"


class TestChords:
    """Ctrl + Alt + key, read from a stream of presses and releases anywhere on the system."""

    def press(self, reader, *keys, now=100.0):
        return [command for key in keys if (command := reader.press(key, now)) is not None]

    @pytest.mark.parametrize(
        ("key", "command"),
        [
            ("a", AddCard(1)),
            ("1", AddCard(1)),
            ("9", AddCard(9)),
            ("k", AddCard(10)),
            ("backspace", Undo()),
            ("enter", StartNewRound()),
            ("tab", NextHand()),
            ("s", Shuffle()),
        ],
    )
    def test_with_both_modifiers(self, key, command):
        assert self.press(ChordReader(), "ctrl", "alt", key) == [command]
        assert self.press(ChordReader(), "alt", "ctrl", key) == [command]

    def test_nothing_without_them(self):
        assert self.press(ChordReader(), "5", "ctrl", "5") == []
        assert self.press(ChordReader(), "alt", "5") == []

    def test_released_modifiers_count_no_longer(self):
        reader = ChordReader()
        self.press(reader, "ctrl", "alt")
        reader.release("alt")
        assert self.press(reader, "5") == []

    def test_a_held_key_counts_once_until_it_is_released(self):
        reader = ChordReader()
        assert self.press(reader, "ctrl", "alt", "5", "5", "5") == [AddCard(5)]
        reader.release("5")
        assert self.press(reader, "5") == [AddCard(5)]

    def test_several_cards_while_the_modifiers_stay_down(self):
        reader = ChordReader()
        assert self.press(reader, "ctrl", "alt", "5", "6") == [AddCard(5), AddCard(6)]

    def test_modifiers_whose_release_was_never_reported_wear_off(self):
        """Ctrl+Alt+Del on Windows opens a screen that swallows the releases. Without a limit, every digit
        typed afterwards, in any program, would add a card."""
        reader = ChordReader()
        self.press(reader, "ctrl", "alt", now=100.0)
        assert self.press(reader, "5", now=100.0 + hotkeys.CHORD_LIFETIME + 0.1) == []

    def test_using_a_hotkey_keeps_the_modifiers_alive(self):
        reader = ChordReader()
        now = 100.0
        self.press(reader, "ctrl", "alt", now=now)
        for _ in range(5):
            now += hotkeys.CHORD_LIFETIME - 0.5
            assert self.press(reader, "5", now=now) == [AddCard(5)]
            reader.release("5")

    def test_function_keys_belong_to_the_system_on_linux(self):
        """Ctrl+Alt+F1 to F6 switch a Linux desktop to a text console."""
        assert self.press(ChordReader(platform="win32"), "ctrl", "alt", "f1") == [ReportAction(Action.HIT)]
        assert self.press(ChordReader(platform="darwin"), "ctrl", "alt", "f6") == [
            ReportAction(Action.INSURANCE)
        ]
        assert self.press(ChordReader(platform="linux"), "ctrl", "alt", "f1") == []


class FakeKeyCode:
    def __init__(self, char=None, vk=None):
        self.char, self.vk = char, vk


class FakeKey:
    """A member of ``pynput.keyboard.Key``: a named key that wraps a key code."""

    def __init__(self, vk):
        self.value = FakeKeyCode(vk=vk)


class FakeListener:
    """Stands in for ``pynput.keyboard.Listener``: a thread that calls back."""

    IS_TRUSTED = True
    dies = False
    made = []

    def __init__(self, on_press, on_release):
        self.on_press, self.on_release = on_press, on_release
        self.stopped = False
        FakeListener.made.append(self)

    def start(self):
        pass

    def is_alive(self):
        return not self.dies and not self.stopped

    def stop(self):
        self.stopped = True

    def canonical(self, key):
        return key

    def type(self, *keys):
        """Press and release the keys on another thread, as pynput does."""

        def run():
            for key in keys:
                self.on_press(key)
            for key in reversed(keys):
                self.on_release(key)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()


@pytest.fixture
def pynput(monkeypatch):
    """A pynput that works without a keyboard."""
    names = ("ctrl", "alt", "alt_gr", "backspace", "enter", "tab", *(f"f{n}" for n in range(1, 7)))
    keys = types.SimpleNamespace(**{name: FakeKey(n) for n, name in enumerate(names, start=1000)})
    keyboard = types.ModuleType("pynput.keyboard")
    keyboard.Key, keyboard.Listener = keys, FakeListener
    package = types.ModuleType("pynput")
    package.keyboard = keyboard
    monkeypatch.setitem(sys.modules, "pynput", package)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    monkeypatch.setattr(FakeListener, "made", [])
    return keyboard


class TestGlobal:
    @pytest.fixture
    def heard(self):
        return []

    @pytest.fixture
    def global_keys(self, heard, qapp):
        keys = GlobalHotkeys(lambda command: heard.append((command, threading.current_thread())))
        keys.problems = []
        keys.failed.connect(keys.problems.append)
        yield keys
        keys.stop()

    def test_off_until_started(self, pynput, global_keys):
        assert FakeListener.made == []
        assert not global_keys.running

    def test_commands_arrive_on_the_gui_thread(self, pynput, global_keys, heard, qtbot):
        assert global_keys.start()
        key = pynput.Key
        FakeListener.made[0].type(key.ctrl, key.alt, FakeKeyCode(char="5"))
        FakeListener.made[0].type(key.ctrl, key.alt, FakeKeyCode(vk=key.tab.value.vk))
        qtbot.waitUntil(lambda: len(heard) == 2)
        assert heard == [(AddCard(5), threading.main_thread()), (NextHand(), threading.main_thread())]

    def test_keys_nobody_can_name_are_ignored(self, pynput, global_keys, heard, qtbot):
        global_keys.start()
        FakeListener.made[0].type(None)
        FakeListener.made[0].type(
            pynput.Key.ctrl, pynput.Key.alt, FakeKeyCode(vk=424242), FakeKeyCode(char="4")
        )
        qtbot.waitUntil(lambda: heard != [])
        assert [command for command, _ in heard] == [AddCard(4)]

    def test_letters_typed_with_altgr_are_not_hotkeys(self, pynput, global_keys, heard, qtbot):
        """Windows reports AltGr as Ctrl and AltGr together. Typing the Polish "ś" must not shuffle the shoe."""
        global_keys.start()
        key = pynput.Key
        FakeListener.made[0].type(key.ctrl, key.alt_gr, FakeKeyCode(char="s"))
        FakeListener.made[0].type(key.ctrl, key.alt, FakeKeyCode(char="4"))
        qtbot.waitUntil(lambda: heard != [])
        assert [command for command, _ in heard] == [AddCard(4)]

    def test_number_pad_on_windows(self, pynput, global_keys, heard, qtbot, monkeypatch):
        """There pynput gives these keys no character, only the number Windows has for them."""
        monkeypatch.setattr(sys, "platform", "win32")
        global_keys.start()
        key = pynput.Key
        FakeListener.made[0].type(key.ctrl, key.alt, FakeKeyCode(vk=0x67), FakeKeyCode(vk=0x60))
        qtbot.waitUntil(lambda: len(heard) == 2)
        assert [command for command, _ in heard] == [AddCard(7), AddCard(10)]

    def test_nothing_after_stop(self, pynput, global_keys, heard, qtbot):
        global_keys.start()
        listener = FakeListener.made[0]
        listener.type(pynput.Key.ctrl, pynput.Key.alt, FakeKeyCode(char="5"))
        global_keys.stop()
        listener.type(pynput.Key.ctrl, pynput.Key.alt, FakeKeyCode(char="6"))
        qtbot.wait(50)
        assert heard == []
        assert not global_keys.running
        qtbot.waitUntil(lambda: listener.stopped)

    def test_can_be_started_again(self, pynput, global_keys):
        global_keys.start()
        global_keys.start()
        assert len(FakeListener.made) == 1
        global_keys.stop()
        assert global_keys.start()
        assert len(FakeListener.made) == 2

    def test_missing_pynput_is_explained(self, global_keys, monkeypatch):
        monkeypatch.delitem(sys.modules, "pynput", raising=False)
        real_import = builtins.__import__

        def no_pynput(name, *args, **kwargs):
            if name.split(".")[0] == "pynput":
                raise ModuleNotFoundError("No module named 'pynput'", name="pynput")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_pynput)
        assert not global_keys.start()
        assert "README" in global_keys.problems[0], "it has the right command for each system"
        assert "pip" not in global_keys.problems[0], "under our name there may be a package of somebody else"

    def test_a_system_that_refuses_is_explained(self, global_keys, monkeypatch, caplog):
        real_import = builtins.__import__

        def refused(name, *args, **kwargs):
            if name.split(".")[0] == "pynput":
                raise ImportError("this platform is not supported: failed to acquire X connection\n\nTry ...")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refused)
        assert not global_keys.start()
        assert "does not let" in global_keys.problems[0]
        assert "\n" not in global_keys.problems[0], "it has to fit the status line"
        assert "failed to acquire X connection" in caplog.text, "why it did is in the log"

    def test_a_listener_that_dies_after_starting_is_reported(self, pynput, global_keys, qtbot, monkeypatch):
        monkeypatch.setattr(FakeListener, "dies", True)
        with qtbot.waitSignal(global_keys.failed) as failed:
            global_keys.start()
        assert "does not let" in failed.args[0]
        assert not global_keys.running

    def test_macos_without_permission_is_explained(self, pynput, global_keys, qtbot, monkeypatch):
        monkeypatch.setattr(FakeListener, "IS_TRUSTED", False)
        with qtbot.waitSignal(global_keys.failed) as failed:
            global_keys.start()
        assert "Privacy & Security" in failed.args[0]

    def test_wayland_is_explained(self, pynput, global_keys, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        assert not global_keys.start()
        assert "Wayland" in global_keys.problems[0]
        assert FakeListener.made == []


def test_the_code_can_only_listen():
    """The app never presses a key (SPEC, ground rule 3)."""
    source = Path(hotkeys.__file__).read_text(encoding="utf-8")
    assert "import Controller" not in source and ".Controller" not in source
