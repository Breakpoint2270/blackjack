"""The app advises and never acts: nothing in it can click, type, bet, start a program or use the network.

This reads the source code. If it fails because of something new, that thing does not belong in this app.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import blackjack_coach

ROOT = Path(blackjack_coach.__file__).parent
#: These belong to the checks. The first plays the user: it presses the keys of the app's own pad. The other starts
#: the checks one after the other. The app never loads them.
CHECKS_ONLY = {ROOT / "verify" / "end_to_end.py", ROOT / "verify" / "checklist.py"}
FILES = sorted(set(ROOT.rglob("*.py")) - CHECKS_ONLY)

#: Modules that send input, start other programs, reach into the system or talk to other computers.
FORBIDDEN = {
    *(
        "pyautogui",
        "pydirectinput",
        "pywinauto",
        "keyboard",
        "mouse",
        "uinput",
        "evdev",
        "Xlib",
        "xcffib",
        "autopy",
    ),
    *("win32api", "win32gui", "win32con", "win32com", "Quartz", "AppKit", "selenium", "playwright"),
    *("ctypes", "cffi", "subprocess", "pty", "pexpect"),
    *(
        "socket",
        "ssl",
        "http",
        "urllib",
        "urllib3",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "telnetlib",
    ),
    *("PySide6.QtNetwork", "PySide6.QtTest", "PySide6.QtWebSockets", "PySide6.QtWebEngineCore"),
}
#: What such libraries, Qt and Windows call the functions that press a key or a button for the user.
FORBIDDEN_CALLS = {
    *("SendInput", "mouse_event", "keybd_event", "SetCursorPos", "PostMessage", "SendMessage"),
    *(
        "click",
        "animateClick",
        "doubleClick",
        "tap",
        "typewrite",
        "hotkey",
        "sendKeys",
        "keyClick",
        "mouseClick",
    ),
    *("fake_input", "sendEvent", "postEvent", "system", "popen", "startfile", "execv", "spawnv"),
    *("openUrl", "startDetached", "QProcess"),
}
#: From pynput, only what listens. Its ``Controller`` is what could press keys.
LISTENING = {"Listener", "Key", "KeyCode"}


def imports(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names |= {f"{node.module}.{alias.name}" for alias in node.names}
    return names


def within(name: str, module: str) -> bool:
    return name == module or name.startswith(module + ".")


@pytest.mark.parametrize("file", FILES, ids=lambda f: str(f.relative_to(ROOT)))
def test_nothing_can_act_for_the_user(file):
    tree = ast.parse(file.read_text(encoding="utf-8"))
    imported = imports(tree)
    assert not {name for name in imported if any(within(name, module) for module in FORBIDDEN)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            assert called not in FORBIDDEN_CALLS, f"line {node.lineno}: {called}()"
            if called in ("import_module", "__import__"):  # only for parts of this package
                assert ast.unparse(node.args[0]).startswith("f'."), f"line {node.lineno}"
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "keyboard"
        ):
            assert node.attr in LISTENING, f"line {node.lineno}: keyboard.{node.attr}"
    pynput = {name for name in imported if within(name, "pynput")}
    assert pynput <= ({"pynput.keyboard"} if file.name == "hotkeys.py" else set())


def test_the_app_does_not_load_what_only_the_checks_need():
    for file in FILES:
        text = file.read_text(encoding="utf-8")
        assert not any(check.stem in text for check in CHECKS_ONLY), file


def test_the_running_app_has_none_of_it():
    """The same once more, by looking at what is there after everything has been loaded."""
    code = """
import importlib, pkgutil, sys
import blackjack_coach
for part in ("app", "engine", "learning", "ui", "vision"):
    package = importlib.import_module(f"blackjack_coach.{part}")
    for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)
importlib.import_module("blackjack_coach.__main__")
print(*sorted(name for name in sys.modules if name.startswith("blackjack_coach.")))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    loaded = done.stdout.split()
    assert "blackjack_coach.app.coach" in loaded and "blackjack_coach.vision.watcher" in loaded, done.stderr
    assert not {f"blackjack_coach.verify.{check.stem}" for check in CHECKS_ONLY} & set(loaded)


def test_this_test_would_notice():
    for code in (
        "import pyautogui",
        "from pynput.mouse import Controller",
        "from PySide6 import QtTest",
        "import urllib.request",
    ):
        names = imports(ast.parse(code))
        assert any(within(n, module) for n in names for module in FORBIDDEN) or any(
            within(n, "pynput") and n != "pynput.keyboard" for n in names
        ), code
