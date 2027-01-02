"""The app advises and never acts: nothing in it can click, type, bet, start a program or use the network.

This reads the source code. Everything that the app takes from Python and from other packages has to stand in the lists
below, so that something new is noticed even if nobody has thought of it. If this fails because of something new, look at
what that can do before you add it. Whatever can act for the user does not belong in this app.
"""

import ast
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import blackjack_coach

ROOT = Path(blackjack_coach.__file__).parent
#: These belong to the checks. The first plays the user: it presses the keys of the app's own pad. The other starts
#: the checks one after the other. The app never loads them.
CHECKS_ONLY = {ROOT / "verify" / "end_to_end.py", ROOT / "verify" / "checklist.py"}
FILES = sorted(set(ROOT.rglob("*.py")) - CHECKS_ONLY)

#: Of these it may use everything: nothing in them acts on anything outside the app but files.
HARMLESS = set(
    [
        "__future__",
        "argparse",
        "atexit",
        "collections",
        "concurrent.futures",
        "contextlib",
        "csv",
        "dataclasses",
        "datetime",
        "enum",
        "functools",
        "hashlib",
        "heapq",
        "io",
        "itertools",
        "json",
        "logging",
        "math",
        "numbers",
        "pathlib",
        "platform",
        "platformdirs",
        "queue",
        "random",
        "re",
        "sqlite3",
        "statistics",
        "struct",
        "tempfile",
        "textwrap",
        "threading",
        "threadpoolctl",
        "time",
        "traceback",
        "types",
        "typing",
        "unicodedata",
        "warnings",
        "zipfile",
        "zlib",
        "numba",
        "numpy",
        "scipy.stats",
        "sklearn",
        "cv2",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
    ]
)
#: And of these only what is named here.
ONLY = {
    "importlib": "import_module metadata",
    "logging.handlers": "QueueHandler QueueListener RotatingFileHandler",
    "mss": "MSS",
    "multiprocessing": "freeze_support get_context",
    "multiprocessing.connection": "Connection",
    "multiprocessing.pool": "Pool",
    "os": "SEEK_END cpu_count environ fdopen fsync replace",
    "pynput.keyboard": "Listener Key",  # only what listens: its Controller is what could press keys
    "signal": "SIGINT SIG_IGN signal",
    "sys": "argv excepthook executable exit platform stderr",
    "winsound": "PlaySound SND_FILENAME SND_NODEFAULT",
}
#: What Qt, Windows and others call what presses a key or a button, moves the pointer, or starts or fetches something.
NEVER = set(
    [
        "SendInput",
        "mouse_event",
        "keybd_event",
        "SetCursorPos",
        "PostMessage",
        "SendMessage",
        "click",
        "animateClick",
        "doubleClick",
        "tap",
        "typewrite",
        "hotkey",
        "sendKeys",
        "keyClick",
        "mouseClick",
        "fake_input",
        "sendEvent",
        "postEvent",
        "QCursor",
        "setPos",
        "system",
        "popen",
        "startfile",
        "execv",
        "spawnv",
        "QProcess",
        "startDetached",
        "QDesktopServices",
        "openUrl",
        "QLibrary",
        "QPluginLoader",
        "VideoCapture",
    ]
)
#: With these any text can become code.
ANY_CODE = {"exec", "eval", "compile", "__import__", "globals", "vars"}


def misdeeds(code: str) -> Iterator[str]:
    """Everything in it that does not stand in the lists."""
    tree = ast.parse(code)
    known: dict[str, str] = {}  # what the names in this file stand for
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                known[alias.asname or alias.name.partition(".")[0]] = (
                    alias.name if alias.asname else alias.name.partition(".")[0]
                )
                yield from not_allowed(alias.name, node)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                known[alias.asname or alias.name] = f"{node.module}.{alias.name}"
                yield from not_allowed(f"{node.module}.{alias.name}", node)
    inner = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in NEVER:
                yield f"line {node.lineno}: .{node.attr}"
            if (path := written_out(node, known)) is not None and id(node) not in inner:
                yield from not_allowed(path, node)
        elif isinstance(node, ast.Name):
            if node.id in ANY_CODE:
                yield f"line {node.lineno}: {node.id}"
            if known.get(node.id) in ONLY and id(node) not in inner:
                yield f"line {node.lineno}: {node.id} itself is handed on"
        elif isinstance(node, ast.Call) and written_out(node.func, known) == "importlib.import_module":
            wanted = ast.unparse(node.args[0])
            if not wanted.startswith("f'."):  # only parts of this package
                yield f"line {node.lineno}: imports {wanted}"


def written_out(node: ast.AST, known: dict[str, str]) -> str | None:
    """With the full name of the module, if it comes from one."""
    if isinstance(node, ast.Name):
        return known.get(node.id)
    if isinstance(node, ast.Attribute) and (before := written_out(node.value, known)) is not None:
        return f"{before}.{node.attr}"
    return None


def not_allowed(path: str, node: ast.stmt | ast.expr) -> Iterator[str]:
    parts = path.split(".")
    complaint = f"line {node.lineno}: {path}"
    if NEVER & set(parts):
        yield complaint
    for n in range(len(parts), 0, -1):
        module, used = ".".join(parts[:n]), parts[n : n + 1]
        if module in ONLY:
            if used and used[0] not in ONLY[module].split() and not any(m.startswith(path) for m in ONLY):
                yield complaint
            return
        if module in HARMLESS:
            return
    if not any(module.startswith(f"{path}.") for module in HARMLESS | {*ONLY}):
        yield complaint


@pytest.mark.parametrize("file", FILES, ids=lambda f: str(f.relative_to(ROOT)))
def test_nothing_can_act_for_the_user(file):
    assert not [*misdeeds(file.read_text(encoding="utf-8"))]


def test_only_the_hotkeys_hear_the_keyboard():
    for file in FILES:
        assert "pynput" not in file.read_text(encoding="utf-8") or file.name == "hotkeys.py", file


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


@pytest.mark.parametrize(
    "code",
    [
        "import pyautogui",
        "from pynput.mouse import Controller",
        "from pynput import keyboard\nkeyboard.Controller().press('h')",
        "from pynput.keyboard import Controller as Listener",
        "from PySide6 import QtTest",
        "from PySide6.QtNetwork import QTcpSocket",
        "from PySide6.QtGui import QCursor\nQCursor.setPos(1, 1)",
        "self.cursor().setPos(1, 1)",
        "from PySide6.QtGui import QDesktopServices\ngo = QDesktopServices.openUrl\ngo('https://example.org')",
        "button.click()",
        "press = button.animateClick",
        "import urllib.request",
        "import webbrowser",
        "import xmlrpc.client",
        "import imaplib",
        "import asyncio\nasyncio.open_connection('example.org', 80)",
        "from logging.handlers import HTTPHandler",
        "import logging.handlers\nlogging.handlers.HTTPHandler('example.org', '/')",
        "from multiprocessing.connection import Client",
        "import cv2\ncv2.VideoCapture('http://example.org/a.mp4')",
        "import subprocess",
        "import os\nos.posix_spawn('/bin/true', ['true'], {})",
        "import os\nos.execl('/bin/true', 'true')",
        "import os as quiet\nquiet.spawnl(0, '/bin/true', 'true')",
        "from os import system as quiet",
        "import os\ngetattr(os, 'sys' + 'tem')('true')",
        "import sys\nsys.modules['subprocess'].run('true')",
        "import mss\nmss.windows.ctypes.windll.user32.mouse_event(2, 0, 0, 0, 0)",
        "import mss.windows",
        "from importlib import import_module as load\nload('subprocess').run('true')",
        "import importlib\nimportlib.import_module('subprocess')",
        "__import__('subprocess')",
        "exec('import subprocess')",
    ],
)
def test_this_test_would_notice(code):
    assert [*misdeeds(code)]
