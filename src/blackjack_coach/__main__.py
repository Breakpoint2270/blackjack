"""Starts the app: ``blackjack-coach`` or ``python -m blackjack_coach``.

Worker processes import this file, too, so it loads nothing until ``main`` is called.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import multiprocessing
import platform
import queue
import signal
import sys
import threading
import time
from collections.abc import Sequence
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from PySide6.QtCore import QLockFile

    from .config import AppConfig

log = logging.getLogger(__name__)
#: Who makes a lock writes into it at once. If there is nothing in it after so many seconds, nobody will.
_WRITTEN = 60.0


def main(argv: Sequence[str] | None = None) -> int:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="blackjack-coach",
        description="Live advice for your own play-money blackjack simulator. It watches, counts and advises. "
        "It never clicks and never bets.",
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--manual", action="store_true", help="start with the card pad")
    start.add_argument("--screen", action="store_true", help="start watching the table chosen last time")
    start.add_argument("--prepare", action="store_true", help="only get ready for the first start, then end")
    parser.add_argument("--icon", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--version", action="version", version=f"Blackjack Coach {__version__}")
    options = parser.parse_args(argv)
    if options.prepare:
        _prepare()
        return 0

    from . import paths
    from .interfaces import Level, Mode

    try:
        only_one = _claim(paths.home() / "running.lock")
    except OSError as problem:
        why = problem.strerror or problem
        _say(f"Blackjack Coach cannot write to its data folder, {paths.where_home_is()}: {why}", options.icon)
        return 1
    if only_one is None:
        _say("Blackjack Coach is already running. Look for its panel, or close it first.", options.icon)
        return 1
    no_log = _write_log()
    log.info(
        "Blackjack Coach %s on Python %s, %s", __version__, platform.python_version(), platform.platform()
    )
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .app.coach import Coach
    from .ui import apply_theme

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Blackjack Coach")
    app.setQuitOnLastWindowClosed(False)  # the windows hide while the table is being chosen
    apply_theme(app)
    new_here = not paths.config_file().exists()
    settings = load_settings(paths.config_file())
    coach = Coach(settings.config, settings_held=settings.held)
    quit_on_ctrl_c(app)
    coach.start(Mode.MANUAL if options.manual else Mode.SCREEN if options.screen else None)
    if message := settings.message or no_log:
        coach.notice(message, Level.WARN)
    if new_here:
        QTimer.singleShot(0, coach, coach.first_start)
    try:
        return app.exec()
    finally:
        coach.close()


def _prepare() -> None:
    """Load every part and compile the maths, so that the first start is quick. If anything does not work on this
    computer, this ends with an error that says so. It needs no panel, and nothing of the user's changes.
    """
    from PySide6.QtWidgets import QApplication

    from .app.brain import WarmUp
    from .app.coach import Coach  # noqa: F401  (everything that the app loads at the start)
    from .config import AppConfig
    from .learning import DecisionLog, load_advisor, retrain  # noqa: F401  (and later)
    from .ui import apply_theme

    app = QApplication.instance() or QApplication(sys.argv[:1])
    apply_theme(app)
    WarmUp(AppConfig().rules).answer()


def _say(text: str, icon: bool) -> None:
    """Something that ends the app before there is a panel. Whoever started it with an ``icon`` sees no terminal. On
    Windows there is none at all then.
    """
    if sys.stderr is not None:
        print(text, file=sys.stderr)
    if icon or sys.stderr is None:
        from PySide6.QtWidgets import QApplication, QMessageBox

        from .ui import apply_theme

        app = QApplication.instance() or QApplication(sys.argv[:1])
        apply_theme(app)
        QMessageBox.warning(None, "Blackjack Coach", text)


def _claim(file: Path) -> QLockFile | None:
    """The sign that the app is running, for as long as this is kept. None if it runs already."""
    from PySide6.QtCore import QLockFile

    lock = QLockFile(str(file))
    lock.setStaleLockTime(0)  # an app may run for days; the lock of one that crashed is noticed anyway
    if lock.tryLock(0):
        return lock
    if lock.error() == QLockFile.LockError.PermissionError:
        raise PermissionError(13, "Permission denied", str(file))
    if lock.error() != QLockFile.LockError.LockFailedError:
        return lock  # there is no room on the disk, for example, which keeps nobody from playing
    process, *_ = lock.getLockInfo()
    try:
        if process or time.time() - file.stat().st_mtime < _WRITTEN:
            return None
        file.unlink()  # it was never written: the disk was full, or the power went off
    except OSError:
        return None
    return lock if lock.tryLock(0) else None


def quit_on_ctrl_c(app) -> None:
    """Make Ctrl+C in the terminal end the app. The app's clock keeps Python awake to notice it.

    Python runs the handler between two of its own instructions, which may be in the middle of painting a window.
    Quitting closes every window, so it waits until the app has finished what it was doing.
    """
    from PySide6.QtCore import QTimer

    signal.signal(signal.SIGINT, lambda *_: QTimer.singleShot(0, app.quit))


class Settings(NamedTuple):
    config: AppConfig
    message: str = ""  # for the user
    held: bool = False  # by another program: nothing may be written over them


def load_settings(path: Path) -> Settings:
    """What there is. A damaged file is put aside, and one that cannot be read now is left where it is."""
    from . import paths
    from .config import AppConfig, ConfigError, HeldError, load

    try:
        return Settings(load(path))
    except HeldError as problem:
        log.warning("The settings cannot be read, so nothing will be saved over them: %s", problem.__cause__)
        return Settings(problem.config, held=True)
    except (ConfigError, UnicodeDecodeError) as problem:
        log.warning("%s", problem)
        aside = path.with_name(path.stem + ".broken" + path.suffix)
        try:
            paths.patiently(lambda: path.replace(aside))
        except OSError:
            return Settings(AppConfig(), "The settings could not be read, so the usual ones are used.")
        return Settings(
            AppConfig(),
            f"The settings could not be read. The usual ones are used; the old file is {aside.name}.",
        )


def _write_log(path: Path | None = None) -> str:
    """Warnings go to the terminal and everything to a file that cannot grow without limit. Returns what the user should
    know if there is no such file.

    The terminal is written to by a thread of its own. A console window on Windows takes nothing while text in it
    is selected, and whoever writes to it then waits. That must never be the thread that draws the panel.
    """
    from . import paths

    files, trouble = [], ""
    try:
        file = RotatingFileHandler(
            path or paths.log_file(), maxBytes=1_000_000, backupCount=2, encoding="utf-8"
        )
        file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        files.append(file)
    except OSError as problem:  # another program holds it
        trouble = f"I go on without a log file: {problem.strerror or problem}"
    waiting: queue.SimpleQueue = queue.SimpleQueue()
    terminal = QueueHandler(waiting)
    terminal.setLevel(logging.WARNING)
    writer = QueueListener(waiting, logging.StreamHandler())
    writer.start()
    atexit.register(writer.stop)  # the last warnings still come out
    logging.basicConfig(level=logging.INFO, handlers=[*files, terminal])

    def unexpected(kind, error, trace) -> None:
        log.critical("Unexpected error", exc_info=(kind, error, trace))

    sys.excepthook = unexpected  # also gets what goes wrong in a slot; the app goes on after that
    threading.excepthook = lambda args: unexpected(args.exc_type, args.exc_value, args.exc_traceback)
    if trouble:
        log.warning(trouble)
    return trouble


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
