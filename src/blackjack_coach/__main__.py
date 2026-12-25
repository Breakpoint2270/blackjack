"""Starts the app: ``blackjack-coach`` or ``python -m blackjack_coach``.

Worker processes import this file, too, so it loads nothing until ``main`` is called.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import signal
import sys
import threading
from collections.abc import Sequence
from logging.handlers import RotatingFileHandler
from pathlib import Path

log = logging.getLogger(__name__)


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
    parser.add_argument("--version", action="version", version=f"Blackjack Coach {__version__}")
    options = parser.parse_args(argv)

    from PySide6.QtCore import QLockFile

    from . import paths
    from .interfaces import Level, Mode

    try:
        only_one = QLockFile(str(paths.home() / "running.lock"))
        only_one.setStaleLockTime(
            0
        )  # an app may run for days; the lock of one that crashed is noticed anyway
        if not only_one.tryLock(0) and only_one.error() == QLockFile.LockError.LockFailedError:
            print(
                "Blackjack Coach is already running. Look for its panel, or close it first.", file=sys.stderr
            )
            return 1
        _write_log(paths.log_file())
    except OSError as problem:
        print(f"Blackjack Coach cannot write to its data folder: {problem}", file=sys.stderr)
        return 1
    from PySide6.QtWidgets import QApplication

    from .app.coach import Coach
    from .ui import apply_theme

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Blackjack Coach")
    app.setQuitOnLastWindowClosed(False)  # the windows hide while the table is being chosen
    apply_theme(app)
    config, problem = load_settings(paths.config_file())
    coach = Coach(config)
    # Python looks for Ctrl+C only between its own instructions; the app's clock sees to it that there are some.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    coach.start(Mode.MANUAL if options.manual else Mode.SCREEN if options.screen else None)
    if problem:
        coach.notice(problem, Level.WARN)
    try:
        return app.exec()
    finally:
        coach.close()


def load_settings(path: Path) -> tuple:
    """(settings, message). A file that cannot be used is put aside, not overwritten."""
    from .config import AppConfig, ConfigError, load

    try:
        return load(path), ""
    except (ConfigError, OSError, UnicodeDecodeError) as problem:
        log.warning("%s", problem)
        aside = path.with_name(path.stem + ".broken" + path.suffix)
        try:
            path.replace(aside)
        except OSError:
            return AppConfig(), "The settings could not be read, so the usual ones are used."
        return (
            AppConfig(),
            f"The settings could not be read. The usual ones are used; the old file is {aside.name}.",
        )


def _write_log(path: Path) -> None:
    """Warnings go to the terminal and everything to a file that cannot grow without limit."""
    file = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    terminal = logging.StreamHandler()
    terminal.setLevel(logging.WARNING)
    logging.basicConfig(level=logging.INFO, handlers=[file, terminal])

    def unexpected(kind, error, trace) -> None:
        log.critical("Unexpected error", exc_info=(kind, error, trace))

    sys.excepthook = unexpected  # also gets what goes wrong in a slot; the app goes on after that
    threading.excepthook = lambda args: unexpected(args.exc_type, args.exc_value, args.exc_traceback)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
