"""The program itself: its options, its settings file, and one real start and stop."""

import os
import signal
import subprocess
import sys
import time

import pytest
from PySide6.QtCore import QLockFile, QObject
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from blackjack_coach import __main__ as program
from blackjack_coach import __version__
from blackjack_coach import ui as ui_module
from blackjack_coach.__main__ import load_settings, main
from blackjack_coach.app import coach as coach_module
from blackjack_coach.config import AppConfig, save
from blackjack_coach.interfaces import Level, Rules


def test_version_and_help(capsys):
    for option, text in (("--version", __version__), ("--help", "never clicks")):
        with pytest.raises(SystemExit) as end:
            main([option])
        assert end.value.code == 0 and text in capsys.readouterr().out


@pytest.mark.parametrize("wrong", [["--manual", "--screen"], ["--autoplay"], ["table"]])
def test_wrong_options_are_refused(wrong, capsys):
    with pytest.raises(SystemExit) as end:
        main(wrong)
    assert end.value.code == 2 and "usage" in capsys.readouterr().err


def test_settings_are_read(tmp_path):
    assert load_settings(tmp_path / "none.json") == (AppConfig(), "", False)
    config = AppConfig(rules=Rules(decks=6))
    save(config, tmp_path / "settings.json")
    assert load_settings(tmp_path / "settings.json") == (config, "", False)


@pytest.mark.parametrize(
    "content",
    [
        b"{",
        b"",
        b"\xff\xfe\x00",
        b"[]",
        b'{"version": 1, "rules": {"decks": 99}}',
        b'{"version": 1, "ui": 5}',
        b'{"betting": {"bankroll": ' + b"9" * 5000 + b"}}",
        b"[" * 200_000,
    ],
)
def test_a_settings_file_that_cannot_be_used_is_kept_and_said(tmp_path, content):
    file = tmp_path / "settings.json"
    file.write_bytes(content)
    config, message, held = load_settings(file)
    assert config == AppConfig() and not held
    assert "settings.broken.json" in message
    assert not file.exists() and (tmp_path / "settings.broken.json").read_bytes() == content


class FakeCoach(QObject):
    def __init__(self, config, *, settings_held):
        super().__init__()
        assert not settings_held

    def start(self, mode=None):
        pass

    def first_start(self):
        pass

    def notice(self, text, level):
        raise AssertionError(text)

    def close(self):
        pass


@pytest.mark.parametrize(("settings_exist", "offered"), [(False, True), (True, False)])
def test_the_trainers_table_is_offered_only_where_there_are_no_settings_yet(
    tmp_path, monkeypatch, qapp, settings_exist, offered
):
    calls = []

    class Noting(FakeCoach):
        def start(self, mode=None):
            calls.append("start")

        def first_start(self):
            calls.append("first start")

    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    if settings_exist:
        save(AppConfig(), tmp_path / "settings.json")
    monkeypatch.setattr(coach_module, "Coach", Noting)
    monkeypatch.setattr(program, "_write_log", lambda: "")
    monkeypatch.setattr(program, "quit_on_ctrl_c", lambda app: None)
    monkeypatch.setattr(QApplication, "exec", lambda *_: QApplication.processEvents() or 0)
    monkeypatch.setattr(ui_module, "apply_theme", lambda app: None)
    assert program.main([]) == 0
    assert calls == ["start", "first start"] if offered else calls == ["start"]


def test_a_second_start_says_that_the_app_is_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    running = QLockFile(str(tmp_path / "running.lock"))
    assert running.tryLock(0)
    assert main([]) == 1
    assert "already running" in capsys.readouterr().err
    assert not (tmp_path / "logs").exists()  # and leaves the files of the other one alone


@pytest.mark.parametrize("terminal", [False, True])
def test_started_with_an_icon_it_says_so_in_a_window(tmp_path, monkeypatch, qapp, capsys, terminal):
    """There is no terminal then on Windows, and on Linux nobody looks at it."""
    said = []
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: said.append((title, text)))
    qapp.setWindowIcon(QIcon())
    running = QLockFile(str(tmp_path / "running.lock"))
    assert running.tryLock(0)
    if not terminal:
        monkeypatch.setattr(sys, "stderr", None)
    assert main(["--icon"] if terminal else []) == 1
    [(title, text)] = said
    assert title == "Blackjack Coach" and "already running" in text
    assert not qapp.windowIcon().isNull(), "it looks like a window of the app"


def test_without_a_terminal_warnings_go_to_the_log_alone(tmp_path):
    code = (
        "import sys; sys.stderr = sys.stdout = None\n"
        "from blackjack_coach.__main__ import _write_log\n"
        "import logging; _write_log(); logging.getLogger('x').warning('a warning'); sys.exit(7)"
    )
    env = {**os.environ, "BLACKJACK_COACH_HOME": str(tmp_path)}
    assert subprocess.run([sys.executable, "-c", code], env=env, timeout=60).returncode == 7
    assert "a warning" in (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")


def prepare(home, *instead):
    """As the installer does it. What lies in the folders ``instead`` is taken for parts of the same name."""
    path = os.pathsep.join([*map(str, instead), os.environ.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-m", "blackjack_coach", "--prepare"],
        env={
            **os.environ,
            "BLACKJACK_COACH_HOME": str(home),
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": path,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_preparing_changes_nothing_that_belongs_to_the_user(tmp_path):
    """The version before may be running meanwhile, and the first start must still be one."""
    running = QLockFile(str(tmp_path / "running.lock"))
    assert running.tryLock(0)
    done = prepare(tmp_path)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert [file.name for file in tmp_path.iterdir()] == ["running.lock"]


@pytest.mark.parametrize("part", ["mss", "numba", "cv2"])
def test_a_part_that_the_computer_refuses_to_load_is_noticed_when_preparing(tmp_path, part):
    (tmp_path / f"{part}.py").write_text("raise ImportError('blocked by a policy')")
    done = prepare(tmp_path / "home", tmp_path)
    assert done.returncode != 0 and "blocked by a policy" in done.stderr


@pytest.mark.parametrize("content", [b"", bytes(60)])
def test_a_lock_that_was_never_written_does_not_stop_the_app_for_ever(tmp_path, content):
    """The disk was full, or the power went off. Qt took such a file for the lock of an app that runs, on every start."""
    file = tmp_path / "running.lock"
    file.write_bytes(content)
    assert program._claim(file) is None, "another app may be about to write it"
    os.utime(file, (time.time() - 90,) * 2)
    mine = program._claim(file)
    assert mine is not None and program._claim(file) is None


def test_the_lock_of_an_app_that_runs_for_days_is_left_alone(tmp_path):
    file = tmp_path / "running.lock"
    running = QLockFile(str(file))
    assert running.tryLock(0)
    os.utime(file, (time.time() - 86_400,) * 2)
    assert program._claim(file) is None and running.isLocked() and file.exists()


def test_a_folder_in_which_nothing_can_be_written_is_no_running_app(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    monkeypatch.setattr(QLockFile, "tryLock", lambda *_: False)
    monkeypatch.setattr(QLockFile, "error", lambda *_: QLockFile.LockError.PermissionError)
    assert main([]) == 1
    said = capsys.readouterr().err
    assert "cannot write to its data folder" in said and "Permission denied" in said


def test_the_app_starts_without_a_log(tmp_path, monkeypatch, qapp):
    """Another program holds the file. The user was told that the data folder cannot be written."""
    messages = []

    class Listening(FakeCoach):
        def notice(self, text, level):
            messages.append((text, level))

    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path))
    save(AppConfig(), tmp_path / "settings.json")
    (tmp_path / "logs" / "app.log").mkdir(parents=True)
    monkeypatch.setattr(coach_module, "Coach", Listening)
    monkeypatch.setattr(program, "quit_on_ctrl_c", lambda app: None)
    monkeypatch.setattr(QApplication, "exec", lambda *_: 0)
    monkeypatch.setattr(ui_module, "apply_theme", lambda app: None)
    assert program.main([]) == 0
    [(text, level)] = messages
    assert text.startswith("I go on without a log file: ") and level is Level.WARN


def test_a_data_folder_that_cannot_be_written_is_said(tmp_path):
    (tmp_path / "file").touch()
    home = tmp_path / "file" / "home"
    app = subprocess.run(
        [sys.executable, "-m", "blackjack_coach"],
        env={**os.environ, "BLACKJACK_COACH_HOME": str(home), "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert app.returncode == 1 and app.stderr.count("\n") == 1
    assert "cannot write" in app.stderr and str(home) in app.stderr


def test_a_terminal_that_takes_no_output_does_not_hold_up_the_app(tmp_path):
    """A Windows console takes nothing while text in it is selected. The panel stopped responding."""
    done = tmp_path / "done"
    script = (
        "import logging, sys\n"
        "from pathlib import Path\n"
        "from blackjack_coach.__main__ import _write_log\n"
        "_write_log(Path(sys.argv[1]))\n"
        "for _ in range(3000): logging.getLogger('blackjack_coach').error('x' * 200)\n"
        "Path(sys.argv[2]).touch()\n"
    )
    log = tmp_path / "app.log"
    app = subprocess.Popen(  # nobody reads its stderr: the pipe fills up, and writing to it waits
        [sys.executable, "-c", script, str(log), str(done)], stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 30
        while not done.exists():
            assert app.poll() is None and time.monotonic() < deadline, "the log waited for the terminal"
            time.sleep(0.05)
        assert log.read_text().count("x" * 200) == 3000
    finally:
        app.kill()
        app.communicate()


def test_the_last_warning_before_the_end_still_reaches_the_terminal(tmp_path):
    script = (
        "import logging, sys\n"
        "from pathlib import Path\n"
        "from blackjack_coach.__main__ import _write_log\n"
        "_write_log(Path(sys.argv[1]))\n"
        "logging.getLogger('blackjack_coach').info('only for the file')\n"
        "logging.getLogger('blackjack_coach').warning('the last words')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "app.log")], capture_output=True, text=True, timeout=30
    )
    assert done.stderr == "WARNING:blackjack_coach:the last words\n"
    assert "only for the file" in (tmp_path / "app.log").read_text()


def children(pid: int) -> list[int]:
    listed = subprocess.run(
        ["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True, check=False
    )
    return [int(line) for line in listed.stdout.split()]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send Ctrl+C to one other process")
@pytest.mark.parametrize("new_here", [False, True], ids=["settings there", "a new computer"])
def test_a_real_start_and_ctrl_c(tmp_path, new_here):
    """On a new computer the question about the table is open when Ctrl+C arrives."""
    if not new_here:
        save(AppConfig(), tmp_path / "settings.json")
    environment = {**os.environ, "BLACKJACK_COACH_HOME": str(tmp_path), "QT_QPA_PLATFORM": "offscreen"}
    app = subprocess.Popen(
        [sys.executable, "-m", "blackjack_coach", "--manual"],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        log = tmp_path / "logs" / "app.log"
        deadline = time.monotonic() + 60
        while not (log.exists() and "The maths is ready" in log.read_text()):
            assert app.poll() is None and time.monotonic() < deadline, app.communicate()[0]
            time.sleep(0.05)
        started = children(app.pid)
        assert len(started) >= 2  # one process for hands, one for the next round
        app.send_signal(signal.SIGINT)
        output, _ = app.communicate(timeout=10)
        if new_here:  # a message box fixes its size, which the screen that is only made up cannot do
            output = output.replace("This plugin does not support propagateSizeHints()\n", "")
        assert (app.returncode, output) == (0, "")
        assert "ERROR" not in log.read_text() and "CRITICAL" not in log.read_text()
        assert f"Blackjack Coach {__version__} on Python " in log.read_text()  # for reports of problems
        until = time.monotonic() + 5
        while any(map(alive, started)) and time.monotonic() < until:
            time.sleep(0.05)
        assert not any(map(alive, started))
        assert (tmp_path / "settings.json").exists() and not (tmp_path / "running.lock").exists()
    finally:
        if app.poll() is None:
            app.kill()


# Ctrl+C is noticed wherever Python happens to be, also in the middle of painting a window.
_CTRL_C_WHILE_PAINTING = """
import signal, sys
from PySide6.QtCore import QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QApplication, QWidget
from blackjack_coach.__main__ import quit_on_ctrl_c

class Window(QWidget):
    painted = 0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), 0)
        painter.end()
        self.painted += 1
        if self.painted == 3:
            signal.raise_signal(signal.SIGINT)
            sum(range(10_000))  # the handler runs here at the latest
        else:
            QTimer.singleShot(20, self.update)

app = QApplication([])
quit_on_ctrl_c(app)
window = Window()
window.resize(200, 100)
window.show()
QTimer.singleShot(20_000, lambda: app.exit(3))  # it did not quit
code = app.exec()
window.hide()
sys.exit(code)
"""


def test_ctrl_c_in_the_middle_of_a_repaint_quits_without_a_complaint(tmp_path):
    script = tmp_path / "painting.py"
    script.write_text(_CTRL_C_WHILE_PAINTING, encoding="utf-8")
    environment = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run(
        [sys.executable, str(script)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert (done.returncode, done.stderr) == (0, "")
