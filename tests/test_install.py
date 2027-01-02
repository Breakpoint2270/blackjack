"""install.py, which a beginner double-clicks: what it does, in which order, and what is left if something goes wrong.

Nothing is fetched or installed here. A real installation with its icons is tried out on computers with Windows, macOS
and Linux, see "Platforms" in DECISIONS.md.
"""

import configparser
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
import urllib.error
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = sys.platform == "win32"

spec = importlib.util.spec_from_file_location("install", ROOT / "install.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class Computer:
    """Does what the steps of an installation leave behind, without doing them."""

    def __init__(self, home: Path) -> None:
        self.folder = home / "BlackjackCoach"
        self.commands: list[list[str]] = []
        self.fails_at = ""  # a word of the command that does not work
        self.no_icons = False
        self.running = ""  # a version
        self.icons: dict[
            str, tuple[Path, bool]
        ] = {}  # name: what it starts, and whether it is on the desktop
        self.said: list[str] = []

    def run(self, command) -> int:
        command = [str(part) for part in command]
        self.commands.append(command)
        if "venv" in command:
            place = Path(command[-1])
            program = installer.python_in(place)
            program.parent.mkdir(parents=True)
            program.write_text("python")
            (place / "pyvenv.cfg").write_text("home = somewhere")
        return int(bool(self.fails_at) and any(self.fails_at in part for part in command))

    def put_icon(self, name: str, command, desktop: bool = False, window: bool = False) -> None:
        if self.no_icons:
            raise PermissionError(13, "Access is denied", name)
        self.icons[name] = Path(command[0]), desktop

    def has_desktop_icon(self, name: str) -> bool:
        return self.icons.get(name, (None, False))[1]

    def is_running(self, place: Path) -> bool:
        return place.name == self.running

    def say(self, text: str = "") -> None:
        self.said.append(text)

    def install(self, source: Path, by_hand: bool = False) -> None:
        installer.install(source, self.folder, self, by_hand)

    @property
    def versions(self) -> list[str]:
        return sorted(p.name for p in (self.folder / "versions").iterdir())


@pytest.fixture
def computer(tmp_path):
    return Computer(tmp_path / "home")


def source(at: Path, version: str) -> Path:
    """An unpacked download."""
    folder = at / f"blackjack-{version}"
    (folder / "src" / "blackjack_coach").mkdir(parents=True)
    (folder / "pyproject.toml").write_text(f'[project]\nname = "blackjack-coach"\nversion = "{version}"\n')
    (folder / "install.py").write_text(f"# the one of {version}")
    (folder / "tested-versions.txt").write_text("numpy==2.5.5\n")
    return folder


def started_by(computer: Computer, name: str) -> str:
    """The version behind an icon."""
    return computer.icons[name][0].relative_to(computer.folder / "versions").parts[0]


# .. a first installation ..


def test_the_steps_of_an_installation(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    venv, pip, prepare = computer.commands
    place = computer.folder / "versions" / "1.6.0"
    assert venv == [sys.executable, "-m", "venv", str(place)]
    assert pip[:4] == [str(installer.python_in(place)), "-m", "pip", "install"]
    assert pip[-1].startswith(str(tmp_path / "blackjack-1.6.0")), "from the folder that was downloaded"
    assert pip[pip.index("--constraint") + 1].endswith("tested-versions.txt"), (
        "the parts that it was tested with"
    )
    assert prepare == [str(installer.python_in(place)), "-m", "blackjack_coach", "--prepare"]
    assert started_by(computer, "Blackjack Coach") == "1.6.0"
    assert computer.icons["Blackjack Coach"][1], "on the desktop"
    assert not computer.icons["Update Blackjack Coach"][1], "only in the menu"
    assert "Blackjack Coach practice table" in computer.icons
    assert "Blackjack Coach (version before)" not in computer.icons


def test_the_folder_of_the_download_is_not_needed_afterwards(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    pip = computer.commands[1]
    assert "-e" not in pip and "--editable" not in pip
    assert (computer.folder / "install.py").read_text() == "# the one of 1.6.0", "for the next update"


@pytest.mark.parametrize("step", ["venv", "pip", "--prepare"])
def test_a_first_installation_that_fails_leaves_nothing_behind(computer, tmp_path, step):
    computer.fails_at = step
    with pytest.raises(installer.Trouble):
        computer.install(source(tmp_path, "1.6.0"))
    assert computer.versions == []
    assert computer.icons == {}


# .. an update ..


def test_an_update_keeps_the_version_before(computer, tmp_path):
    for version in ("1.6.0", "1.7.0"):
        computer.install(source(tmp_path, version))
    assert computer.versions == ["1.6.0", "1.7.0"]
    assert started_by(computer, "Blackjack Coach") == "1.7.0"
    assert started_by(computer, "Blackjack Coach (version before)") == "1.6.0"


def test_older_ones_go(computer, tmp_path):
    for version in ("1.6.0", "1.7.0", "1.8.0"):
        computer.install(source(tmp_path, version))
    assert computer.versions == ["1.7.0", "1.8.0"]
    assert started_by(computer, "Blackjack Coach (version before)") == "1.7.0"


@pytest.mark.parametrize("step", ["venv", "pip", "--prepare"])
def test_an_update_that_fails_leaves_everything_as_it_was(computer, tmp_path, step):
    computer.install(source(tmp_path, "1.6.0"))
    computer.install(source(tmp_path, "1.7.0"))
    before = dict(computer.icons)
    computer.fails_at = step
    with pytest.raises(installer.Trouble) as trouble:
        computer.install(source(tmp_path, "1.8.0"))
    assert "1.7.0" in str(trouble.value), "it says that the old one still works"
    assert computer.versions == ["1.6.0", "1.7.0"]
    assert computer.icons == before


def test_stopping_it_leaves_everything_as_it_was(computer, tmp_path, monkeypatch):
    computer.install(source(tmp_path, "1.6.0"))

    def ctrl_c(command) -> int:
        Computer.run(computer, command)
        raise KeyboardInterrupt

    monkeypatch.setattr(computer, "run", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        computer.install(source(tmp_path, "1.7.0"))
    assert computer.versions == ["1.6.0"]
    assert started_by(computer, "Blackjack Coach") == "1.6.0"


def test_the_same_version_again_repairs_it(computer, tmp_path):
    for version in ("1.5.9", "1.6.0"):
        computer.install(source(tmp_path, version))
    computer.install(source(tmp_path / "again", "1.6.0"))
    assert computer.versions == ["1.5.9", "1.6.0-2"], "in a new place, for that may fail, too"
    assert started_by(computer, "Blackjack Coach") == "1.6.0-2"
    assert started_by(computer, "Blackjack Coach (version before)") == "1.5.9", "the same one is no help"
    computer.install(source(tmp_path / "and again", "1.6.0"))
    assert computer.versions == ["1.5.9", "1.6.0"], "the first place was free again"


def test_a_version_that_is_running_stays_until_the_next_time(computer, tmp_path):
    """On Windows its files can be deleted, all but a few, and it would stop somewhere in the middle of a game."""
    for version in ("1.6.0", "1.7.0"):
        computer.install(source(tmp_path, version))
    computer.running = "1.6.0"
    computer.install(source(tmp_path, "1.8.0"))
    assert computer.versions == ["1.6.0", "1.7.0", "1.8.0"]
    computer.running = ""
    computer.install(source(tmp_path, "1.9.0"))
    assert computer.versions == ["1.8.0", "1.9.0"]


def test_what_could_not_be_deleted_goes_the_next_time(computer, tmp_path, monkeypatch):
    """Something that looks for viruses holds a file, for example."""
    for version in ("1.6.0", "1.7.0"):
        computer.install(source(tmp_path, version))
    with monkeypatch.context() as held:
        held.setattr(installer.shutil, "rmtree", lambda *_, **__: None)
        computer.install(source(tmp_path, "1.8.0"))
    assert computer.versions == ["1.6.0", "1.7.0", "1.8.0"]
    computer.install(source(tmp_path, "1.9.0"))
    assert computer.versions == ["1.8.0", "1.9.0"]


def test_a_desktop_icon_that_was_thrown_away_stays_away(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    computer.icons["Blackjack Coach"] = computer.icons["Blackjack Coach"][0], False
    computer.install(source(tmp_path, "1.7.0"))
    assert not computer.icons["Blackjack Coach"][1]
    computer.install(source(tmp_path, "1.8.0"), by_hand=True)
    assert computer.icons["Blackjack Coach"][1], "whoever starts the file themselves wants to have it"


def test_without_its_icons_the_app_can_still_be_started(computer, tmp_path):
    """A program that guards the folders of the user can forbid to write to the desktop."""
    computer.install(source(tmp_path, "1.6.0"))
    computer.no_icons = True
    with pytest.raises(installer.Trouble) as trouble:
        computer.install(source(tmp_path, "1.7.0"))
    python = str(installer.python_in(computer.folder / "versions" / "1.7.0"))
    assert "Access is denied" in str(trouble.value) and f"{python} -m blackjack_coach" in str(trouble.value)
    assert computer.versions == ["1.6.0", "1.7.0"], "the old icons still start the old one"


def test_only_what_it_made_itself_is_ever_deleted(computer, tmp_path):
    mine = computer.folder / "versions" / "holiday pictures"
    mine.mkdir(parents=True)
    (mine / "beach.jpg").write_text("sun")
    (computer.folder / "notes.txt").write_text("mine")
    for version in ("1.6.0", "1.7.0", "1.8.0"):
        computer.install(source(tmp_path, version))
    assert (mine / "beach.jpg").read_text() == "sun"
    assert (computer.folder / "notes.txt").read_text() == "mine"


def test_a_note_about_the_versions_that_got_damaged_does_not_stop_it(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    (computer.folder / "installed.json").write_text('{"now": ')
    computer.install(source(tmp_path, "1.7.0"))
    assert started_by(computer, "Blackjack Coach") == "1.7.0"


# .. fetching the newest version ..


def zipped(folder: Path, to: Path) -> Path:
    """As GitHub packs it: everything in one folder."""
    with zipfile.ZipFile(to, "w") as file:
        for path in folder.rglob("*"):
            file.write(path, Path("blackjack-main") / path.relative_to(folder))
    return to


def fetching(file: Path):
    def fetch(address: str, to: Path) -> None:
        assert address.startswith("https://")
        to.write_bytes(file.read_bytes())

    return fetch


def test_a_newer_version_is_installed_by_its_own_installer(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    computer.commands.clear()
    newest = zipped(source(tmp_path, "1.10.0"), tmp_path / "main.zip")
    installer.update(computer.folder, computer, fetching(newest))
    (command,) = computer.commands
    assert command[0] == sys.executable
    assert Path(command[1]).name == "install.py" and str(tmp_path / "blackjack-1.10.0") not in command[1]
    assert command[2:] == ["--yes", "--folder", str(computer.folder)]
    assert not Path(command[1]).exists(), "what was fetched is thrown away again"


@pytest.mark.parametrize("newest", ["1.6.0", "1.5.9"])
def test_nothing_happens_if_there_is_nothing_newer(computer, tmp_path, newest):
    computer.install(source(tmp_path, "1.6.0"))
    computer.commands.clear()
    file = zipped(source(tmp_path / "web", newest), tmp_path / "main.zip")
    installer.update(computer.folder, computer, fetching(file))
    assert computer.commands == []
    assert any("newest version" in text for text in computer.said)


@pytest.mark.parametrize(
    "problem",
    [
        urllib.error.URLError("no internet"),
        urllib.error.HTTPError("https://x", 404, "Not Found", None, None),
        TimeoutError("timed out"),
        ConnectionResetError("cut off"),
    ],
)
def test_without_internet_it_says_what_to_do(computer, tmp_path, problem):
    computer.install(source(tmp_path, "1.6.0"))

    def fetch(address: str, to: Path) -> None:
        raise problem

    with pytest.raises(installer.Trouble) as trouble:
        installer.update(computer.folder, computer, fetch)
    assert "1.6.0" in str(trouble.value), "the old one still works"
    assert "README" in str(trouble.value), "there is another way"


@pytest.mark.parametrize("content", [b"<html>sign in first</html>", b""])
def test_something_else_than_the_app_is_not_installed(computer, tmp_path, content):
    computer.install(source(tmp_path, "1.6.0"))
    computer.commands.clear()
    wrong = tmp_path / "wrong.zip"
    wrong.write_bytes(content)
    with pytest.raises(installer.Trouble):
        installer.update(computer.folder, computer, fetching(wrong))
    assert computer.commands == []


def test_the_newest_version_can_be_fetched_where_there_is_none(computer, tmp_path):
    newest = zipped(source(tmp_path, "1.6.0"), tmp_path / "main.zip")
    computer.folder.mkdir(parents=True)
    installer.update(computer.folder, computer, fetching(newest))
    assert [Path(command[1]).name for command in computer.commands] == ["install.py"]
    assert not any("You have" in text for text in computer.said)


def test_a_failure_of_the_newer_installer_is_passed_on(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    newest = zipped(source(tmp_path, "1.7.0"), tmp_path / "main.zip")
    computer.fails_at = "--yes"
    with pytest.raises(installer.Trouble):
        installer.update(computer.folder, computer, fetching(newest))


# .. what it asks of the computer ..


@pytest.mark.parametrize(
    "version, bits, ok",
    [
        ((3, 11), 64, False),
        ((3, 12), 64, True),
        ((3, 13), 64, True),
        ((3, 15), 64, True),
        ((3, 16), 64, False),
        ((3, 13), 32, False),
    ],
)
def test_which_python_it_needs(version, bits, ok):
    words = installer.wrong_python(version, bits)
    assert (words == "") is ok
    if not ok:
        assert "3.13" in words, "it names one that works"


def test_it_asks_for_the_same_python_as_the_app():
    needs = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["requires-python"]
    oldest, newest = installer.PYTHONS
    assert needs == f">={oldest[0]}.{oldest[1]},<{newest[0]}.{newest[1] + 1}"


def test_a_full_disk_is_noticed_before_anything_is_fetched(computer, tmp_path, monkeypatch):
    monkeypatch.setattr(installer, "free_space", lambda folder: 300_000_000)
    with pytest.raises(installer.Trouble, match="room"):
        computer.install(source(tmp_path, "1.6.0"))
    assert computer.commands == []


def test_a_file_that_was_opened_inside_the_zip_says_so(tmp_path):
    """Windows then unpacks only the file that was double-clicked."""
    with pytest.raises(installer.Trouble, match="unpack it first"):
        installer.version_of(tmp_path)


def test_the_file_can_be_read_by_an_old_python():
    """Otherwise it could not say that it needs a newer one."""
    import ast

    ast.parse((ROOT / "install.py").read_text(encoding="utf-8"), feature_version=(3, 8))
    before_main = (ROOT / "install.py").read_text(encoding="utf-8").split("\ndef ")[0]
    assert "tomllib" not in before_main, "3.10 and older do not have it"


# .. the window that opens with a double click ..


@pytest.fixture
def window(tmp_path, monkeypatch):
    """Runs the file as a double click does, with this as the download. Returns what was asked, in turn."""
    asked = []

    def start(*options: str, press=lambda question: "") -> int:
        def answer(question: str) -> str:
            asked.append(question.strip())
            return press(question)

        monkeypatch.setattr("builtins.input", answer)
        return installer.main([*options, "--folder", str(tmp_path / "BlackjackCoach")])

    start.asked = asked
    return start


def test_it_says_what_it_will_do_and_waits_for_a_yes(window, monkeypatch, capsys):
    def no(question: str) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(installer, "install", lambda *_, **__: pytest.fail("nobody has said yes"))
    assert window(press=no) == 1
    said = capsys.readouterr().out
    assert "BlackjackCoach" in said and "internet" in said and "Nothing has changed" in said


@pytest.mark.parametrize("problem", [installer.Trouble("no room"), RuntimeError("no idea")])
def test_the_window_stays_open_until_what_went_wrong_has_been_read(window, monkeypatch, capsys, problem):
    def fail(*_, **__) -> None:
        raise problem

    monkeypatch.setattr(installer, "install", fail)
    assert window() == 1
    assert window.asked[-1] == "Press Enter to close this window."
    out, err = capsys.readouterr()
    assert str(problem) in out + err


def test_an_update_asks_nothing(window, monkeypatch):
    monkeypatch.setattr(installer, "install", lambda *_, **__: None)
    assert window("--yes") == 0 and window.asked == []


# .. icons ..


def test_an_icon_among_the_programs_of_linux(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    folder = tmp_path / 'my "100%" $folder'
    python = folder / "versions" / "1.6.0" / "bin" / "python"
    installer.Linux(folder).put_icon("Blackjack Coach (version before)", [python, "-m", "blackjack_coach"])
    (file,) = (tmp_path / "data" / "applications").iterdir()
    assert file.name == "blackjack-coach-version-before.desktop"
    entry = configparser.RawConfigParser()
    entry.optionxform = str
    entry.read(file, encoding="utf-8")
    entry = entry["Desktop Entry"]
    assert (entry["Type"], entry["Name"]) == ("Application", "Blackjack Coach (version before)")
    assert entry["Terminal"] == "false"
    # First come the rules for any text in such a file, then those for a command.
    line = re.sub(r"\\(.)", r"\1", entry["Exec"])
    command = [re.sub(r"\\(.)", r"\1", part) for part in re.findall(r'"((?:[^"\\]|\\.)*)"', line)]
    assert [part.replace("%%", "%") for part in command] == [str(python), "-m", "blackjack_coach", "--icon"]


def test_an_icon_on_a_mac(tmp_path, monkeypatch):
    desktop, folder = tmp_path / "Desktop", tmp_path / "my 'folder'"
    monkeypatch.setattr(installer.Mac, "desktop", desktop)
    desktop.mkdir()
    folder.mkdir()
    mac = installer.Mac(folder)
    mac.put_icon("Blackjack Coach", [sys.executable, "-c", "print('it is a start')"], desktop=True)
    assert mac.has_desktop_icon("Blackjack Coach") and not mac.has_desktop_icon("Update Blackjack Coach")
    for place in (desktop, folder):
        file = place / "Blackjack Coach.command"
        if not WINDOWS:
            assert subprocess.run([file], capture_output=True, text=True).stdout == "it is a start\n"


@pytest.mark.parametrize("kind", ["ico", "png"])
def test_the_app_brings_its_picture(kind):
    assert (ROOT / "src" / f"{installer.PICTURE}.{kind}").is_file()


# .. the parts ..


def test_every_part_that_the_app_needs_has_a_tested_version():
    tested = {
        re.sub(r"[-_.]+", "-", line.split("==")[0]).lower()
        for line in (ROOT / "tested-versions.txt").read_text(encoding="utf-8").splitlines()
        if "==" in line
    }
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    needed = project["dependencies"] + extras["hotkeys"] + extras["learning"]
    names = {re.sub(r"[-_.]+", "-", re.match(r"[\w.-]+", part).group(0)).lower() for part in needed}
    assert names <= tested


def test_the_note_about_what_is_installed(computer, tmp_path):
    computer.install(source(tmp_path, "1.6.0"))
    computer.install(source(tmp_path, "1.7.0"))
    assert json.loads((computer.folder / "installed.json").read_text()) == {"now": "1.7.0", "before": "1.6.0"}
