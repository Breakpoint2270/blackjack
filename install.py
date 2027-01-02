"""Installs Blackjack Coach, or brings it up to date. Double-click this file, or type: python install.py

It makes the folder "BlackjackCoach" in your home folder, fetches the parts that the app needs from the Python package
index (https://pypi.org), and puts an icon on the desktop. It changes nothing else. Your settings, your balance and what
you have taught the app lie in another folder and stay as they are. If something goes wrong, the version that you had is
still there and still works.

The app itself never uses the internet. This file does, and only when you start it.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback
import urllib.request
import zipfile
from pathlib import Path

NAME = "Blackjack Coach"
UPDATE, BEFORE, PRACTICE = f"Update {NAME}", f"{NAME} (version before)", f"{NAME} practice table"
#: The newest version, as GitHub packs it.
NEWEST = "https://github.com/Breakpoint2270/blackjack/archive/refs/heads/main.zip"
#: The oldest and the newest Python that it works with, and the one to get if there is none.
PYTHONS, USUAL = ((3, 12), (3, 15)), "3.13"
#: So many bytes an installation takes at most.
ROOM = 1_500_000_000
#: The app's picture, once it is installed: .ico for Windows, .png for Linux.
PICTURE = "blackjack_coach/ui/icon"


class Trouble(Exception):
    """Something the user has to know. The text says what can be done."""


def wrong_python(version, bits):
    """What is wrong with the Python that runs this, or nothing."""
    if PYTHONS[0] <= tuple(version) <= PYTHONS[1] and bits == 64:
        return ""
    found = "Python {}.{}{}".format(*version, "" if bits == 64 else " for 32 bits")
    get = (
        f"Open the Start menu, type: terminal, press Enter, and type there: py install {USUAL}"
        if sys.platform == "win32"
        else f"Get Python {USUAL} from https://www.python.org/downloads/"
    )
    return f"{NAME} does not work with {found}. {get}\nThen start this file again."


def another_python():
    """A command that starts a Python which the app works with. Windows can have several side by side."""
    if sys.platform != "win32" or not shutil.which("py"):
        return []
    oldest, newest = (minor for _, minor in PYTHONS)
    usual = int(USUAL.split(".")[1])
    for minor in (usual, *(m for m in range(newest, oldest - 1, -1) if m != usual)):
        command = ["py", f"-3.{minor}"]
        if subprocess.run([*command, "-c", ""], capture_output=True).returncode == 0:
            return command
    return []


# .. what is on the disk ..


def python_in(place):
    """The Python of an installed version."""
    return place / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def version_of(source):
    """The version of an unpacked download."""
    import tomllib  # older versions of Python do not have it, and are told so

    if not (source / "src" / "blackjack_coach").is_dir():
        raise Trouble(
            "The other files of the app are missing here. If you opened the ZIP file, unpack it first: "
            "right-click it, Extract All. Then start install.py in the new folder."
        )
    with (source / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def installed(folder):
    """The names of the versions that are there: the present one and the one before it."""
    try:
        note = json.loads((folder / "installed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        note = {}
    names = (note.get(key) if isinstance(note, dict) else None for key in ("now", "before"))
    return tuple(name if name and python_in(folder / "versions" / name).exists() else "" for name in names)


def _plain(name):
    """A version can lie in a place with a number behind it: "1.6.0-2"."""
    return name.partition("-")[0]


def _as_numbers(version):
    return [int(part) if part.isdigit() else 0 for part in _plain(version).split(".")]


def _a_place_for(version, versions):
    place, number = versions / version, 1
    while place.exists():
        number += 1
        place = versions / f"{version}-{number}"
    return place


def free_space(folder):
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free


def _clear_out(versions, keep, system):
    """Throw away the versions that nobody needs any more. Nothing but what this file has put there."""
    for place in versions.iterdir():
        if place.name in keep or not (place / "pyvenv.cfg").is_file() or system.is_running(place):
            continue
        for part in place.iterdir():
            shutil.rmtree(part, ignore_errors=True)
        # The file that tells a version goes only with the rest, so that the next time finds what is left.
        if not any(part.is_dir() for part in place.iterdir()):
            shutil.rmtree(place, ignore_errors=True)


# .. the two things that it does ..


def install(source, folder, system, by_hand=False):
    """Install this download beside the version that is there, and let the icons start it once it is ready.

    An icon on the desktop that the user has thrown away comes back only if they start this ``by_hand``.
    """
    version = version_of(source)
    now, before = installed(folder)
    still_there = f"\nVersion {_plain(now)} is still there and works as before." if now else ""
    versions = folder / "versions"
    if free_space(versions) < ROOM:
        raise Trouble("There is too little room on this disk. The app needs 1.5 GB." + still_there)
    versions.mkdir(parents=True, exist_ok=True)
    place = _a_place_for(version, versions)
    python = python_in(place)
    # The hotkeys need a part that Linux would have to build first, and not every computer can do that.
    extras = "" if sys.platform.startswith("linux") else "[hotkeys]"
    fetch = [python, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--prefer-binary"]
    steps = (
        (
            "Making a place for it",
            [sys.executable, "-m", "venv", place],
            "Python could not make a place for the app.",
        ),
        (
            "Fetching its parts. That takes a few minutes, and many lines go by",
            [*fetch, "--constraint", source / "tested-versions.txt", f"{source}{extras}"],
            "The parts of the app could not be fetched. Is the internet there? Then try it again.",
        ),
        (
            "Preparing the maths, so that the first start is quick. That takes up to a minute",
            [python, "-m", "blackjack_coach", "--prepare"],
            "The app cannot start on this computer. The lines above say why.",
        ),
    )
    try:
        for number, (what, command, problem) in enumerate(steps, 1):
            system.say(f"\n{number} of {len(steps) + 1}: {what} ...")
            if system.run([str(part) for part in command]) != 0:
                raise Trouble(problem + still_there)
    except BaseException:
        shutil.rmtree(place, ignore_errors=True)
        raise

    system.say(f"\n{len(steps) + 1} of {len(steps) + 1}: Icons ...")
    if now and _plain(now) != version:
        before = now
    shutil.copyfile(source / "install.py", folder / "install.py")
    note = {"now": place.name, "before": before}
    (folder / "installed.json").write_text(json.dumps(note), encoding="utf-8")
    app = [python, "-m", "blackjack_coach"]
    try:
        system.put_icon(NAME, app, desktop=by_hand or not now or system.has_desktop_icon(NAME))
        system.put_icon(PRACTICE, [python, "-m", "blackjack_coach.vision.mock_table", "--start-after", "60"])
        system.put_icon(UPDATE, [python, folder / "install.py", "--newest"], window=True)
        if before:
            system.put_icon(BEFORE, [python_in(versions / before), *app[1:]])
    except OSError as problem:
        command = subprocess.list2cmdline([str(part) for part in app])
        raise Trouble(
            f"Version {version} is ready, but its icons could not be made: {problem}\nThis starts it:\n{command}"
        ) from problem
    _clear_out(versions, {place.name, before}, system)


def update(folder, system, fetch):
    """Look for a newer version and let that install itself."""
    have = _plain(installed(folder)[0])
    other_way = "\nYou can also download it again and start install.py in the new folder, as the README says."
    if have:
        system.say(f"You have version {have}. Looking for a newer one ...")
        other_way = f"\nVersion {have} still works." + other_way
    with tempfile.TemporaryDirectory(prefix="blackjack-coach-", ignore_cleanup_errors=True) as there:
        file = Path(there) / "newest.zip"
        try:
            fetch(NEWEST, file)
        except OSError as problem:  # the errors of urllib are some, too
            raise Trouble(f"The newest version could not be fetched: {problem}." + other_way) from problem
        try:
            with zipfile.ZipFile(file) as packed:
                packed.extractall(Path(there) / "new")
            (source,) = (Path(there) / "new").iterdir()
            version = version_of(source)
        except (zipfile.BadZipFile, ValueError, KeyError, OSError, Trouble) as problem:
            raise Trouble("What was fetched is not the app." + other_way) from problem
        if have and _as_numbers(version) <= _as_numbers(have):
            system.say("That is the newest version.")
            return
        system.say(f"There is version {version}.")
        command = [sys.executable, source / "install.py", "--yes", "--folder", folder]
        if system.run([str(part) for part in command]) != 0:
            raise Trouble(f"Version {version} was not installed.")


def _fetch(address, to):
    with urllib.request.urlopen(address, timeout=60) as answer, to.open("wb") as file:
        shutil.copyfileobj(answer, file)


# .. this computer ..


class System:
    """This computer: it runs commands, shows text and has icons."""

    #: Where the user finds the app in the end.
    found = f'Double-click "{NAME}" on your desktop to start it.'
    newer = f'If there is a newer version one day, open "Update {NAME}".'

    def __init__(self, folder):
        self.folder = folder

    def say(self, text=""):
        print(text, flush=True)

    def run(self, command):
        # Python would load from these, and from the present folder. Neither has to do with the app.
        others = ("PYTHONPATH", "PYTHONHOME", "__PYVENV_LAUNCHER__")
        clean = {name: value for name, value in os.environ.items() if name not in others}
        return subprocess.run(command, cwd=self.folder, env=clean).returncode

    def is_running(self, place):
        """Whether this version is in use, as far as that does harm. Elsewhere it goes on without its files."""
        return False


class Windows(System):
    newer = f"If there is a newer version one day, open the Start menu and type: {UPDATE}"

    def __init__(self, folder):
        super().__init__(folder)
        self.desktop = _known_folder("B4BFCC3A-DB2C-424C-B029-7FE99A87C641")
        self.menu = _known_folder("A77F5D77-2E2B-44C3-A6A2-ABA601054A51") / NAME

    def put_icon(self, name, command, desktop=False, window=False):
        python, *rest = command
        # The app needs no black window beside its own.
        program = python if window else python.with_name("pythonw.exe")
        picture = (python.parents[1] / "Lib" / "site-packages" / PICTURE).with_suffix(".ico")
        for place in (self.menu, self.desktop) if desktop else (self.menu,):
            place.mkdir(exist_ok=True)
            _make_shortcut(
                place / f"{name}.lnk", program, subprocess.list2cmdline(map(str, rest)), self.folder, picture
            )

    def has_desktop_icon(self, name):
        return (self.desktop / f"{name}.lnk").exists()

    def is_running(self, place):
        try:
            for program in ("python.exe", "pythonw.exe"):
                with (place / "Scripts" / program).open("r+b"):  # nobody may write to a program that runs
                    pass
        except PermissionError:
            return True
        except OSError:
            pass
        return False

    def start(self, name):
        os.startfile(self.menu / f"{name}.lnk")


class Mac(System):
    newer = f'If there is a newer version one day, open "{UPDATE}" in the folder BlackjackCoach in your home folder.'
    desktop = Path.home() / "Desktop"

    def put_icon(self, name, command, desktop=False, window=False):
        for place in (self.folder, self.desktop) if desktop else (self.folder,):
            file = place / f"{name}.command"
            file.write_text("#!/bin/sh\nexec " + shlex.join(map(str, command)) + "\n", encoding="utf-8")
            file.chmod(0o755)

    def has_desktop_icon(self, name):
        return (self.desktop / f"{name}.command").exists()

    def start(self, name):
        subprocess.run(["open", str(self.folder / f"{name}.command")])


class Linux(System):
    found = f'You find "{NAME}" among your programs.'

    def __init__(self, folder):
        super().__init__(folder)
        self.menu = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "applications"

    def put_icon(self, name, command, desktop=False, window=False):
        pictures = Path(command[0]).parents[1].glob(f"lib/python*/site-packages/{PICTURE}.png")
        # Without a terminal the app has to say in a window why it cannot start.
        more = [] if window or name == PRACTICE else ["--icon"]
        lines = (
            "[Desktop Entry]",
            "Type=Application",
            f"Name={name}",
            f"Exec={_as_in_a_desktop_file([*command, *more])}",
            f"Icon={next(pictures, '')}",
            f"Terminal={'true' if window else 'false'}",
            "Categories=Game;",
        )
        self.menu.mkdir(parents=True, exist_ok=True)
        self._file(name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _file(self, name):
        words = "".join(letter if letter.isalpha() else " " for letter in name.lower()).split()
        return self.menu / ("-".join(words) + ".desktop")

    def has_desktop_icon(self, name):
        return False  # there are only those among the programs

    def start(self, name):
        python = python_in(self.folder / "versions" / installed(self.folder)[0])
        command = [str(python), "-m", "blackjack_coach", "--icon"]
        nothing = subprocess.DEVNULL
        subprocess.Popen(command, cwd=self.folder, start_new_session=True, stdout=nothing, stderr=nothing)


def _as_in_a_desktop_file(command):
    """https://specifications.freedesktop.org/desktop-entry-spec/latest/exec-variables.html"""
    parts = []
    for part in map(str, command):
        for letter in '\\"`$':
            part = part.replace(letter, "\\" + letter)
        parts.append('"' + part.replace("%", "%%") + '"')
    return " ".join(parts).replace("\\", "\\\\")


def _guid(text):
    import ctypes
    import uuid

    return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _known_folder(which):
    """A folder of the user on Windows. The desktop, for example, may lie in OneDrive."""
    import ctypes

    path = ctypes.c_wchar_p()
    ctypes.OleDLL("shell32").SHGetKnownFolderPath(_guid(which), 0, None, ctypes.byref(path))
    found = Path(path.value)
    ctypes.windll.ole32.CoTaskMemFree(path)
    return found


def _make_shortcut(file, program, arguments, folder, picture):
    """Make a .lnk file with the functions of Windows. A script of PowerShell could do it in one line, but not on every
    computer: Smart App Control, for one, does not let it.
    """
    import ctypes

    def call(thing, number, *given):
        """One of the methods of a COM object, by its place in the table."""
        table = ctypes.cast(thing, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        by_type = {str: ctypes.c_wchar_p, int: ctypes.c_int}
        kinds = [by_type.get(type(value), ctypes.c_void_p) for value in given]
        return ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p, *kinds)(table[number])(thing, *given)

    release, set_folder, set_arguments, set_picture, set_program, save = 2, 9, 11, 17, 20, 6
    link, as_file = ctypes.c_void_p(), ctypes.c_void_p()
    ole = ctypes.OleDLL("ole32")
    ole.CoInitialize(None)
    shell_link, its_kind = "00021401-0000-0000-C000-000000000046", "000214F9-0000-0000-C000-000000000046"
    ole.CoCreateInstance(_guid(shell_link), None, 1, _guid(its_kind), ctypes.byref(link))
    try:
        call(link, set_program, str(program))
        call(link, set_arguments, arguments)
        call(link, set_folder, str(folder))
        call(link, set_picture, str(picture), 0)
        call(link, 0, _guid("0000010B-0000-0000-C000-000000000046"), ctypes.byref(as_file))
        try:
            call(as_file, save, str(file), 1)
        finally:
            call(as_file, release)
    finally:
        call(link, release)


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Installs {NAME}, or brings it up to date.")
    parser.add_argument("--newest", action="store_true", help="fetch the newest version and install that")
    parser.add_argument(
        "--folder", type=Path, default=Path.home() / "BlackjackCoach", help="where the app goes"
    )
    parser.add_argument("--yes", action="store_true", help="ask nothing, and do not start the app")
    argv = sys.argv[1:] if argv is None else argv
    options = parser.parse_args(argv)

    def wait(text):
        if not options.yes:
            input(f"\n{text} ")

    problem = wrong_python(sys.version_info[:2], 64 if sys.maxsize > 2**32 else 32)
    if problem:
        other = another_python()
        if other:
            return subprocess.run([*other, os.path.abspath(__file__), *argv]).returncode
        print(problem)
        wait("Press Enter to close this window.")
        return 1
    try:
        folder = options.folder.absolute()
        system = {"win32": Windows, "darwin": Mac}.get(sys.platform, Linux)(folder)
        source = Path(__file__).resolve().parent
        if options.newest or source == folder.resolve():  # this is the copy for updates
            update(folder, system, _fetch)
            wait("Press Enter to close this window.")
            return 0
        version, now = version_of(source), installed(folder)[0]
        system.say(f"This installs {NAME} {version} in the folder {folder}.")
        if now:
            system.say(f"You have version {_plain(now)}. Your settings and your balance stay as they are.")
        system.say("It needs the internet, 1.5 GB of room and a few minutes.")
        wait("Press Enter to go on, or close this window to leave everything as it is.")
        install(source, folder, system, by_hand=not options.yes)
        system.say(f"\nDone. {system.found}")
        if now:
            system.say(
                "If the app is open now, that is still the version before. Close it and start it again."
            )
        system.say(system.newer)
        if not options.yes:
            wait("Press Enter to start it now, or close this window.")
            system.start(NAME)
        return 0
    except Trouble as trouble:
        print(f"\n{trouble}")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing has changed.")
        return 1
    except Exception:
        traceback.print_exc()
        print("\nThat should not happen. Nothing of yours is lost. The lines above say what went wrong.")
    wait("Press Enter to close this window.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
