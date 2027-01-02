"""Plays a beginner who installs the app with install.py, starts it with its icon and updates it, on a real computer.

install_check.py short|full FOLDER_OF_THE_REPOSITORY
"""

import base64
import functools
import http.server
import io
import json
import os
import pathlib
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile

WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
NAME = "Blackjack Coach"
REPO = pathlib.Path(sys.argv[2]).resolve()
HOME = pathlib.Path.home()
FOLDER = HOME / "BlackjackCoach"
WORK = pathlib.Path(tempfile.mkdtemp(prefix="install check "))
DOWNLOADS = WORK / "Downloads (new) ü"
failures = []


def check(what, ok, more=""):
    print(f"{'PASS' if ok else 'FAIL'} {what}{f': {more}' if more != '' else ''}", flush=True)
    if not ok:
        failures.append(what)


def section(text):
    print(f"\n==== {text}", flush=True)


# .. the download ..


def download(version, needs=""):
    """An unpacked ZIP file of this version, as GitHub makes it."""
    place = DOWNLOADS / f"{version}{'-broken' if needs else ''}"
    packed = subprocess.run(
        ["git", "archive", "--format=zip", "--prefix=blackjack-main/", "HEAD"], cwd=REPO, capture_output=True, check=True
    ).stdout
    zipfile.ZipFile(io.BytesIO(packed)).extractall(place)
    source = place / "blackjack-main"
    for file, pattern in (
        ("pyproject.toml", r'^version = ".*"'),
        ("src/blackjack_coach/__init__.py", r'^__version__ = ".*"'),
    ):
        text = (source / file).read_text(encoding="utf-8")
        word = pattern.split(" ")[0][1:]
        text, n = re.subn(pattern, f'{word} = "{version}"', text, flags=re.M)
        assert n == 1, file
        if needs and file == "pyproject.toml":
            text = text.replace("dependencies = [\n", f'dependencies = [\n    "{needs}",\n', 1)
        (source / file).write_text(text, encoding="utf-8")
    return source


class Newest(http.server.BaseHTTPRequestHandler):
    """GitHub, as far as the update needs it."""

    source = None

    def do_GET(self):
        if self.source is None:
            self.send_error(404)
            return
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as file:
            for path in self.source.rglob("*"):
                file.write(path, pathlib.Path("blackjack-main") / path.relative_to(self.source))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data.getvalue())

    def log_message(self, *args):
        pass


class Server(http.server.ThreadingHTTPServer):
    def server_bind(self):
        """Without asking for the name of this computer, which makes a Mac ask about the local network."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", self.server_address[1]


# .. what the user does ..


def run(command, text="", **more):
    began = time.monotonic()
    done = subprocess.run([str(c) for c in command], input=text, capture_output=True, text=True, errors="replace", **more)
    return done, time.monotonic() - began


def installer(script, *options, text="", python=sys.executable, show=12, env=None):
    done, took = run([python, script, *options], text, cwd=pathlib.Path(script).parent, env=env)
    out = (done.stdout + done.stderr).strip().splitlines()
    for line in [*out[:show], "...", *out[-show:]] if len(out) > 2 * show else out:
        print("   |", line[:230])
    print(f"   exit code {done.returncode} after {took:.0f} s", flush=True)
    return done


def python_of(version):
    return FOLDER / "versions" / version / ("Scripts/python.exe" if WINDOWS else "bin/python")


def icons():
    """What every icon starts."""
    if WINDOWS:
        code = (
            "$s = New-Object -ComObject WScript.Shell; "
            "$f = @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop')); "
            f"Get-ChildItem $f -Recurse -Filter '*{NAME}*.lnk' | ForEach-Object {{ $l = $s.CreateShortcut($_.FullName); "
            "@{file=$_.FullName; target=$l.TargetPath; arguments=$l.Arguments; folder=$l.WorkingDirectory; "
            "picture=$l.IconLocation} | ConvertTo-Json -Compress }"
        )
        out = run(["powershell", "-NoProfile", "-Command", code])[0].stdout
        return [json.loads(line) for line in out.splitlines() if line.strip()]
    if MAC:
        places = [p for folder in (FOLDER, HOME / "Desktop") for p in sorted(folder.glob("*.command"))]
        return [{"file": str(p), "target": p.read_text(encoding="utf-8").splitlines()[1]} for p in places]
    folder = HOME / ".local/share/applications"
    return [
        {"file": str(p), **dict(line.split("=", 1) for line in p.read_text(encoding="utf-8").splitlines() if "=" in line)}
        for p in sorted(folder.glob("*.desktop"))
    ]


def icon(name, desktop=False):
    for one in icons():
        file = pathlib.Path(one["file"])
        named = one.get("Name") or file.stem
        if named == name and (not (WINDOWS or MAC) or (file.parent.name == "Desktop") == desktop):
            return one
    return None


def double_click(one):
    if WINDOWS:
        os.startfile(one["file"])
    elif MAC:
        subprocess.run(["open", one["file"]], check=True)
    else:
        subprocess.run(["gio", "launch", one["file"]], check=True)


# .. what there is to see ..


def windows():
    """(title, class, process) of every window that can be seen."""
    if WINDOWS:
        import ctypes
        from ctypes import wintypes

        user, found = ctypes.windll.user32, []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def note(handle, _):
            if user.IsWindowVisible(handle):
                title, kind, process = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(300), wintypes.DWORD()
                user.GetWindowTextW(handle, title, 300)
                user.GetClassNameW(handle, kind, 300)
                user.GetWindowThreadProcessId(handle, ctypes.byref(process))
                if title.value:
                    found.append((title.value, kind.value, process.value, handle))
            return True

        user.EnumWindows(note, 0)
        return found
    if MAC:
        return []
    out = run(["xwininfo", "-root", "-tree"])[0].stdout
    return [(m[1], m[2], 0, 0) for m in re.finditer(r'0x\w+ "([^"]*)": \("([^"]*)"', out)]


def data_folder():
    if WINDOWS:
        return pathlib.Path(os.environ["LOCALAPPDATA"]) / "BlackjackCoach"
    return HOME / ("Library/Application Support/BlackjackCoach" if MAC else ".local/share/BlackjackCoach")


def log():
    file = data_folder() / "logs" / "app.log"
    return file.read_text(encoding="utf-8") if file.exists() else ""


def process():
    """The number of the running app, which its lock names."""
    try:
        return int((data_folder() / "running.lock").read_text().split("\n")[0])
    except (OSError, ValueError):
        return 0


def end_app():
    number = process()
    if number and WINDOWS:
        run(["taskkill", "/F", "/T", "/PID", number])
    elif number:
        try:
            os.kill(number, 2)
        except ProcessLookupError:
            number = 0
    time.sleep(2)
    return number


def tables():
    """The numbers of the practice tables that run."""
    if WINDOWS:
        return sorted({w[2] for w in windows() if w[0].startswith("Blackjack table")})
    return sorted(int(n) for n in run(["pgrep", "-f", "blackjack_coach.vision.mock_table"])[0].stdout.split())


def end_tables():
    for number in tables():
        if WINDOWS:
            run(["taskkill", "/F", "/T", "/PID", number])
        else:
            try:
                os.kill(number, 15)
            except ProcessLookupError:
                pass
    time.sleep(3)


def versions():
    return sorted(p.name for p in (FOLDER / "versions").iterdir())


def show(name, python):
    """A picture of the screen in the log, where it can be read from everywhere."""
    code = (
        "import sys, base64, cv2, mss, numpy as np\n"
        "with mss.MSS() as s: shot = np.asarray(s.grab(s.monitors[0]))[:, :, :3]\n"
        "small = cv2.resize(shot, (1100, round(1100 * shot.shape[0] / shot.shape[1])), interpolation=cv2.INTER_AREA)\n"
        "print(base64.b64encode(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 55])[1]).decode())"
    )
    done, _ = run([python, "-c", code])
    text = done.stdout.strip()
    if not text:
        print("no picture:", done.stderr[-300:])
    for n in range(0, len(text), 4000):
        print(f"PICTURE {name} {n // 4000:03d} {text[n : n + 4000]}", flush=True)


def start_and_look(one, version, name):
    """Double-click an icon, and see whether the panel comes."""
    before, began = len(log()), time.monotonic()
    double_click(one)
    seen = 0.0
    while time.monotonic() - began < 60 and not seen:
        time.sleep(0.25)
        up = f"Blackjack Coach {version} on Python" in log()[before:]
        if up and (MAC or any(title == NAME for title, *_ in windows())):
            seen = time.monotonic() - began
    check(f"{name}: the icon starts version {version}", bool(seen), f"{seen:.1f} s")
    time.sleep(6)
    print("   windows:", sorted({w[:2] for w in windows() if "lackjack" in w[0] or "ython" in w[0]}))
    new = log()[before:]
    for line in new.splitlines():
        if " INFO " not in line:
            print("   log:", line[:230])
    check(f"{name}: no error in the log", "ERROR" not in new and "CRITICAL" not in new and "Traceback" not in new)
    show(name.replace(" ", "-"), python_of(version))
    return new


# .. the story ..


def first_installation():
    section("The download is opened inside the ZIP file")
    alone = WORK / "alone"
    alone.mkdir()
    shutil.copy(REPO / "install.py", alone)
    done = installer(alone / "install.py", text="\n\n\n")
    check("it says that the ZIP has to be unpacked", done.returncode == 1 and "npack it first" in done.stdout)
    check("and leaves nothing behind", not FOLDER.exists())

    section("The first installation, with a double click")
    source = download("1.6.0")
    done = installer(source / "install.py", "--yes", show=25)
    check("installed", done.returncode == 0)
    shutil.rmtree(source.parent)  # the download is not needed any more
    found = icons()
    for one in found:
        print("   icon:", one)
    there = [python_of("1.6.0")]
    check("the version lies in its own folder", there[0].exists())
    names = {pathlib.Path(one["file"]).stem.lower().replace("-", " ") for one in found}
    check(
        "the icons are there",
        names == {"blackjack coach", "update blackjack coach", "blackjack coach practice table"},
        names,
    )
    if WINDOWS:
        check("one on the desktop", icon(NAME, desktop=True) is not None)
        for one in found:
            picture = one["picture"].rsplit(",", 1)[0]
            check(f"its picture exists ({pathlib.Path(one['file']).name})", pathlib.Path(picture).exists(), picture)
    done, _ = run([there[0], "-m", "pip", "list", "--format=json"])
    has = {p["name"].lower().replace("_", "-"): p["version"] for p in json.loads(done.stdout)}
    tested = dict(
        line.strip().lower().replace("_", "-").split("==")
        for line in (REPO / "tested-versions.txt").read_text(encoding="utf-8").splitlines()
        if "==" in line
    )
    print("   parts:", has)
    other = {n: v for n, v in has.items() if n not in ("pip", "setuptools", "blackjack-coach") and tested.get(n) != v}
    check("every part has the version that was tested", not other, other)
    size = sum(p.stat().st_size for p in FOLDER.rglob("*") if p.is_file() and not p.is_symlink())
    print(f"   size: {size / 1e6:.0f} MB", flush=True)


def use_it():
    section("The app, started with its icon")
    print("   screen:", run([python_of("1.6.0"), "-c", "import mss; print(mss.MSS().monitors)"])[0].stdout.strip()[:200])
    start_and_look(icon(NAME, desktop=True) or icon(NAME), "1.6.0", "first start")
    if WINDOWS:
        section("The icon again, while the app is running")
        before = {w[3] for w in windows()}
        double_click(icon(NAME, desktop=True))
        box = None
        for _ in range(80):
            time.sleep(0.25)
            box = next((w for w in windows() if w[3] not in before and w[0] == NAME), None)
            if box:
                break
        check("a window says that it is running", box is not None, box)
        time.sleep(1)
        show("second-start", python_of("1.6.0"))
        if box:
            import ctypes

            ctypes.windll.user32.PostMessageW(box[3], 0x10, 0, 0)
            time.sleep(2)
            check("and goes away again", not any(w[3] == box[3] for w in windows()))
        code = "Get-CimInstance Win32_Process | Where-Object Name -like '*python*' | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId) $($_.CommandLine)\" }"
        print(run(["powershell", "-NoProfile", "-Command", code])[0].stdout)
        consoles = [w for w in windows() if w[1] in ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS")]
        print("   consoles:", consoles)
    section("The practice table")
    double_click(icon(f"{NAME} practice table"))
    time.sleep(12)
    print("   windows:", sorted({w[:2] for w in windows()}))
    show("practice-table", python_of("1.6.0"))


def updates():
    server = Server(("127.0.0.1", 0), Newest)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/main.zip"
    copy = FOLDER / "install.py"

    def look_for_updates(python, env=None):
        text = copy.read_text(encoding="utf-8")
        text, n = re.subn(r'^NEWEST = ".*"$', f'NEWEST = "{address}"', text, flags=re.M)
        assert n == 1
        copy.write_text(text, encoding="utf-8")
        return installer(copy, "--newest", text="\n\n", python=python, env=env)

    section("Nothing newer")
    Newest.source = download("1.6.0")
    done = look_for_updates(python_of("1.6.0"))
    check("it says so", done.returncode == 0 and "newest version" in done.stdout)

    section("The page does not exist, as for a private project")
    Newest.source = None
    done = look_for_updates(python_of("1.6.0"))
    check("it says what to do", done.returncode == 1 and "README" in done.stdout)

    section("An update, while the app is running")
    Newest.source = download("1.7.0")
    done = look_for_updates(python_of("1.6.0"))
    check("updated", done.returncode == 0 and python_of("1.7.0").exists() and python_of("1.6.0").exists())
    for one in icons():
        print("   icon:", one)
    check("a way back", icon(f"{NAME} (version before)") is not None)
    print("   ended the old one:", end_app())
    start_and_look(icon(NAME), "1.7.0", "after the update")
    end_app()
    start_and_look(icon(f"{NAME} (version before)"), "1.6.0", "the version before")
    end_app()

    section("An update that fails")
    Newest.source = download("1.8.0", needs="numpy==99.0")
    done = look_for_updates(python_of("1.7.0"))
    check("it says so", done.returncode == 1 and "1.7.0 is still there" in done.stdout + done.stderr)
    check("and leaves nothing behind", not python_of("1.8.0").parents[1].exists())
    start_and_look(icon(NAME), "1.7.0", "after the failure")

    section("Without internet")
    Newest.source = download("1.8.0")
    env = {**os.environ, "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""}
    done = look_for_updates(python_of("1.7.0"), env)
    check("it says so", done.returncode == 1 and "1.7.0 still works" in done.stdout)

    section("The next update, while the app is running and the practice table of the version before the last, too")
    before = tables()
    check("the old practice table is running", bool(before), before)
    done = look_for_updates(python_of("1.7.0"))
    check("updated", done.returncode == 0)
    if WINDOWS:
        check("the oldest stays, because it is running", versions() == ["1.6.0", "1.7.0", "1.8.0"], versions())
        whole = sum(1 for p in (FOLDER / "versions" / "1.6.0").rglob("*") if p.is_file())
        check("with all its files", whole > 1000, whole)
    else:
        check("the oldest has gone", versions() == ["1.7.0", "1.8.0"], versions())
    check("and the practice table goes on", tables() == before, tables())
    show("still-running", python_of("1.8.0"))
    end_app()
    end_tables()
    check("now it is closed", not tables(), tables())

    section("The same version once more, by hand")
    source = download("1.8.0") if not (DOWNLOADS / "1.8.0").exists() else DOWNLOADS / "1.8.0" / "blackjack-main"
    done = installer(source / "install.py", text="\n\n")
    check("installed again", done.returncode == 0 and python_of("1.8.0-2").exists())
    # The way back leads to another version, not to the same one.
    check("and only this one and the version before are left", versions() == ["1.7.0", "1.8.0-2"], versions())
    time.sleep(10)
    check("and started", process() != 0)
    show("installed-again", python_of("1.8.0-2"))
    end_app()
    server.shutdown()


def main():
    print(sys.version, sys.executable, FOLDER)
    story = [first_installation, use_it] if sys.argv[1] == "short" else [first_installation, use_it, updates]
    for part in story:
        try:
            part()
        except Exception:
            traceback.print_exc(file=sys.stdout)
            check(part.__name__, False, "stopped")
    end_app()
    print(f"\n{len(failures)} failed: {failures}" if failures else "\nall PASS")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
