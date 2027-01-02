"""One file with all that is needed to find out why something went wrong."""

import io
import json
import os
import platform
import time
import unicodedata
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from blackjack_coach import __version__, paths
from blackjack_coach.app import problem as problem_module
from blackjack_coach.app.eyes import Snapshot
from blackjack_coach.app.problem import Evidence, save
from blackjack_coach.app.story import Told
from blackjack_coach.config import AppConfig, from_dict
from blackjack_coach.interfaces import CardSeen, DetectedCard, HandView, PanelState, Rect, Zone
from blackjack_coach.learning import CorrectionStore

NOW = time.mktime((2027, 1, 1, 14, 32, 5, 0, 0, -1))
REGION = Rect(100, 50, 64, 48)
PANEL = cv2.imencode(".png", np.full((6, 4, 3), 200, np.uint8))[1].tobytes()


def a_picture(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (REGION.h, REGION.w, 3), np.uint8)


def a_card(label: str, **more) -> DetectedCard:
    return DetectedCard(Rect(5, 6, 7, 8), label, 0.9, Zone.PLAYER, ((label, 0.9), ("3", 0.1)), **more)


SHOTS = (
    Snapshot(
        70.0,
        REGION,
        a_picture(1),
        (a_card("5", patch=np.zeros((3, 3))),),
        (CardSeen(1, "5", Zone.PLAYER, 69.5),),
    ),
    Snapshot(99.0, REGION, a_picture(2), (a_card("5"), a_card("K")), ()),
)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path / "data"))
    return tmp_path


def evidence(**more) -> Evidence:
    known = Evidence(
        taken=NOW,
        clock=100.0,
        config=AppConfig(),
        state=PanelState(status="Watching the table", hands=(HandView((), 16, False, False, "playing"),)),
        panel=PANEL,
        shots=SHOTS,
        story=(
            Told(68.0, "begins", {"manual": False}),
            Told(69.5, "handle", CardSeen(1, "5", Zone.PLAYER, 69.5)),
        ),
        journal=("CardSeen(1)", "_Confirmed(1)"),
        screens=("Screen 1: a large one",),
    )
    return replace(known, **more)


def opened(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as file:
        assert file.testzip() is None
        return {name: file.read(name) for name in file.namelist()}


def test_all_of_it_is_in_one_file(home):
    paths.log_file().write_text("a line\n", encoding="utf-8")
    path = save(evidence(), "the 5 was a 3")
    assert path == home / "data" / "problems" / "problem-2027-01-01-143205.zip"
    assert list(opened(path)) == [
        "problem.txt",
        "panel.png",
        "panel.json",
        "table-01.png",
        "table-02.png",
        "table.json",
        "story.jsonl",
        "journal.txt",
        "settings.json",
        "app.log",
    ]


def test_it_lies_on_the_desktop_if_there_is_one(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "desktop", lambda: tmp_path)
    path = save(evidence(), "")
    assert path == tmp_path / "problem-2027-01-01-143205.zip"
    assert [file.name for file in tmp_path.iterdir() if file.is_file()] == [path.name]


def test_a_desktop_that_cannot_be_written_to_costs_nothing(tmp_path, monkeypatch):
    """Windows can guard it against programs that it does not know, and a company can keep it on a drive far away."""
    desktop, write = tmp_path / "Desktop", Path.write_bytes
    desktop.mkdir()

    def guarded(self, content):
        if self.parent == desktop:
            raise PermissionError(13, "Permission denied", str(self))
        return write(self, content)

    monkeypatch.setattr(paths, "desktop", lambda: desktop)
    monkeypatch.setattr(Path, "write_bytes", guarded)
    path = save(evidence(), "it took me a minute to write this")
    assert path.parent == paths.problems_dir() and not [*desktop.iterdir()]
    assert b"it took me a minute" in opened(path)["problem.txt"]


def test_it_says_what_the_user_wrote_and_what_runs_where():
    text = opened(save(evidence(), "the 5\nwas a 3 ♥"))["problem.txt"].decode()
    for said in (
        "2027-01-01 14:32:05",
        "the 5\n",
        "was a 3 ♥",
        "Screen 1: a large one",
        "The clock showed 100.0",
    ):
        assert said in text
    assert f"Blackjack Coach {__version__}" in text and f"Python {platform.python_version()}" in text


def test_it_says_that_the_user_wrote_nothing():
    assert "(nothing)" in opened(save(evidence(), " \n "))["problem.txt"].decode()


def test_the_pictures_are_exactly_what_was_seen():
    """A card is read by single pixels, so nothing may be lost."""
    files = opened(save(evidence(), ""))
    for n, shot in enumerate(SHOTS, 1):
        picture = cv2.imdecode(np.frombuffer(files[f"table-{n:02}.png"], np.uint8), cv2.IMREAD_COLOR)
        assert np.array_equal(picture, shot.picture)
    assert files["panel.png"] == PANEL


def test_for_every_picture_it_says_what_was_read_in_it():
    first, newest = json.loads(opened(save(evidence(), ""))["table.json"])
    assert first["file"] == "table-01.png" and newest["file"] == "table-02.png"
    assert first["seconds_before"] == 30.0 and newest["seconds_before"] == 1.0
    assert first["region"] == {"is": "Rect", "x": 100, "y": 50, "w": 64, "h": 48}
    (card,) = first["cards"]
    assert (
        card["label"] == "5" and card["zone"] == "player" and card["candidates"] == [["5", 0.9], ["3", 0.1]]
    )
    assert "patch" not in card, "the picture shows it already"
    (event,) = first["events"]
    assert event["is"] == "CardSeen" and event["card_id"] == 1 and event["label"] == "5"
    assert [c["label"] for c in newest["cards"]] == ["5", "K"] and newest["events"] == []
    assert not newest["failed"]


@pytest.mark.parametrize(("room", "left_out"), [(3, 0), (2, 1), (0, 2)])
def test_it_stays_small_enough_to_be_attached_to_a_message(monkeypatch, room, left_out):
    """The oldest pictures are left out first, and the newest one never is. What was read in them is always there."""
    shots = (SHOTS[0], replace(SHOTS[0], t=80.0, picture=a_picture(3)), SHOTS[1])
    size = max(
        len(content) for name, content in opened(save(evidence(shots=shots), "")).items() if "table-" in name
    )
    monkeypatch.setattr(problem_module, "_PICTURES_ROOM", room * size)
    files = opened(save(evidence(shots=shots), ""))
    names = ["table-01.png", "table-02.png", "table-03.png"][left_out:]
    assert [name for name in files if name.startswith("table-")] == names
    read = json.loads(files["table.json"])
    assert [shot["file"] for shot in read] == [None] * left_out + names
    assert [len(shot["cards"]) for shot in read] == [1, 1, 2]


def test_it_holds_what_the_app_knew():
    files = opened(save(evidence(), ""))
    panel = json.loads(files["panel.json"])
    assert panel["status"] == "Watching the table" and panel["hands"][0]["total"] == 16
    story = [json.loads(line) for line in files["story.jsonl"].decode().splitlines()]
    assert [(entry["t"], entry["how"]) for entry in story] == [(68.0, "begins"), (69.5, "handle")]
    assert story[1]["what"]["is"] == "CardSeen" and story[1]["what"]["label"] == "5"
    assert files["journal.txt"].decode().splitlines() == ["CardSeen(1)", "_Confirmed(1)"]
    assert from_dict(json.loads(files["settings.json"])) == AppConfig()


def test_without_a_table_there_are_no_pictures():
    files = opened(save(evidence(shots=()), "wrong advice"))
    assert not [name for name in files if name.startswith("table")]


def test_of_the_log_it_has_the_end(monkeypatch):
    monkeypatch.setattr(problem_module, "_LOG", 1000)
    paths.log_file().write_text("".join(f"line {n}\n" for n in range(5000)), encoding="utf-8")
    text = opened(save(evidence(), ""))["app.log"].decode()
    assert text.endswith("line 4999\n") and len(text) <= 1000 and text.startswith("line ")


def test_a_log_that_was_begun_anew_a_moment_ago_is_not_all():
    paths.log_file().with_name("app.log.1").write_text("what led to it\n", encoding="utf-8")
    paths.log_file().write_text("new\n", encoding="utf-8")
    assert opened(save(evidence(), ""))["app.log"].decode() == "what led to it\nnew\n"


@pytest.mark.parametrize(
    "written",
    [
        r"C:\Users\Pat Smith\AppData\x.py",
        r"c:\users\pat smith\AppData\x.py",
        "C:/Users/Pat Smith/AppData/x.py",
        r"'C:\\Users\\Pat Smith\\AppData\\x.py'",
    ],
)
def test_the_name_of_the_user_is_left_out(monkeypatch, written):
    """It is in the path of every file that the log speaks of."""

    class Home:
        def __str__(self):
            return r"C:\Users\Pat Smith"

    monkeypatch.setattr(problem_module.Path, "home", lambda: Home())
    paths.log_file().write_text(f"File {written}, line 3\n", encoding="utf-8")
    files = opened(save(evidence(journal=(f"read {written}",), screens=(f"runs in {written}",)), ""))
    for name in ("app.log", "journal.txt", "problem.txt"):
        text = files[name].decode()
        assert "smith" not in text.lower() and "~" in text and "x.py" in text


@pytest.mark.parametrize("name", ["Łuk Żółw", "José", "Jose\u0301", "O'Neil", "Zoë & Co"])
@pytest.mark.parametrize("folder", ["C:\\Users\\", "/Users/"])
def test_no_name_is_left_in_any_way_of_writing_it(monkeypatch, folder, name):
    """JSON writes some letters as numbers, Python doubles the backslashes, and a Mac may take an é to pieces."""
    home = folder + name
    monkeypatch.setattr(problem_module.Path, "home", lambda: home)
    places = [f"{unicodedata.normalize(form, home)}{folder[-1]}x.py" for form in ("NFC", "NFD")]
    said = " and ".join([*places, *map(repr, places), *map(json.dumps, places)])
    paths.log_file().write_text(said, encoding="utf-8")
    told = Told(1.0, "handle", {"what": said})
    files = opened(save(evidence(state=PanelState(status=said), journal=(said,), story=(told,)), ""))
    for file in ("app.log", "journal.txt", "panel.json", "story.jsonl"):
        text = files[file].decode()
        assert text.count("x.py") == 6 and text.count("~") == 6, text


def test_the_cards_that_the_user_has_put_right_are_in_it():
    """They are pictures of this very table, and the user has said what they show."""
    store = CorrectionStore(paths.corrections_dir())
    store.add(np.zeros((32, 24), np.uint8), "5", "3", 0.8, "fixed")
    files = opened(save(evidence(), ""))
    names = [name for name in files if name.startswith("corrections/")]
    assert len(names) == 2 and "corrections/index.jsonl" in names
    assert json.loads(files["corrections/index.jsonl"])["label"] == "5"


def test_of_very_many_corrections_the_latest_are_enough(monkeypatch):
    monkeypatch.setattr(problem_module, "_CORRECTIONS", 250)
    folder = paths.corrections_dir()
    (folder / "index.jsonl").write_text("x" * 100, encoding="utf-8")
    for n in range(4):
        (folder / f"{n}.png").write_bytes(bytes(100))
        os.utime(folder / f"{n}.png", (n, n))
    names = [name for name in opened(save(evidence(), "")) if name.startswith("corrections/")]
    assert names == ["corrections/index.jsonl", "corrections/3.png"]


def test_the_model_that_was_retrained_here_is_in_it():
    for n in (1, 2, 10):
        (paths.models_dir() / f"ranks-{n}.npz").write_bytes(bytes([n]))
    files = opened(save(evidence(), ""))
    assert [name for name in files if name.endswith(".npz")] == ["ranks-10.npz"] and files[
        "ranks-10.npz"
    ] == b"\n"


def test_two_in_one_second_are_two_files():
    first, second = save(evidence(), "one"), save(evidence(), "two")
    assert (
        first != second and b"one" in opened(first)["problem.txt"] and b"two" in opened(second)["problem.txt"]
    )


def test_what_cannot_be_read_is_said_and_the_rest_is_there(monkeypatch):
    def locked(*_, **__):
        raise PermissionError("in use by another program")

    monkeypatch.setattr(problem_module, "_log", locked)
    files = opened(save(evidence(), "hm"))
    assert "app.log" not in files and "table.json" in files
    assert "app.log: in use by another program" in files["problem.txt"].decode()


def test_a_full_disk_leaves_no_half_file(monkeypatch):
    def full(*_, **__):
        raise OSError("no space left")

    monkeypatch.setattr(problem_module.zipfile.ZipFile, "writestr", full)
    with pytest.raises(OSError, match="no space"):
        save(evidence(), "")
    assert list(paths.problems_dir().iterdir()) == []


def test_the_file_can_be_read_without_unpacking_it():
    """Whoever gets it looks at it in memory: no name in it may lead out of a folder."""
    with zipfile.ZipFile(io.BytesIO(save(evidence(), "").read_bytes())) as file:
        assert all(not name.startswith(("/", "..")) and "\\" not in name for name in file.namelist())
