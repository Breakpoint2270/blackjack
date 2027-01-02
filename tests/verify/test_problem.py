"""A file made by "Report a problem" is read again: its pictures, and the game in it."""

import json
import struct
import typing
import zipfile
import zlib
from dataclasses import fields, replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from blackjack_coach.app import problem as reporting
from blackjack_coach.app.eyes import Snapshot
from blackjack_coach.app.problem import Evidence
from blackjack_coach.app.session import AnswerIsDone, GameSession
from blackjack_coach.app.story import Told, as_line
from blackjack_coach.config import AppConfig, VisionConfig
from blackjack_coach.interfaces import (
    Action,
    AddCard,
    AppCommand,
    Calibration,
    CardSeen,
    CorrectCard,
    HandsLayout,
    HandView,
    NewRound,
    PanelState,
    Rect,
    ReportAction,
    Rules,
    Shuffle,
    TableEvent,
    Undo,
    UserCommand,
    Zone,
)
from blackjack_coach.verify import problem as tool
from blackjack_coach.vision.ranks import built_in
from blackjack_coach.vision.reader import CardReader

from ..vision.felt import Felt

REGION = Rect(40, 30, 900, 600)
TABLE = Calibration(REGION, (0, 0, 1, 0.5), (0, 0.5, 0.6, 1))
GIVEN = (
    ("first_look", (CardSeen(1, "5", Zone.PLAYER, 1.0), CardSeen(2, "K", Zone.DEALER, 1.2))),
    ("handle", CardSeen(3, "8", Zone.PLAYER, 1.4, joins=1, candidates=(("8", 0.7), ("6", 0.3)))),
    ("handle", HandsLayout(((1, 3),))),
    ("handle", CorrectCard(3, "6")),
    ("handle", AnswerIsDone(Action.HIT)),
    ("handle", CardSeen(4, "9", Zone.PLAYER, 5.0, joins=1)),
    ("handle", NewRound(9.0)),
    ("set_rules", Rules(decks=6)),
    ("handle", CardSeen(5, "A", Zone.PLAYER, 10.0)),
    ("handle", CardSeen(6, "A", Zone.DEALER, 11.0)),
    ("handle", Undo()),
)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BLACKJACK_COACH_HOME", str(tmp_path / "data"))
    return tmp_path


def a_game(given=GIVEN) -> GameSession:
    session = GameSession(Rules(), manual=False)
    for how, what in given:
        getattr(session, how)(what)
    session.auto_target = False
    return session


def a_file(session: GameSession, shots=(), **state):
    """What the button makes of this game."""
    known = {"cards_seen": session.cards_seen, "running_count": session.running_count}
    config = AppConfig(vision=VisionConfig(calibration=TABLE))
    evidence = Evidence(
        taken=0.0,
        clock=20.0,
        config=config,
        state=PanelState(**known | state),
        panel=b"",
        shots=shots,
        story=session.story.told,
        journal=session.journal,
        screens=(),
    )
    return reporting.save(evidence, "the 8 was a 6")


def a_picture(*cards: tuple[str, int, int]) -> Snapshot:
    felt = Felt(REGION.w, REGION.h)
    for text, x, y in cards:
        felt.card(text, x, y, 150)
    picture = felt.picture()
    return Snapshot(18.0, REGION, picture, CardReader(TABLE, built_in()).observe(picture, 1.0).cards)


@pytest.mark.parametrize(
    "kind", [*typing.get_args(TableEvent.__value__), *typing.get_args(UserCommand.__value__), AnswerIsDone]
)
def test_everything_that_is_put_into_a_game_can_be_read_again(kind):
    if kind is AppCommand:  # it never gets there
        return
    hints = typing.get_type_hints(kind)
    plain = {name: st.none() for name in ("patch", "picture") if name in hints}
    plain |= {
        name: st.floats(allow_nan=False, allow_infinity=False) for name, h in hints.items() if h is float
    }

    @given(st.builds(kind, **plain))
    def there_and_back(thing):
        assert tool.as_told(as_line(Told(1.5, "handle", thing))) == Told(1.5, "handle", thing)

    there_and_back()


def test_a_game_comes_to_the_same_when_it_is_played_again():
    session = a_game()
    steps = [*tool.play_again(tool.open_file(a_file(session)).story)]
    assert [step.how for step, _ in steps] == [entry.how for entry in session.story.told]
    again = steps[-1][1]
    assert again.journal == session.journal
    assert (again.cards_seen, again.running_count, again.rules) == (5, session.running_count, Rules(decks=6))
    assert not again.auto_target


def test_every_step_is_told_with_what_it_leads_to(capsys):
    assert tool.main([str(a_file(a_game()))]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "the 8 was a 6" in lines
    steps = [line for line in lines if line.startswith(" ") and "|" in line]
    assert len(steps) == len(GIVEN) + 2
    (corrected,) = (line for line in steps if "CorrectCard" in line)
    assert "card_id=3, label='6'" in corrected and corrected.endswith("| 5 6 : K | 3 cards, count +1")


def test_it_says_whether_the_panel_showed_the_same(capsys):
    assert tool.main([str(a_file(a_game()))]) == 0
    assert "The panel showed the same." in capsys.readouterr().out
    assert tool.main([str(a_file(a_game(), cards_seen=7))]) == 1
    assert "cards_seen: 7 on the panel, 5 when played again" in capsys.readouterr().out


def test_the_hands_on_the_panel_are_compared_as_well(capsys):
    session = a_game(GIVEN[:-5])
    hands = session.hand_views(lambda query: None)
    dealer = session.dealer_cards
    assert tool.main([str(a_file(session, hands=hands, dealer=dealer))]) == 0
    wrong = (replace(hands[0], total=12),)
    assert tool.main([str(a_file(session, hands=wrong, dealer=dealer))]) == 1
    assert "my hands: 12 on the panel, 20 when played again" in capsys.readouterr().out


def test_a_picture_that_is_read_as_before_is_no_news(capsys):
    shot = a_picture(("Ks", 400, 60), ("5h", 300, 380), ("3c", 420, 380))
    assert tool.main([str(a_file(a_game(), (shot,)))]) == 0
    out = capsys.readouterr().out
    assert "table-01.png, 2.0 s before: 5 3 : K" in out and "now read" not in out


def test_what_is_read_otherwise_now_is_pointed_out(capsys):
    shot = a_picture(("Ks", 400, 60), ("5h", 300, 380), ("3c", 420, 380))
    wrong = tuple(replace(card, label="5") if card.label == "3" else card for card in shot.cards)
    assert tool.main([str(a_file(a_game(), (replace(shot, cards=wrong),)))]) == 1
    out = capsys.readouterr().out
    assert "table-01.png, 2.0 s before: 5 5 : K" in out and "now read as 5 3 : K" in out


def another(path, **instead):
    """A good file with other contents under some names, or with nothing there."""
    good = a_file(a_game(), (a_picture(("5s", 360, 290)),))
    with zipfile.ZipFile(good) as file, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as made:
        for name in file.namelist():
            content = instead.get(name.partition(".")[0].replace("-", "_"), file.read(name))
            if content is not None:
                made.writestr(name, content)
    return path


def a_step(how, what) -> bytes:
    return json.dumps({"t": 1, "how": how, "what": what}).encode()


def a_huge_picture() -> bytes:
    """A hundred bytes that say that they are a picture of 30,000 times 30,000 pixels."""
    about = b"IHDR" + struct.pack(">IIBBBBB", 30_000, 30_000, 1, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + about + struct.pack(">I", zlib.crc32(about))


@pytest.mark.parametrize(
    "instead",
    [
        {"settings": None},
        {"settings": b'{"no such thing": 1}'},
        {"panel": b"[" * 100_000 + b"]" * 100_000},
        {"table_01": b"no picture"},
        {"table_01": a_huge_picture()},
        {"story": a_step("close", None)},
        {"story": a_step("handle", 5)},
        {"story": a_step("handle", {"is": "Rules"})},
        {"story": a_step("handle", {"is": "AddCard", "value": "ace"})},
        {"story": a_step("handle", {"is": "AddCard", "value": 1, "price": 2})},
        {"story": a_step("handle", {"is": "HandsCleared", "hands": [[1, "two"]]})},
        {"story": a_step("handle", {"is": "HandsCleared", "hands": 7})},
        {"story": a_step("first_look", {"is": "AddCard", "value": 1})},
        {"story": a_step("set_manual", "yes")},
        {"story": a_step("begins", {"rules": {"is": "Rules"}, "manual": True, "x": 1})},
        {"story": a_step("begins", {"rules": None, "manual": True})},
        {"story": a_step("begins", None)},
    ],
    ids=lambda instead: " ".join(f"{name}: {content!r:.50}" for name, content in instead.items()),
)
def test_a_file_that_is_something_else_is_refused(tmp_path, capsys, instead):
    assert tool.main([str(another(tmp_path / "x.zip", **instead))]) == 2
    out, err = capsys.readouterr()
    assert err.startswith("This is not a file that can be looked into: ") and not out


def test_what_is_no_archive_is_refused(tmp_path, capsys, monkeypatch):
    nothing, text, large = tmp_path / "1.zip", tmp_path / "2.zip", another(tmp_path / "3.zip")
    text.write_bytes(b"hello")
    monkeypatch.setattr(tool, "_LARGEST", 10)
    assert [tool.main([str(path)]) for path in (nothing, text, large)] == [2, 2, 2]


def test_pictures_that_are_too_large_together_are_refused(tmp_path, capsys, monkeypatch):
    """The same small picture can be named a thousand times."""
    path = another(tmp_path / "x.zip")
    assert tool.main([str(path)]) in (0, 1)
    monkeypatch.setattr(tool, "_MOST_PIXELS", 2 * REGION.w * REGION.h)
    with zipfile.ZipFile(path) as file:
        read = json.loads(file.read("table.json"))
    assert tool.main([str(another(tmp_path / "2.zip", table=json.dumps(2 * read)))]) in (0, 1)
    assert tool.main([str(another(tmp_path / "3.zip", table=json.dumps(3 * read)))]) == 2


def test_a_text_cannot_take_over_the_terminal(tmp_path, capsys):
    """Whatever is no letter could change its title, fill the clipboard or hide a line."""
    words = "\x1b]0;title\x07 hidden\x1b[2J\x9b8m\r and so on\nthe 5 was a 3 ♥\n"
    tool.main([str(another(tmp_path / "x.zip", problem=words.encode()))])
    out = capsys.readouterr().out
    assert "the 5 was a 3 ♥\n" in out and not set(out) & set("\x1b\x07\x9b\r")


def test_nothing_but_the_game_is_started_by_a_story():
    """The file comes from somebody else."""
    for how in ("__init__", "story", "_do", "collect_decisions", "close"):
        with pytest.raises(ValueError):
            tool.as_told(json.dumps({"t": 1.0, "how": how, "what": None}))
    for name in ("GameSession", "Path", "AppCommand", "nothing"):
        with pytest.raises(ValueError):
            tool.as_told(json.dumps({"t": 1.0, "how": "handle", "what": {"is": name}}))


def test_all_fields_of_a_hand_that_are_compared_exist():
    assert {"total", "cards"} <= {field.name for field in fields(HandView)}


def test_commands_without_anything_to_say_are_read_too():
    for thing in (Undo(), Shuffle(), AddCard(3), ReportAction(Action.STAND)):
        assert tool.as_told(as_line(Told(0.0, "handle", thing))).what == thing
