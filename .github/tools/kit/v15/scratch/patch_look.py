def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("src/blackjack_coach/paths.py", ('''def decision_log() -> Path:
''', '''def table_file() -> Path:
    """What the user's table looks like without cards, so that it can be found on another day."""
    return home() / "table.png"


def decision_log() -> Path:
'''), ('''def replace_file(path: Path, text: str) -> None:
    """All of it or nothing, also when the computer goes off in the middle."""
    fresh = path.with_suffix(".new")
    fresh.write_text(text, encoding="utf-8")
    fresh.replace(path)
''', '''def replace_file(path: Path, content: str | bytes) -> None:
    """All of it or nothing, also when the computer goes off in the middle."""
    fresh = path.with_suffix(".new")
    if isinstance(content, bytes):
        fresh.write_bytes(content)
    else:
        fresh.write_text(content, encoding="utf-8")
    fresh.replace(path)
'''))

patch("src/blackjack_coach/app/coach.py", ('''from ..ui.wording import a_card
from ..vision.rows import look_at
''', '''from ..ui.wording import a_card
from ..vision.memory import TableLook
from ..vision.rows import look_at
'''), ('''#: A message about something that happened stays so many seconds, and longer for a longer text.
''', '''#: What the table looks like goes on file so many seconds after the last time, if there is anything new to it.
_BETWEEN_LOOKS = 60.0
#: A message about something that happened stays so many seconds, and longer for a longer text.
'''), ('''def saved_order() -> bool:
''', '''def saved_look() -> TableLook | None:
    """What the table looked like when it was last seen. None if that is not known, and then it is learned again."""
    try:
        return TableLook.from_png(paths.table_file().read_bytes())
    except FileNotFoundError:
        return None
    except OSError:
        log.exception("The picture of the table cannot be read.")
        return None


def saved_order() -> bool:
'''), ('''        self._paused = False
        self._trouble = ""  # that keeps us from seeing
''', '''        self._look = saved_look()  # what is on file about the table
        self._look_kept = -inf  # when it was written
        self._paused = False
        self._trouble = ""  # that keeps us from seeing
'''), ('''        self.voice.close()
        self.eyes.stop(wait=1.0)
''', '''        self.voice.close()
        self._keep_look(at_once=True)
        self.eyes.stop(wait=1.0)
'''), ('''    def _type_cards(self) -> None:
        self.eyes.stop()
''', '''    def _type_cards(self) -> None:
        self._keep_look(at_once=True)
        self.eyes.stop()
'''), ('''        self._cover_windows()
        self.eyes.start(self.config.vision.calibration, self.config.vision, just_chosen=just_chosen)
        self._remember(start_mode=Mode.SCREEN)
''', '''        self._cover_windows()
        if just_chosen:
            self._forget_look()
        else:
            self._keep_look(at_once=True)
        vision = self.config.vision
        self.eyes.start(vision.calibration, vision, just_chosen=just_chosen, look=self._look)
        self._remember(start_mode=Mode.SCREEN)
'''), ('''    def _tick(self) -> None:
        """Messages come and go with time."""
        if self._find_status() != self._status:
            self.refresh_soon()
''', '''    def _tick(self) -> None:
        """Messages come and go with time, and the table gets to be known better."""
        self._keep_look()
        if self._find_status() != self._status:
            self.refresh_soon()
'''), ('''    def _with_files(self, complaint: str, job: Callable[[], None]) -> None:
''', '''    def _keep_look(self, *, at_once: bool = False) -> None:
        """Write down what the table looks like by now, so that it is found again when the app is next started,
        wherever it is then."""
        look, now = self.eyes.look, time.monotonic()
        if look is None or (self._look is not None and look.picture is self._look.picture):
            return
        if at_once or now - self._look_kept >= _BETWEEN_LOOKS:
            self._look, self._look_kept = look, now
            self._with_files(
                "The picture of the table could not be saved",
                lambda: paths.replace_file(paths.table_file(), look.as_png()),
            )

    def _forget_look(self) -> None:
        """It is another table, or there is something wrong with what is known about it."""
        self._look, self._look_kept = None, -inf
        self._with_files(
            "The picture of the last table could not be deleted",
            lambda: paths.table_file().unlink(missing_ok=True),
        )

    def _with_files(self, complaint: str, job: Callable[[], None]) -> None:
'''), ('''            return Level.OK, "No cards for a while. If the table has moved, choose it again in the menu."
''', '''            return Level.OK, "No cards for a while. If there are cards on the table, choose it again in the menu."
'''))

patch("src/blackjack_coach/app/eyes.py", ('''_OUT_OF_SIGHT = "The table is out of sight. If it looks different now, choose it again in the menu."
''', '''_OUT_OF_SIGHT = (
    "The table is out of sight. I am looking for it. If it looks different now, choose it again in the menu."
)
'''))
patch("src/blackjack_coach/vision/capture.py", ('''"The chosen part is not on any screen now. Please choose the table again."''', '''"The chosen part is not on any screen now. If I do not find the table, choose it again in the menu."'''))

patch("tests/app/test_coach.py", ('''def test_a_table_that_was_out_of_sight_is_said_to_be_found(watching):
    watching.eyes.trouble.emit("The table is out of sight.")
    watching.eyes.moved.emit(Rect(200, 100, 875, 625))
    watching.eyes.trouble.emit("")
    assert watching.settled().status == "I have found the table."
    watching.files_written()
    assert load(paths.config_file()).vision.calibration == replace(TABLE, region=Rect(200, 100, 875, 625))
''', '''def test_the_table_is_remembered_in_the_size_it_has_now(watching):
    """The zoom of the browser was changed."""
    there = Rect(200, 100, 875, 625)
    watching.eyes.moved.emit(there)
    assert watching.settled().status == "The table has moved. I am following it."
    watching.files_written()
    assert load(paths.config_file()).vision.calibration == replace(TABLE, region=there)
'''))
