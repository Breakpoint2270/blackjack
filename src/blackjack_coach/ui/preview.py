"""Pictures of every window in every state, without a screen:

    python -m blackjack_coach.ui.preview --out pictures

They are for the README and for looking at the design. The windows are the real ones; only the game in them
comes from ``samples``. ``QT_SCALE_FACTOR=2`` gives pictures twice as fine.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QRectF
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLineEdit

from ..config import AppConfig
from ..interfaces import Action, CardView, Rules, SurrenderRule, Zone
from .pad import ManualPad
from .panel import SidePanel
from .region import MonitorShot, RegionSelector
from .report import ReportWindow
from .review import Question, ReviewWindow
from .samples import panel_samples, report_samples, review_samples, table_picture
from .settings import TABS, SettingsDialog
from .theme import apply_theme


def pictures() -> Iterator[tuple[str, QPixmap]]:
    """(name, picture) one after the other. Nothing is ever shown on a screen."""
    yield from _panel()
    yield from _pad()
    yield from _report()
    yield from _review()
    yield from _selector()
    yield from _settings()


def _panel() -> Iterator[tuple[str, QPixmap]]:
    panel = SidePanel()
    samples = panel_samples()
    for name, state in samples.items():
        panel.render(state)
        yield f"panel-{name}", panel.grab()
    for name, state in samples.items():
        panel.render(replace(state, compact=True))
        yield f"small-{name}", panel.grab()
    decision = samples["stand"]
    panel.render(decision)
    panel.table.picked.emit(decision.hands[0].cards[1].card_id)
    yield "panel-correct-a-card", panel.grab()
    panel.picker.closed.emit()
    panel.table.add.emit(Zone.DEALER, None)
    panel.render(replace(decision, added=(CardView(-1, "10", typed=True), CardView(-2, "5", typed=True))))
    yield "panel-add-a-card", panel.grab()
    panel.adding.closed.emit()
    panel.odds.past_wanted.emit()
    yield "panel-last-round", panel.grab()
    panel.past.add.emit(Zone.PLAYER, None)
    yield "panel-add-to-last-round", panel.grab()


def _pad() -> Iterator[tuple[str, QPixmap]]:
    pad = ManualPad()
    samples = panel_samples()
    for name, sample in (
        ("empty", "idle-manual"),
        ("dealer-next", "waiting-manual"),
        ("decision", "stand"),
        ("insurance", "insurance-good"),
        ("split", "four-hands"),
    ):
        pad.render(samples[sample])
        yield f"pad-{name}", pad.grab()
    pad.set_rules(Rules(surrender=SurrenderRule.LATE))
    pad.render(samples["five-options"])
    yield "pad-surrender", pad.grab()


def _report() -> Iterator[tuple[str, QPixmap]]:
    report = ReportWindow()
    samples = report_samples()
    for name, state in samples.items():
        report.render(state)
        yield f"report-{name}", report.grab()
    report.render(samples["normal"])
    report.chart.point_at(40)
    yield "report-read", report.grab()
    report.look(table=True)
    yield "report-table", report.grab()
    report.look(whole=True)
    yield "report-table-of-sessions", report.grab()
    report.look(table=False)
    yield "report-all-sessions", report.grab()


def _review() -> Iterator[tuple[str, QPixmap]]:
    review = ReviewWindow()
    samples = review_samples()
    for name, state in samples.items():
        review.render(state)
        yield f"review-{name}", review.grab()
    everything = samples["normal"].everything
    assert everything is not None
    review.render(samples["normal"])
    review.look(whole=False)
    yield "review-this-session", review.grab()
    review.look(whole=True)
    sixteen, insurance = (
        next(habit for habit in everything.habits if (habit.best is best))
        for best in (Action.HIT, Action.STAND)
    )
    review.begin([Question(sixteen.example, sixteen.times), Question(insurance.example, insurance.times)])
    yield "review-ask", review.grab()
    review.practice.answer(Action.STAND)
    yield "review-wrong", review.grab()
    review.practice.say_misread()
    yield "review-misread", review.grab()
    review.practice.ask_next()
    yield "review-ask-insurance", review.grab()
    review.practice.answer(Action.INSURANCE)
    yield "review-insurance", review.grab()
    review.practice.ask_next()
    review.practice.answer(Action.HIT)
    yield "review-right", review.grab()
    review.practice.ask_next()
    review.practice.answer(Action.STAND)
    review.practice.ask_next()
    yield "review-score", review.grab()


def _selector() -> Iterator[tuple[str, QPixmap]]:
    main = MonitorShot(0, 0, 1280, 800, table_picture(1280, 800))
    second = MonitorShot(1280, 0, 800, 600, table_picture(800, 600))
    selector = RegionSelector([main, second])
    for sheet in selector.sheets:
        sheet.resize(sheet.shot.width, sheet.shot.height)
    yield "selector-other-monitor", selector.sheets[1].grab()
    boxes = (
        ("table", QRectF(184, 136, 752, 530)),
        ("dealer", QRectF(400, 150, 330, 140)),
        ("my-cards", QRectF(400, 440, 330, 214)),
    )
    for number, (name, box) in enumerate(boxes, start=1):
        yield f"selector-{number}-{name}-suggested", selector.current.grab()
        selector.selection.draw(box)
        selector.refresh()
        yield f"selector-{number}-{name}", selector.current.grab()
        selector.accept()


def _settings() -> Iterator[tuple[str, QPixmap]]:
    dialog = SettingsDialog(AppConfig())
    for number, (name, _) in enumerate(TABS):
        dialog.tabs.setCurrentIndex(number)
        yield f"settings-{name.lower().replace(' ', '-')}", dialog.grab()
    for key, text in (("betting.bankroll", "lots"), ("betting.min_bet", "600"), ("vision.fps", "500")):
        editor = dialog.rows[key].editor
        assert isinstance(editor, QLineEdit)
        editor.setText(text)
    dialog.accept()
    yield "settings-refused", dialog.grab()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackjack_coach.ui.preview", description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="folder for the PNG files")
    out: Path = parser.parse_args(argv).out
    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
        apply_theme(app)
    out.mkdir(parents=True, exist_ok=True)
    for name, picture in pictures():
        file = out / f"{name}.png"
        if not picture.save(str(file)):
            raise OSError(f"could not write {file}")
        print(file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
