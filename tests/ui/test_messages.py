"""Whatever the app has to say in a sentence can be read to its end, on the large panel and on the small one."""

import ast
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

import blackjack_coach
from blackjack_coach.interfaces import Level
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples

from .inspection import texts

SOURCE = Path(blackjack_coach.__file__).parent
#: Who says something in the panel's last lines. What retraining has come to is longer, but begins with the verdict.
SPEAKERS = (
    "__main__",
    "app/coach",
    "app/eyes",
    "app/rules_check",
    "app/workers",
    "ui/hotkeys",
    "vision/capture",
    "vision/watcher",
)
#: What stands in the gaps of a sentence, by the code of the gap, at its longest.
LONGEST = {
    "_first_line(problem)": "gdi32.GetDIBits() failed",
    "a_card(event.label)": "an ace",
    "aside.name": "settings.broken.json",
    "allowed": "allow 4 after splitting",
    "both": "twice, last in an earlier shoe",
    "cure": "Move it, or make it small with the arrow at its top.",
    "damaged[0].name": "ranks-20270102-213015.npz",
    "event.total": "21",
    "first[1]": "128",
    "last[1]": "129",
    "path.name": "ranks-20270102-213015.npz",
    "problem.place()": "the data folder, under problems",
    "rules.max_split_hands": "4",
    "self._shuffles.damaged[0].name": "20270102-213015.npz",
    "seen[found[-1]].hands": "3",
    "waiting": "12",
    "was": "queen",
    "what": "12 decisions",
    "where(found[-1])": "An earlier shoe",
    "where(hit[-1])": "An earlier shoe",
}
UNKNOWN = "{?}"
#: These stand somewhere else: in the terminal, or in the question about a shuffle.
ELSEWHERE = ("Live advice for your own", "Blackjack Coach ", UNKNOWN + ", but the table was out of sight")


def as_shown(text: ast.expr) -> str:
    if isinstance(text, ast.JoinedStr):
        pieces = (p.value for p in text.values)  # words, or the code of a gap
        return "".join(p if isinstance(p, str) else LONGEST.get(ast.unparse(p), UNKNOWN) for p in pieces)
    return text.value if isinstance(text, ast.Constant) and isinstance(text.value, str) else ""


def sentences(part: str) -> Iterator[str]:
    """Every text in this part of the app that reads like a sentence for the user."""
    tree = ast.parse((SOURCE / f"{part}.py").read_text(encoding="utf-8"))
    bodies = (n.body for n in ast.walk(tree) if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef))
    skipped = {id(b[0].value) for b in bodies if b and isinstance(b[0], ast.Expr)}  # what explains the code
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            skipped |= {id(piece) for piece in ast.walk(node) if piece is not node}
        if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("log."):
            skipped |= {id(piece) for piece in ast.walk(node)}
    for node in ast.walk(tree):
        text = "" if id(node) in skipped or not isinstance(node, ast.expr) else as_shown(node)
        if text.endswith(".") and text.count(" ") > 2 and "\n" not in text and not text.startswith(ELSEWHERE):
            yield text


MESSAGES = sorted({text for part in SPEAKERS for text in sentences(part)})


def test_the_messages_are_found():
    for known in (
        "The table has moved. I am following it.",
        "The panel covers part of the table. Move it, or make it small with the arrow at its top.",
        "12 decisions cannot be saved for now. Is the disk full? I will go on trying.",
        "An earlier shoe: the dealer hit a soft 17. Your settings say the dealer stands on it.",
        "ranks-20270102-213015.npz cannot be read now, so I go on without it. Please start me again.",
        "The chosen part is not on any screen now. If I do not find the table, choose it again in the menu.",
    ):
        assert known in MESSAGES
    assert [m for m in MESSAGES if UNKNOWN in m] == [], "say in LONGEST how long it can get"


@pytest.mark.parametrize("compact", [False, True], ids=["large", "small"])
def test_no_message_is_cut(shown, compact):
    panel, state = shown(SidePanel()), panel_samples()["stand"]
    cut = []
    for message in MESSAGES:
        panel.render(replace(state, compact=compact, level=Level.WARN, status=message))
        if message not in texts(panel) or panel.footer.status.is_cut():
            cut.append(message)
    assert cut == []
