"""Does every message of the app fit into the footer, in both panels?"""
import ast
import sys
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import QApplication

from blackjack_coach.interfaces import Level
from blackjack_coach.ui.panel import SidePanel
from blackjack_coach.ui.samples import panel_samples as samples

app = QApplication([])
panel = SidePanel()
some = samples()["stand"]
texts = set()
for path in Path("src/blackjack_coach/app").glob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) else "23 of 52" for v in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        else:
            continue
        if len(text) > 25 and text[0].isupper() and "\n" not in text and text.endswith((".", "?", "!")):
            texts.add(text)
texts.add("The panel covers part of the table. Move it, or make it small with the arrow at its top.")
for compact in (False, True):
    for text in sorted(texts):
        panel.render(replace(some, status=text, level=Level.WARN, compact=compact))
        if panel.footer.status.is_cut():
            print("small" if compact else "full ", len(text), text)
print(len(texts), "messages")
