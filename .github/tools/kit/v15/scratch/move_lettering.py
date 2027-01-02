"""Moves the finding of lettering out of words.py into lettering.py."""
import re
from pathlib import Path

root = Path("src/blackjack_coach/vision")
text = (root / "words.py").read_text()

def cut(text, start, end):
    a = text.index(start)
    b = text.index(end, a)
    return text[:a] + text[b:], text[a:b]

text, inks = cut(text, "def _inks(", "def shuffle_phrases(")
text, places = cut(text, "def _places_of_words(", "def _standard(")
text, known = cut(text, "def _known(", "def shuffle_phrases(")
(Path("/tmp/work/v15/scratch") / "moved.txt").write_text("\n#####\n".join([known, inks, places]))
(root / "words.py").write_text(text)
