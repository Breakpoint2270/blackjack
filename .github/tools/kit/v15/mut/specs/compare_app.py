T = "app/printed_totals.py"
TESTS = ["tests/app/test_hand_totals.py"]
S = "app/session.py"
M = {
 "missed forgotten": ("now = replace(now, missed=before.missed)", "pass"),
 "missed never noted": ("missed=value_label(fix.value) if isinstance(fix, AddCard) else None", "missed=None"),
 "missed never cleared": ("missed=value_label(fix.value) if isinstance(fix, AddCard) else None", "missed=value_label(fix.value) if isinstance(fix, AddCard) else now.missed"),
 "missed though it does not fit": ("if said.missed is not None and fits(numbers, [*_values(cards), LABEL_TO_VALUE[said.missed]]):", "if said.missed is not None:"),
 "missed though I have added one": ("if before is not None and added <= before.typed:", "if before is not None:"),
 "agreed never noted": ("            self._agreed.update((i, known[i]) for i in made_by)", "            pass"),
 "agreed though it did not fit": ("if numbers and fits(numbers, [LABEL_TO_VALUE[known[i]] for i in made_by]):", "if numbers:"),
 "agreed as something else": ("if self._agreed.get(card.view.card_id) == card.view.label", "if card.view.card_id in self._agreed"),
 "agreed is never wrong": ("        if not verdict.fits and verdict.best is None:  # then the total before may have been read wrong\n", "        if False:\n"),
 "typed later held against": ("later = [card for card in typed if card.view.card_id not in said.typed]", "later = []"),
 "typed: only without": ("                cards.append(card)\n        if any", "                pass\n        if any"),
 "typed: only with": ("                if fits(numbers, _values(cards)):\n                    return None\n                cards.append(card)", "                cards.append(card)"),
 "typed before counts as later": ("if card.view.card_id not in said.typed]", "]"),
 "other hands: typed cards": ("if any(fits(numbers, [*_values(cards), *_values([one])]) for one in typed):", "if False:"),
 "another card by now": ("elif len(cards) + len(typed) < len(hand.cards):", "elif False:"),
 "left does not count": ("if any(card.view.card_id in left for card in hand.cards):", "if False:"),
 "left is not noted": ("                self._add(_LeftAsIs(card_id))", "                pass", S),
 "left does not survive a new look": ("case _Confirmed(card_id=i) | _SameAnswer(card_id=i) | _LeftAsIs(card_id=i) if i in of_it:", "case _Confirmed(card_id=i) | _SameAnswer(card_id=i) if i in of_it:", S),
}
