from pathlib import Path
t = Path("tests/vision/test_tracker.py"); s = t.read_text()
def sub(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old)
    s = s.replace(old, new)
a = s.index('@pytest.mark.parametrize("gives", [0, 20], ids=["in the same place", "moves over"])')
b = s.index('@pytest.mark.parametrize("zone", ["d", "p"])\n@pytest.mark.parametrize("wrongly", [4, 6, 10, 15])')
s = s[:a] + '''@pytest.mark.parametrize("gives", [0, 10], ids=["stays", "moves over"])
@pytest.mark.parametrize("covered", ["7", "6", "nothing"])
def test_a_misread_card_is_no_new_one_when_its_hand_makes_room_later(covered, gives):
    """What is read at its place had been there long before the hand moved for the next card, and covered others."""
    table = Table()
    dealer, hand = "9d@500,100", [card("7p@300,400"), card("6p@320,400")]
    table.look([card(dealer), *hand], 10)
    table.look([card(dealer), *hand, card("3p@340,400")], 4)
    table.look([card(dealer), *hand, card("8p@340,400")], 30)
    left = [c for c in [*hand, card("8p@340,400")] if c.label != covered]
    for share, place in ((0.5, "640,300"), (1, "480,350"), *[(1, f"{360 - gives},400")] * 20):
        moved = [replace(c, box=Rect(round(c.box.x - share * gives), 400, 14, 20)) for c in left]
        table.look([card(dealer), *moved, card(f"Kp@{place}")])
    assert rounds(table.events) == 0
    assert sorted(label for label, zone in on_the_table(table.events) if zone is Zone.PLAYER)[1:] == [
        "6",
        "7",
        "K",
    ]


''' + s[b:]
t.write_text(s)
