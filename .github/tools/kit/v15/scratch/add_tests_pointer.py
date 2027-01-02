from pathlib import Path
p = Path("tests/vision/test_tracker.py"); s = p.read_text()
old = '''    [(0, 0, 0, 0.65), (-0.1, -0.1, -0.1, 0.65), (0, 0, 0.2, 0.4), (0.1, 0.25, 0.1, 0), (0, 0.4, 0, 0)],
    ids=[
        "its suit",
        "its suit, blurred",
        "the pointer below it",
        "the pointer above it",
        "the pointer on top",
    ],
)
def test_a_rank_that_is_joined'''
new = '''    [
        (0, 0, 0, 0.65),
        (-0.1, -0.1, -0.1, 0.65),
        (0, 0, 0.2, 0.4),
        (0.1, 0.25, 0.1, 0),
        (0, 0.4, 0, 0),
        (0.2, 0, -0.3, 0.3),
    ],
    ids=[
        "its suit",
        "its suit, blurred",
        "the pointer below it",
        "the pointer above it",
        "the pointer on top",
        "the pointer beside it",
    ],
)
def test_a_rank_that_is_joined'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''def test_a_rank_that_is_joined_with_its_suit_as_the_table_turns_dark'''
new = '''def test_another_players_card_that_first_looked_like_one_of_mine_is_still_his():
    """It had landed under the mouse pointer. The two together looked like another rank, and as large as mine."""
    table = Table()
    rest = [card(c) for c in "6p@420,400 10p@500,400 9d@500,100 5p@100,400~ 8p@120,400~".split()]
    table.look(rest, 15)
    his = card("Kp@140,400~")
    joined = replace(his, box=Rect(143, 400, 12, 20), label="9", candidates=(("9", 0.955), ("Q", 0.045)))
    table.look([*rest, replace(joined, confidence=0.955)], 4)
    table.look([*rest, his], 30)
    assert ("K", Zone.OTHER) in on_the_table(table.events)
    assert len(on_the_table(table.events)) == 6


def test_a_rank_that_is_joined_with_its_suit_as_the_table_turns_dark'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''@pytest.mark.parametrize("zone", ["d", "p"])
@pytest.mark.parametrize("wrongly", [4, 6, 10, 15])
def test_a_hit_card_that_is_misread_at_first_is_one_card(zone, wrongly):'''
new = '''def test_a_card_that_landed_under_the_pointer_is_corrected_once_it_can_be_read():
    """As long as the pointer is near it, the right rank is read, too, but without being sure of it."""
    table = Table()
    rest = [card("9d@500,100"), card("7p@300,400"), card("6p@320,400")]
    table.look(rest, 10)
    table.look([*rest, card("3p@340,400")], 4)
    hit = card("8p@340,400")
    table.look([*rest, replace(hit, confidence=0.87, candidates=(("8", 0.87), ("3", 0.13)))], 20)
    assert ("3", Zone.PLAYER) in on_the_table(table.events)
    table.look([*rest, replace(hit, confidence=0.999, candidates=(("8", 0.999), ("3", 0.001)))], 5)
    assert on_the_table(table.events)[-1] == ("8", Zone.PLAYER)
    assert len(on_the_table(table.events)) == 4


def test_two_sure_pictures_of_another_rank_do_not_change_a_card():
    table = Table()
    rest = [card("9d@500,100"), card("7p@300,400"), card("8p@320,400")]
    table.look(rest, 10)
    doubtful = replace(rest[2], label="3", confidence=0.87, candidates=(("3", 0.87), ("8", 0.13)))
    table.look([*rest[:2], doubtful], 20)
    sure = replace(doubtful, confidence=0.999, candidates=(("3", 0.999), ("8", 0.001)))
    assert table.look([*rest[:2], sure], 2) == []
    assert table.look([*rest[:2], doubtful], 1) == []
    assert table.look(rest, 10) == []


@pytest.mark.parametrize("gives", [0, 20], ids=["in the same place", "moves over"])
def test_a_misread_card_is_no_new_one_when_its_hand_makes_room_later(gives):
    """What is read at its place had been there long before the hand moved for the next card."""
    table = Table()
    dealer = "9d@500,100"
    table.show(f"{dealer} 7p@300,400 6p@320,400", pictures=10)
    table.show(f"{dealer} 7p@300,400 6p@320,400 3p@340,400", pictures=4)
    table.show(f"{dealer} 7p@300,400 6p@320,400 8p@340,400", pictures=30)
    x = 340 - gives
    table.show(f"{dealer} 7p@{x - 40},400 8p@{x},400 Kp@640,300")
    table.show(f"{dealer} 7p@{x - 40},400 8p@{x},400 Kp@480,350")
    table.show(f"{dealer} 7p@{x - 40},400 8p@{x},400 Kp@{x + 20},400", pictures=20)
    mine = [label for label, zone in on_the_table(table.events) if zone is Zone.PLAYER]
    assert len(mine) == 4 and mine[-1] == "K"


@pytest.mark.parametrize("zone", ["d", "p"])
@pytest.mark.parametrize("wrongly", [4, 6, 10, 15])
def test_a_hit_card_that_is_misread_at_first_is_one_card(zone, wrongly):'''
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s)
