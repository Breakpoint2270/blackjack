from pathlib import Path
t = Path("tests/vision/test_tracker.py"); s = t.read_text()
old = '''def test_an_equal_card_of_another_colour_is_a_second_card():
'''
new = '''@pytest.mark.parametrize("seen", [1, 5])
def test_an_equal_card_dealt_after_a_covered_one_was_read_for_a_moment_is_a_second_card(seen):
    """In a long hand of another player the covered cards can be read only now and then. They have long arrived."""
    table = Felt()
    hand = ["4o@800,400", "2o@820,400", "Ao@840,400", "5o@860,400", "Qo@880,400"]
    for n in range(6):
        table.show(" ".join([ROUND, *hand[:n]]), pictures=10)
    covered = " ".join([ROUND, hand[0], *hand[3:]])
    table.show(covered, pictures=20)
    table.show(" ".join([ROUND, *hand[:2], *hand[3:]]), pictures=seen)
    table.show(covered, pictures=8)
    table.show(f"{covered} 2d@520,100", pictures=10)
    counted = sorted(label for label, _ in on_the_table(table.events))
    assert counted == sorted(["10", "6", "9", "4", "2", "A", "5", "Q", "2"])


def test_an_equal_card_of_another_colour_is_a_second_card():
'''
assert s.count(old) == 1; t.write_text(s.replace(old, new))
