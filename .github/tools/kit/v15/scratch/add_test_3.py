from pathlib import Path
t = Path("tests/vision/test_tracker.py"); s = t.read_text()
old = '''def test_a_rank_that_is_joined_with_its_suit_as_the_table_turns_dark'''
new = '''@pytest.mark.parametrize("label", ["J", "4"])
def test_another_players_card_is_his_where_one_of_mine_lay_in_the_last_round(label):
    """The table shows the next round at once. His hand lies a little higher than mine, but partly in the same place."""
    table = Table()
    table.show("Jp@440,400 10p@460,400 9d@500,100 5p@100,393~ 8p@120,393~", pictures=15)
    table.show(f"6p@500,400 7p@520,400 Kd@500,100 {label}p@442,393~ 2p@462,393~", pictures=15)
    assert rounds(table.events) == 1
    last = on_the_table(table.events)[5:]
    assert sorted(label for label, zone in last if zone is Zone.PLAYER) == ["6", "7"]
    assert sorted(label for label, zone in last if zone is Zone.OTHER) == ["2", label]


def test_a_rank_that_is_joined_with_its_suit_as_the_table_turns_dark'''
assert s.count(old) == 1; t.write_text(s.replace(old, new))
