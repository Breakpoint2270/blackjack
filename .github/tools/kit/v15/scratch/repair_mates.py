from pathlib import Path
t = Path("tests/vision/test_tracker.py"); s = t.read_text()
a = s.index('@pytest.mark.parametrize("label", ["J", "4"])\ndef test_another_players_card_is_his_where_one_of_mine_lay_in_the_last_round')
b = s.index('def test_a_rank_that_is_joined_with_its_suit_as_the_table_turns_dark')
s = s[:a] + '''@pytest.mark.parametrize("higher", [0, 5])
@pytest.mark.parametrize("was, now", [("J", "J"), ("4", "4"), ("4", "K")])
def test_another_players_card_is_his_where_one_of_mine_lay_in_the_last_round(was, now, higher):
    """The table shows the next round at once, without an animation. The dealer's card happens to have the same rank."""
    table = Felt()
    table.show(f"8d@296,109 7d@345,109 6p@141,225 Qp@168,225 {was}p@195,225", pictures=15)
    his = [card(f"{rank}o@{x},{225 - higher}~") for rank, x in (("2", 184), (now, 198), ("3", 212))]
    his = [replace(c, box=replace(c.box, h=13)) for c in his]
    table.look([*his, card("8d@296,109"), card("9p@296,225"), card("Kp@346,225")], 15)
    assert rounds(table.events) == 1
    last = on_the_table(table.events)[5:]
    assert sorted(label for label, zone in last if zone is Zone.PLAYER) == ["9", "K"]
    assert sorted(label for label, zone in last if zone is Zone.OTHER) == sorted(["2", "3", now])


''' + s[b:]
t.write_text(s)
