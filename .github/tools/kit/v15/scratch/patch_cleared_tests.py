def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("tests/vision/test_tracker.py", ('''    FACE_LABELS,
    CardRelabelled,
    CardRetracted,
    CardSeen,
''', '''    FACE_LABELS,
    CardRelabelled,
    CardRetracted,
    CardsCleared,
    CardSeen,
'''), ('''def test_a_cleared_table_is_a_new_round():
''', '''BUST = "8o@100,300 5o@120,300 Ko@140,300"


def test_a_hand_that_is_taken_off_the_table_while_the_round_goes_on_is_told():
    """Another player has gone bust. Whoever looks at the table afresh later should not look for these cards."""
    table = Table()
    number = numbers(table.show(f"{ROUND} {BUST}", pictures=10))
    gone = CardsCleared(tuple(number[label] for label in ("8", "5", "K")))
    assert table.seconds(3, ROUND) == [gone]
    assert table.seconds(1) == [NewRound(pytest.approx(table.t - 1 + 1 / 15))]


def test_cards_that_lie_there_again_were_not_taken_off_the_table():
    table = Table()
    table.show(f"{ROUND} {BUST}", pictures=10)
    table.seconds(2, ROUND)
    assert table.seconds(1, f"{ROUND} {BUST}") == [CardsCleared(())]


@pytest.mark.parametrize("why", ["something lies over it", "only for a moment", "a single card"])
def test_a_hand_that_cannot_be_seen_is_not_always_taken_off_the_table(why):
    table, hand = Table(), BUST.split()[0] if why == "a single card" else BUST
    table.show(f"{ROUND} {hand}", pictures=10)
    if why == "something lies over it":
        table.covered = lambda place: True
    assert table.seconds(0.3 if why == "only for a moment" else 3, ROUND) == []


def test_a_cleared_table_is_a_new_round():
'''))
patch("tests/app/test_session.py", ('''    def test_the_table_is_empty_so_the_round_is_over(self):
        s = play(manual(), 10, 9, 6)
''', '''    #: My 10 and 6, the dealer's 9, and another player who has gone bust with 9, 3 and Q.
    BUST = (
        seen(1, "10"),
        seen(2, "9", Zone.DEALER),
        seen(3, "6", joins=1),
        seen(4, "9", Zone.OTHER),
        seen(5, "3", Zone.OTHER, joins=4),
        seen(6, "Q", Zone.OTHER, joins=5),
    )

    def test_a_card_like_one_that_was_cleared_away_is_a_new_one(self):
        """The zoom was changed after another player's hand had been taken off the table."""
        s = play(screen(), *self.BUST, CardsCleared((4, 5, 6)))
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        assert s.round == 1 and s.questions() == ()
        play(s, seen(4, "3", joins=3), seen(5, "9", Zone.DEALER, joins=2))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10, 3, 9))

    def test_also_after_another_look(self):
        s = play(screen(), *self.BUST, CardsCleared((4, 5, 6)))
        for _ in range(2):
            s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        play(s, seen(4, "3", joins=3))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10, 3))

    def test_a_card_like_one_that_was_only_covered_is_that_one(self):
        """It was cleared away for a moment, as it seemed, but it was back before the first look."""
        s = play(screen(), *self.BUST, CardsCleared((4, 5, 6)), CardsCleared(()))
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        play(s, seen(4, "9", Zone.OTHER), seen(5, "3", Zone.OTHER, joins=4), seen(6, "Q", Zone.OTHER, joins=5))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10))

    def test_many_cards_that_were_cleared_away_are_no_sign_of_another_round(self):
        """Nobody has to be asked. Only my hand and the dealer's are left of the cards of five players."""
        others = [seen(10 + n, label, Zone.OTHER) for n, label in enumerate("48K37J5TQ".replace("T", "9"))]
        s = play(screen(), *self.BUST[:3], *others, CardsCleared(tuple(range(10, 19))))
        before = s.unseen
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        assert s.round == 1 and s.questions() == () and s.unseen == before

    def test_the_answer_about_the_round_remembers_what_was_cleared_away(self):
        s = play(screen(), *self.BUST, CardsCleared((4, 5, 6)))
        s.first_look([seen(1, "10"), seen(2, "4", Zone.DEALER), seen(3, "2", joins=1)])
        (question,) = s.questions()
        assert isinstance(question, RoundQuestion) and "9, 3" not in question.reason
        play(s, AnswerRound(True), seen(4, "3", joins=3))
        assert s.round == 1 and 8 * 4 - 2 == s.unseen[2]

    def test_what_is_cleared_away_during_the_first_look_counts_for_the_next_one(self):
        s = screen()
        s.first_look([*self.BUST, CardsCleared((4, 5, 6))])
        s.first_look([seen(1, "10"), seen(2, "9", Zone.DEALER), seen(3, "6", joins=1)])
        play(s, seen(4, "3", joins=3))
        assert s.unseen == remove_cards(EIGHT, (10, 9, 6, 9, 3, 10, 3))

    def test_the_table_is_empty_so_the_round_is_over(self):
        s = play(manual(), 10, 9, 6)
'''))
