"""What the session report says: numbers that add up, and no more certainty than there is."""

import math
import re
from dataclasses import replace

import pytest

from blackjack_coach.interfaces import PlayedRound, Reckoning, Report
from blackjack_coach.ui import report_words as words
from blackjack_coach.ui.wording import MINUS


def after(
    rounds: int, *, result: float, worth: float = -2.53, lost: float = 9.47, spread: float = 101.0, **more
):
    """A report whose totals are these. Only the end of its curve matters here."""
    curve = (Reckoning(0.0, 0.0, 0.0),) * (rounds - 1) + (Reckoning(result, worth - lost, spread),)
    given = {"staked": 1240.0, "moves": 58, "mistakes": 4, **more}
    return Report(curve=curve, worth=worth, lost=lost, **given)


def number(text: str) -> float:
    return float(text.replace(MINUS, "-").replace("+", "").replace(",", ""))


class TestTheSum:
    def test_the_three_parts_and_their_names(self):
        said = words.parts(after(59, result=85.0))
        assert said == [
            ("Expected from your bets", f"{MINUS}2.53"),
            ("4 mistakes in 58 moves", f"{MINUS}9.47"),
            ("Luck", "+97.00"),
        ]

    @pytest.mark.parametrize("result", [85.0, -0.5, 12.25, 1234.5, -98765.0, 0.0])
    @pytest.mark.parametrize("worth", [-2.534, 0.0049, 812.345])
    def test_they_add_up_as_they_are_written(self, result, worth):
        report = after(59, result=result, worth=worth, lost=9.478)
        total = sum(number(text) for _, text in words.parts(report))
        assert total == pytest.approx(number(words.result(report)), abs=0.5 if abs(result) >= 1000 else 0.005)

    def test_one_mistake_and_none(self):
        assert words.parts(after(5, result=1, moves=1, mistakes=1))[1][0] == "1 mistake in 1 move"
        assert words.parts(after(5, result=1, lost=0.0, mistakes=0))[1] == (
            "No mistake in 58 moves",
            "0.00",
        )

    def test_moves_that_nobody_has_judged_are_not_called_right(self):
        report = after(5, result=1, lost=0.0, moves=0, mistakes=0)
        assert words.parts(report)[1] == ("No move judged yet", "\u2013")
        assert words.parts(replace(report, unjudged=8))[1] == ("Mistakes: not logged", "\u2013")

    def test_the_result(self):
        assert words.result(after(3, result=85.0)) == "+85"
        assert words.result(after(3, result=-12.5)) == f"{MINUS}12.50"
        assert words.result(after(3, result=0.0)) == "0"
        assert words.result(Report()) == "\u2013"

    def test_what_it_is_the_result_of(self):
        assert words.extent(after(59, result=85.0)) == "59 rounds, 1,240 bet in all"
        assert words.extent(after(1, result=85.0, staked=12.5)) == "1 round, 12.50 bet"

    def test_the_scale_of_the_rounds_says_what_it_counts(self):
        assert words.round_marks(after(36, result=0.0)) == [
            (0, "0"),
            (10, "10"),
            (20, "20"),
            (30, "30 rounds"),
        ]
        assert words.round_marks(after(1, result=0.0)) == [(0, "0"), (1, "1 round")]
        assert words.round_marks(after(20_400, result=0.0))[-1] == (20_000, "20,000 rounds")

    def test_at_the_end_of_the_line_there_is_room_for_cents_or_for_thousands(self):
        assert words.ending(after(9, result=-112.5)) == f"{MINUS}112.50"
        assert words.ending(after(9, result=85.0)) == "+85"
        assert words.ending(after(9, result=-1112.6)) == f"{MINUS}1,113"
        assert words.ending(after(9, result=23_456.0)) == "+23,456"
        assert words.extent(Report()) == "No round has ended yet"


class TestTheVerdict:
    def test_luck_is_called_normal_while_it_is(self):
        said = words.verdict(after(59, result=85.0))
        assert said == f"Normal luck: after 59 rounds, 19 of 20 results lie between {MINUS}210 and +186."

    def test_the_border_is_where_the_chart_draws_it(self):
        edge = after(59, result=0.0, worth=0.0, lost=0.0, spread=100.0).reach
        assert words.verdict(after(59, result=edge - 0.01, worth=0.0, lost=0.0, spread=100.0)).startswith(
            "Normal luck"
        )
        beyond = words.verdict(after(59, result=edge + 0.01, worth=0.0, lost=0.0, spread=100.0))
        assert beyond == "Rare luck: only about 1 in 40 results is as good as this."

    def test_bad_luck_is_called_that(self):
        said = words.verdict(after(59, result=-300.0, worth=0.0, lost=0.0, spread=100.0))
        assert said == "Rare luck: only about 1 in 740 results is as bad as this."

    def test_beyond_all_bounds(self):
        said = words.verdict(after(59, result=900.0, worth=0.0, lost=0.0, spread=100.0))
        assert said == "Rare luck: fewer than 1 in 10,000 results are as good as this."

    def test_it_is_never_said_that_a_few_rounds_show_skill(self):
        for result in (-500.0, 0.0, 85.0, 500.0):
            said = (
                f"{words.verdict(after(59, result=result))} {words.outlook(after(59, result=result))}".lower()
            )
            assert "skill" not in said or "rounds like these before skill" in said

    def test_nothing_is_said_about_luck_when_mostly_lost_rounds_are_left(self):
        said = words.verdict(after(20, result=-150.0, left_out=10))
        assert said == (
            "Too many rounds are left out to tell luck from skill. A bust always shows, other ends may not, so this "
            "looks worse than it was."
        )

    def test_nor_when_mistakes_may_hide_in_it(self):
        """A mistake that nobody knows of counts as luck. 58 moves were judged."""
        some, many = (after(59, result=-300.0, unjudged=number) for number in (6, 7))
        assert words.verdict(some).startswith("Rare luck")
        assert words.verdict(many) == "Too many moves were not logged to tell luck from mistakes."
        assert words.outlook(some) and not words.outlook(many)

    def test_before_the_first_round(self):
        assert words.verdict(Report()) == "A round shows up here as soon as it has ended."
        assert words.verdict(Report(left_out=2)) == "No round has shown yet how it ended."


class TestTheOutlook:
    def test_how_long_it_takes_until_skill_weighs_as_much_as_luck(self):
        # 59 rounds with an average of -12 and a spread of 101: that is as large as the average after 59 * (101 / 12)**2.
        said = words.outlook(after(59, result=85.0))
        assert said == "It takes about 4,200 rounds like these before skill weighs as much as luck."

    def test_it_is_as_long_as_the_sums_say(self):
        """After that many rounds the average and the spread are the same."""
        report = after(59, result=85.0)
        rounds = 59 * (report.spread / report.expected) ** 2
        average, spread = report.expected * rounds / 59, report.spread * math.sqrt(rounds / 59)
        assert abs(average) == pytest.approx(spread)

    def test_numbers_beyond_all_patience(self):
        assert words.outlook(after(59, result=85.0, worth=0.001, lost=0.0)) == (
            "It takes more than a million rounds like these before skill weighs as much as luck."
        )

    def test_a_few_rounds_say_nothing_about_others_like_them(self):
        assert words.outlook(after(19, result=85.0)) == ""
        assert words.outlook(Report()) == ""
        assert words.outlook(after(59, result=85.0, worth=0.0, lost=0.0)) == ""
        assert words.outlook(after(20, result=-150.0, left_out=10)) == ""

    def test_when_there_are_so_many(self):
        assert words.outlook(after(5000, result=-1200.0, worth=-200.0, lost=1000.0, spread=1000.0)) == (
            "With so many rounds, skill weighs more than luck."
        )


class TestTheSmallPrint:
    def test_what_is_left_out_and_what_is_taken_for_granted(self):
        assumed = "It is taken for granted that you bet what was suggested, unless you named another bet."
        assert words.small_print(after(59, result=85.0)) == assumed
        assert words.small_print(after(59, result=85.0, left_out=1)) == (
            f"1 round is left out, because the cards did not show how it ended. {assumed}"
        )
        assert words.small_print(after(59, result=85.0, left_out=3)) == (
            f"3 rounds are left out, because the cards did not show how they ended. {assumed}"
        )

    def test_which_mistakes_are_taken_for_luck(self):
        one, three = (words.small_print(after(59, result=85.0, unjudged=number)) for number in (1, 3))
        assert one.startswith("1 move was not logged: a mistake there counts as luck. It is taken")
        assert three.startswith("3 moves were not logged: a mistake there counts as luck. It is taken")
        both = words.small_print(after(59, result=85.0, left_out=1, unjudged=3))
        assert both.startswith(
            "1 round is left out, because the cards did not show how it ended. 3 moves were"
        )


class TestAPointOfTheCurve:
    def test_one_round(self):
        report = Report(curve=(Reckoning(15.0, -0.06, 11.4), Reckoning(5.0, -0.12, 16.1)))
        assert words.reading(report, 2) == f"Round 2: +5, expected {MINUS}0.12, normal {MINUS}31.68 to +31.44"
        assert words.reading(report, 0) == "Before the first round"


class TestTheScale:
    @pytest.mark.parametrize(
        ("low", "high", "marks"),
        [
            (-210, 186, [-200, -100, 0, 100]),
            (-9.5, 31, [0, 10, 20, 30]),
            (0, 59, [0, 20, 40]),
            (0, 1, [0, 0.25, 0.5, 0.75, 1]),
            (-0.3, 0.2, [-0.2, 0, 0.2]),
            (-98_000, 4_000, [-80_000, -60_000, -40_000, -20_000, 0]),
            (-98_000, 21_000, [-75_000, -50_000, -25_000, 0]),
        ],
    )
    def test_marks_are_round_numbers(self, low, high, marks):
        assert words.marks(low, high) == pytest.approx(marks)

    @pytest.mark.parametrize(
        ("rounds", "marks"), [(1, [0, 1]), (3, [0, 1, 2, 3]), (11, [0, 5, 10]), (59, [0, 20, 40])]
    )
    def test_there_are_no_halves_of_rounds(self, rounds, marks):
        assert words.marks(0, rounds, whole=True) == marks

    @pytest.mark.parametrize("seed", range(40))
    def test_there_are_always_a_few_and_all_of_them_lie_inside(self, seed):
        import random

        choose = random.Random(seed)
        low = -choose.random() * 10 ** choose.uniform(-1, 6)
        high = choose.random() * 10 ** choose.uniform(-1, 6)
        marks = words.marks(low, high)
        assert 2 <= len(marks) <= 6 and low <= marks[0] and marks[-1] <= high
        assert 0 in marks


class TestTheTable:
    ROUNDS = (
        PlayedRound(1, 1, 10.0, 15.0, -0.006, 1.3, 2, 0, 0.0),
        PlayedRound(1, 2, 20.0, None, 0.01, 1.3),
        PlayedRound(1, 3, 20.0, -20.0, 0.01, 1.3, 3, 1, 0.05),
    )
    REPORT = Report(ROUNDS, (Reckoning(15.0, -0.06, 11.4), Reckoning(-5.0, -0.86, 25.5)), left_out=1)

    def test_every_round_newest_first(self):
        assert words.round_rows(self.REPORT) == [
            ("2", "20", "+0.20", f"{MINUS}1.00", f"{MINUS}20", f"{MINUS}5"),
            ("", "20", "", "", "unclear", ""),
            ("1", "10", f"{MINUS}0.06", "", "+15", "+15"),
        ]

    def test_rounds_for_which_the_maths_was_never_ready(self):
        report = Report((PlayedRound(1, 1, 10.0, 15.0),), left_out=1)
        assert words.round_rows(report) == [("", "10", "", "", "+15", "")]

    def test_what_was_not_logged_is_not_called_free_of_mistakes(self):
        unknown = PlayedRound(1, 1, 10.0, 15.0, -0.006, 1.3, unjudged=2)
        part = replace(unknown, moves=1, mistakes=1, ev_lost=0.05)
        curve = (Reckoning(15.0, -0.06, 11.4), Reckoning(30.0, -0.62, 16.1))
        rows = words.round_rows(Report((unknown, part), curve, unjudged=4, lost=0.5))
        assert [row[3] for row in rows] == [f"{MINUS}0.50", "\u2013"]
        session = after(3, result=5.0, lost=0.0, moves=0, mistakes=0, unjudged=4)
        assert words.session_rows([(1_798_761_600.0, session)])[0][3] == "\u2013"

    def test_as_many_cells_as_headings(self):
        for rows, headings in (
            (words.round_rows(self.REPORT), words.ROUND_COLUMNS),
            (words.session_rows([(1_798_761_600.0, self.REPORT)]), words.SESSION_COLUMNS),
        ):
            assert {len(row) for row in rows} == {len(headings)}

    def test_every_session_newest_first(self):
        first, second = after(59, result=85.0), after(3, result=-12.5, worth=0.5, lost=0.0)
        rows = words.session_rows([(1_798_761_600.0, first), (1_798_848_000.0, second)])
        assert [row[1:] for row in rows] == [
            ("3", "+0.50", "", f"{MINUS}12.50", "+72.50"),
            ("59", f"{MINUS}2.53", f"{MINUS}9.47", "+85", "+85"),
        ]
        assert all(re.fullmatch(r"\d{1,2} [A-Z][a-z]{2} \d\d:\d\d", row[0]) for row in rows)
