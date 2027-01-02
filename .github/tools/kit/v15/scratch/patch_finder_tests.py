def patch(p, *pairs):
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (p, s.count(old), old[:70])
        s = s.replace(old, new)
    open(p, "w").write(s)


patch("tests/vision/test_finder.py", ('''@pytest.mark.parametrize("at", [(0, 0), (913, 437), (-180, 300), (1200, 600)])
''', '''def as_it_is(picture: np.ndarray) -> TableFinder:
    """All that is known of the table is this picture, with whatever lies on it. So it is after a change of the zoom."""
    return TableFinder(TableLook(picture, np.ones(picture.shape[:2], bool)))


@pytest.mark.parametrize("times", [0.8, 1.0, 1.25])
@pytest.mark.parametrize("since", [12.0, 16.0, 20.0])
def test_a_table_is_found_with_a_message_over_its_words_and_other_cards(theme, since, times):
    now, _ = table(theme, 9.0, times)
    high, wide = now.shape[:2]
    cv2.rectangle(now, (wide // 5, high // 3), (4 * wide // 5, high // 2), (25, 25, 25), -1)
    cv2.putText(now, "DEALER WINS", (wide // 3, int(0.44 * high)), 0, 1.4 * times, (240, 240, 240), 3)
    shown, place = screen(now, 300, 40)
    assert off(as_it_is(table(theme, since)[0]).find(shown), place) <= 4


@pytest.mark.parametrize(
    "seed, t, before, after",
    [
        (110, 28.16, 1.1, 1.0),
        (121, 7.43, 0.8, 0.9),
        (131, 10.83, 1.25, 1.0),
        (136, 18.12, 1.25, 1.0),
        (149, 24.01, 0.9, 0.8),
        (158, 21.16, 0.9, 0.8),
        (183, 2.5, 0.8, 1.0),
    ],
)
def test_hands_that_grow_out_of_step_do_not_turn_the_table(seed, t, before, after):
    """The gaps between the cards of a hand do not grow with them everywhere. A table that is turned by one degree then
    fits more of what was known than one that is not."""

    def at(times: float) -> np.ndarray:
        seats = random.Random(f"moved window {seed}").randrange(3)
        scene = mock_scene(
            seed, seats=seats, size=SIZE, rounds=3, animated=seed % 3 != 1, decision_delay=2.5, times=times
        )
        for k in range(int(5 * t)):
            scene.timeline.advance(k / 5)
        scene.timeline.advance(t)
        return scene.frame(t).copy()

    shown, place = screen(at(after), 200, 60)
    assert off(as_it_is(at(before)).find(shown), place) <= 4


@pytest.mark.parametrize("at", [(0, 0), (913, 437), (-180, 300), (1200, 600)])
'''))
