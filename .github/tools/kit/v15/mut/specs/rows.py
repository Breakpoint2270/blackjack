T = "vision/recogniser.py"
TESTS = ["tests/vision/test_choice.py", "tests/vision/test_mock_trainer.py", "-k", "right_across or test_choice"]
M = {
 "taller keeps the bonus": ("    whole = smaller if _is_first_of_two(smaller, larger) else larger", "    whole = larger"),
 "whole gets none": ("    return _WHOLE_BONUS if shape is whole else 0.0", "    return 0.0"),
 "blank is less": ("_BLANK = 0.7", "_BLANK = 0.85"),
 "blank is more": ("_BLANK = 0.7", "_BLANK = 0.3"),
 "exact end": ("abs(box.y + shape.rows - part.symbol.box.bottom) <= 1", "abs(box.y + shape.rows - part.symbol.box.bottom) <= 0"),
 "no gap needed": ("return shape.rows < box.h and abs(", "return abs("),
 "also without ink below": ("    return int(ends[0]) + 1 if len(ends) else box.h", "    return int(ends[0]) + 1 if len(ends) else int(ink[-1]) + 1 if len(ink) else box.h"),
 "the last piece": ("    return int(ends[0]) + 1 if len(ends) else box.h", "    return int(ends[-1]) + 1 if len(ends) else box.h"),
 "no row missing": ("np.diff(ink) > 1", "np.diff(ink) > 2"),
 "however little higher": ("if not 1.2 * smaller", "if not 1.0 * smaller"),
}
