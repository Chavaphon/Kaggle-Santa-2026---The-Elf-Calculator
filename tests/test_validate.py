import pytest

from elfcalc import InvalidProgram, Puzzle, run_program, write_submission, validate_submission

EXAMPLE = Puzzle(id="example_0001", starting_values=(3,), targets=(1, 2, 5, 8), value_limit=9)
EXAMPLE_PROGRAM = [["/", 0, 0, 1], ["-", 0, 1, 2], ["+", 0, 2, 3], ["+", 0, 3, 4]]


def test_worked_example():
    assert run_program(EXAMPLE, EXAMPLE_PROGRAM) == 4


def test_worked_example_from_json_cell():
    cell = '[["/",0,0,1],["-",0,1,2],["+",0,2,3],["+",0,3,4]]'
    assert run_program(EXAMPLE, cell) == 4


def test_target_in_overwritten_register_stays_covered():
    p = Puzzle("t", (3,), (6, 3), 100)
    assert run_program(p, [["+", 0, 0, 0], ["+", 0, 0, 0]]) == 2  # 6 then 12


def test_destination_may_be_source():
    p = Puzzle("t", (3,), (6,), 100)
    assert run_program(p, [["+", 0, 0, 0]]) == 1


def test_empty_program_when_targets_already_present():
    p = Puzzle("t", (3, 5), (5,), 100)
    assert run_program(p, []) == 0


@pytest.mark.parametrize(
    "program, msg",
    [
        ([["-", 0, 0, 1]], "not positive"),          # 3 - 3 = 0
        ([["/", 0, 1, 2]], "undefined"),              # r1 undefined
        ([["+", 0, 0, 1], ["/", 0, 1, 2]], "not exact"),  # 3 / 6
        ([["*", 0, 0, 1]], "exceeds"),                # 9 > limit 8
        ([["%", 0, 0, 1]], "operator"),
        ([["+", 0, 0, 48]], "out of range"),
        ([["+", 0, True, 1]], "out of range"),        # booleans are not integers
        ([["+", 0, 0.0, 1]], "out of range"),
        ([["+", 0, 0]], "4-element"),
        ([["+", 0, 0, 1]], "never produced"),         # 6 produced, 7 not
    ],
)
def test_illegal_programs(program, msg):
    p = Puzzle("t", (3,), (7,), 8)
    with pytest.raises(InvalidProgram, match=msg):
        run_program(p, program)


def test_intermediate_over_limit_rejected_even_if_reduced_later():
    p = Puzzle("t", (3,), (1,), 8)
    with pytest.raises(InvalidProgram, match="exceeds"):
        run_program(p, [["*", 0, 0, 1], ["/", 1, 1, 2]])


def test_instruction_limit():
    p = Puzzle("t", (3,), (3,), 8)
    with pytest.raises(InvalidProgram, match="4096"):
        run_program(p, [["/", 0, 0, 1]] * 4097)


def test_submission_roundtrip_and_missing_ids(tmp_path):
    puzzles = {EXAMPLE.id: EXAMPLE, "other": Puzzle("other", (2,), (4,), 10)}
    path = tmp_path / "sub.csv"
    write_submission(path, {EXAMPLE.id: EXAMPLE_PROGRAM})
    assert validate_submission(path, puzzles, require_all=False) == {EXAMPLE.id: 4}
    with pytest.raises(ValueError, match="missing"):
        validate_submission(path, puzzles)
