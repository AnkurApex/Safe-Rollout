from engine.controller import step


def test_hold_changes_nothing():
    assert step("HOLD", 1, 1, 2) == ("wait", 1, 1)


def test_needs_two_bad_in_a_row():
    action, ok, bad = step("BAD", 0, 0, 2)
    assert action == "wait"
    assert step("BAD", ok, bad, 2)[0] == "rollback"


def test_ok_resets_bad_counter():
    _, ok, bad = step("BAD", 0, 1, 3)
    assert step("OK", ok, bad, 3)[2] == 0


def test_two_ok_passes_stage():
    _, ok, bad = step("OK", 0, 0, 2)
    assert step("OK", ok, bad, 2)[0] == "pass"

