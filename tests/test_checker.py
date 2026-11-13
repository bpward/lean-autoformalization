from src.checker import check

def test_valid_statement_passes():
    code = "import Mathlib\n\ntheorem foo : (1 : ℕ) + 1 = 2 := by norm_num\n"
    success, errors = check(code)
    assert success
    assert errors == []


def test_type_error_is_reported():
    code = 'import Mathlib\n\ntheorem foo : (1 : ℕ) = "a" := by simp\n'
    success, errors = check(code)
    assert not success
    assert len(errors) > 0


def test_sorry_is_flagged():
    code = "import Mathlib\n\ntheorem foo : (1 : ℕ) = 2 := by sorry\n"
    success, errors = check(code)
    assert not success
    assert "sorry" in errors[0]


def test_allow_sorry_accepts_unfinished_proof():
    code = "import Mathlib\n\ntheorem foo : (1 : ℕ) = 1 := by sorry\n"
    success, errors = check(code, allow_sorry=True)
    assert success
    assert errors == []


def test_timeout_does_not_hang():
    code = "import Mathlib\n\ntheorem foo : (1 : ℕ) + 1 = 2 := by norm_num\n"
    success, errors = check(code, timeout=0.01)  # far too short on purpose
    assert not success
    assert "timeout" in errors[0].lower()