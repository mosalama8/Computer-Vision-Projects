import pytest

from bubblegrader.config import GradingConfig
from bubblegrader.grade import decide_status, read_id, read_question, rescore, score_reading, question_flags
from bubblegrader.key import KeyEntry, parse_key_string
from bubblegrader.models import Registration, SheetResult

G = GradingConfig()
L = "ABCDE"


@pytest.mark.parametrize("fills,status,answer", [
    ([0.02, 0.9, 0.03, 0.0, 0.01], "answered", "B"),
    ([0.0, 0.0, 0.0, 0.0, 0.0], "blank", None),
    ([0.05, 0.1, 0.0, 0.0, 0.03], "blank", None),
    ([0.0, 0.3, 0.0, 0.0, 0.0], "ambiguous", "B"),            # only a faint mark
    ([0.9, 0.0, 0.8, 0.0, 0.0], "multiple", None),
    ([0.46, 0.0, 0.0, 0.5, 0.0], "multiple", None),
    ([0.9, 0.0, 0.0, 0.0, 0.3], "answered", "A"),             # light smudge, clearly dominated
    ([0.5, 0.0, 0.0, 0.0, 0.35], "ambiguous", "A"),           # competing partial mark
])
def test_decide_status(fills, status, answer):
    s, a, _ = decide_status(fills, L, G)
    assert (s, a) == (status, answer)


def test_scoring_rules():
    entry = KeyEntry(frozenset("B"), 2.0)
    r = read_question(1, [0, 0.9, 0, 0, 0], L, G)
    score_reading(r, entry, G)
    assert r.correct and r.points == 2.0
    r = read_question(1, [0.9, 0, 0, 0, 0], L, G)
    score_reading(r, entry, G)
    assert r.correct is False and r.points == 0.0
    r = read_question(1, [0.9, 0.9, 0, 0, 0], L, G)           # multiple scores 0 even if B is among them
    score_reading(r, entry, G)
    assert r.points == 0.0
    score_reading(r, KeyEntry(frozenset()), G)                # ignored question
    assert r.correct is None and r.points == 0.0


def test_wrong_penalty_only_for_wrong_answers():
    g = GradingConfig(wrong_penalty=0.25)
    e = KeyEntry(frozenset("B"))
    wrong = read_question(1, [0.9, 0, 0, 0, 0], L, g)
    blank = read_question(1, [0, 0, 0, 0, 0], L, g)
    score_reading(wrong, e, g)
    score_reading(blank, e, g)
    assert wrong.points == -0.25 and blank.points == 0.0


def test_ambiguous_policy():
    e = KeyEntry(frozenset("B"))
    r = read_question(1, [0, 0.3, 0, 0, 0], L, G)
    score_reading(r, e, G)
    assert r.points == 1.0                                    # tentative (default)
    g0 = GradingConfig(ambiguous_policy="zero")
    r = read_question(1, [0, 0.3, 0, 0, 0], L, g0)
    score_reading(r, e, g0)
    assert r.points == 0.0


def test_multi_answer_key():
    e = KeyEntry(frozenset("BC"))
    for fills in ([0, 0.9, 0, 0, 0], [0, 0, 0.9, 0, 0]):
        r = read_question(1, fills, L, G)
        score_reading(r, e, G)
        assert r.correct


def test_read_id():
    cols = [[0.9 if d == c else 0.0 for d in range(10)] for c in range(8)]
    assert read_id(cols, G).digits == "01234567"
    cols[3] = [0.0] * 10
    r = read_id(cols, G)
    assert r.digits[3] == "?" and not r.valid
    cols[3] = [0.9, 0.9] + [0.0] * 8
    assert read_id(cols, G).column_status[3] == "multiple"


def test_rescore_applies_override_and_clears_flag(cfg):
    key = parse_key_string("B" * 40, cfg)
    qs = [read_question(q, [0, 0.9, 0, 0, 0], L, G) for q in range(1, 41)]
    qs[4] = read_question(5, [0.9, 0.9, 0, 0, 0], L, G)       # multiple
    for q in qs:
        score_reading(q, key.entries[q.question], G)
    res = SheetResult("a.jpg", "needs_review", "11111111", 39.0, 40.0, 97.5, qs, None, Registration(True),
                      question_flags(qs, G))
    assert res.review_flags
    new = rescore(res, key, G, {"5": "B"})
    assert new.score == 40.0 and new.status == "graded" and new.questions[4].overridden
    assert res.score == 39.0                                  # original untouched
    new = rescore(res, key, G, {"5": "A"})
    assert new.score == 39.0 and new.status == "graded"       # a person decided: wrong, no flag left
    new = rescore(res, key, G, {"5": "-"})
    assert new.questions[4].status == "blank"
    new = rescore(res, key, G, {"ID": "99999999"})
    assert new.student_id == "99999999"
