import numpy as np
import pytest

from bubblegrader.analysis import item_analysis
from bubblegrader.grade import read_question, score_reading
from bubblegrader.config import GradingConfig
from bubblegrader.key import parse_key_csv, parse_key_string
from bubblegrader.models import AnswerKeyError, Registration, SheetResult


def test_key_string_ok_and_errors(cfg):
    k = parse_key_string("ABCDE" * 8, cfg)
    assert k.max_score == 40
    with pytest.raises(AnswerKeyError, match="40 questions"):
        parse_key_string("ABC", cfg)
    with pytest.raises(AnswerKeyError, match="invalid"):
        parse_key_string("Z" * 40, cfg)


def test_key_csv(cfg):
    rows = "\n".join(f"{q},{'AB'[q % 2]},{2 if q > 38 else 1}" for q in range(1, 41))
    k = parse_key_csv("question,answer,points\n" + rows, cfg)
    assert k.max_score == 38 + 4
    k = parse_key_csv("question,answer\n" + "\n".join(f"{q},B|C" for q in range(1, 41)), cfg)
    assert k[1].accepted == frozenset("BC")
    k = parse_key_csv("question,answer\n" + "\n".join(f"{q},{'-' if q == 3 else 'A'}" for q in range(1, 41)), cfg)
    assert k[3].ignored and k.max_score == 39


@pytest.mark.parametrize("text,msg", [
    ("", "empty"),
    ("q,a\n1,A", "header"),
    ("question,answer\n1,A", "no entry"),
    ("question,answer\n" + "\n".join(f"{q},A" for q in range(1, 41)) + "\n1,B", "twice"),
    ("question,answer\n41,A", "outside"),
    ("question,answer\nx,A", "integer"),
    ("question,answer,points\n" + "\n".join(f"{q},A,0" for q in range(1, 41)), "positive"),
])
def test_key_csv_errors(cfg, text, msg):
    with pytest.raises(AnswerKeyError, match=msg):
        parse_key_csv(text, cfg)


def _sheet(cfg, key, name, answers):
    g = GradingConfig()
    qs = []
    for q in range(1, 41):
        fills = [0.0] * 5
        if answers.get(q):
            fills["ABCDE".index(answers[q])] = 0.9
        r = read_question(q, fills, "ABCDE", g)
        score_reading(r, key.entries[q], g)
        qs.append(r)
    return SheetResult(name, "graded", None, sum(r.points for r in qs), key.max_score, 0, qs, None,
                       Registration(True))


def test_item_analysis_known_values(cfg):
    key = parse_key_string("A" * 40, cfg)
    sheets = []
    for i in range(12):
        # student i answers the first (i * 40 // 11) questions correctly: a perfectly ordered cohort
        n_right = round(i * 40 / 11)
        ans = {q: ("A" if q <= n_right else "B") for q in range(1, 41)}
        sheets.append(_sheet(cfg, key, f"s{i}", ans))
    ia = item_analysis(sheets, key, cfg)
    q1, q40 = ia.items[0], ia.items[-1]
    assert q1.facility == pytest.approx(11 / 12)                # everyone except student 0
    assert q40.facility == pytest.approx(1 / 12)                # only the top student
    assert q1.discrimination is not None and q40.discrimination == pytest.approx(1 / 3)   # top 3 of 12: 1 of 3 right vs 0 of 3
    assert ia.exam.n_sheets == 12 and ia.exam.kr20 is not None and ia.exam.kr20 > 0.9
    assert ia.exam.mean == pytest.approx(np.mean([s.score for s in sheets]), abs=0.01)
    assert "very_hard" in q40.flags


def test_item_analysis_small_n_has_no_discrimination(cfg):
    key = parse_key_string("A" * 40, cfg)
    sheets = [_sheet(cfg, key, f"s{i}", {q: "A" for q in range(1, 41)}) for i in range(3)]
    ia = item_analysis(sheets, key, cfg)
    assert all(it.discrimination is None for it in ia.items)
    assert ia.exam.kr20 is None


def test_check_key_flag(cfg):
    key = parse_key_string("A" * 40, cfg)
    sheets = [_sheet(cfg, key, f"s{i}", {q: ("C" if q == 7 else "A") for q in range(1, 41)}) for i in range(12)]
    ia = item_analysis(sheets, key, cfg)
    assert "check_key" in ia.items[6].flags


def test_no_sheets(cfg):
    key = parse_key_string("A" * 40, cfg)
    ia = item_analysis([], key, cfg)
    assert ia.exam.n_sheets == 0 and ia.items == []
