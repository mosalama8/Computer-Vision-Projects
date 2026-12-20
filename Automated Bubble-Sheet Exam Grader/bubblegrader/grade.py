"""Decision rules: fills -> answer status, scoring, student ID, manual overrides.

Everything here is pure (no images), so it is easy to unit-test.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

from .config import GradingConfig
from .key import AnswerKey, KeyEntry
from .models import Flag, IdReading, QuestionReading, SheetResult


def decide_status(fills: Sequence[float], labels: str, g: GradingConfig) -> Tuple[str, Optional[str], List[str]]:
    """Return (status, answer, marked_letters) for one row of bubbles.

    * multiple   - two or more bubbles at/above ``mark_threshold``  (never auto-resolved)
    * answered   - exactly one mark, and no competing second mark
    * ambiguous  - a single mark with a competing faint/partial one (2nd/1st > ambiguous_ratio and
                   2nd >= faint_threshold), or ONLY a faint mark; ``answer`` is the strongest option
    * blank      - nothing at/above ``faint_threshold``
    """
    order = sorted(range(len(fills)), key=lambda i: fills[i], reverse=True)
    top = fills[order[0]]
    second = fills[order[1]] if len(order) > 1 else 0.0
    marked = [labels[i] for i in range(len(fills)) if fills[i] >= g.mark_threshold]
    if len(marked) >= 2:
        return "multiple", None, marked
    if len(marked) == 1:
        if second >= g.faint_threshold and second / max(top, 1e-9) > g.ambiguous_ratio:
            return "ambiguous", labels[order[0]], marked
        return "answered", marked[0], marked
    if top >= g.faint_threshold:
        return "ambiguous", labels[order[0]], []
    return "blank", None, []


def read_question(q: int, fills: Sequence[float], labels: str, g: GradingConfig) -> QuestionReading:
    status, answer, marked = decide_status(fills, labels, g)
    return QuestionReading(question=q, status=status, answer=answer, marked=marked,
                           fills=[round(float(f), 3) for f in fills])


def read_id(columns: Sequence[Sequence[float]], g: GradingConfig) -> IdReading:
    """``columns[c][d]`` = fill of digit d in column c."""
    digits, statuses = [], []
    for col in columns:
        status, ans, _ = decide_status(col, "0123456789", g)
        statuses.append(status)
        digits.append(ans if status == "answered" else "?")
    return IdReading(digits="".join(digits), valid="?" not in digits and len(digits) > 0, column_status=statuses)


def score_reading(r: QuestionReading, entry: Optional[KeyEntry], g: GradingConfig) -> None:
    """Fill in ``r.correct`` and ``r.points`` in place."""
    if entry is None or entry.ignored:
        r.correct, r.points = None, 0.0
        return
    counts_answer = r.status == "answered" or (r.status == "ambiguous" and g.ambiguous_policy == "tentative"
                                               and r.answer is not None)
    if counts_answer and r.answer is not None:
        if r.answer in entry.accepted:
            r.correct, r.points = True, entry.points
        else:
            r.correct, r.points = False, -abs(g.wrong_penalty)
    else:                                    # blank, multiple, or ambiguous under the 'zero' policy
        r.correct, r.points = False, 0.0


def question_flags(readings: Sequence[QuestionReading], g: GradingConfig) -> List[Flag]:
    flags: List[Flag] = []
    for r in readings:
        if r.overridden:
            continue
        if r.status == "multiple":
            flags.append(Flag("multiple_marks", "review",
                              f"Q{r.question}: multiple bubbles marked ({'/'.join(r.marked)}); scored 0.", r.question))
        elif r.status == "ambiguous":
            what = "only a faint mark" if not r.marked else "a competing partial mark"
            tent = "scored as " + str(r.answer) if g.ambiguous_policy == "tentative" else "scored 0"
            flags.append(Flag("ambiguous_mark", "review",
                              f"Q{r.question}: ambiguous ({what}); tentatively {r.answer}, {tent}.", r.question))
    n = len(readings)
    blanks = sum(r.status == "blank" for r in readings)
    if n and blanks / n > g.mostly_blank_frac:
        flags.append(Flag("mostly_blank", "review",
                          f"{blanks} of {n} questions are blank - empty sheet, missed bubbles or bad lighting?"))
    return flags


def totals(readings: Sequence[QuestionReading], key: AnswerKey) -> Tuple[float, float, float]:
    score = float(sum(r.points for r in readings))
    mx = key.max_score
    return score, mx, (100.0 * score / mx if mx > 0 else 0.0)


def finalize(result: SheetResult) -> SheetResult:
    if result.status != "failed":
        result.status = "needs_review" if result.review_flags else "graded"
    return result


_QUESTION_FLAG_CODES = {"multiple_marks", "ambiguous_mark"}


def rescore(result: SheetResult, key: AnswerKey, g: GradingConfig,
            overrides: Dict[str, str]) -> SheetResult:
    """Return a NEW result with manual overrides applied.

    ``overrides`` maps a question number (as string) to a letter ('-' = blank), and may contain
    the key ``"ID"`` to set the student ID.  Overridden questions are scored as a clean answer and
    no longer raise review flags.
    """
    res = copy.deepcopy(result)
    if res.status == "failed" and not res.questions:
        return res
    done = set()
    for r in res.questions:
        ov = overrides.get(str(r.question))
        if ov is not None:
            ov = ov.strip().upper()
            r.overridden = True
            r.status = "answered" if ov not in ("", "-") else "blank"
            r.answer = ov if ov not in ("", "-") else None
            r.marked = [r.answer] if r.answer else []
            done.add(r.question)
        score_reading(r, key.entries.get(r.question), g)
    res.flags = [f for f in res.flags if not (f.code in _QUESTION_FLAG_CODES and f.question in done)]
    if "ID" in overrides:
        sid = overrides["ID"].strip()
        res.student_id = sid or None
        if res.id_reading is not None:
            res.id_reading = IdReading(digits=sid, valid=bool(sid), column_status=res.id_reading.column_status)
        res.flags = [f for f in res.flags if f.code not in ("id_unreadable", "id_missing")]
    res.score, res.max_score, res.percent = totals(res.questions, key)
    if res.status == "failed":
        res.status = "needs_review"          # a human supplied the answers, but keep it visible
    return finalize(res)
