"""Answer-key parsing and validation."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Union

from .config import Config
from .models import AnswerKeyError


@dataclass(frozen=True)
class KeyEntry:
    accepted: FrozenSet[str]     # empty set => question is ignored (not scored)
    points: float = 1.0

    @property
    def ignored(self) -> bool:
        return not self.accepted

    def display(self) -> str:
        return "-" if self.ignored else "|".join(sorted(self.accepted))


@dataclass
class AnswerKey:
    entries: Dict[int, KeyEntry] = field(default_factory=dict)

    @property
    def max_score(self) -> float:
        return float(sum(e.points for e in self.entries.values() if not e.ignored))

    def __getitem__(self, q: int) -> KeyEntry:
        return self.entries[q]

    def to_csv_text(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["question", "answer", "points"])
        for q in sorted(self.entries):
            e = self.entries[q]
            w.writerow([q, e.display(), f"{e.points:g}"])
        return buf.getvalue()


def _parse_answer(raw: str, labels: str, where: str) -> FrozenSet[str]:
    raw = (raw or "").strip().upper()
    if raw in ("", "-"):
        return frozenset()
    parts = [p.strip() for p in raw.replace("/", "|").replace(",", "|").split("|") if p.strip()]
    bad = [p for p in parts if len(p) != 1 or p not in labels]
    if bad:
        raise AnswerKeyError(f"{where}: invalid answer {bad[0]!r}; allowed: {', '.join(labels)} "
                             "(use B|C for several accepted answers, '-' to skip the question).")
    return frozenset(parts)


def _check_complete(entries: Dict[int, KeyEntry], cfg: Config) -> None:
    missing = [q for q in range(1, cfg.layout.n_questions + 1) if q not in entries]
    if missing:
        shown = ", ".join(map(str, missing[:10])) + (" ..." if len(missing) > 10 else "")
        raise AnswerKeyError(f"The key has no entry for question(s): {shown}. "
                             f"The sheet has {cfg.layout.n_questions}; use '-' for questions to ignore.")
    if not any(not e.ignored for e in entries.values()):
        raise AnswerKeyError("The key has no scored questions.")


def parse_key_string(s: str, cfg: Config) -> AnswerKey:
    """'ABCDE...' - exactly one character per question, '-' to ignore a question."""
    chars = "".join(ch for ch in s if not ch.isspace() and ch != ",")
    n = cfg.layout.n_questions
    if len(chars) != n:
        raise AnswerKeyError(f"Key string has {len(chars)} answers but the sheet has {n} questions.")
    entries = {i + 1: KeyEntry(_parse_answer(ch, cfg.option_labels, f"question {i + 1}"))
               for i, ch in enumerate(chars)}
    _check_complete(entries, cfg)
    return AnswerKey(entries)


def parse_key_csv(text: str, cfg: Config) -> AnswerKey:
    """CSV with header ``question,answer[,points]``."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        raise AnswerKeyError("The answer-key file is empty.")
    header = [c.strip().lower() for c in rows[0]]
    if "question" not in header or "answer" not in header:
        raise AnswerKeyError("The key CSV needs a header row with 'question' and 'answer' columns "
                             "(optional 'points').")
    iq, ia = header.index("question"), header.index("answer")
    ip = header.index("points") if "points" in header else None
    entries: Dict[int, KeyEntry] = {}
    for n, r in enumerate(rows[1:], start=2):
        where = f"key line {n}"
        try:
            q = int(r[iq].strip())
        except (ValueError, IndexError):
            raise AnswerKeyError(f"{where}: question number is not an integer.") from None
        if not (1 <= q <= cfg.layout.n_questions):
            raise AnswerKeyError(f"{where}: question {q} is outside 1..{cfg.layout.n_questions}.")
        if q in entries:
            raise AnswerKeyError(f"{where}: question {q} appears twice.")
        acc = _parse_answer(r[ia] if ia < len(r) else "", cfg.option_labels, f"{where} (question {q})")
        pts = 1.0
        if ip is not None and ip < len(r) and r[ip].strip():
            try:
                pts = float(r[ip])
            except ValueError:
                raise AnswerKeyError(f"{where}: points {r[ip]!r} is not a number.") from None
            if pts <= 0:
                raise AnswerKeyError(f"{where}: points must be positive.")
        entries[q] = KeyEntry(acc, pts)
    _check_complete(entries, cfg)
    return AnswerKey(entries)


def load_key(source: Union[str, Path], cfg: Config) -> AnswerKey:
    """``source`` is a CSV path.  (Use parse_key_string for inline keys.)"""
    p = Path(source)
    if not p.is_file():
        raise AnswerKeyError(f"Answer key file not found: {p}")
    return parse_key_csv(p.read_text(encoding="utf-8-sig"), cfg)
