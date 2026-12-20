"""Item analysis (per-question difficulty / discrimination) and exam-level statistics.

All figures describe THIS batch of sheets.  With few students they are noisy: the discrimination
index is not computed below ``MIN_N_DISCRIMINATION`` sheets, and every flag is a prompt to look at
the question, not a verdict.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import Config
from .key import AnswerKey
from .models import SheetResult

MIN_N_DISCRIMINATION = 10
VERY_HARD = 0.20
VERY_EASY = 0.90
POOR_DISCRIMINATION = 0.10
UPPER_LOWER_FRAC = 0.27


@dataclass
class ItemStat:
    question: int
    key: str
    n: int
    facility: Optional[float]                 # share of sheets answering correctly (blank/multiple = wrong)
    discrimination: Optional[float]           # upper-27% facility minus lower-27% facility
    distribution: Dict[str, int]              # letters + blank / multiple / ambiguous
    flags: List[str] = field(default_factory=list)


@dataclass
class ExamStats:
    n_sheets: int
    mean: Optional[float] = None
    median: Optional[float] = None
    sd: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    kr20: Optional[float] = None
    note: str = ""


@dataclass
class ItemAnalysis:
    items: List[ItemStat]
    exam: ExamStats

    def rows(self, labels: str) -> List[Dict[str, object]]:
        out = []
        for it in self.items:
            row: Dict[str, object] = {"question": it.question, "key": it.key, "n": it.n,
                                      "facility": _r(it.facility), "discrimination": _r(it.discrimination)}
            for c in labels:
                row[f"n_{c}"] = it.distribution.get(c, 0)
            row["n_blank"] = it.distribution.get("blank", 0)
            row["n_multiple"] = it.distribution.get("multiple", 0)
            row["n_ambiguous"] = it.distribution.get("ambiguous", 0)
            row["flags"] = ";".join(it.flags)
            out.append(row)
        return out


def _r(x: Optional[float], nd: int = 3):
    return None if x is None else round(float(x), nd)


def item_analysis(results: Sequence[SheetResult], key: AnswerKey, cfg: Config) -> ItemAnalysis:
    sheets = [r for r in results if r.status != "failed" and r.questions]
    n = len(sheets)
    labels = cfg.option_labels
    scored_qs = [q for q in sorted(key.entries) if not key.entries[q].ignored]
    if n == 0:
        return ItemAnalysis([], ExamStats(0, note="No sheets could be read."))

    correct = np.zeros((n, len(scored_qs)), dtype=float)
    for i, s in enumerate(sheets):
        by_q = {r.question: r for r in s.questions}
        for j, q in enumerate(scored_qs):
            correct[i, j] = 1.0 if by_q[q].correct else 0.0
    raw_total = correct.sum(axis=1)                       # number correct, used for grouping and KR-20
    scores = np.array([s.score if s.score is not None else 0.0 for s in sheets], dtype=float)

    # upper / lower groups by raw number correct
    k = max(1, int(round(UPPER_LOWER_FRAC * n)))
    order = np.argsort(-raw_total, kind="stable")
    upper, lower = order[:k], order[-k:]

    items: List[ItemStat] = []
    for j, q in enumerate(scored_qs):
        entry = key.entries[q]
        dist = {c: 0 for c in labels}
        dist.update({"blank": 0, "multiple": 0, "ambiguous": 0})
        for s in sheets:
            r = {x.question: x for x in s.questions}[q]
            if r.status == "answered" and r.answer:
                dist[r.answer] += 1
            else:
                dist[r.status] += 1
        fac = float(correct[:, j].mean())
        disc = None
        if n >= MIN_N_DISCRIMINATION and k >= 1:
            disc = float(correct[upper, j].mean() - correct[lower, j].mean())
        flags: List[str] = []
        if fac < VERY_HARD:
            flags.append("very_hard")
        if fac > VERY_EASY:
            flags.append("very_easy")
        if disc is not None and disc < POOR_DISCRIMINATION:
            flags.append("poor_discrimination")
        if n >= MIN_N_DISCRIMINATION:
            letters = {c: dist[c] for c in labels}
            modal = max(letters, key=lambda c: letters[c])
            correct_n = sum(dist[c] for c in entry.accepted)
            if modal not in entry.accepted and letters[modal] > correct_n and letters[modal] / n >= 0.4:
                flags.append("check_key")      # most students chose a different answer than the key
        items.append(ItemStat(q, entry.display(), n, fac, disc, dist, flags))

    sd = float(np.std(scores, ddof=1)) if n > 1 else None
    exam = ExamStats(n_sheets=n, mean=_r(scores.mean(), 2), median=_r(float(np.median(scores)), 2),
                     sd=_r(sd, 2), min=_r(scores.min(), 2), max=_r(scores.max(), 2))
    kq = len(scored_qs)
    var_pop = float(raw_total.var())
    if n >= 2 and kq >= 2 and var_pop > 0:
        p = correct.mean(axis=0)
        exam.kr20 = _r(kq / (kq - 1) * (1 - float((p * (1 - p)).sum()) / var_pop), 3)
        exam.note = "KR-20 treats every question as worth equal points; with few sheets it is very noisy."
    else:
        exam.note = "KR-20 not computed (needs >= 2 sheets with different scores)."
    return ItemAnalysis(items, exam)
