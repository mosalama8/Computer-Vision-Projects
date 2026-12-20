"""Draw grading results on the rectified sheet so a human can verify them at a glance.

Colours (BGR): green = student's answer is correct, red = wrong, blue ring = the keyed answer,
orange = flagged for review (multiple / ambiguous), grey = question not scored.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .bubbles import bubble_diameter_px
from .config import Config
from .key import AnswerKey
from .layout import mm_to_px
from .models import SheetResult
from .pipeline import SheetDebug

GREEN, RED, BLUE, ORANGE, GREY = (60, 170, 60), (50, 50, 220), (230, 130, 20), (0, 140, 255), (150, 150, 150)


def annotate(result: SheetResult, dbg: SheetDebug, cfg: Config, key: AnswerKey,
             max_width: Optional[int] = None) -> np.ndarray:
    img = dbg.rectified.color.copy()
    L = cfg.layout
    r = int(round(bubble_diameter_px(L, cfg.rectify.work_dpi) / 2))
    t = max(2, r // 5)
    labels = cfg.option_labels
    pos = dbg.positions

    def circle(k, colour, grow=3, thick=t):
        x, y = pos[k]
        cv2.circle(img, (int(round(x)), int(round(y))), r + grow, colour, thick, cv2.LINE_AA)

    for rd in result.questions:
        q = rd.question
        entry = key.entries.get(q)
        scored = entry is not None and not entry.ignored
        if rd.status in ("multiple", "ambiguous") and not rd.overridden:
            marked = rd.marked or ([rd.answer] if rd.answer else [])
            for ch in marked:
                circle(("q", q, labels.index(ch)), ORANGE, 4, t + 1)
        elif rd.status == "answered" and rd.answer:
            colour = GREY if not scored else (GREEN if rd.correct else RED)
            circle(("q", q, labels.index(rd.answer)), colour, 3, t + 1)
        if scored and not rd.correct:
            for ch in entry.accepted:
                circle(("q", q, labels.index(ch)), BLUE, 7, max(2, t - 1))

    if result.id_reading is not None:
        colour = GREEN if result.id_reading.valid else ORANGE
        for c, ch in enumerate(result.id_reading.digits):
            if ch.isdigit() and ("id", c, int(ch)) in pos:
                circle(("id", c, int(ch)), colour, 3, t)
            else:
                x, y = pos[("id", c, 0)]
                cv2.putText(img, "?", (int(x) - 8, int(y) - r - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ORANGE, 2,
                            cv2.LINE_AA)

    h, w = img.shape[:2]
    y = int(mm_to_px(L.page_h_mm - 10, cfg.rectify.work_dpi))
    score = "n/a" if result.score is None else f"{result.score:g}/{result.max_score:g} ({result.percent:.0f}%)"
    txt = f"{result.file} | ID {result.student_id or '?'} | score {score} | {result.status.upper()}"
    cv2.putText(img, txt, (int(mm_to_px(30, cfg.rectify.work_dpi)), y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                ORANGE if result.status != "graded" else (40, 40, 40), 2, cv2.LINE_AA)
    if max_width and w > max_width:
        img = cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    return img
