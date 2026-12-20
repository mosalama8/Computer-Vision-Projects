"""Single-sheet and batch grading."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .bubbles import bubble_diameter_px, detect_bubble_centres, fill_ratios, locate_grid, make_ink
from .config import Config
from .grade import finalize, question_flags, read_id, read_question, score_reading, totals
from .imageio import load_image
from .key import AnswerKey
from .layout import id_positions, positions_px, question_positions
from .models import (Flag, GraderError, IdReading, QuestionReading, Registration, RegistrationError,
                     SheetResult)
from .rectify import Rectified, find_quads, rectify


@dataclass
class SheetDebug:
    """Intermediate images/positions, used for annotation and the review UI."""
    rectified: Rectified
    positions: Dict[tuple, Tuple[float, float]]
    ink: np.ndarray


def failed_result(name: str, message: str, code: str = "registration") -> SheetResult:
    return SheetResult(file=name, status="failed", student_id=None, score=None, max_score=None, percent=None,
                       questions=[], id_reading=None, registration=Registration(found=False),
                       flags=[Flag(code, "error", message)])


def grade_image(img: np.ndarray, name: str, cfg: Config, key: AnswerKey) -> Tuple[SheetResult, Optional[SheetDebug]]:
    L, B, G = cfg.layout, cfg.bubbles, cfg.grading
    quads = find_quads(img, cfg, top=4)
    if not quads:
        return failed_result(name, "Could not find the 4 corner markers. Make sure all four black squares are "
                                   "fully visible, unobscured and not cut off, the page fills most of the photo "
                                   "and the photo is in focus."), None
    dpi = cfg.rectify.work_dpi
    d_px = bubble_diameter_px(L, dpi)
    expected = {("q", q, k): p for (q, k), p in positions_px(question_positions(L), dpi).items()}
    if L.id_digits:
        expected.update({("id", c, d): p for (c, d), p in positions_px(id_positions(L), dpi).items()})
    # Try the best marker quads in turn; keep the one whose printed bubbles line up best.  This guards
    # against a spurious blob being taken for a corner marker.
    best = None
    for quad in quads:
        try:
            rect = rectify(img, cfg, quad)
        except RegistrationError as exc:
            if best is None:
                last_exc = exc
            continue
        ink = make_ink(rect.gray, B, d_px)
        loc = locate_grid(expected, detect_bubble_centres(ink, B, d_px), d_px, B)
        if best is None or loc.matched_fraction > best[2].matched_fraction:
            best = (rect, ink, loc)
        if loc.matched_fraction >= 0.85:
            break
    if best is None:
        return failed_result(name, str(last_exc)), None
    rect, ink, loc = best
    fills = fill_ratios(ink, loc.positions, d_px, B.inner_frac)

    flags: List[Flag] = list(rect.flags)
    reg = rect.registration
    reg.grid_matched_fraction = round(loc.matched_fraction, 3)
    reg.grid_shift_px = round(loc.shift_px, 2)
    if loc.matched_fraction < B.min_matched_frac_warn:
        flags.append(Flag("weak_alignment", "review",
                          f"Only {loc.matched_fraction:.0%} of the printed bubbles were located; "
                          "bubble positions are estimated - check this sheet (blur, fold, glare or a partly "
                          "visible page?)."))
    if loc.shift_px > B.max_shift_frac_warn * d_px:
        flags.append(Flag("grid_shift", "warning",
                          f"The bubble grid was shifted by {loc.shift_px:.1f}px relative to the markers "
                          "(printing scale/offset or a bent page)."))

    labels = cfg.option_labels
    readings: List[QuestionReading] = []
    for q in range(1, L.n_questions + 1):
        r = read_question(q, [fills[("q", q, k)] for k in range(L.n_options)], labels, G)
        score_reading(r, key.entries.get(q), G)
        readings.append(r)
    flags.extend(question_flags(readings, G))

    id_reading: Optional[IdReading] = None
    student_id: Optional[str] = None
    if L.id_digits:
        cols = [[fills[("id", c, d)] for d in range(10)] for c in range(L.id_digits)]
        id_reading = read_id(cols, G)
        if id_reading.valid:
            student_id = id_reading.digits
        elif G.require_student_id:
            blank = all(s == "blank" for s in id_reading.column_status)
            flags.append(Flag("id_missing" if blank else "id_unreadable", "review",
                              "Student ID is empty." if blank else
                              f"Student ID could not be read cleanly (read '{id_reading.digits}')."))
            student_id = None
        else:
            student_id = None

    score, mx, pct = totals(readings, key)
    result = SheetResult(file=name, status="graded", student_id=student_id, score=score, max_score=mx,
                         percent=pct, questions=readings, id_reading=id_reading, registration=reg, flags=flags)
    return finalize(result), SheetDebug(rect, loc.positions, ink)


def grade_file(path: Union[str, Path], cfg: Config, key: AnswerKey) -> Tuple[SheetResult, Optional[SheetDebug]]:
    p = Path(path)
    try:
        img = load_image(p)
    except GraderError as exc:
        return failed_result(p.name, str(exc), "load_error"), None
    return grade_image(img, p.name, cfg, key)


def flag_duplicate_ids(results: Sequence[SheetResult]) -> None:
    """Batch-level check: two sheets with the same student ID are both flagged."""
    by_id: Dict[str, List[SheetResult]] = defaultdict(list)
    for r in results:
        if r.student_id:
            by_id[r.student_id].append(r)
    for sid, group in by_id.items():
        if len(group) > 1:
            names = ", ".join(g.file for g in group)
            for r in group:
                if not any(f.code == "duplicate_id" for f in r.flags):
                    r.flags.append(Flag("duplicate_id", "review",
                                        f"Student ID {sid} appears on {len(group)} sheets ({names})."))
                finalize(r)


def grade_batch(paths: Sequence[Union[str, Path]], cfg: Config, key: AnswerKey,
                progress: Optional[Callable[[int, int, str], None]] = None,
                keep_debug: bool = False) -> Tuple[List[SheetResult], Dict[str, SheetDebug]]:
    results: List[SheetResult] = []
    debug: Dict[str, SheetDebug] = {}
    for i, p in enumerate(paths):
        res, dbg = grade_file(p, cfg, key)
        results.append(res)
        if keep_debug and dbg is not None:
            debug[res.file] = dbg
        if progress:
            progress(i + 1, len(paths), res.file)
    flag_duplicate_ids(results)
    return results, debug
