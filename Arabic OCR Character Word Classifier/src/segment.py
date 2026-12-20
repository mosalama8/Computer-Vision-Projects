"""Connected-component segmentation for (separated) Arabic letters.

Arabic specifics handled here:
  * dots are separate connected components -> they are detected and glued back to the letter they belong to
  * reading order is right-to-left, line by line from the top
  * word breaks are inferred from the gaps between letters
  * two letters written touching form one component -> optionally split at the narrowest column

What it does NOT do: cut cursive (joined) words into letters. Joined letters form a single
component, so this segmenter is meant for letters written separately (or isolated characters)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Comp:
    id: int
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class Group:
    """One letter: a base component plus the dots attached to it."""
    base: Comp
    dots: List[Comp] = field(default_factory=list)
    box: Tuple[int, int, int, int] = (0, 0, 0, 0)          # x0, y0, x1, y1 (exclusive)
    mask: Optional[np.ndarray] = None                       # uint8 ink mask local to box
    flags: List[str] = field(default_factory=list)

    def update_box(self):
        parts = [self.base] + self.dots
        self.box = (min(c.x for c in parts), min(c.y for c in parts),
                    max(c.x + c.w for c in parts), max(c.y + c.h for c in parts))

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2

    @property
    def w(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def h(self) -> int:
        return self.box[3] - self.box[1]


# --------------------------------------------------------------------------- #
# Pure logic on components (testable without images)
# --------------------------------------------------------------------------- #
def split_bases_and_dots(comps: List[Comp], dot_area_frac: float = 0.25, dot_size_frac: float = 0.5):
    """Dots are small in AREA and in SIZE relative to the letter bodies."""
    if not comps:
        return [], [], 0.0
    areas = np.array([c.area for c in comps], float)
    ref_area = float(np.percentile(areas, 85))
    cand = [c for c in comps if c.area >= dot_area_frac * ref_area]
    ref_h = float(np.median([c.h for c in cand])) if cand else float(np.median([c.h for c in comps]))
    bases, dots = [], []
    for c in comps:
        if c.area >= dot_area_frac * ref_area or max(c.w, c.h) > dot_size_frac * ref_h:
            bases.append(c)
        else:
            dots.append(c)
    return bases, dots, ref_h


def attach_dots(bases: List[Comp], dots: List[Comp], ref_h: float, max_cost_frac: float = 0.8) -> List[Group]:
    """Give every dot to the nearest letter (horizontal overlap first, small vertical gap next).
    Dots that are far from every letter are discarded as noise."""
    groups = [Group(b) for b in bases]
    for d in dots:
        best, best_cost = None, None
        for g in groups:
            b = g.base
            x0, x1 = b.x - 0.15 * b.w, b.x + 1.15 * b.w
            dx = 0.0 if x0 <= d.cx <= x1 else min(abs(d.cx - x0), abs(d.cx - x1))
            dy = max(0, b.y - (d.y + d.h), d.y - (b.y + b.h))
            cost = dx + 0.6 * dy
            if best_cost is None or cost < best_cost:
                best, best_cost = g, cost
        if best is not None and best_cost <= max_cost_frac * ref_h:
            best.dots.append(d)
    for g in groups:
        g.update_box()
    return groups


def assign_lines(groups: List[Group], line_tol: float = 0.6) -> List[List[Group]]:
    """Cluster letters into text lines (top to bottom); inside a line, order right-to-left."""
    if not groups:
        return []
    med_h = float(np.median([g.h for g in groups]))
    lines: List[List[Group]] = []
    for g in sorted(groups, key=lambda g: g.cy):
        for line in lines:
            if abs(g.cy - float(np.mean([m.cy for m in line]))) <= line_tol * med_h:
                line.append(g)
                break
        else:
            lines.append([g])
    lines.sort(key=lambda l: float(np.mean([m.cy for m in l])))
    return [sorted(l, key=lambda g: -g.cx) for l in lines]          # right-to-left


def split_words(line: List[Group], single_gap_factor: float = 1.2, ratio: float = 1.8) -> List[List[Group]]:
    """Break a right-to-left ordered line into words using the gaps between neighbouring letters.
    Gaps are split into 'small' and 'large' with a 1-D Otsu threshold."""
    if len(line) < 2:
        return [line] if line else []
    gaps = [line[i].box[0] - line[i + 1].box[2] for i in range(len(line) - 1)]   # right letter x0 - left letter x1
    med_w = float(np.median([g.w for g in line]))
    if len(gaps) == 1:
        cut = [gaps[0] > single_gap_factor * med_w]
    else:
        order = np.sort(gaps)
        best_t, best_var = None, -1.0
        for t in (order[:-1] + order[1:]) / 2:
            lo, hi = order[order <= t], order[order > t]
            if len(lo) == 0 or len(hi) == 0:
                continue
            var = len(lo) * len(hi) * (hi.mean() - lo.mean()) ** 2
            if var > best_var:
                best_t, best_var = t, var
        cut = [False] * len(gaps)
        if best_t is not None:
            lo, hi = order[order <= best_t], order[order > best_t]
            lo_m = max(float(lo.mean()), 1.0)
            if hi.mean() >= ratio * lo_m and hi.mean() >= 0.5 * med_w:
                cut = [g > best_t for g in gaps]
    words, cur = [], [line[0]]
    for g, c in zip(line[1:], cut):
        if c:
            words.append(cur)
            cur = []
        cur.append(g)
    words.append(cur)
    return words


def find_split_column(col_sums: np.ndarray, min_part_frac: float = 0.25, valley_frac: float = 0.25) -> Optional[int]:
    """Column at which a too-wide group (two touching letters) should be cut: the thinnest
    vertical slice of ink in the middle of the group. None if there is no clear neck."""
    n = len(col_sums)
    if n < 8:
        return None
    s = np.convolve(col_sums.astype(float), np.ones(3) / 3, mode="same")
    lo, hi = int(n * min_part_frac), int(n * (1 - min_part_frac))
    if hi <= lo:
        return None
    k = lo + int(np.argmin(s[lo:hi]))
    typical = float(np.median(s[s > 0])) if np.any(s > 0) else 0.0
    return k if typical > 0 and s[k] <= valley_frac * typical else None


# --------------------------------------------------------------------------- #
# Image-level wrapper
# --------------------------------------------------------------------------- #
def extract_groups(ink: np.ndarray, min_area_frac: float = 0.0015, split_wide: bool = True,
                   wide_factor: float = 1.8):
    """ink: uint8 mask (255 = ink). Returns (lines of letter groups, notes)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    page_area = ink.shape[0] * ink.shape[1]
    comps = [Comp(i, int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4]))
             for i in range(1, n) if stats[i, 4] >= max(8, min_area_frac * page_area * 0.05)]
    # discard specks that are tiny relative to the biggest components
    if comps:
        biggest = max(c.area for c in comps)
        comps = [c for c in comps if c.area >= 0.01 * biggest]
    notes = []
    bases, dots, ref_h = split_bases_and_dots(comps)
    groups = attach_dots(bases, dots, ref_h)
    dropped = len(dots) - sum(len(g.dots) for g in groups)
    if dropped:
        notes.append(f"{dropped} stray dot(s) ignored")
    for g in groups:
        x0, y0, x1, y1 = g.box
        ids = [g.base.id] + [d.id for d in g.dots]
        g.mask = np.isin(labels[y0:y1, x0:x1], ids).astype(np.uint8) * 255
    if split_wide and groups:
        med_w = float(np.median([g.w for g in groups]))
        out = []
        for g in groups:
            cut = find_split_column((g.mask > 0).sum(axis=0)) if g.w > wide_factor * med_w else None
            if cut is None:
                out.append(g)
                continue
            for part, (a, b) in enumerate(((0, cut), (cut, g.w))):
                m = g.mask[:, a:b]
                ys, xs = np.nonzero(m)
                if len(ys) == 0:
                    continue
                sub = Group(g.base, [], (g.box[0] + a + int(xs.min()), g.box[1] + int(ys.min()),
                                         g.box[0] + a + int(xs.max()) + 1, g.box[1] + int(ys.max()) + 1))
                sub.mask = m[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                sub.flags.append("split from a wide blob")
                out.append(sub)
        groups = out
    return assign_lines(groups), notes
