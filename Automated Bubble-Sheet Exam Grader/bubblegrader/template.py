"""Render the blank printable answer sheet (PNG and/or PDF) from the layout."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import Config
from .layout import (canonical_size, id_positions, marker_centres_mm, marker_sizes_mm, mm_to_px,
                     question_positions)


def render_template(cfg: Config, dpi: int = 200) -> np.ndarray:
    """Return the blank sheet as an 8-bit BGR image at ``dpi``."""
    L = cfg.layout
    w, h = canonical_size(L, dpi)
    img = np.full((h, w, 3), 255, np.uint8)
    px = lambda mm: mm_to_px(mm, dpi)          # noqa: E731
    ink = (20, 20, 20)
    font = cv2.FONT_HERSHEY_SIMPLEX
    thin = max(1, int(round(px(0.25))))
    line = max(1, int(round(px(0.35))))

    def text(s, x_mm, y_mm, scale_mm=3.2, thick=None, colour=ink):
        cv2.putText(img, s, (int(px(x_mm)), int(px(y_mm))), font, px(scale_mm) / 22.0, colour,
                    thick or thin, cv2.LINE_AA)

    # --- corner markers (big one top-left => orientation) -------------------------------
    for (cx, cy), size in zip(marker_centres_mm(L), marker_sizes_mm(L)):
        x0, y0 = int(round(px(cx - size / 2))), int(round(px(cy - size / 2)))
        x1, y1 = int(round(px(cx + size / 2))), int(round(px(cy + size / 2)))
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), -1)

    # --- header -------------------------------------------------------------------------
    text(L.title, L.marker_inset_mm + 12, 20, 5.2, thick=max(2, thin + 1))
    text("Name: ______________________________   Date: ______________", L.marker_inset_mm + 12, 34, 3.4)
    text("Use a dark pencil or pen. Fill the bubble completely. Erase fully to change an answer.",
         L.marker_inset_mm + 12, 43, 2.6)
    text("Do not fold, staple or write on the black squares in the corners.",
         L.marker_inset_mm + 12, 48, 2.6)

    r_px = int(round(px(L.bubble_diameter_mm / 2)))

    def bubble(x_mm, y_mm):
        cv2.circle(img, (int(round(px(x_mm))), int(round(px(y_mm)))), r_px, ink, line, cv2.LINE_AA)

    # --- student-ID grid ----------------------------------------------------------------
    if L.id_digits:
        text("Student ID", L.id_left_mm - 16, L.id_top_mm - 6, 3.4, thick=max(2, thin + 1))
        for (c, dgt), (x, y) in id_positions(L).items():
            bubble(x, y)
            if c == 0:
                text(str(dgt), x - 8, y + 1.2, 3.0)

    # --- questions ------------------------------------------------------------------------
    pos = question_positions(L)
    labels = cfg.option_labels
    for (q, k), (x, y) in pos.items():
        bubble(x, y)
        if k == 0:
            text(f"{q}", x - 11 if q < 10 else x - 12.5, y + 1.2, 3.0)
    # option letters above each block
    n_blocks_ = (L.n_questions + L.rows_per_block - 1) // L.rows_per_block
    for b in range(n_blocks_):
        first_q = b * L.rows_per_block + 1
        for k in range(L.n_options):
            x, _ = pos[(first_q, k)]
            text(labels[k], x - 1.2, L.questions_top_mm - 6.5, 3.2)
    return img


def save_template(cfg: Config, png: Optional[str | Path] = None, pdf: Optional[str | Path] = None,
                  dpi: int = 200) -> np.ndarray:
    img = render_template(cfg, dpi)
    if png:
        cv2.imwrite(str(png), img)
    if pdf:
        from PIL import Image
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(str(pdf), "PDF", resolution=float(dpi))
    return img
