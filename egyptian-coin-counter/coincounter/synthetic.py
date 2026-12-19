"""Synthetic scene generator for tests and the demo.

IMPORTANT: these images are drawn by code.  They contain NO real Egyptian coin
designs and NO real coin sizes; the diameters used by the tests/demo are
arbitrary placeholders.  They exist to exercise the pipeline's geometry.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

Coin = Tuple[float, float, float]  # (cx_px, cy_px, diameter_mm)
Card = Tuple[float, float, float, float, float]  # (cx, cy, w_mm, h_mm, angle_deg)


def make_scene(
    coins: Sequence[Coin],
    px_per_mm: float = 6.0,
    size_hw: Tuple[int, int] = (1200, 1600),
    card: Optional[Card] = None,
    ref_circle: Optional[Coin] = None,
    seed: int = 0,
    noise: float = 3.0,
    bg: Tuple[int, int, int] = (190, 192, 194),
    coin_bgr: Tuple[int, int, int] = (70, 150, 200),
    kinds: Optional[Sequence[str]] = None,
    ruler: Optional[Tuple[float, float, float, float, float]] = None,
) -> np.ndarray:
    """``kinds`` (optional, one per coin): gold | silver | bimetal | holed.

    ``ruler`` = (cx, cy, length_mm, width_mm, angle_deg): a translucent-looking ruler with
    1 mm ticks (longer at 5 and 10 mm) along one long edge.
    """
    h, w = size_hw
    img = np.full((h, w, 3), bg, np.uint8)

    if card is not None:
        cx, cy, wmm, hmm, ang = card
        box = cv2.boxPoints(((cx, cy), (wmm * px_per_mm, hmm * px_per_mm), ang))
        cv2.fillPoly(img, [box.astype(np.int32)], (245, 245, 240), cv2.LINE_AA)

    def draw_coin(cx, cy, dmm, tone):
        r = int(round(dmm * px_per_mm / 2))
        cv2.circle(img, (int(cx), int(cy)), r, tone, -1, cv2.LINE_AA)
        darker = tuple(int(c * 0.6) for c in tone)
        cv2.circle(img, (int(cx), int(cy)), r, darker, 3, cv2.LINE_AA)
        lighter = tuple(min(255, int(c * 1.12)) for c in tone)
        cv2.circle(img, (int(cx), int(cy)), int(r * 0.78), lighter, 2, cv2.LINE_AA)

    if ruler is not None:
        rx, ry, lmm, wmm, rang = ruler
        Lp, Wp = int(round(lmm * px_per_mm)), int(round(wmm * px_per_mm))
        patch = np.full((Lp, Wp, 3), (205, 160, 110), np.uint8)       # blue plastic (BGR)
        for i in range(int(lmm) + 1):
            y = int(round(i * px_per_mm))
            n = 14 if i % 10 == 0 else 9 if i % 5 == 0 else 5
            if 0 <= y < Lp:
                cv2.line(patch, (Wp - 1, y), (Wp - 1 - int(n * px_per_mm * 0.35), y), (60, 60, 60), 1)
        mask = np.full((Lp, Wp), 255, np.uint8)
        M = cv2.getRotationMatrix2D((Wp / 2, Lp / 2), rang, 1.0)
        M[0, 2] += rx - Wp / 2
        M[1, 2] += ry - Lp / 2
        warped = cv2.warpAffine(patch, M, (w, h), flags=cv2.INTER_LINEAR)
        wmask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
        img[wmask > 0] = warped[wmask > 0]

    gold, silver = (60, 165, 215), (140, 140, 145)

    def draw_kind(cx, cy, dmm, kind):
        r = int(round(dmm * px_per_mm / 2))
        c = (int(cx), int(cy))
        if kind == "gold":
            draw_coin(cx, cy, dmm, gold)
        elif kind == "silver":
            draw_coin(cx, cy, dmm, silver)
        elif kind == "bimetal":                      # silver rim, gold centre disc
            draw_coin(cx, cy, dmm, silver)
            cv2.circle(img, c, int(r * 0.68), gold, -1, cv2.LINE_AA)
            cv2.circle(img, c, int(r * 0.68), (40, 100, 140), 3, cv2.LINE_AA)
        elif kind == "holed":                        # silver with a hole showing the paper
            draw_coin(cx, cy, dmm, silver)
            cv2.circle(img, c, int(r * 0.2), bg, -1, cv2.LINE_AA)
            cv2.circle(img, c, int(r * 0.2), (110, 110, 115), 2, cv2.LINE_AA)
        else:
            raise ValueError(f"unknown coin kind {kind!r}")

    for i, (cx, cy, dmm) in enumerate(coins):
        if kinds is None:
            draw_coin(cx, cy, dmm, coin_bgr)
        else:
            draw_kind(cx, cy, dmm, kinds[i])
    if ref_circle is not None:
        draw_coin(*ref_circle, (150, 150, 155))

    rng = np.random.default_rng(seed)
    img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)
