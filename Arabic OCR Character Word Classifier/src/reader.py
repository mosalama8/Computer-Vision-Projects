"""Page / word reader: image -> binarise -> deskew -> connected components -> letters (dots attached)
-> classifier -> right-to-left text.

The classifier is any callable (N, 32, 32) float32 -> (N, classes) probabilities."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List

import cv2
import numpy as np

from .preprocess import binarize, ensure_light_background, estimate_skew, normalize_glyph, rotate, to_gray
from .segment import Group, extract_groups, split_words


@dataclass
class Glyph:
    box: tuple
    index: int
    letter: str
    prob: float
    top3: list
    n_dots: int
    flags: List[str] = field(default_factory=list)


@dataclass
class ReadResult:
    text: str
    lines: List[List[List[Glyph]]]          # lines -> words -> glyphs (reading order)
    skew_deg: float
    notes: List[str]

    @property
    def glyphs(self) -> List[Glyph]:
        return [g for line in self.lines for word in line for g in word]

    @property
    def uncertain(self) -> List[Glyph]:
        return [g for g in self.glyphs if g.flags]


class Reader:
    def __init__(self, classifier: Callable, letters: List[str], binarize_method: str = "sauvola",
                 deskew: bool = True, min_prob: float = 0.5, split_wide: bool = True, word_ratio: float = 1.8):
        self.classifier, self.letters = classifier, letters
        self.method, self.deskew, self.min_prob = binarize_method, deskew, min_prob
        self.split_wide, self.word_ratio = split_wide, word_ratio

    @staticmethod
    def glyph_crop(g8: np.ndarray, g: Group, pad: int = 2) -> np.ndarray:
        """Grey crop of one letter with everything that is not part of it painted out
        (keeps the anti-aliased strokes the classifier was trained on)."""
        h, w = g8.shape
        x0, y0, x1, y1 = g.box
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        crop = g8[Y0:Y1, X0:X1].copy()
        m = np.zeros(crop.shape, np.uint8)
        m[y0 - Y0:y0 - Y0 + g.mask.shape[0], x0 - X0:x0 - X0 + g.mask.shape[1]] = g.mask
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        crop[m == 0] = 255
        return crop

    def segment(self, image: np.ndarray):
        """image -> (grey page after deskew, lines of letter groups, notes, skew angle)."""
        g8 = (ensure_light_background(to_gray(image)) * 255).astype(np.uint8)
        ink = binarize(g8, self.method)
        skew = 0.0
        if self.deskew:
            skew = estimate_skew(ink)
            if skew:
                ink, g8 = rotate(ink, skew), rotate(g8, skew, border=255)
        lines, notes = extract_groups(ink, split_wide=self.split_wide)
        return g8, lines, notes, skew

    def read(self, image: np.ndarray) -> ReadResult:
        g8, lines, notes, skew = self.segment(image)
        flat = [g for line in lines for g in line]
        if not flat:
            return ReadResult("", [], skew, notes + ["no letters found"])
        crops = np.stack([normalize_glyph(self.glyph_crop(g8, g)) for g in flat])
        probs = np.asarray(self.classifier(crops))
        info = {}
        for g, p in zip(flat, probs):
            order = np.argsort(p)[::-1]
            flags = list(g.flags)
            if p[order[0]] < self.min_prob:
                flags.append(f"low confidence ({p[order[0]]:.2f})")
            info[id(g)] = Glyph(g.box, int(order[0]), self.letters[int(order[0])], float(p[order[0]]),
                                [(self.letters[int(i)], float(p[i])) for i in order[:3]], len(g.dots), flags)
        out_lines, text_lines = [], []
        for line in lines:
            words = [[info[id(g)] for g in w] for w in split_words(line, ratio=self.word_ratio)]
            out_lines.append(words)
            text_lines.append(" ".join("".join(gl.letter for gl in w) for w in words))
        return ReadResult("\n".join(text_lines), out_lines, skew, notes)
