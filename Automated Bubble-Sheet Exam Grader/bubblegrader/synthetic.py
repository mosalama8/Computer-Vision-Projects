"""SYNTHETIC filled sheets + simulated phone photos.

These are for testing and demos only.  A pass on synthetic data shows the code behaves as designed
under the distortions modelled here (rotation, perspective, lighting, shadow, noise, blur, JPEG);
it is NOT a measurement of accuracy on real, hand-filled, phone-photographed sheets.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import Config
from .layout import id_positions, mm_to_px, question_positions
from .template import render_template


# ----------------------------------------------------------------------------------------------
# Filling a template
# ----------------------------------------------------------------------------------------------
@dataclass
class SheetTruth:
    file: str
    student_id: str
    intended: str          # one char per question: letter | '-' blank | '*' multiple marks (deliberate)
    kinds: Dict[int, str]  # question -> 'normal' | 'faint' | 'multiple' | 'erased' | 'blank'


def _mark(img, cx, cy, r_px, rng, strength: str):
    """Draw a pencil-like mark (on a local patch, so it is fast).  strength: dark | faint | smudge."""
    jx, jy = rng.normal(0, 0.06 * r_px, 2)
    ccx, ccy = cx + jx, cy + jy
    if strength == "dark":
        rad, grey = r_px * rng.uniform(0.82, 1.0), rng.uniform(25, 85)
    elif strength == "faint":
        rad, grey = r_px * rng.uniform(0.35, 0.55), rng.uniform(110, 150)
    else:   # smudge left by an imperfect erasure
        rad, grey = r_px * rng.uniform(0.5, 0.8), rng.uniform(205, 225)
    half = int(np.ceil(r_px * 1.6))
    x0, y0 = int(round(ccx)) - half, int(round(ccy)) - half
    H, W = img.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + 2 * half + 1, W), min(y0 + 2 * half + 1, H)
    if xb <= xa or yb <= ya:
        return
    patch = img[ya:yb, xa:xb]
    layer = np.zeros(patch.shape[:2], np.uint8)
    cv2.circle(layer, (int(round(ccx - xa)), int(round(ccy - ya))), max(1, int(round(rad))), 255, -1, cv2.LINE_AA)
    tex = cv2.GaussianBlur(rng.normal(0, 1, patch.shape[:2]).astype(np.float32), (0, 0), 1.2)
    tex = 1.0 + 0.12 * tex / (tex.std() + 1e-6)
    a = (layer.astype(np.float32) / 255.0)[..., None]
    colour = np.clip(grey * tex, 0, 255)[..., None]
    patch[:] = np.clip(patch * (1 - a) + colour * a, 0, 255).astype(np.uint8)


def fill_sheet(cfg: Config, answers: Dict[int, str], student_id: str, rng: np.random.Generator,
               dpi: int = 200, blank_img: Optional[np.ndarray] = None,
               p_faint: float = 0.0, p_multiple: float = 0.0, p_erased: float = 0.0,
               ) -> Tuple[np.ndarray, str, Dict[int, str]]:
    """Return (filled image, intended string, kinds).  ``answers[q]`` is a letter, or '' for blank."""
    L = cfg.layout
    img = (blank_img if blank_img is not None else render_template(cfg, dpi)).copy()
    r_px = mm_to_px(L.bubble_diameter_mm / 2, dpi)
    labels = cfg.option_labels
    pos = question_positions(L)
    intended, kinds = [], {}
    for q in range(1, L.n_questions + 1):
        a = answers.get(q, "")
        if not a:
            intended.append("-")
            kinds[q] = "blank"
            continue
        k = labels.index(a)
        roll = rng.random()
        if roll < p_multiple:
            other = rng.choice([i for i in range(L.n_options) if i != k])
            for kk in (k, int(other)):
                x, y = pos[(q, kk)]
                _mark(img, mm_to_px(x, dpi), mm_to_px(y, dpi), r_px, rng, "dark")
            intended.append("*")
            kinds[q] = "multiple"
        elif roll < p_multiple + p_faint:
            x, y = pos[(q, k)]
            _mark(img, mm_to_px(x, dpi), mm_to_px(y, dpi), r_px, rng, "faint")
            intended.append(a)
            kinds[q] = "faint"
        elif roll < p_multiple + p_faint + p_erased:
            other = rng.choice([i for i in range(L.n_options) if i != k])
            x0, y0 = pos[(q, int(other))]
            _mark(img, mm_to_px(x0, dpi), mm_to_px(y0, dpi), r_px, rng, "smudge")
            x, y = pos[(q, k)]
            _mark(img, mm_to_px(x, dpi), mm_to_px(y, dpi), r_px, rng, "dark")
            intended.append(a)
            kinds[q] = "erased"
        else:
            x, y = pos[(q, k)]
            _mark(img, mm_to_px(x, dpi), mm_to_px(y, dpi), r_px, rng, "dark")
            intended.append(a)
            kinds[q] = "normal"
    if L.id_digits and student_id:
        ip = id_positions(L)
        for c, ch in enumerate(student_id[: L.id_digits]):
            x, y = ip[(c, int(ch))]
            _mark(img, mm_to_px(x, dpi), mm_to_px(y, dpi), r_px, rng, "dark")
    return img, "".join(intended), kinds


# ----------------------------------------------------------------------------------------------
# Simulating a photograph
# ----------------------------------------------------------------------------------------------
@dataclass
class PhotoParams:
    canvas: Tuple[int, int] = (2400, 3200)      # (w, h) of the simulated photo
    rotation_deg: float = 0.0                   # in-plane rotation (any angle; 180 = upside down)
    perspective: float = 0.03                   # corner jitter as a fraction of the page size
    margin: float = 0.07                        # page margin inside the photo (fraction)
    light_gradient: float = 0.15                # 0..1 strength of a linear lighting gradient
    shadow: float = 0.0                         # 0..1 darkness of a soft shadow across part of the page
    noise_sigma: float = 3.0
    blur_sigma: float = 0.8
    jpeg_quality: int = 88
    background: int = 95


LEVELS = {
    "clean": dict(rotation=(0, 2), perspective=0.01, light=0.05, shadow=0.0, noise=1.5, blur=0.5),
    "moderate": dict(rotation=(-8, 8), perspective=0.03, light=0.2, shadow=0.0, noise=3.0, blur=0.9),
    "hard": dict(rotation=(-15, 15), perspective=0.05, light=0.3, shadow=0.35, noise=5.0, blur=1.3),
}


def random_photo_params(rng: np.random.Generator, level: str = "moderate",
                        allow_orientation: bool = False) -> PhotoParams:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {list(LEVELS)}")
    lv = LEVELS[level]
    rot = float(rng.uniform(*lv["rotation"]))
    if allow_orientation:
        rot += float(rng.choice([0, 90, 180, 270]))
    return PhotoParams(rotation_deg=rot, perspective=lv["perspective"], light_gradient=lv["light"],
                       shadow=lv["shadow"], noise_sigma=lv["noise"], blur_sigma=lv["blur"],
                       jpeg_quality=int(rng.integers(80, 93)))


def simulate_photo(sheet: np.ndarray, p: PhotoParams, rng: np.random.Generator) -> np.ndarray:
    """Place the sheet on a background with perspective, rotation, lighting, noise, blur and JPEG."""
    sh, sw = sheet.shape[:2]
    W, H = p.canvas
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    # fit the sheet inside the canvas (rotation may swap which dimension is limiting)
    th = np.deg2rad(p.rotation_deg)
    bw = abs(sw * np.cos(th)) + abs(sh * np.sin(th))
    bh = abs(sw * np.sin(th)) + abs(sh * np.cos(th))
    scale = min(W * (1 - 2 * p.margin) / bw, H * (1 - 2 * p.margin) / bh)
    cx, cy = W / 2, H / 2
    pts = []
    for x, y in src:
        dx, dy = (x - sw / 2) * scale, (y - sh / 2) * scale
        pts.append((cx + dx * np.cos(th) - dy * np.sin(th), cy + dx * np.sin(th) + dy * np.cos(th)))
    dst = np.array(pts, np.float32)
    jit = rng.uniform(-1, 1, dst.shape).astype(np.float32) * p.perspective * min(W, H)
    dst = dst + jit
    M = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(sheet, M, (W, H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                                 borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
    mask = (mask.astype(np.float32) / 255.0)[..., None]

    bg_noise = cv2.GaussianBlur(rng.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 6)
    bg = p.background + 14 * cv2.resize(bg_noise / (bg_noise.std() + 1e-6), (W, H))
    bg = np.repeat(np.clip(bg, 0, 255)[..., None], 3, axis=2)
    out = warped.astype(np.float32) * mask + bg * (1 - mask)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = (xx * np.cos(ang) + yy * np.sin(ang))
    grad = (grad - grad.min()) / (grad.max() - grad.min())
    out *= (1 - p.light_gradient * grad)[..., None]
    if p.shadow > 0:
        ang2 = rng.uniform(0, 2 * np.pi)
        d = (xx - cx) * np.cos(ang2) + (yy - cy) * np.sin(ang2)
        edge = rng.uniform(-0.1, 0.25) * min(W, H)
        soft = 1 / (1 + np.exp(-(d - edge) / (0.02 * min(W, H))))
        out *= (1 - p.shadow * soft)[..., None]
    out = cv2.GaussianBlur(out, (0, 0), p.blur_sigma) if p.blur_sigma > 0 else out
    out += rng.normal(0, p.noise_sigma, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(p.jpeg_quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------------------------
# Whole dataset
# ----------------------------------------------------------------------------------------------
def random_key(cfg: Config, rng: np.random.Generator) -> Dict[int, str]:
    return {q: cfg.option_labels[int(rng.integers(cfg.layout.n_options))]
            for q in range(1, cfg.layout.n_questions + 1)}


def generate_dataset(cfg: Config, n_sheets: int, out_dir: str | Path, seed: int = 0, level: str = "moderate",
                     p_faint: float = 0.02, p_multiple: float = 0.02, p_erased: float = 0.03,
                     p_blank: float = 0.03, allow_orientation: bool = False,
                     duplicate_id_pair: bool = False) -> Tuple[Dict[int, str], List[SheetTruth]]:
    """Write ``sheet_XXX.jpg``, ``answer_key.csv`` and ``truth.csv`` into ``out_dir``.

    Students get a random ability so item analysis has something to show.  Everything is SYNTHETIC.
    """
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = cfg.layout
    key = random_key(cfg, rng)
    blank_sheet = render_template(cfg, 200)
    truths: List[SheetTruth] = []
    ids = [f"{int(x):0{L.id_digits}d}" for x in rng.choice(10 ** L.id_digits, n_sheets, replace=False)] \
        if L.id_digits else [""] * n_sheets
    if duplicate_id_pair and n_sheets >= 2 and L.id_digits:
        ids[1] = ids[0]
    for i in range(n_sheets):
        ability = rng.uniform(0.35, 0.95)
        answers: Dict[int, str] = {}
        for q in range(1, L.n_questions + 1):
            if rng.random() < p_blank:
                answers[q] = ""
            elif rng.random() < ability:
                answers[q] = key[q]
            else:
                answers[q] = rng.choice([c for c in cfg.option_labels if c != key[q]])
        sheet, intended, kinds = fill_sheet(cfg, answers, ids[i], rng, 200, blank_sheet, p_faint, p_multiple, p_erased)
        photo = simulate_photo(sheet, random_photo_params(rng, level, allow_orientation), rng)
        name = f"sheet_{i + 1:03d}.jpg"
        cv2.imwrite(str(out / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truths.append(SheetTruth(name, ids[i], intended, kinds))
    with open(out / "answer_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer"])
        for q in sorted(key):
            w.writerow([q, key[q]])
    with open(out / "truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id", "answers"])
        for t in truths:
            w.writerow([t.file, t.student_id, t.intended])
    return key, truths
