"""Dataset loading. Everything is converted to ONE canonical form:
float32 arrays (N, 32, 32) in [0,1], light background, dark ink, character cropped and centred
(preprocess.normalize_glyph), so training and inference see identical inputs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .labels import AHCD_NAMES
from .preprocess import SIZE, ensure_light_background, normalize_glyph

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_gray(path) -> Optional[np.ndarray]:
    """cv2.imread fails on non-ASCII Windows paths; imdecode on the raw bytes does not."""
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def canonicalize(X: np.ndarray, renormalize: bool = True) -> np.ndarray:
    """(N, H, W) uint8/float -> (N, 32, 32) float32 canonical glyphs."""
    out = np.empty((len(X), SIZE, SIZE), np.float32)
    for i, img in enumerate(X):
        if renormalize:
            out[i] = normalize_glyph(img)
        else:
            a = ensure_light_background(img)
            out[i] = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA) if a.shape != (SIZE, SIZE) else a
    return out


# ------------------------------------------------------------------ AHCD (CSV) ----
def _find_csv(folder: Path, split: str, kind: str) -> Path:
    hits = [p for p in folder.rglob("*.csv") if split in p.name.lower() and kind in p.name.lower()]
    if not hits:
        found = sorted(p.name for p in folder.rglob("*.csv"))
        raise FileNotFoundError(f"no {split} {kind} CSV under {folder}. CSV files found: {found}")
    return hits[0]


def detect_orientation(X: np.ndarray, y: np.ndarray) -> str:
    """The AHCD CSV rows are often stored transposed. 'alef' (class 0) is a tall, thin stroke:
    if its ink is wider than tall, the images are transposed."""
    sel = X[y == 0][:300]
    ratios = []
    for img in sel:
        a = ensure_light_background(img)
        ys, xs = np.nonzero(a < 0.5)
        if len(ys):
            ratios.append((ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1))
    if not ratios:
        return "as-is"
    return "as-is" if float(np.median(ratios)) > 1.0 else "transpose"


def load_ahcd_csv(folder, orientation: str = "auto", renormalize: bool = True) -> dict:
    folder = Path(folder)
    out = {}
    for split in ("train", "test"):
        X = np.loadtxt(_find_csv(folder, split, "image"), delimiter=",", dtype=np.float32)
        y = np.loadtxt(_find_csv(folder, split, "label"), delimiter=",", dtype=np.float32).astype(int).ravel()
        if len(X) != len(y):
            raise ValueError(f"{split}: {len(X)} images but {len(y)} labels")
        if y.min() == 1:
            y = y - 1                                   # labels 1..28 -> 0..27
        X = X.reshape(-1, SIZE, SIZE)
        out[split] = (X, y)
    if orientation == "auto":
        orientation = detect_orientation(*out["train"])
    for split in ("train", "test"):
        X, y = out[split]
        out[split] = (np.transpose(X, (0, 2, 1)) if orientation == "transpose" else X, y)
    return {"X_train": canonicalize(out["train"][0], renormalize), "y_train": out["train"][1],
            "X_test": canonicalize(out["test"][0], renormalize), "y_test": out["test"][1],
            "names": list(AHCD_NAMES), "orientation": orientation}


# ----------------------------------------------------------------- image folders ----
def _load_dir(root: Path, names: List[str], renormalize: bool):
    X, y = [], []
    for idx, name in enumerate(names):
        d = root / name
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in EXTS:
                img = read_gray(p)
                if img is not None:
                    X.append(img if img.shape == (SIZE, SIZE) else cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
                    y.append(idx)
    if not X:
        return np.zeros((0, SIZE, SIZE), np.float32), np.zeros(0, int)
    return canonicalize(np.stack(X), renormalize), np.array(y)


def load_folder(root, renormalize: bool = True) -> dict:
    """root/<class>/*.png, optionally with root/train/<class> and root/test/<class>.
    If the folder names are AHCD names (alef, beh, ...) the full 28-letter AHCD order is used (so a
    partial set of letters still gets the right class indices); otherwise folders are sorted alphabetically."""
    root = Path(root)
    train_dir = root / "train" if (root / "train").is_dir() else root
    test_dir = root / "test" if (root / "test").is_dir() else None
    names = sorted(d.name for d in train_dir.iterdir() if d.is_dir() and d.name not in ("train", "test"))
    if names and set(names) <= set(AHCD_NAMES):
        names = list(AHCD_NAMES)        # always index against the full alphabet, even if some letters are missing
    Xtr, ytr = _load_dir(train_dir, names, renormalize)
    res = {"X_train": Xtr, "y_train": ytr, "names": names}
    if test_dir is not None:
        res["X_test"], res["y_test"] = _load_dir(test_dir, names, renormalize)
    return res


def split_val(y: np.ndarray, frac: float = 0.1, seed: int = 0):
    """Stratified train/validation indices."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=frac, stratify=y, random_state=seed)
    return tr, va


def ascii_glyph(img: np.ndarray) -> str:
    """A 32x32 glyph as text (two characters per pixel), so you can check orientation in the terminal."""
    chars = " .:-=+*#%@"
    rows = []
    for row in 1.0 - np.clip(img, 0, 1):
        rows.append("".join(chars[int(v * (len(chars) - 1))] * 2 for v in row))
    return "\n".join(rows)


def write_image(path, img_uint8: np.ndarray) -> None:
    """cv2.imwrite fails on non-ASCII Windows paths; encode in memory and write the bytes."""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img_uint8)
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))
