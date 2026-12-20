"""Turn photos of YOUR handwriting into a labelled test set, with no manual labelling.

Write the alphabet on paper, from alef to yeh, RIGHT TO LEFT, with the letters separated, one
alphabet per line (3-5 lines per page is plenty). Photograph the page and run:

  python make_samples.py photos\\page1.jpg photos\\page2.jpg --out data\\mine --writer salama

Every line that contains exactly 28 letters is cut into 28 crops and saved in class folders
(alef, beh, teh, ...), because the letter order tells us the labels. Lines with a different number of
letters are reported and skipped: usually a dot detached from its letter, two letters touching, or a
stray mark. Retake or rewrite those lines more carefully."""
import argparse
import sys
from pathlib import Path

import numpy as np

from src.data import read_gray, write_image
from src.labels import AHCD_NAMES
from src.preprocess import normalize_glyph
from src.reader import Reader

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+", help="image files or folders")
    ap.add_argument("--out", default="data/mine")
    ap.add_argument("--writer", default="me", help="label for the file names (several writers = better test)")
    ap.add_argument("--n", type=int, default=28, help="letters per line (default 28)")
    ap.add_argument("--method", choices=["sauvola", "otsu", "adaptive"], default="sauvola")
    ap.add_argument("--no-deskew", action="store_true")
    a = ap.parse_args()

    files = []
    for p in map(Path, a.photos):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    reader = Reader(lambda X: np.zeros((len(X), 1)), ["?"], a.method, deskew=not a.no_deskew)
    saved = skipped = 0
    for f in files:
        img = read_gray(f)
        if img is None:
            print(f"{f.name}: could not read")
            continue
        g8, lines, notes, skew = reader.segment(img)
        print(f"{f.name}: {len(lines)} line(s) found" + (f" ({'; '.join(notes)})" if notes else ""))
        for li, line in enumerate(lines, 1):
            if len(line) != a.n:
                print(f"   line {li}: {len(line)} letters, expected {a.n}  -> skipped")
                skipped += 1
                continue
            for k, g in enumerate(line):                       # right to left = alef first
                glyph = normalize_glyph(Reader.glyph_crop(g8, g))
                d = Path(a.out) / AHCD_NAMES[k]
                d.mkdir(parents=True, exist_ok=True)
                write_image(d / f"{a.writer}_{f.stem}_L{li}.png", (glyph * 255).astype(np.uint8))
            saved += 1
            print(f"   line {li}: ok, {a.n} samples saved")
    print(f"\n{saved} line(s) saved, {skipped} skipped. Samples are in {a.out}")


if __name__ == "__main__":
    main()
