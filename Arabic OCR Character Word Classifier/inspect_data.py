"""Check a dataset BEFORE training: shapes, class balance, orientation, and what the glyphs look like.

  python inspect_data.py --data C:\\datasets\\ahcd --format ahcd-csv
  python inspect_data.py --data data\\mine --format folder --save-sheet results\\sheet.png

The glyphs are printed as text art so you can verify orientation and the class order without opening an
image: class 0 (alef) must look like a tall vertical stroke."""
import argparse
import sys

import cv2
import numpy as np

from src.data import ascii_glyph, load_ahcd_csv, load_folder, write_image
from src.labels import AHCD_NAMES

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["ahcd-csv", "folder"], default="ahcd-csv")
    ap.add_argument("--orientation", choices=["auto", "as-is", "transpose"], default="auto")
    ap.add_argument("--show", type=int, nargs="*", default=[0, 1, 2], help="class indices to print as text art")
    ap.add_argument("--save-sheet", default=None, help="optional: write a contact sheet PNG (one glyph per class)")
    a = ap.parse_args()

    d = load_ahcd_csv(a.data, a.orientation) if a.format == "ahcd-csv" else load_folder(a.data)
    names = d["names"]
    print(f"train {d['X_train'].shape}  test {d['X_test'].shape if 'X_test' in d else 'none'}  classes {len(names)}")
    if "orientation" in d:
        print(f"CSV orientation used: {d['orientation']}  (auto-detected from the alef class unless you set it)")
    counts = np.bincount(d["y_train"], minlength=len(names))
    print(f"train samples per class: min {counts.min()}  max {counts.max()}")
    for c in a.show:
        if c < len(names) and (d["y_train"] == c).any():
            print(f"\nclass {c} = {names[c]}  (first training sample)")
            print(ascii_glyph(d["X_train"][int(np.nonzero(d["y_train"] == c)[0][0])]))
    if len(names) == 28 and names == list(AHCD_NAMES):
        print("\nCheck: class 0 should look like a tall thin vertical stroke (alef); class 1 like a shallow bowl with one dot below (beh).")
    if a.save_sheet:
        tiles = []
        for c in range(len(names)):
            idx = np.nonzero(d["y_train"] == c)[0]
            tiles.append(cv2.resize((d["X_train"][idx[0]] * 255).astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST)
                         if len(idx) else np.full((96, 96), 255, np.uint8))
        cols = 7
        while len(tiles) % cols:
            tiles.append(np.full((96, 96), 255, np.uint8))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        write_image(a.save_sheet, np.vstack(rows))
        print(f"contact sheet written to {a.save_sheet} (left to right, top to bottom = class 0, 1, 2, ...)")


if __name__ == "__main__":
    main()
