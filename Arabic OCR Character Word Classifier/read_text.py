"""Read text from photos of Arabic written with SEPARATED letters (one word or several lines).

  python read_text.py data\\words --checkpoint runs\\resnet18_finetune\\model.pt --save-vis results\\vis
  python read_text.py word.jpg --baseline runs\\baseline\\model.joblib
  python read_text.py data\\words --checkpoint runs\\resnet18_finetune\\model.pt --labels data\\words\\words.csv

words.csv has the columns  file,text  (UTF-8; text in normal logical order, i.e. typed right to left).
It reports character error rate (CER), word error rate (WER) and exact-match accuracy, not just
per-letter accuracy. The recognised text is written to a UTF-8 file: open it in VS Code or Notepad,
because many Windows consoles do not display Arabic correctly."""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from src.data import read_gray, write_image
from src.metrics import levenshtein
from src.reader import Reader
from src.report import label_names

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_classifier(a):
    if a.baseline:
        import joblib
        from src.baseline import HogSvmClassifier
        d = joblib.load(a.baseline)
        c = HogSvmClassifier(d["clf"], d["letters"])
        return c, c.letters
    from src.infer import TorchClassifier
    c = TorchClassifier(a.checkpoint, "cpu")
    return c, c.letters


def draw(img, result, names):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for k, g in enumerate(result.glyphs):
        x0, y0, x1, y1 = g.box
        color = (0, 140, 255) if g.flags else (60, 190, 60)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        cv2.putText(vis, f"{k + 1}:{names[g.index]} {g.prob:.2f}", (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image file or folder")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint")
    g.add_argument("--baseline", help="runs/baseline/model.joblib from baseline.py")
    ap.add_argument("--labels", default=None, help="CSV with columns file,text for CER/WER")
    ap.add_argument("--method", choices=["sauvola", "otsu", "adaptive"], default="sauvola")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--min-prob", type=float, default=0.5)
    ap.add_argument("--out", default="results/reading.csv")
    ap.add_argument("--save-vis", default=None, help="folder for annotated images (boxes + letter names)")
    a = ap.parse_args()

    clf, letters = load_classifier(a)
    names = label_names(letters)
    reader = Reader(clf, letters, a.method, deskew=not a.no_deskew, min_prob=a.min_prob)
    src = Path(a.input)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXTS) if src.is_dir() else [src]
    refs = {}
    if a.labels:
        with open(a.labels, newline="", encoding="utf-8-sig") as fh:
            refs = {r["file"].strip(): r["text"].strip() for r in csv.DictReader(fh)}

    rows, edits_c, ref_c, edits_w, ref_w, exact, n_ref = [], 0, 0, 0, 0, 0, 0
    for f in files:
        img = read_gray(f)
        if img is None:
            print(f"- {f.name}: could not read, skipped")
            continue
        res = reader.read(img)
        row = {"file": f.name, "text": res.text.replace("\n", " | "), "letters": len(res.glyphs),
               "uncertain": len(res.uncertain), "skew_deg": round(res.skew_deg, 1), "notes": "; ".join(res.notes)}
        if f.name in refs:
            ref = refs[f.name]
            hyp = res.text.replace("\n", " ")
            rc, hc = ref.replace(" ", ""), hyp.replace(" ", "")
            ec, ew = levenshtein(rc, hc), levenshtein(ref.split(), hyp.split())
            edits_c, ref_c, edits_w, ref_w = edits_c + ec, ref_c + len(rc), edits_w + ew, ref_w + len(ref.split())
            exact, n_ref = exact + (ref.split() == hyp.split()), n_ref + 1
            row.update({"reference": ref, "CER": round(ec / max(len(rc), 1), 3), "match": ref.split() == hyp.split()})
        rows.append(row)
        print(f"- {f.name}: {row['letters']} letters, {row['uncertain']} uncertain" + (f", CER {row['CER']:.2f}" if "CER" in row else ""))
        if a.save_vis:
            Path(a.save_vis).mkdir(parents=True, exist_ok=True)
            write_image(Path(a.save_vis) / f"{f.stem}_vis.png", draw(img, res, names))

    if rows:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        try:
            fh = open(out, "w", newline="", encoding="utf-8-sig")
        except PermissionError:
            out = out.with_name(out.stem + "_new.csv")
            fh = open(out, "w", newline="", encoding="utf-8-sig")
        with fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nrecognised text written to {out} (UTF-8: open in VS Code or Excel)")
    if n_ref:
        print(f"\nagainst {n_ref} labelled images:  CER {edits_c / max(ref_c, 1):.2%} | WER {edits_w / max(ref_w, 1):.2%} | "
              f"exact-match {exact / n_ref:.2%}")


if __name__ == "__main__":
    main()
