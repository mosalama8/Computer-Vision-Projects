"""Classical baseline: HOG + SVM (no deep learning). Train on the training set, test on the test set.

  python baseline.py --data C:\\datasets\\ahcd --format ahcd-csv
  python baseline.py --data C:\\datasets\\ahcd --format ahcd-csv --eval-folder data\\mine   # also test on your own samples
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np

from src.baseline import hog_features, train_svm
from src.data import load_ahcd_csv, load_folder
from src.labels import load_classes
from src.report import label_names, summarize, write_report

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["ahcd-csv", "folder"], default="ahcd-csv")
    ap.add_argument("--orientation", choices=["auto", "as-is", "transpose"], default="auto")
    ap.add_argument("--no-renormalize", action="store_true")
    ap.add_argument("--classes", default=None, help="JSON with {'letters': [...]} (default: AHCD 28 letters)")
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training samples (quick test)")
    ap.add_argument("--eval-folder", default=None, help="folder of your own samples (class sub-folders)")
    ap.add_argument("--out", default="runs/baseline")
    a = ap.parse_args()

    ren = not a.no_renormalize
    d = load_ahcd_csv(a.data, a.orientation, ren) if a.format == "ahcd-csv" else load_folder(a.data, ren)
    letters = load_classes(a.classes)
    if len(letters) != len(d["names"]):
        raise SystemExit(f"{len(d['names'])} classes in the data but {len(letters)} letters in the class list; pass --classes")
    Xtr, ytr = d["X_train"], d["y_train"]
    if a.limit:
        Xtr, ytr = Xtr[:a.limit], ytr[:a.limit]
    t0 = time.time()
    clf = train_svm(Xtr, ytr, a.C)
    print(f"trained HOG+SVM on {len(Xtr)} samples in {time.time() - t0:.0f}s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "letters": letters}, out / "model.joblib")

    sets = [("test", d["X_test"], d["y_test"])] if "X_test" in d else []
    if a.eval_folder:
        mine = load_folder(a.eval_folder, ren)
        sets.append(("your samples", mine["X_train"], mine["y_train"]))
    for name, X, y in sets:
        pred = clf.predict(hog_features(X))
        summ = write_report(out / name.replace(" ", "_"), y, pred, letters, f"HOG+SVM on {name}")
        print(f"{name:<14} accuracy {summ['accuracy']:.2%}  macro-F1 {summ['macro_f1']:.3f}  "
              f"dot-only errors {summ['dot_only_errors']}/{summ['errors']}")
    print(f"reports in {out}")


if __name__ == "__main__":
    main()
