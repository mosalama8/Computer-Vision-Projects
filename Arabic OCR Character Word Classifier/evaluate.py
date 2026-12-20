"""Evaluate a trained model on a labelled test set or on YOUR OWN handwriting samples.

  python evaluate.py --checkpoint runs\\resnet18_finetune\\model.pt --data C:\\datasets\\ahcd
  python evaluate.py --checkpoint runs\\resnet18_finetune\\model.pt --folder data\\mine

Your own samples come from make_samples.py (class folders named alef, beh, teh, ...). They are the honest
test of generalisation: the writer is not in the training data and the pen/paper/camera are yours."""
import argparse
import sys
from pathlib import Path

from src.data import load_ahcd_csv, load_folder
from src.infer import TorchClassifier
from src.report import write_report

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=None, help="AHCD CSV folder (uses its test split)")
    ap.add_argument("--format", choices=["ahcd-csv", "folder"], default="ahcd-csv")
    ap.add_argument("--folder", default=None, help="folder of your own samples (class sub-folders); all are used")
    ap.add_argument("--orientation", choices=["auto", "as-is", "transpose"], default="auto")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    clf = TorchClassifier(a.checkpoint, a.device)
    if a.folder:
        d = load_folder(a.folder)
        X, y, title, tag = d["X_train"], d["y_train"], f"{a.checkpoint} on {a.folder}", "own_samples"
    elif a.data:
        d = load_ahcd_csv(a.data, a.orientation) if a.format == "ahcd-csv" else load_folder(a.data)
        X, y, title, tag = d["X_test"], d["y_test"], f"{a.checkpoint} on the test set", "test"
    else:
        raise SystemExit("give --data or --folder")
    if len(clf.letters) != len(d["names"]):
        raise SystemExit(f"the model has {len(clf.letters)} classes but the data has {len(d['names'])}: "
                         "the class lists differ (use folder names alef, beh, teh, ... for the 28 AHCD letters)")
    pred = clf(X).argmax(axis=1)
    out = a.out or str(Path(a.checkpoint).parent / f"eval_{tag}")
    s = write_report(out, y, pred, clf.letters, title)
    print(f"samples {s['n']} | accuracy {s['accuracy']:.2%} | macro-F1 {s['macro_f1']:.3f} | "
          f"dot-only errors {s['dot_only_errors']}/{s['errors']} ({s['dot_only_share']:.0%})")
    print(f"report: {Path(out) / 'report.txt'}")


if __name__ == "__main__":
    main()
