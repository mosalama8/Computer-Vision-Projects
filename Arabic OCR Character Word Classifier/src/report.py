"""Write evaluation reports (no deep-learning library needed)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

import numpy as np

from .labels import AHCD_NAMES
from .metrics import confusion_matrix, error_breakdown, per_class_report, top_confusions


def label_names(letters: List[str]) -> List[str]:
    """ASCII names for console output (Windows consoles often cannot print Arabic)."""
    return list(AHCD_NAMES) if len(letters) == len(AHCD_NAMES) else [str(i) for i in range(len(letters))]


def summarize(y_true, y_pred, letters: List[str]) -> dict:
    n = len(letters)
    cm = confusion_matrix(y_true, y_pred, n)
    p, r, f1 = per_class_report(cm)
    present = cm.sum(axis=1) > 0
    out = {"n": int(len(y_true)), "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
           "macro_f1": float(f1[present].mean())}
    out.update(error_breakdown(y_true, y_pred, letters))
    return out, cm, (p, r, f1)


def write_report(out_dir, y_true, y_pred, letters: List[str], title: str = "") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = label_names(letters)
    summ, cm, (p, r, f1) = summarize(y_true, y_pred, letters)
    (out_dir / "metrics.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    with open(out_dir / "confusion.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ predicted"] + [f"{l} ({n})" for l, n in zip(letters, names)])
        for i, row in enumerate(cm):
            w.writerow([f"{letters[i]} ({names[i]})"] + row.tolist())
    lines = [title or "evaluation", "",
             f"samples {summ['n']}   accuracy {summ['accuracy']:.4f}   macro-F1 {summ['macro_f1']:.4f}",
             f"errors {summ['errors']}   of which dot-only (right shape family, wrong dots): "
             f"{summ['dot_only_errors']} ({summ['dot_only_share']:.0%})", "",
             f"{'class':<8}{'name':<8}{'precision':>10}{'recall':>8}{'f1':>7}{'support':>9}"]
    for i in range(len(letters)):
        lines.append(f"{letters[i]:<8}{names[i]:<8}{p[i]:>10.3f}{r[i]:>8.3f}{f1[i]:>7.3f}{int(cm[i].sum()):>9}")
    lines += ["", "most frequent confusions (true -> predicted : count)"]
    idx = {l: n for l, n in zip(letters, names)}
    for t, pr, c in top_confusions(cm, letters, 12):
        lines.append(f"  {t} ({idx[t]}) -> {pr} ({idx[pr]}) : {c}")
    (out_dir / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    return summ


def print_summary(summ: dict, top, names_of) -> None:
    print(f"samples {summ['n']} | accuracy {summ['accuracy']:.2%} | macro-F1 {summ['macro_f1']:.3f} | "
          f"dot-only errors {summ['dot_only_errors']}/{summ['errors']} ({summ['dot_only_share']:.0%})")
