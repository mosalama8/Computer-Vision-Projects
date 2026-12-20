#!/usr/bin/env python
"""Compare the grader's readings with a ground-truth CSV and report SILENT errors.

truth.csv columns:  file, student_id, answers
  answers = one character per question: letter, '-' = left blank, '*' = deliberately multiple marks.
  (Write this by hand from the physical sheets - that is what makes the evaluation meaningful.)

A *silent error* is a question whose reading differs from the truth AND which the tool did not flag
(status answered/blank).  Errors on flagged questions (multiple/ambiguous) go to a person, so they
are counted separately.  Run on REAL photos to get real numbers; the synthetic runs in the README are
only robustness checks.

usage: python scripts/evaluate.py IMAGES_DIR TRUTH_CSV [--config cfg.yaml] [--key KEY_CSV]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bubblegrader.config import load_config           # noqa: E402
from bubblegrader.imageio import list_images          # noqa: E402
from bubblegrader.key import AnswerKey, KeyEntry      # noqa: E402
from bubblegrader.pipeline import grade_batch         # noqa: E402


def evaluate(images, truth_csv, cfg, key=None):
    truth = {}
    with open(truth_csv, newline="") as f:
        for row in csv.DictReader(f):
            truth[row["file"]] = row
    if key is None:    # the key does not matter for reading accuracy
        key = AnswerKey({q: KeyEntry(frozenset(cfg.option_labels[0])) for q in range(1, cfg.layout.n_questions + 1)})
    paths = [p for p in list_images(images) if p.name in truth]
    results, _ = grade_batch(paths, cfg, key)
    stats = dict(sheets=len(results), failed=0, questions=0, correct=0, silent=0, flagged_wrong=0,
                 flagged_right=0, ids=0, ids_right=0, ids_silent=0)
    details = []
    for r in results:
        t = truth[r.file]
        if r.status == "failed":
            stats["failed"] += 1
            details.append((r.file, "FAILED", r.flags[0].message))
            continue
        want = t["answers"]
        got = r.answer_string()
        for i, (g, w) in enumerate(zip(got, want), start=1):
            stats["questions"] += 1
            flagged = r.questions[i - 1].status in ("multiple", "ambiguous")
            ok = (g == w) or (w == "*" and g == "*")
            if ok and not flagged:
                stats["correct"] += 1
            elif ok and flagged:
                stats["flagged_right"] += 1
            elif flagged:
                stats["flagged_wrong"] += 1
            else:
                stats["silent"] += 1
                details.append((r.file, f"Q{i}", f"read {g!r}, truth {w!r}"))
        if cfg.layout.id_digits:
            stats["ids"] += 1
            if r.student_id == t["student_id"]:
                stats["ids_right"] += 1
            elif r.student_id:
                stats["ids_silent"] += 1
                details.append((r.file, "ID", f"read {r.student_id}, truth {t['student_id']}"))
    return stats, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("truth")
    ap.add_argument("--config")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    s, details = evaluate(a.images, a.truth, cfg)
    q = max(s["questions"], 1)
    print(f"sheets {s['sheets']}  (failed to register: {s['failed']})")
    print(f"questions compared      : {s['questions']}")
    print(f"  read correctly        : {s['correct']}  ({s['correct'] / q:.2%})")
    print(f"  correct but flagged   : {s['flagged_right']}")
    print(f"  wrong AND flagged     : {s['flagged_wrong']}   <- caught by manual review")
    print(f"  SILENT errors         : {s['silent']}  ({s['silent'] / q:.3%})   <- the number that matters")
    if s["ids"]:
        print(f"student IDs exactly right: {s['ids_right']}/{s['ids']}   wrong-but-unflagged: {s['ids_silent']}")
    for d in details[:40]:
        print("  ", *d)
    return 0 if s["silent"] == 0 and s["ids_silent"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
