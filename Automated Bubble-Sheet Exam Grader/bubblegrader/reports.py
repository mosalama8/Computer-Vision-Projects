"""Write the output files (CSV / JSON)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import __version__
from .analysis import ItemAnalysis
from .config import Config
from .key import AnswerKey
from .models import SheetResult


def _csv_text(header: Sequence[str], rows: Sequence[Dict[str, object]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(header), lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def results_rows(results: Sequence[SheetResult]) -> List[Dict[str, object]]:
    rows = []
    for r in results:
        rows.append({
            "file": r.file, "status": r.status, "student_id": r.student_id or "",
            "score": "" if r.score is None else round(r.score, 2),
            "max_score": "" if r.max_score is None else round(r.max_score, 2),
            "percent": "" if r.percent is None else round(r.percent, 1),
            "n_review_flags": len(r.review_flags),
            "flags": "; ".join(f.code for f in r.flags),
        })
    return rows


def results_csv(results: Sequence[SheetResult]) -> str:
    return _csv_text(["file", "status", "student_id", "score", "max_score", "percent", "n_review_flags", "flags"],
                     results_rows(results))


def answers_matrix_csv(results: Sequence[SheetResult], cfg: Config) -> str:
    """One row per sheet; one column per question: letter, '-' blank, '*' multiple, '?' ambiguous."""
    n = cfg.layout.n_questions
    header = ["file", "student_id"] + [f"Q{q}" for q in range(1, n + 1)]
    rows = []
    for r in results:
        if not r.questions:
            continue
        s = r.answer_string()
        rows.append({"file": r.file, "student_id": r.student_id or "", **{f"Q{i + 1}": s[i] for i in range(n)}})
    return _csv_text(header, rows)


def item_analysis_csv(ia: ItemAnalysis, cfg: Config) -> str:
    header = ["question", "key", "n", "facility", "discrimination"] + [f"n_{c}" for c in cfg.option_labels] + \
             ["n_blank", "n_multiple", "n_ambiguous", "flags"]
    return _csv_text(header, ia.rows(cfg.option_labels))


def review_rows(results: Sequence[SheetResult]) -> List[Dict[str, object]]:
    rows = []
    for r in results:
        if r.status == "graded":
            continue
        fl = r.review_flags
        qs = sorted({f.question for f in fl if f.question is not None})
        rows.append({
            "file": r.file, "student_id": r.student_id or "", "status": r.status,
            "reasons": "; ".join(sorted({f.code for f in fl})),
            "questions": " ".join(map(str, qs)),
            "details": " | ".join(f.message for f in fl),
        })
    return rows


def review_queue_csv(results: Sequence[SheetResult]) -> str:
    return _csv_text(["file", "student_id", "status", "reasons", "questions", "details"], review_rows(results))


def summary_dict(results: Sequence[SheetResult], ia: ItemAnalysis, key: AnswerKey, cfg: Config) -> Dict[str, object]:
    counts = {s: sum(r.status == s for r in results) for s in ("graded", "needs_review", "failed")}
    return {
        "tool_version": __version__,
        "n_sheets": len(results),
        "status_counts": counts,
        "max_score": key.max_score,
        "exam": ia.exam.__dict__,
        "items_flagged": {str(i.question): i.flags for i in ia.items if i.flags},
        "thresholds": {"mark_threshold": cfg.grading.mark_threshold,
                       "faint_threshold": cfg.grading.faint_threshold,
                       "ambiguous_ratio": cfg.grading.ambiguous_ratio,
                       "ambiguous_policy": cfg.grading.ambiguous_policy,
                       "wrong_penalty": cfg.grading.wrong_penalty},
        "caveat": ("Sheets with status needs_review may be mis-scored until a person checks them; "
                   "statistics include their tentative scores."),
    }


def write_reports(out_dir: str | Path, results: Sequence[SheetResult], ia: ItemAnalysis, key: AnswerKey,
                  cfg: Config) -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "results.csv": results_csv(results),
        "answers_matrix.csv": answers_matrix_csv(results, cfg),
        "item_analysis.csv": item_analysis_csv(ia, cfg),
        "review_queue.csv": review_queue_csv(results),
        "summary.json": json.dumps(summary_dict(results, ia, key, cfg), indent=2),
        "sheets_detail.json": json.dumps([r.to_dict() for r in results], indent=1),
    }
    paths = {}
    for name, text in files.items():
        p = out / name
        p.write_text(text, encoding="utf-8")
        paths[name] = p
    return paths
