"""Manual corrections made by a person after reviewing flagged sheets."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Dict, List, Sequence, Union

from .config import Config
from .grade import rescore
from .key import AnswerKey
from .models import AnswerKeyError, SheetResult

Overrides = Dict[str, Dict[str, str]]       # file -> {"12": "B", "ID": "20240001"}


def parse_overrides(text: str, cfg: Config) -> Overrides:
    """CSV with header ``file,question,answer``.  question = 1..N or ID.  answer '-' = blank."""
    rows = [r for r in csv.reader(io.StringIO(text.lstrip("\ufeff"))) if any(c.strip() for c in r)]
    if not rows:
        return {}
    header = [c.strip().lower() for c in rows[0]]
    if header[:3] != ["file", "question", "answer"]:
        raise AnswerKeyError("Overrides CSV needs the header: file,question,answer")
    out: Overrides = {}
    labels = cfg.option_labels
    for n, r in enumerate(rows[1:], start=2):
        if len(r) < 3:
            raise AnswerKeyError(f"overrides line {n}: expected 3 columns.")
        f, q, a = r[0].strip(), r[1].strip(), r[2].strip()
        if q.upper() == "ID":
            out.setdefault(f, {})["ID"] = a
            continue
        if not q.isdigit() or not (1 <= int(q) <= cfg.layout.n_questions):
            raise AnswerKeyError(f"overrides line {n}: question must be 1..{cfg.layout.n_questions} or ID.")
        a = a.upper()
        if a not in ("-", "") and a not in labels:
            raise AnswerKeyError(f"overrides line {n}: answer must be one of {', '.join(labels)} or '-'.")
        out.setdefault(f, {})[str(int(q))] = a or "-"
    return out


def load_overrides(path: Union[str, Path], cfg: Config) -> Overrides:
    p = Path(path)
    if not p.is_file():
        raise AnswerKeyError(f"Overrides file not found: {p}")
    return parse_overrides(p.read_text(encoding="utf-8-sig"), cfg)


def overrides_to_csv(ov: Overrides) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["file", "question", "answer"])
    for f in sorted(ov):
        for q, a in sorted(ov[f].items(), key=lambda kv: (kv[0] != "ID", int(kv[0]) if kv[0].isdigit() else 0)):
            w.writerow([f, q, a])
    return buf.getvalue()


def apply_manual_overrides(results: Sequence[SheetResult], key: AnswerKey, cfg: Config,
                           ov: Overrides) -> List[SheetResult]:
    """Return new results with corrections applied (the inputs are not modified)."""
    from .pipeline import flag_duplicate_ids
    out = []
    for r in results:
        out.append(rescore(r, key, cfg.grading, ov[r.file]) if r.file in ov and ov[r.file] else r)
    for r in out:                                           # IDs may have changed
        r.flags = [f for f in r.flags if f.code != "duplicate_id"]
    flag_duplicate_ids(out)
    return out
