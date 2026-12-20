"""Command line: ``python -m bubblegrader template|grade|demo``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2

from .analysis import item_analysis
from .annotate import annotate
from .config import load_config
from .imageio import list_images
from .key import load_key, parse_key_string
from .models import GraderError
from .overrides import apply_manual_overrides, load_overrides
from .pipeline import grade_batch
from .reports import write_reports
from .template import save_template


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="YAML config (see config/default.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override a config value, e.g. --set grading.mark_threshold=0.5")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bubblegrader", description="Grade photographed bubble sheets.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template", help="print the blank answer sheet (PNG + PDF)")
    _add_common(t)
    t.add_argument("--out", default="sheet_template", help="output path without extension")
    t.add_argument("--dpi", type=int, default=200)

    g = sub.add_parser("grade", help="grade a folder (or single file) of sheet photos")
    _add_common(g)
    g.add_argument("images", help="image file or folder")
    kg = g.add_mutually_exclusive_group(required=True)
    kg.add_argument("--key", help="answer key CSV (question,answer[,points])")
    kg.add_argument("--key-string", help="e.g. ABCDE... one letter per question, '-' to skip")
    g.add_argument("--out", default="output", help="output folder")
    g.add_argument("--overrides", help="manual corrections CSV (file,question,answer)")
    g.add_argument("--no-annotate", action="store_true", help="skip annotated PNGs")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
        if args.cmd == "template":
            base = Path(args.out)
            save_template(cfg, png=base.with_suffix(".png"), pdf=base.with_suffix(".pdf"), dpi=args.dpi)
            print(f"Wrote {base.with_suffix('.png')} and {base.with_suffix('.pdf')}")
            print("Print at 100% / 'actual size' on A4 (no 'fit to page') on white paper.")
            return 0

        key = load_key(args.key, cfg) if args.key else parse_key_string(args.key_string, cfg)
        paths = list_images(args.images)
        if not paths:
            print("No images found.", file=sys.stderr)
            return 2
        results, debug = grade_batch(
            paths, cfg, key, keep_debug=not args.no_annotate,
            progress=lambda i, n, name: print(f"[{i}/{n}] {name}", flush=True))
        if args.overrides:
            results = apply_manual_overrides(results, key, cfg, load_overrides(args.overrides, cfg))
        ia = item_analysis(results, key, cfg)
        out = Path(args.out)
        write_reports(out, results, ia, key, cfg)
        if not args.no_annotate:
            ann = out / "annotated"
            ann.mkdir(parents=True, exist_ok=True)
            for r in results:
                if r.file in debug:
                    cv2.imwrite(str(ann / f"{Path(r.file).stem}_graded.png"),
                                annotate(r, debug[r.file], cfg, key, max_width=1100))
        n_ok = sum(r.status == "graded" for r in results)
        n_rev = sum(r.status == "needs_review" for r in results)
        n_fail = sum(r.status == "failed" for r in results)
        print(f"\n{len(results)} sheets: {n_ok} graded, {n_rev} NEED REVIEW, {n_fail} failed. Output: {out}/")
        if n_rev or n_fail:
            print(f"Check {out / 'review_queue.csv'} before trusting those scores.")
        return 0
    except GraderError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
