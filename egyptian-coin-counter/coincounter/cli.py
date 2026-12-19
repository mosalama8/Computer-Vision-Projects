"""Command-line interface.

    python -m coincounter.cli photo.jpg --config config/default.yaml --out outputs/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional

import cv2

from .annotate import annotate
from .config import load_config
from .imageio import load_image
from .models import CoinCounterError
from .pipeline import CoinPipeline
from .summary import coin_rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="coincounter", description="Detect, classify, count and total coins in a photo."
    )
    ap.add_argument("images", nargs="+", help="one or more image files")
    ap.add_argument("--config", default="config/default.yaml", help="YAML config file")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="section.key=value",
                    help="override a config value (repeatable), e.g. --set hough.param2=25")
    ap.add_argument("--out", default="outputs", help="output directory")
    ap.add_argument("--quiet", action="store_true", help="only print the totals line")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, args.overrides)
    except CoinCounterError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    pipe = CoinPipeline(cfg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 0

    for path in args.images:
        print(f"\n=== {path} ===")
        try:
            img = load_image(path)
            result = pipe.process(img, source=str(path))
        except CoinCounterError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            exit_code = max(exit_code, 1)
            continue

        stem = Path(path).stem
        cv2.imwrite(str(out_dir / f"{stem}_annotated.png"), annotate(img, result))
        (out_dir / f"{stem}_result.json").write_text(
            json.dumps(result.to_dict(), indent=2), encoding="utf-8"
        )
        rows = coin_rows(result.coins)
        if rows:
            with open(out_dir / f"{stem}_coins.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        _print_result(result, args.quiet)
        if result.status == "failed":
            exit_code = max(exit_code, 1)
    return exit_code


def _print_result(result, quiet: bool) -> None:
    s = result.summary
    if not quiet:
        cal = result.calibration
        scale = f"{cal.px_per_mm:.3f} px/mm" if cal.ok else "NOT CALIBRATED"
        print(f"status: {result.status} | scale: {scale} | detected: {s['detected_coins']}")
        for issue in result.issues:
            print(f"  [{issue.severity.upper()}] {issue.message}")
        for row in s["per_denomination"]:
            if row["count"]:
                print(f"  {row['label']:<20} x{row['count']:<3} = {row['subtotal']:.2f}")
        for c in result.coins:
            mm = "n/a" if c.diameter_mm is None else f"{c.diameter_mm:.2f} mm"
            print(f"  coin #{c.id:<3} {mm:>10}  {c.label:<14} conf={c.confidence:.2f} [{c.status}]")
    note = "" if s["total_is_complete"] else "  (INCOMPLETE - see warnings)"
    print(f"TOTAL: {s['grand_total_text']}{note}")


if __name__ == "__main__":
    sys.exit(main())
