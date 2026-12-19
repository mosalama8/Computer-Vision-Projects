"""Evaluate the pipeline against YOUR hand-counted ground truth.

    python scripts/validate.py --images data/validation --truth data/validation/ground_truth.csv \
        --config config/default.yaml [--set hough.refine_radius=false] [--csv-out report.csv]

Ground-truth CSV (see data/validation/ground_truth_template.csv):
    filename, expected_total, count_<denomination_id>, count_<denomination_id>, ...
Any of the expected_* / count_* columns may be omitted or left blank.

This script reports ONLY what it measures on the images you give it.  With a small
or unrepresentative set the numbers mean little - treat them as a regression check
and a way to compare settings, not as a published accuracy figure.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coincounter.config import Config, load_config  # noqa: E402
from coincounter.imageio import load_image  # noqa: E402
from coincounter.models import CoinCounterError  # noqa: E402
from coincounter.pipeline import CoinPipeline  # noqa: E402


def _num(s: Optional[str]) -> Optional[float]:
    s = (s or "").strip()
    return float(s) if s else None


def evaluate(cfg: Config, images_dir: Path, truth_csv: Path) -> Dict[str, object]:
    with open(truth_csv, newline="", encoding="utf-8") as fh:
        truth = list(csv.DictReader(fh))
    if not truth:
        raise CoinCounterError(f"{truth_csv} has no rows.")
    pipe = CoinPipeline(cfg)
    ids = [d.id for d in cfg.denominations]

    rows: List[Dict[str, object]] = []
    for t in truth:
        name = t["filename"].strip()
        row: Dict[str, object] = {"filename": name, "status": "", "notes": ""}
        try:
            res = pipe.process(load_image(images_dir / name), source=name)
        except CoinCounterError as exc:
            row.update(status="load_error", notes=str(exc))
            rows.append(row)
            continue
        row["status"] = res.status
        row["complete"] = res.summary["total_is_complete"]
        row["detected_total"] = res.summary["grand_total"]
        row["detected_coins"] = res.summary["detected_coins"]
        exp_total = _num(t.get("expected_total"))
        row["expected_total"] = exp_total
        row["total_error"] = None if exp_total is None else res.summary["grand_total"] - exp_total
        by_id = {r["id"]: r["count"] for r in res.summary["per_denomination"]}
        exp_counts = {i: _num(t.get(f"count_{i}")) for i in ids}
        known = {i: v for i, v in exp_counts.items() if v is not None}
        row["expected_coins"] = sum(known.values()) if len(known) == len(ids) and ids else None
        row["count_mismatches"] = {i: (by_id[i], int(v)) for i, v in known.items()
                                   if by_id[i] != int(v)}
        rows.append(row)

    ok_rows = [r for r in rows if r["status"] not in ("", "load_error", "failed")]
    with_total = [r for r in ok_rows if r.get("total_error") is not None]
    with_counts = [r for r in ok_rows if r.get("expected_coins") is not None]
    agg = {
        "images_in_truth_file": len(rows),
        "images_that_ran": len(ok_rows),
        "images_failed_or_unreadable": len(rows) - len(ok_rows),
        "images_with_expected_total": len(with_total),
        "exact_total_matches": sum(abs(r["total_error"]) < 1e-9 for r in with_total),
        "mean_abs_total_error": (sum(abs(r["total_error"]) for r in with_total) / len(with_total)
                                 if with_total else None),
        "images_with_full_expected_counts": len(with_counts),
        "images_with_all_counts_matching": sum(not r["count_mismatches"] for r in with_counts),
        "images_flagged_incomplete_by_tool": sum(not r.get("complete", True) for r in ok_rows),
    }
    return {"rows": rows, "aggregate": agg}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--csv-out")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
        report = evaluate(cfg, Path(args.images), Path(args.truth))
    except (CoinCounterError, FileNotFoundError, KeyError) as exc:
        print(f"ERROR: {exc!r}" if not isinstance(exc, CoinCounterError) else f"ERROR: {exc}",
              file=sys.stderr)
        return 2

    for r in report["rows"]:
        print(f"{r['filename']:<28} {r['status']:<10} detected={r.get('detected_total')} "
              f"expected={r.get('expected_total')} err={r.get('total_error')} "
              f"{'mismatch ' + str(r['count_mismatches']) if r.get('count_mismatches') else ''}"
              f"{r['notes']}")
    print("\nAGGREGATE (on the images you supplied only):")
    for k, v in report["aggregate"].items():
        print(f"  {k}: {v}")

    if args.csv_out:
        keys = sorted({k for r in report["rows"] for k in r})
        with open(args.csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(report["rows"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
