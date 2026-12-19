"""Measure nominal denomination diameters from YOUR labelled photos.

Folder layout (folder name == denomination id from your config):

    data/reference_coins/
        <denomination_id>/photo1.jpg   # coins of ONLY this denomination + reference object
        <denomination_id>/photo2.jpg   # several coins per photo is fine and efficient
        ...

Usage:
    python scripts/calibrate_denominations.py --config config/default.yaml \
        --dir data/reference_coins --write config/denominations.measured.yaml

Why measure instead of typing in spec-sheet numbers?  The pipeline measures the
outer edge it *sees* (rim, shadow, edge-fit bias).  Nominal diameters measured by
the SAME pipeline on photos taken the SAME way cancel those biases.

The tolerance written out is a SUGGESTION (3 x std-dev, min 0.3 mm). Check it.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coincounter.config import Config, load_config  # noqa: E402
from coincounter.imageio import load_image  # noqa: E402
from coincounter.models import CoinCounterError  # noqa: E402
from coincounter.pipeline import CoinPipeline  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_COINS_TO_WRITE = 5


def measure_folder(cfg: Config, root: Path, record_color: bool = False) -> Dict[str, dict]:
    """Return {denomination_id: stats} measured from root/<id>/*.{jpg,png,...}."""
    ids = {d.id for d in cfg.denominations}
    if not ids:
        raise CoinCounterError(
            "The config has no denominations. Add entries (id/label/value, diameter_mm: null) "
            "first - folder names must match their ids."
        )
    if record_color:
        cfg.classify.use_color = True
    pipe = CoinPipeline(cfg)

    out: Dict[str, dict] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name not in ids:
            print(f"! skipping folder '{folder.name}': no denomination with that id in the config")
            continue
        diam: List[float] = []
        hsv: List[List[float]] = []
        skipped: List[str] = []
        for img_path in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT):
            try:
                res = pipe.process(load_image(img_path), source=str(img_path))
            except CoinCounterError as exc:
                skipped.append(f"{img_path.name}: {exc}")
                continue
            if not res.calibration.ok:
                skipped.append(f"{img_path.name}: calibration failed")
                continue
            for c in res.coins:
                if "possible_overlap" in c.flags or "touches_image_border" in c.flags:
                    continue
                diam.append(c.diameter_mm)
                if record_color and c.color_hsv:
                    hsv.append(c.color_hsv)
        out[folder.name] = {
            "n": len(diam), "diameters": diam, "skipped": skipped,
            "median": statistics.median(diam) if diam else None,
            "mean": statistics.fmean(diam) if diam else None,
            "std": statistics.pstdev(diam) if len(diam) > 1 else None,
            "min": min(diam) if diam else None, "max": max(diam) if diam else None,
            "color_hsv": [round(statistics.median(v[i] for v in hsv), 1) for i in range(3)]
            if len(hsv) >= MIN_COINS_TO_WRITE else None,
        }
    return out


def suggest_tolerance(std: Optional[float]) -> float:
    return round(max(0.3, 3.0 * (std or 0.0)), 2)


def build_denominations(cfg: Config, stats: Dict[str, dict]) -> List[dict]:
    result = []
    for d in cfg.denominations:
        entry = {k: v for k, v in asdict(d).items() if v not in (None, "")}
        s = stats.get(d.id)
        if s and s["n"] >= MIN_COINS_TO_WRITE:
            entry["diameter_mm"] = round(s["median"], 2)
            entry["tolerance_mm"] = suggest_tolerance(s["std"])
            if s["color_hsv"]:
                entry["color_hsv"] = s["color_hsv"]
        result.append(entry)
    return result


def overlap_warnings(cfg: Config, dens: List[dict]) -> List[str]:
    warns = []
    meas = [d for d in dens if d.get("diameter_mm")]
    for i, a in enumerate(meas):
        for b in meas[i + 1:]:
            gap = abs(a["diameter_mm"] - b["diameter_mm"])
            ta = a.get("tolerance_mm", cfg.classify.tolerance_mm_default)
            tb = b.get("tolerance_mm", cfg.classify.tolerance_mm_default)
            if gap < ta + tb:
                warns.append(
                    f"'{a['id']}' ({a['diameter_mm']} mm) and '{b['id']}' ({b['diameter_mm']} mm) "
                    f"have overlapping tolerance windows (gap {gap:.2f} mm < {ta + tb:.2f}). "
                    "Radius alone cannot reliably separate them."
                )
    return warns


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--dir", default="data/reference_coins")
    ap.add_argument("--write", help="write full denominations YAML here (then set "
                                    "denominations_file: in your config)")
    ap.add_argument("--record-color", action="store_true",
                    help="also record median HSV per denomination (unvalidated colour check)")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, args.overrides)
        root = Path(args.dir)
        if not root.is_dir():
            raise CoinCounterError(f"Directory not found: {root}")
        stats = measure_folder(cfg, root, args.record_color)
    except CoinCounterError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not stats:
        print("No matching denomination folders with images were found.", file=sys.stderr)
        return 1

    print(f"{'id':<16}{'n':>4}{'median':>9}{'mean':>9}{'std':>7}{'min':>8}{'max':>8}  suggested tol")
    for did, s in stats.items():
        if not s["n"]:
            print(f"{did:<16}{0:>4}  (no usable coins)")
        else:
            std = s["std"] if s["std"] is not None else float("nan")
            print(f"{did:<16}{s['n']:>4}{s['median']:>9.2f}{s['mean']:>9.2f}{std:>7.2f}"
                  f"{s['min']:>8.2f}{s['max']:>8.2f}  +/-{suggest_tolerance(s['std'])} mm")
        for msg in s["skipped"]:
            print(f"    skipped {msg}")
        if 0 < s["n"] < MIN_COINS_TO_WRITE:
            print(f"    ! only {s['n']} coin(s); need >= {MIN_COINS_TO_WRITE} to write a value")

    dens = build_denominations(cfg, stats)
    for w in overlap_warnings(cfg, dens):
        print("WARNING:", w)

    if args.write:
        header = (f"# Generated {date.today()} by scripts/calibrate_denominations.py\n"
                  "# Diameters are MEDIANS measured by this pipeline on your own photos.\n"
                  "# Tolerances are suggestions (3 x std, min 0.3 mm) - review them.\n")
        Path(args.write).write_text(
            header + yaml.safe_dump({"denominations": dens}, sort_keys=False), encoding="utf-8")
        print(f"\nWrote {args.write}. Add  denominations_file: {Path(args.write).name}  "
              "to your config.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
