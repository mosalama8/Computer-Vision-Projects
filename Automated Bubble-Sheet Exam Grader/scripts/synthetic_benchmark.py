#!/usr/bin/env python
"""Robustness check on SYNTHETIC sheets at three difficulty levels.

This is NOT an accuracy estimate for real photographed sheets - the synthetic photos only model the
distortions coded in bubblegrader/synthetic.py.  Use scripts/evaluate.py on real, hand-labelled
photos for real numbers.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate                                # noqa: E402

from bubblegrader.config import load_config                 # noqa: E402
from bubblegrader.synthetic import generate_dataset         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="sheets per level")
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    cfg = load_config()
    print(f"{'level':9} {'sheets':>6} {'failed':>6} {'questions':>9} {'clean-ok':>9} {'flagged':>8} "
          f"{'SILENT':>7} {'ID ok':>9}")
    for i, level in enumerate(("clean", "moderate", "hard")):
        with tempfile.TemporaryDirectory() as tmp:
            generate_dataset(cfg, a.n, tmp, seed=a.seed + i, level=level, allow_orientation=True)
            s, _ = evaluate(tmp, Path(tmp) / "truth.csv", cfg)
        flagged = s["flagged_right"] + s["flagged_wrong"]
        print(f"{level:9} {s['sheets']:>6} {s['failed']:>6} {s['questions']:>9} {s['correct']:>9} {flagged:>8} "
              f"{s['silent']:>7} {s['ids_right']:>4}/{s['ids']:<4}")


if __name__ == "__main__":
    main()
