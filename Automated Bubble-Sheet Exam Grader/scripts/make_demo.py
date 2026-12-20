#!/usr/bin/env python
"""Generate SYNTHETIC demo sheets, grade them, and write example outputs.

    python scripts/make_demo.py [--out samples/synthetic] [--n 12]

Everything produced here is synthetic (simulated filling + simulated photos).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2                                                   # noqa: E402

from bubblegrader.analysis import item_analysis             # noqa: E402
from bubblegrader.annotate import annotate                  # noqa: E402
from bubblegrader.config import load_config                 # noqa: E402
from bubblegrader.imageio import list_images                # noqa: E402
from bubblegrader.key import load_key                       # noqa: E402
from bubblegrader.pipeline import grade_batch               # noqa: E402
from bubblegrader.reports import write_reports              # noqa: E402
from bubblegrader.synthetic import generate_dataset         # noqa: E402
from bubblegrader.template import render_template           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/synthetic")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--docs", help="also write example images for the README into this folder")
    a = ap.parse_args()
    cfg = load_config()
    out = Path(a.out)
    generate_dataset(cfg, a.n, out, seed=a.seed, level="moderate", p_faint=0.03, p_multiple=0.03,
                     p_erased=0.04, duplicate_id_pair=True)
    key = load_key(out / "answer_key.csv", cfg)
    results, dbg = grade_batch(list_images(out), cfg, key, keep_debug=True)
    ia = item_analysis(results, key, cfg)
    write_reports(out / "output", results, ia, key, cfg)
    print(f"{len(results)} synthetic sheets graded -> {out / 'output'}")
    if a.docs:
        docs = Path(a.docs)
        docs.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(docs / "sheet_template.png"), render_template(cfg, 100))
        flagged = next(r for r in results if r.status == "needs_review" and r.review_flags and r.questions
                       and any(f.question for f in r.flags))
        cv2.imwrite(str(docs / "example_annotated_synthetic.png"), annotate(flagged, dbg[flagged.file], cfg, key, 900))
        photo = cv2.imread(str(out / flagged.file))
        cv2.imwrite(str(docs / "example_photo_synthetic.jpg"), cv2.resize(photo, None, fx=0.35, fy=0.35,
                                                                          interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
        print("wrote README images to", docs)


if __name__ == "__main__":
    main()
