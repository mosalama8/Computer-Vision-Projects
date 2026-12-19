"""Generate a SYNTHETIC demo image (not real coins) for trying the pipeline.

    python scripts/make_demo_image.py            # writes samples/demo_synthetic.png
    python -m coincounter.cli samples/demo_synthetic.png --config config/demo.yaml
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coincounter.synthetic import make_scene  # noqa: E402


def main() -> None:
    coins = [
        (300, 300, 20.0), (520, 330, 25.0), (760, 300, 30.0),
        (350, 620, 25.0), (600, 640, 20.0), (880, 600, 30.0),
        (300, 900, 30.0), (560, 920, 20.0), (800, 900, 25.0),
    ]
    img = make_scene(coins, px_per_mm=6.0, size_hw=(1200, 1600),
                     card=(1250, 300, 85.60, 53.98, 8.0), seed=1)
    out = Path(__file__).resolve().parents[1] / "samples" / "demo_synthetic.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"Wrote {out}  (SYNTHETIC: 3x demo_a/20mm, 3x demo_b/25mm, 3x demo_c/30mm)")


if __name__ == "__main__":
    main()
