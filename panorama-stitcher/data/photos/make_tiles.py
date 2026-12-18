import cv2, random
from pathlib import Path

script_dir = Path(__file__).parent
src = cv2.imread(str(script_dir / "images (2).jpeg"))
n, overlap = 5, 0.4                       # 5 tiles, 40% overlap
H, W = src.shape[:2]
tw = round(W / (1 + (n - 1) * (1 - overlap)))
step = round(tw * (1 - overlap))

out = Path("data/photos"); out.mkdir(parents=True, exist_ok=True)
order = list(range(n)); random.seed(1); random.shuffle(order)   # shuffled, so the order must be recovered
for k, i in enumerate(order):
    cv2.imwrite(str(out / f"tile_{k+1}.png"), src[:, i * step : i * step + tw])