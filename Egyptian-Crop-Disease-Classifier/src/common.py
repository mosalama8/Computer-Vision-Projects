from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

def load_split(csv_path):
    df = pd.read_csv(csv_path)
    required = {"filepath", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} must contain columns: {required}")
    return df

def read_rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size:
            im = im.resize((size, size))
        return np.asarray(im)

def list_images(data_dir):
    root = Path(data_dir)
    rows = []
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder does not exist: {root}")
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"filepath": str(path.resolve()), "label": class_dir.name})
    return pd.DataFrame(rows, columns=["filepath", "label"])

def check_image(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False

def load_labels(labels_path):
    with open(labels_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["classes"]
