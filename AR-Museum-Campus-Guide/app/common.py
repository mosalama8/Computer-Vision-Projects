import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_json(relative_path):
    path = ROOT / relative_path
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
