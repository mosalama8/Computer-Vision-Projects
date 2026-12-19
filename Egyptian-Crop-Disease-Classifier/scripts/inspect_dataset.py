import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from src.common import list_images, check_image

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/raw")
    args = p.parse_args()
    df = list_images(args.data_dir)
    if df.empty:
        raise SystemExit("No images found. Put images inside class-named subfolders in data/raw.")
    print("\nImage counts by class:")
    print(df.groupby("label").size().to_string())
    bad = [path for path in df.filepath if not check_image(path)]
    print(f"\nTotal images: {len(df)}")
    print(f"Unreadable images: {len(bad)}")
    for path in bad[:30]:
        print("BAD:", path)
    if bad:
        print("\nRemove or replace unreadable images, then run this script again.")

if __name__ == "__main__":
    main()
