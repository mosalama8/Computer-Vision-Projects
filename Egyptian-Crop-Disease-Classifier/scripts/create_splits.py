
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import numpy as np
import pandas as pd
from src.common import list_images, check_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--output_dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = list_images(args.data_dir)

    if df.empty:
        raise SystemExit("No images found in data/raw.")

    df = df[df.filepath.map(check_image)].reset_index(drop=True)

    if df.empty:
        raise SystemExit("No readable images found.")

    rng = np.random.default_rng(args.seed)

    train_rows = []
    val_rows = []
    test_rows = []

    for label, group in df.groupby("label"):
        rows = group.to_dict("records")
        rng.shuffle(rows)

        n = len(rows)

        if n < 3:
            raise SystemExit(
                f"Class '{label}' has only {n} images. "
                "At least 3 are needed."
            )

        # For small classes, guarantee one image in each split.
        n_train = max(1, int(n * 0.70))
        n_val = max(1, int(n * 0.15))

        # Ensure at least one test image remains.
        if n_train + n_val >= n:
            n_train = n - 2
            n_val = 1

        train_rows.extend(rows[:n_train])
        val_rows.extend(rows[n_train:n_train + n_val])
        test_rows.extend(rows[n_train + n_val:])

        print(
            f"{label}: {n} total | "
            f"{n_train} train | {n_val} validation | "
            f"{n - n_train - n_val} test"
        )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(train_rows).to_csv(output / "train.csv", index=False)
    pd.DataFrame(val_rows).to_csv(output / "val.csv", index=False)
    pd.DataFrame(test_rows).to_csv(output / "test.csv", index=False)

    classes = sorted(df.label.unique().tolist())

    with open(output / "labels.json", "w", encoding="utf-8") as f:
        json.dump({"classes": classes}, f, indent=2)

    print("\nSplitting completed successfully.")
    print(f"Training images: {len(train_rows)}")
    print(f"Validation images: {len(val_rows)}")
    print(f"Test images: {len(test_rows)}")


if __name__ == "__main__":
    main()
