import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score
from src.common import load_split
from src.features import extract_features

def make_xy(df):
    X = np.vstack([extract_features(p) for p in df.filepath])
    return X, df.label.to_numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_dir", default="data/splits")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--model_dir", default="models")
    args = p.parse_args()
    train = load_split(Path(args.splits_dir) / "train.csv")
    val = load_split(Path(args.splits_dir) / "val.csv")
    print("Extracting training features...")
    X_train, y_train = make_xy(train)
    print("Extracting validation features...")
    X_val, y_val = make_xy(val)
    best = None
    for k in [1, 3, 5, 7, 9]:
        if k > len(X_train):
            continue
        pipe = Pipeline([("scale", StandardScaler()),
                         ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance"))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_val)
        score = f1_score(y_val, pred, average="macro", zero_division=0)
        print(f"k={k}: validation macro-F1={score:.4f}")
        if best is None or score > best[0]:
            best = (score, k, pipe)
    if best is None:
        raise SystemExit("Not enough training images to fit kNN.")
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(best[2], Path(args.model_dir) / "knn_pipeline.joblib")
    np.savez(Path(args.model_dir) / "knn_feature_config.npz",
             hsv_bins=[8,8,8], lbp_points=24, lbp_radius=3)
    print(f"Saved kNN model (k={best[1]}, validation macro-F1={best[0]:.4f}).")

if __name__ == "__main__":
    main()
