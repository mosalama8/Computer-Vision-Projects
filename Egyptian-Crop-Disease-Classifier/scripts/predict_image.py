import argparse
from pathlib import Path
import joblib
import numpy as np
from src.features import extract_features
from src.cnn_utils import load_cnn, predict_cnn_image

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--image",required=True)
    p.add_argument("--model",choices=["knn","cnn"],default="cnn")
    p.add_argument("--model_dir",default="models")
    p.add_argument("--labels",default="data/splits/labels.json")
    args=p.parse_args()
    image=Path(args.image)
    if not image.exists(): raise SystemExit(f"Image not found: {image}")
    if args.model=="knn":
        model=joblib.load(Path(args.model_dir)/"knn_pipeline.joblib")
        pred=model.predict(extract_features(str(image)).reshape(1,-1))[0]
        print("Predicted class:",pred)
    else:
        model,classes,device=load_cnn(Path(args.model_dir)/"resnet18_leaf_classifier.pth",args.labels)
        for label,prob in predict_cnn_image(image,model,classes,device):
            print(f"{label}: {prob:.4f}")

if __name__=="__main__":
    main()
