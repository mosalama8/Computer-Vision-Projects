import argparse, json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)
from src.common import load_split, load_labels
from src.features import extract_features
from src.cnn_utils import load_cnn, make_loader

def metrics(y_true,y_pred,classes):
    pr,re,f1,_=precision_recall_fscore_support(y_true,y_pred,labels=classes,average="macro",zero_division=0)
    return {"accuracy":float(accuracy_score(y_true,y_pred)),
            "macro_precision":float(pr),"macro_recall":float(re),"macro_f1":float(f1),
            "classification_report":classification_report(y_true,y_pred,labels=classes,
                target_names=classes,output_dict=True,zero_division=0)}

def save_cm(y_true,y_pred,classes,path,title):
    cm=confusion_matrix(y_true,y_pred,labels=classes)
    fig,ax=plt.subplots(figsize=(max(7,len(classes)*0.7),max(6,len(classes)*0.6)))
    ConfusionMatrixDisplay(cm,display_labels=classes).plot(ax=ax,xticks_rotation=45,cmap="Blues",colorbar=False)
    ax.set_title(title); fig.tight_layout(); fig.savefig(path,dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--splits_dir",default="data/splits")
    p.add_argument("--model_dir",default="models")
    p.add_argument("--output_dir",default="results")
    p.add_argument("--batch_size",type=int,default=16)
    args=p.parse_args()
    split=Path(args.splits_dir); model_dir=Path(args.model_dir); out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    test=load_split(split/"test.csv"); classes=load_labels(split/"labels.json")
    results={}
    knn_path=model_dir/"knn_pipeline.joblib"
    if knn_path.exists():
        knn=joblib.load(knn_path)
        X=np.vstack([extract_features(p) for p in test.filepath])
        pred=knn.predict(X)
        results["knn"]=metrics(test.label.to_numpy(),pred,classes)
        save_cm(test.label.to_numpy(),pred,classes,out/"knn_confusion_matrix.png","kNN confusion matrix")
    cnn_path=model_dir/"resnet18_leaf_classifier.pth"
    if cnn_path.exists():
        model,cnn_classes,device=load_cnn(cnn_path,split/"labels.json")
        class_to_idx={c:i for i,c in enumerate(cnn_classes)}
        loader=make_loader(split/"test.csv",class_to_idx,args.batch_size,False)
        preds=[]; truth=[]
        import torch
        model.eval()
        with torch.no_grad():
            for x,y in loader:
                logits=model(x.to(device))
                preds.extend([cnn_classes[i] for i in logits.argmax(1).cpu().tolist()])
                truth.extend([cnn_classes[i] for i in y.tolist()])
        results["cnn"]=metrics(truth,preds,classes)
        save_cm(truth,preds,classes,out/"cnn_confusion_matrix.png","ResNet18 confusion matrix")
    if not results:
        raise SystemExit("No trained models found. Run train_knn.py and/or train_cnn.py first.")
    with open(out/"test_metrics.json","w",encoding="utf-8") as f: json.dump(results,f,indent=2)
    print(json.dumps({k:{m:v for m,v in val.items() if m!="classification_report"} for k,val in results.items()},indent=2))
    if "knn" in results and "cnn" in results:
        diff=results["cnn"]["accuracy"]-results["knn"]["accuracy"]
        print(f"\nCNN accuracy minus kNN accuracy: {diff:+.4f} ({diff*100:+.2f} percentage points)")
        names=["kNN","ResNet18"]; vals=[results["knn"]["accuracy"],results["cnn"]["accuracy"]]
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(names,vals); ax.set_ylim(0,1)
        ax.set_ylabel("Test accuracy"); ax.set_title("Held-out test accuracy comparison")
        for i,v in enumerate(vals): ax.text(i,v+0.02,f"{v:.3f}",ha="center")
        fig.tight_layout(); fig.savefig(out/"model_comparison.png",dpi=180); plt.close(fig)

if __name__=="__main__":
    main()
