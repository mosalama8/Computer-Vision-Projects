import argparse, json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.optim import Adam
from src.cnn_utils import build_model, make_loader, get_device
from src.common import load_labels, set_seed

def evaluate_loss(model, loader, criterion, device):
    model.eval(); total_loss=0; correct=0; total=0
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            out=model(x); loss=criterion(out,y)
            total_loss += loss.item()*y.size(0)
            correct += (out.argmax(1)==y).sum().item(); total += y.size(0)
    return total_loss/max(total,1), correct/max(total,1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--splits_dir",default="data/splits")
    p.add_argument("--model_dir",default="models")
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--batch_size",type=int,default=16)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--image_size",type=int,default=224)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    set_seed(args.seed)
    labels_path=Path(args.splits_dir)/"labels.json"
    classes=load_labels(labels_path)
    class_to_idx={name:i for i,name in enumerate(classes)}
    train_loader=make_loader(Path(args.splits_dir)/"train.csv",class_to_idx,args.batch_size,True,args.image_size)
    val_loader=make_loader(Path(args.splits_dir)/"val.csv",class_to_idx,args.batch_size,False,args.image_size)
    device=get_device(); print("Using device:",device)
    model=build_model(len(classes),pretrained=True,freeze_backbone=True).to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=Adam(model.fc.parameters(),lr=args.lr)
    best_acc=-1
    out=Path(args.model_dir); out.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        model.train(); running=0; seen=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad()
            loss=criterion(model(x),y); loss.backward(); optimizer.step()
            running += loss.item()*y.size(0); seen += y.size(0)
        val_loss,val_acc=evaluate_loss(model,val_loader,criterion,device)
        print(f"Epoch {epoch+1}/{args.epochs} | train_loss={running/max(seen,1):.4f} | val_loss={val_loss:.4f} | val_accuracy={val_acc:.4f}")
        if val_acc>best_acc:
            best_acc=val_acc
            torch.save({"state_dict":model.state_dict(),"classes":classes,
                        "image_size":args.image_size},out/"resnet18_leaf_classifier.pth")
    print(f"Saved best checkpoint. Best validation accuracy={best_acc:.4f}")

if __name__=="__main__":
    main()
