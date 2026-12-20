"""Train a character classifier.

  python train.py --selftest                                              # 10-second check that PyTorch + the code work
  python train.py --data C:\\datasets\\ahcd --model resnet18 --mode finetune
  python train.py --data C:\\datasets\\ahcd --model small_cnn
  python train.py --data C:\\datasets\\ahcd --model resnet18 --mode frozen      # ablation: frozen backbone
  python train.py --data C:\\datasets\\ahcd --model resnet18 --mode scratch     # ablation: no ImageNet pre-training

Each run writes runs/<name>/: model.pt, metrics.json, report.txt, confusion.csv, history.csv.
The test set is used ONCE, after training, with the checkpoint that had the best validation accuracy."""
import argparse
import csv
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.augment import random_affine_batch
from src.data import load_ahcd_csv, load_folder, split_val
from src.labels import load_classes
from src.models import build_model, count_params
from src.report import write_report

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_tensor(X):
    return torch.from_numpy(np.ascontiguousarray(X)).float().unsqueeze(1)


@torch.no_grad()
def predict_logits(model, X, device, bs=512):
    model.eval()
    out = [model(X[i:i + bs].to(device)).float().cpu() for i in range(0, len(X), bs)]
    return torch.cat(out)


def accuracy(model, X, y, device):
    return float((predict_logits(model, X, device).argmax(1) == y).float().mean())


def make_optimizer(model, name, mode, lr, wd):
    if name != "small_cnn" and mode == "finetune":
        groups = [{"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": lr * 0.1},
                  {"params": list(model.head.parameters()), "lr": lr}]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    return torch.optim.AdamW(groups, weight_decay=wd)


def fit(model, Xtr, ytr, Xva, yva, a, device, log=print):
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    opt = make_optimizer(model, a.model, a.mode, a.lr, a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
    gen = torch.Generator().manual_seed(a.seed)
    best, best_state, wait, hist = -1.0, None, 0, []
    n = len(Xtr)
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            if len(idx) < 2:                        # BatchNorm cannot train on a single sample
                continue
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            if a.aug:
                xb = random_affine_batch(xb)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        va = accuracy(model, Xva, yva, device)
        hist.append({"epoch": ep, "train_loss": total / n, "val_acc": va, "seconds": time.time() - t0})
        log(f"epoch {ep:>3}/{a.epochs}  train loss {total / n:.4f}  val acc {va:.4f}  ({time.time() - t0:.0f}s)")
        if va > best:
            best, wait = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= a.patience:
                log(f"early stop: no improvement for {a.patience} epochs")
                break
    model.load_state_dict(best_state)
    return hist, best


def selftest():
    """Runs every model on random data: forward, backward, augmentation, save and reload."""
    from src.infer import TorchClassifier
    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
    rng = np.random.default_rng(0)
    X = to_tensor(rng.random((160, 32, 32)).astype(np.float32))
    y = torch.from_numpy(rng.integers(0, 5, 160))
    aug = random_affine_batch(X[:16])
    assert aug.shape == X[:16].shape and 0.0 <= float(aug.min()) and float(aug.max()) <= 1.0 + 1e-5, "augmentation broke"
    for name, mode in [("small_cnn", "finetune"), ("resnet18", "frozen"), ("resnet18", "finetune"),
                       ("resnet18", "scratch"), ("mobilenet_v3_small", "finetune")]:
        a = SimpleNamespace(model=name, mode=mode, epochs=2, batch=64, lr=1e-3, wd=1e-4, label_smoothing=0.05,
                            patience=5, aug=True, seed=0)
        m = build_model(name, 5, mode, pretrained=False)
        total, trainable = count_params(m)
        hist, best = fit(m, X, y, X, y, a, torch.device("cpu"), log=lambda *_: None)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.pt"
            torch.save({"state_dict": m.state_dict(), "model": name, "mode": mode, "letters": list("ابتثج")}, path)
            probs = TorchClassifier(str(path))(X[:8, 0].numpy())
        assert probs.shape == (8, 5) and abs(float(probs.sum(axis=1).mean()) - 1.0) < 1e-4
        print(f"  ok  {name:<20}{mode:<9} params {total:>9,} trainable {trainable:>9,}  save/reload ok")
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data")
    ap.add_argument("--format", choices=["ahcd-csv", "folder"], default="ahcd-csv")
    ap.add_argument("--orientation", choices=["auto", "as-is", "transpose"], default="auto")
    ap.add_argument("--classes", default=None)
    ap.add_argument("--model", choices=["small_cnn", "resnet18", "mobilenet_v3_small"], default="resnet18")
    ap.add_argument("--mode", choices=["frozen", "finetune", "scratch"], default="finetune")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.add_argument("--no-renormalize", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-root", default="runs")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.data:
        raise SystemExit("--data is required (or use --selftest)")

    set_seed(a.seed)
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    ren = not a.no_renormalize
    d = load_ahcd_csv(a.data, a.orientation, ren) if a.format == "ahcd-csv" else load_folder(a.data, ren)
    letters = load_classes(a.classes)
    if len(letters) != len(d["names"]):
        raise SystemExit(f"{len(d['names'])} classes in the data but {len(letters)} letters in the class list; pass --classes")
    Xall, yall = d["X_train"], d["y_train"]
    if "X_test" not in d:
        tr_idx, te_idx = split_val(yall, 0.2, a.seed)
        d["X_test"], d["y_test"] = Xall[te_idx], yall[te_idx]
        Xall, yall = Xall[tr_idx], yall[tr_idx]
        print("no test split in the data: held out a random 20% (NOT writer-independent)")
    tr, va = split_val(yall, a.val_frac, a.seed)
    Xtr, ytr, Xva, yva = to_tensor(Xall[tr]), torch.from_numpy(yall[tr]), to_tensor(Xall[va]), torch.from_numpy(yall[va])
    Xte, yte = to_tensor(d["X_test"]), d["y_test"]

    model = build_model(a.model, len(letters), a.mode, pretrained=True).to(device)
    total, trainable = count_params(model)
    name = a.name or (a.model if a.model == "small_cnn" else f"{a.model}_{a.mode}")
    print(f"{name}: {total:,} parameters ({trainable:,} trainable) on {device}; "
          f"train {len(Xtr)} / val {len(Xva)} / test {len(Xte)}")
    hist, best = fit(model, Xtr, ytr, Xva, yva, a, device)

    pred = predict_logits(model, Xte, device).argmax(1).numpy()
    out = Path(a.out_root) / name
    summ = write_report(out, yte, pred, letters, f"{name} on the held-out test set")
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "model": a.model, "mode": a.mode,
                "letters": letters, "val_acc": best, "args": vars(a)}, out / "model.pt")
    print(f"\nbest validation accuracy {best:.2%}")
    print(f"TEST accuracy {summ['accuracy']:.2%} | macro-F1 {summ['macro_f1']:.3f} | "
          f"dot-only errors {summ['dot_only_errors']}/{summ['errors']} ({summ['dot_only_share']:.0%})")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
