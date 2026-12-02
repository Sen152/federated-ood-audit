"""Centralized CIFAR-10 sanity check for the FOOGD failure diagnosis.

Same backbone as FOOGD: WideResNet(depth=40, num_classes=10, widen_factor=2, dropRate=0.3).
Same data: clean CIFAR-10, CIFAR mean/std, no augmentation.
Same optimizer family: SGD, batch 128, 20 epochs, cross-entropy only (no score model / SAG / MMD).

This script imports the model read-only from C:/tmp/FOOGD-main and never writes there.
It is a sanity check, not a FOOGD run.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO = "C:/tmp/FOOGD-main"
DATA = "C:/tmp/data"
CIFAR_MEAN = [x / 255 for x in [125.3, 123.0, 113.9]]
CIFAR_STD = [x / 255 for x in [63.0, 62.1, 66.7]]

sys.path.insert(0, REPO)
from src.models.wideresnet import WideResNet  # noqa: E402


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_acc(model, loader, device, limit=None):
    model.eval()
    c = m = 0
    for i, (x, y) in enumerate(loader):
        if limit is not None and m >= limit:
            break
        x, y = x.to(device), y.to(device)
        c += int((model(x).argmax(1) == y).sum())
        m += len(y)
    return c / m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--test-limit", type=int, default=None)
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    train_ds = datasets.CIFAR10(DATA, train=True, download=False, transform=tf)
    test_ds = datasets.CIFAR10(DATA, train=False, download=False, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                             num_workers=0, pin_memory=True)

    model = WideResNet(depth=40, num_classes=10, widen_factor=2, dropRate=0.3).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.weight_decay)

    t0 = time.time()
    history = []
    best_acc = 0.0
    best_epoch = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        run_loss = 0.0
        correct = seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            run_loss += float(loss.detach()) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)
        test_acc = eval_acc(model, test_loader, device, args.test_limit)
        train_acc = correct / seen
        rec = {
            "epoch": epoch,
            "train_loss": run_loss / seen,
            "train_acc_trainmode": train_acc,
            "test_acc": test_acc,
            "epoch_seconds": round(time.time() - ep_t0, 2),
        }
        history.append(rec)
        if test_acc > best_acc:
            best_acc, best_epoch = test_acc, epoch
        print(f"[{args.tag}] epoch {epoch:02d}/{args.epochs} "
              f"loss={rec['train_loss']:.4f} train={train_acc:.4f} test={test_acc:.4f} "
              f"({rec['epoch_seconds']:.1f}s)", flush=True)

    # eval-mode train-subset accuracy (5k) to compare with the FOOGD B global model
    train_eval_loader = DataLoader(Subset(train_ds, np.arange(5000)), batch_size=args.batch,
                                   shuffle=False, num_workers=0, pin_memory=True)
    train_eval_acc = eval_acc(model, train_eval_loader, device)

    result = {
        "tag": args.tag,
        "config": {
            "model": "WideResNet(depth=40, num_classes=10, widen_factor=2, dropRate=0.3)",
            "dataset": "clean CIFAR-10, CIFAR mean/std, no augmentation",
            "epochs": args.epochs,
            "batch": args.batch,
            "lr": args.lr,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "loss": "cross_entropy only (no score model, no SAG/MMD)",
            "seed": args.seed,
        },
        "final_test_acc": float(history[-1]["test_acc"]),
        "best_test_acc": float(best_acc),
        "best_epoch": int(best_epoch),
        "train_acc_evalmode_5k": float(train_eval_acc),
        "final_train_acc_trainmode": float(history[-1]["train_acc_trainmode"]),
        "history": history,
        "minutes": round((time.time() - t0) / 60, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if torch.cuda.is_available() else 0.0,
    }

    if args.append and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        doc = {
            "experiment": "sanity_central",
            "meta": {
                "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "repo": REPO,
                "data": DATA,
                "note": "centralized sanity check; not a FOOGD run",
            },
            "variants": {},
        }
    doc["variants"][args.tag] = result
    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc["meta"]["command"] = " ".join(sys.argv)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    print(f"[saved] {args.out}  final={result['final_test_acc']:.4f} "
          f"best={result['best_test_acc']:.4f}  {result['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
