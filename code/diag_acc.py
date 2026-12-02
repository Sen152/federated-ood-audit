"""One-off clean-accuracy diagnostic for a FOOGD checkpoint (inference only).

Used for diag A (Fourier + lambda1=0, 20 rounds). Reports clean CIFAR-10 test
accuracy under ImageNet mean/std (the training-consistent preprocessing used in
E1_100r), plus CIFAR-norm / no-norm and a clean train-subset check.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO = "C:/tmp/FOOGD-main"
DATA = "C:/tmp/data"
IM_MEAN = [0.485, 0.456, 0.406]
IM_STD = [0.229, 0.224, 0.225]
CIFAR_MEAN = [x / 255 for x in [125.3, 123.0, 113.9]]
CIFAR_STD = [x / 255 for x in [63.0, 62.1, 66.7]]


def load_backbone(ckpt, device):
    sys.path.insert(0, REPO)
    from src.models.wideresnet import WideResNet
    from src.models.resnet import ResNet18
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["clients"][0]["backbone"]
    if any(k.startswith("layer1.") for k in sd):
        bb = ResNet18(num_classes=10).to(device)
    else:
        bb = WideResNet(depth=40, num_classes=10, widen_factor=2, dropRate=0.3).to(device)
    bb.load_state_dict(sd)
    bb.eval()
    return bb, ck


@torch.no_grad()
def acc(bb, ds, device, batch=256, limit=None):
    n = len(ds) if limit is None else min(limit, len(ds))
    dl = DataLoader(Subset(ds, np.arange(n)), batch_size=batch, shuffle=False, num_workers=0)
    c = m = 0
    for x, y in dl:
        c += int((bb(x.to(device)).argmax(1).cpu() == y).sum())
        m += len(y)
    return c / m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--train-limit", type=int, default=5000)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    t0 = time.time()
    bb, ck = load_backbone(args.ckpt, device)

    def make(mean, std, train=False):
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return datasets.CIFAR10(DATA, train=train, download=False, transform=tf)

    test_im = make(IM_MEAN, IM_STD, False)
    train_im = make(IM_MEAN, IM_STD, True)
    test_ci = make(CIFAR_MEAN, CIFAR_STD, False)
    test_raw = datasets.CIFAR10(DATA, train=False, download=False,
                                transform=transforms.Compose([transforms.ToTensor()]))

    res = {
        "experiment": "diag_A_nosag_clean_acc",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "ckpt": args.ckpt,
            "ckpt_mtime": datetime.fromtimestamp(os.path.getmtime(args.ckpt)).strftime("%Y-%m-%d %H:%M:%S"),
            "device": str(device),
            "preprocessing_primary": "ImageNet mean/std (training-consistent, same as E1_100r)",
            "n_test": len(test_im),
            "n_train_subset": args.train_limit,
        },
        "clean_test_acc_imagenet": None,
        "clean_test_acc_cifar_norm": None,
        "clean_test_acc_no_norm": None,
        "clean_train_subset_acc_imagenet": None,
        "minutes": None,
    }
    res["clean_test_acc_imagenet"] = acc(bb, test_im, device, args.batch)
    res["clean_test_acc_cifar_norm"] = acc(bb, test_ci, device, args.batch)
    res["clean_test_acc_no_norm"] = acc(bb, test_raw, device, args.batch)
    res["clean_train_subset_acc_imagenet"] = acc(bb, train_im, device, args.batch,
                                                 args.train_limit)
    res["minutes"] = round((time.time() - t0) / 60, 3)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    print("[saved]", args.out, flush=True)


if __name__ == "__main__":
    main()
