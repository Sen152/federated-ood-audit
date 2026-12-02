"""Clean-accuracy round curve for the 100r alpha=0.5 run (inference only)."""
import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_fisher import load_models  # noqa: E402

IM_MEAN = [0.485, 0.456, 0.406]
IM_STD = [0.229, 0.224, 0.225]
CIFAR_MEAN = [x / 255 for x in [125.3, 123.0, 113.9]]
CIFAR_STD = [x / 255 for x in [63.0, 62.1, 66.7]]
DATA = "C:/tmp/data"
CKPT_DIR = r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet"


@torch.no_grad()
def acc(bb, ds, device, batch=256, limit=None):
    n = len(ds) if limit is None else min(limit, len(ds))
    dl = torch.utils.data.DataLoader(Subset(ds, np.arange(n)), batch_size=batch,
                                     shuffle=False, num_workers=0)
    c = m = 0
    for x, y in dl:
        c += int((bb(x.to(device)).argmax(1).cpu() == y).sum())
        m += len(y)
    return c / m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "round_curve_a0.5_100r.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)

    def ds(mean, std, train=False):
        return datasets.CIFAR10(DATA, train=train, download=False,
                                transform=transforms.Compose([transforms.ToTensor(),
                                                              transforms.Normalize(mean, std)]))
    test_im = ds(IM_MEAN, IM_STD, False)
    test_ci = ds(CIFAR_MEAN, CIFAR_STD, False)
    train_im = ds(IM_MEAN, IM_STD, True)

    out = {
        "experiment": "round_curve_a0.5_100r",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "ckpt_dir": CKPT_DIR,
            "note": "clean CIFAR-10 acc at 10-round checkpoints of the 100r alpha=0.5 paper-recipe run",
        },
        "rounds": {},
    }
    for r in range(10, 101, 10):
        ckpt = os.path.join(CKPT_DIR, f"model_{r}.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] missing {ckpt}", flush=True)
            continue
        bb, sm, ck, hashes = load_models(ckpt, device)
        rec = {
            "round": r,
            "ckpt": ckpt,
            "ckpt_mtime": datetime.fromtimestamp(os.path.getmtime(ckpt)).strftime("%Y-%m-%d %H:%M:%S"),
            "clean_test_acc_imagenet": acc(bb, test_im, device, args.batch),
            "clean_test_acc_cifar_norm": acc(bb, test_ci, device, args.batch),
            "clean_train5k_acc_imagenet": acc(bb, train_im, device, args.batch, 5000),
        }
        out["rounds"][str(r)] = rec
        print(f"round {r:3d}: ImageNet {rec['clean_test_acc_imagenet']:.4f}  "
              f"CIFAR {rec['clean_test_acc_cifar_norm']:.4f}  train5k {rec['clean_train5k_acc_imagenet']:.4f}",
              flush=True)
    out["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", args.out)


if __name__ == "__main__":
    main()
