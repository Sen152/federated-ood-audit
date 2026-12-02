"""Deterministic Dirichlet client-distribution statistics for CIFAR-10."""
import json
import os
from datetime import datetime

import numpy as np
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "C:/tmp/data"
ALPHAS = [5.0, 1.0, 0.5, 0.3, 0.2, 0.1]
K = 10


def dirichlet_distribution(alpha, num_client=10, num_class=10, seed=21):
    rng = np.random.default_rng(seed)
    d = rng.dirichlet(np.repeat(alpha, num_client), size=num_class).transpose()
    d /= d.sum()
    return d


def split_by_distribution(targets, distribution):
    num_client, num_class = distribution.shape
    sample_number = np.floor(distribution * len(targets))
    class_idx = {c: np.where(targets == c)[0] for c in range(num_class)}
    starts = np.zeros((num_client + 1, num_class), dtype=np.int32)
    for i in range(num_client):
        starts[i + 1] = starts[i] + sample_number[i]
    out = {}
    for k in range(num_client):
        idx = np.array([], dtype=np.int32)
        for c in range(num_class):
            s, e = starts[k, c], starts[k + 1, c]
            idx = np.concatenate((idx, class_idx[c][s:e].tolist())).astype(np.int32)
        out[k] = idx
    return out


def kl(p, q):
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def jsd(p, q):
    m = 0.5 * (p + q)
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def entropy(p):
    p = np.asarray(p, np.float64)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def main():
    targets = np.array(datasets.CIFAR10(DATA, train=True, download=False).targets)
    global_p = np.bincount(targets, minlength=K) / len(targets)
    out = {
        "experiment": "client_distribution_by_alpha",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data": "clean CIFAR-10 train (50000), same dirichlet split as FOOGD",
            "seed": 21,
            "num_client": 10,
            "num_class": 10,
            "distribution": "np.random.default_rng(21).dirichlet(alpha * ones(10), size=10).T; normalized globally",
            "definitions": {
                "entropy": "Shannon entropy of a client's class proportions, nats",
                "kl_uniform": "KL(client || uniform), nats",
                "kl_global": "KL(client || global class proportions), nats",
                "tv": "0.5 * sum_c |p_ic - p_jc|",
                "jsd": "Jensen-Shannon divergence in nats",
                "min_class_prop": "minimum class proportion across the 10 clients x 10 classes",
            },
        },
        "alphas": {},
    }
    for alpha in ALPHAS:
        dist = dirichlet_distribution(alpha)
        split = split_by_distribution(targets, dist)
        props, counts, sizes = [], [], []
        for k in range(10):
            idx = split[k]
            cnt = np.bincount(targets[idx], minlength=K).astype(np.float64)
            p = cnt / cnt.sum()
            props.append(p)
            counts.append(cnt.astype(int).tolist())
            sizes.append(int(len(idx)))
        props = np.array(props)
        ent = np.array([entropy(p) for p in props])
        klu = np.array([kl(p, np.ones(K) / K) for p in props])
        klg = np.array([kl(p, global_p) for p in props])
        tv = np.zeros((10, 10))
        js = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                tv[i, j] = 0.5 * np.sum(np.abs(props[i] - props[j]))
                js[i, j] = jsd(props[i], props[j])
        iu = np.triu_indices(10, 1)
        per_client = []
        for k in range(10):
            per_client.append({
                "client": k,
                "size": sizes[k],
                "class_counts": counts[k],
                "class_proportions": props[k].tolist(),
                "entropy": float(ent[k]),
                "kl_uniform": float(klu[k]),
                "kl_global": float(klg[k]),
                "min_class_prop": float(np.min(props[k])),
                "max_class_prop": float(np.max(props[k])),
                "top_class": int(np.argmax(props[k])),
            })
        out["alphas"][f"{alpha:g}"] = {
            "alpha": alpha,
            "client_sizes": sizes,
            "per_client": per_client,
            "summary": {
                "mean_client_entropy": float(np.mean(ent)),
                "min_client_entropy": float(np.min(ent)),
                "mean_kl_uniform": float(np.mean(klu)),
                "mean_kl_global": float(np.mean(klg)),
                "max_kl_global": float(np.max(klg)),
                "mean_pairwise_tv": float(np.mean(tv[iu])),
                "max_pairwise_tv": float(np.max(tv[iu])),
                "mean_pairwise_jsd": float(np.mean(js[iu])),
                "max_pairwise_jsd": float(np.max(js[iu])),
                "min_class_prop": float(np.min(props)),
                "mean_per_client_min_class_prop": float(np.mean(np.min(props, axis=1))),
                "max_class_prop": float(np.max(props)),
                "mean_client_size": float(np.mean(sizes)),
                "min_client_size": int(np.min(sizes)),
                "max_client_size": int(np.max(sizes)),
            },
            "tv_matrix": tv.tolist(),
            "jsd_matrix": js.tolist(),
        }
        sp = out["alphas"][f"{alpha:g}"]["summary"]
        print(f"alpha={alpha:g}: H={sp['mean_client_entropy']:.3f} "
              f"KLu={sp['mean_kl_uniform']:.3f} TVmean={sp['mean_pairwise_tv']:.3f} "
              f"TVmax={sp['max_pairwise_tv']:.3f} JSDmean={sp['mean_pairwise_jsd']:.3f} "
              f"minp={sp['min_class_prop']:.4f} sizes={sp['min_client_size']}-{sp['max_client_size']}")
    out["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    p = os.path.join(HERE, "results", "client_distribution_by_alpha.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", p)


if __name__ == "__main__":
    main()
