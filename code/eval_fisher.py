"""Paper 2 -- Fisher-difference / SCOPED-ratio evaluation for FOOGD checkpoints.

Inference only.  Imports C:\\tmp\\FOOGD-main read-only; never writes there.

Key definitions (FOOGD convention, s ~= grad_z log p_sigma(z)):

    sq      = ||s(z)||^2
    J       = ds/dz                (d x d)                                
    trJ     = Tr(J)                (Hutchinson, Rademacher probes)
    kappa   = -trJ                 (SCOPED curvature, positive for log-concave p)
    T       = sq / max(kappa, eps) (SCOPED score-curvature ratio)
    Delta   = mean_ID[ sq + trJ ]  (Fisher difference; 0 for a correct score field)

Sign correction
---------------
SCOPED Appendix D states T = ||s||^2 / (-Tr(grad s)) and multiplies by
sign(sum_i s_i).  That is a *per-sample* sign.  For the FOOGD score field we
measured that sum_i s_i < 0 on ~87% of ID samples, so the literal rule makes
T negative on ~87% of ID samples, which is incompatible with a density fitted
to T.  We therefore use the global sign implied by the Fisher identity:
epsilon = +1 if mean_ID(trJ) < 0 else -1, and
    T = sq / max(-epsilon * trJ, eps).
The literal Appendix-D variant is still computed and reported (suffix _lit) as
a sensitivity check.  Both choices are recorded in the JSON metadata.

Preprocessing
-------------
Training used FourierDGDataset -> get_post_transform() with ImageNet mean/std.
The repo's test.py / old eval_foogd.py used CIFAR mean/std -- a train/test
mismatch.  We evaluate with ImageNet stats (training-consistent) and report the
ID-accuracy of both on a 2k subset as a check.

Subcommands
-----------
    e1   correct SCOPED ratio vs norm / trace / raw sum / z-score / Energy / MSP
    e2   sigma_eval sweep of Delta and T (Gaussian noise in feature space)
    e3   per-client feasibility + per-client-data surrogate analysis
    e4   |Delta_g| vs alpha scan over available 20-round checkpoints

All outputs are JSON; make_reports.py turns the JSON into markdown tables.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KernelDensity
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO = "C:/tmp/FOOGD-main"
DATA = "C:/tmp/data"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ImageNet stats: what FourierDGDataset.get_post_transform() used in training.
IM_MEAN = [0.485, 0.456, 0.406]
IM_STD = [0.229, 0.224, 0.225]
# CIFAR stats: what the repo test.py / old eval_foogd.py used (mismatch).
CIFAR_MEAN = [x / 255 for x in [125.3, 123.0, 113.9]]
CIFAR_STD = [x / 255 for x in [63.0, 62.1, 66.7]]

EPS_KAPPA = 1e-6


# --------------------------------------------------------------------------- #
# basic utils
# --------------------------------------------------------------------------- #
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha_state(sd):
    m = hashlib.sha256()
    for k in sorted(sd):
        m.update(k.encode())
        m.update(sd[k].detach().cpu().numpy().tobytes())
    return m.hexdigest()[:16]


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, indent=1, ensure_ascii=False)
    print(f"[saved] {path}", flush=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# models / data
# --------------------------------------------------------------------------- #
def load_models(ckpt, device):
    sys.path.insert(0, REPO)
    from src.models.wideresnet import WideResNet
    from src.models.resnet import ResNet18
    from src.models.score import Energy, MLPScore

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    clients = ck["clients"]
    sd = clients[0]["backbone"]
    is_resnet = any(k.startswith("layer1.") for k in sd)
    if is_resnet:
        bb = ResNet18(num_classes=10).to(device)
    else:
        bb = WideResNet(depth=40, num_classes=10, widen_factor=2, dropRate=0.3).to(device)
    bb.load_state_dict(sd)
    feat_dim = bb.fc.in_features
    sm = Energy(net=MLPScore(in_dim=feat_dim)).to(device)
    sm.load_state_dict(clients[0]["score_model"])
    bb.eval()
    sm.eval()
    hashes = {
        "backbone": [sha_state(c["backbone"]) for c in clients],
        "score_model": [sha_state(c["score_model"]) for c in clients],
    }
    hashes["backbones_all_identical"] = len(set(hashes["backbone"])) == 1
    hashes["score_models_all_identical"] = len(set(hashes["score_model"])) == 1
    return bb, sm, ck, hashes


def make_dataset(name, train=False):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IM_MEAN, IM_STD)])
    if name == "cifar10":
        return datasets.CIFAR10(DATA, train=train, download=False, transform=tf)
    if name == "cifar100":
        return datasets.CIFAR100(DATA, train=train, download=False, transform=tf)
    if name == "svhn":
        return datasets.SVHN(DATA, split="train" if train else "test", download=False, transform=tf)
    raise ValueError(name)


@torch.no_grad()
def extract(bb, ds, device, batch=256, limit=None):
    """Return pooled features (N,d), logits (N,10), labels (N,)."""
    n = len(ds) if limit is None else min(limit, len(ds))
    idx = np.arange(n)
    dl = DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False, num_workers=0)
    feats, logits, labels = [], [], []
    for x, y in dl:
        x = x.to(device)
        f = bb.intermediate_forward(x)
        feats.append(f.float().cpu())
        logits.append(bb.fc(f).float().cpu())
        labels.append(y.cpu())
    return torch.cat(feats), torch.cat(logits), torch.cat(labels)


def id_accuracy(logits, labels):
    return float((logits.argmax(1) == labels).float().mean())


# --------------------------------------------------------------------------- #
# Hutchinson score statistics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _no_grad_noise(n, dim, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.randn(n, dim, generator=g)


def score_stats(sm, feats, device, probe=64, batch=256, sigma=0.0, base_noise=None,
                probe_counts=(8, 16, 32, 64)):
    """Per-sample sq=||s||^2, trJ (Hutchinson), per-sample SE, sum(s), probe curve.

    If sigma > 0, evaluate at z~ = z + sigma * base_noise (base_noise must be
    pre-drawn with a fixed seed so different sigma values share the same draw).
    """
    n, dim = feats.shape
    probe_counts = tuple(sorted(p for p in probe_counts if p <= probe))
    sq = np.empty(n, np.float64)
    tr = np.empty(n, np.float64)
    tr_se = np.empty(n, np.float64)
    sum_s = np.empty(n, np.float64)
    tr_at = {p: np.empty(n, np.float64) for p in probe_counts}
    t0 = time.time()
    for start in range(0, n, batch):
        end = min(start + batch, n)
        z = feats[start:end].to(device).float()
        if sigma > 0.0:
            z = z + float(sigma) * base_noise[start:end].to(device)
        z = z.detach().requires_grad_(True)
        s = sm(z)
        b = z.shape[0]
        sq_b = (s * s).sum(-1)
        ss_b = s.sum(-1)
        acc = torch.zeros(b, device=device)
        probes = []
        for p in range(1, probe + 1):
            v = torch.randint(0, 2, (b, dim), device=device, dtype=torch.float32) * 2.0 - 1.0
            g = torch.autograd.grad((s * v).sum(), z, retain_graph=(p < probe))[0]
            t = (g * v).sum(-1)
            probes.append(t)
            acc = acc + t
            if p in tr_at:
                tr_at[p][start:end] = (acc / p).double().cpu().numpy()
        P = torch.stack(probes, 0).detach()  # (probe, b)
        sq[start:end] = sq_b.detach().double().cpu().numpy()
        sum_s[start:end] = ss_b.detach().double().cpu().numpy()
        tr[start:end] = P.mean(0).cpu().numpy()
        tr_se[start:end] = (P.std(0) / np.sqrt(probe)).cpu().numpy()
    out = {
        "sq": sq, "tr": tr, "tr_se": tr_se, "sum_s": sum_s,
        "tr_at": tr_at, "probe": probe, "seconds": time.time() - t0,
        "noise_sigma": float(sigma),
    }
    return out


# --------------------------------------------------------------------------- #
# KDE
# --------------------------------------------------------------------------- #
class KDE1D:
    """1-D Gaussian KDE on standardized values; bandwidth by 5-fold CV."""

    GRID = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)

    def __init__(self, calib, seed=0):
        calib = np.asarray(calib, np.float64)
        self.mu = float(calib.mean())
        self.sd = float(calib.std()) or 1.0
        z = (calib - self.mu) / self.sd
        z_cv = z
        if len(z_cv) > 4000:
            rng = np.random.default_rng(seed)
            z_cv = z_cv[rng.choice(len(z_cv), 4000, replace=False)]
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        best, best_bw = -np.inf, 0.1
        cv_table = {}
        for bw in self.GRID:
            scores = []
            for tr_i, va_i in kf.split(z_cv):
                kde = KernelDensity(bandwidth=bw, kernel="gaussian",
                                    algorithm="kd_tree", atol=1e-4)
                kde.fit(z_cv[tr_i, None])
                scores.append(float(np.mean(kde.score_samples(z_cv[va_i, None]))))
            m = float(np.mean(scores))
            cv_table[str(bw)] = m
            if m > best:
                best, best_bw = m, bw
        self.bw = best_bw
        self.cv_table = cv_table
        self.kde = KernelDensity(bandwidth=best_bw, kernel="gaussian",
                                 algorithm="kd_tree", atol=1e-4).fit(z[:, None])

    def score(self, values):
        z = (np.asarray(values, np.float64) - self.mu) / self.sd
        return -self.kde.score_samples(z[:, None])


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def auroc(id_scores, ood_scores):
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    return float(roc_auc_score(y, np.r_[id_scores, ood_scores]))


def fpr95(id_scores, ood_scores):
    thr = np.percentile(id_scores, 95)
    return float(np.mean(np.asarray(ood_scores) >= thr))


def summarize(id_scores, ood_scores):
    return {
        "auroc": auroc(id_scores, ood_scores),
        "fpr95": fpr95(id_scores, ood_scores),
        "id_mean": float(np.mean(id_scores)),
        "ood_mean": float(np.mean(ood_scores)),
        "id_median": float(np.median(id_scores)),
        "ood_median": float(np.median(ood_scores)),
    }


def bootstrap_auc(id_scores, ood_scores, n_boot=300, seed=0):
    rng = np.random.default_rng(seed)
    ni, no = len(id_scores), len(ood_scores)
    y = np.r_[np.zeros(ni), np.ones(no)]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.integers(0, ni, ni)
        oo = rng.integers(0, no, no)
        vals[b] = roc_auc_score(y, np.r_[id_scores[ii], ood_scores[oo]])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def bootstrap_diff(id_a, ood_a, id_b, ood_b, n_boot=300, seed=0):
    """Paired bootstrap of AUROC(a) - AUROC(b) on the same resampled samples.

    Each score uses its own ID array (scores live on different scales), but the
    ID and OOD indices are shared across a and b, so the difference is paired.
    """
    rng = np.random.default_rng(seed)
    ni, no = len(id_a), len(ood_a)
    assert len(id_b) == ni and len(ood_b) == no
    y = np.r_[np.zeros(ni), np.ones(no)]
    d = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.integers(0, ni, ni)
        oo = rng.integers(0, no, no)
        d[b] = (roc_auc_score(y, np.r_[id_a[ii], ood_a[oo]])
                - roc_auc_score(y, np.r_[id_b[ii], ood_b[oo]]))
    return {"mean": float(d.mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}


def zscore_pair(x, ref):
    return (x - ref.mean()) / (ref.std() + 1e-12)


# --------------------------------------------------------------------------- #
# score construction (shared by e1 / e3)
# --------------------------------------------------------------------------- #
def build_scores(sq_in, logits, tr, kde_T=None, kde_logT=None,
                 kde_Tlit=None, sign=-1, sum_s=None):
    """Return dict of OOD scores (higher = more out-of-distribution)."""
    if isinstance(sq_in, torch.Tensor):
        sq = sq_in.detach().cpu().numpy()
    else:
        sq = np.asarray(sq_in, np.float64)
    if isinstance(tr, torch.Tensor):
        tr = tr.detach().cpu().numpy()
    kappa = -tr
    T = sq / np.maximum(-sign * tr, EPS_KAPPA)  # see module docstring
    out = {
        "sm_norm": np.sqrt(sq),
        "sm_sq": sq,
        "trace_raw": tr,                     # literal tr(J), higher = OOD here
        "kappa": kappa,                      # -trJ, curvature magnitude
        "raw_sum": sq + tr,                  # literal old-eval formula (higher=OOD)
        "neg_raw_sum": -(sq + tr),           # -Delta
        "abs_delta": np.abs(sq + tr),
        "ratio_T": T,
    }
    if logits is not None:
        lg = logits.numpy() if isinstance(logits, torch.Tensor) else logits
        lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
        out["energy"] = -lse                      # Energy E=-logsumexp, higher = OOD
        sm = np.exp(lg - lg.max(1, keepdims=True))
        sm = sm / sm.sum(1, keepdims=True)
        out["msp"] = -sm.max(1)                   # -max softmax, higher = OOD
    return out, sq, tr, kappa, T


def add_calibrated_scores(scores, sq, kappa, T, ref, kde_T, kde_logT,
                          kde_Tlit=None, T_lit=None):
    """Add z-score sums and KDE scores, using ID calibration statistics in `ref`.

    zsum       : z(||s||^2) + z(trJ)  -- the old eval_foogd.py convention (raw trace)
    zsum_kappa : z(||s||^2) + z(-trJ) -- both terms oriented higher=OOD
    """
    zq = zscore_pair(sq, ref["sq"])
    zk = zscore_pair(kappa, ref["kappa"])
    scores["zsum"] = zq - zk          # == z(sq) + z(trJ)
    scores["zsum_kappa"] = zq + zk
    scores["ratio_T_dev"] = np.abs(T - ref["T_median"])
    if kde_T is not None:
        scores["ratio_T_kde"] = kde_T.score(T)
    if kde_logT is not None:
        scores["ratio_T_logkde"] = kde_logT.score(np.log(np.maximum(T, 1e-12)))
    if kde_Tlit is not None and T_lit is not None:
        scores["ratio_T_lit_kde"] = kde_Tlit.score(T_lit)
    return scores


# --------------------------------------------------------------------------- #
# deterministic dirichlet partition (copied from FOOGD data_partition.py)
# --------------------------------------------------------------------------- #
def dirichlet_distribution(alpha, num_client, num_class, seed):
    rng = np.random.default_rng(seed)
    d = rng.dirichlet(np.repeat(alpha, num_client), size=num_class).transpose()
    d /= d.sum()
    return d


def split_by_distribution(targets, distribution):
    num_client, num_class = distribution.shape[0], distribution.shape[1]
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


def id_split(n, calib=5000, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return np.sort(perm[:calib]), np.sort(perm[calib:])


# --------------------------------------------------------------------------- #
# E1
# --------------------------------------------------------------------------- #
def run_e1(args):
    device = torch.device(args.device)
    out_path = args.out
    doc = load_json(out_path) if (args.append and os.path.exists(out_path)) else {}
    doc.setdefault("experiment", "E1_ratio")
    doc.setdefault("models", {})
    doc.setdefault("meta", {
        "created": now(),
        "repo": REPO,
        "data": DATA,
        "probe": args.probe,
        "seed": args.seed,
        "preprocessing": "ImageNet mean/std (training-consistent)",
        "eps_kappa": EPS_KAPPA,
    })
    spec = [c.split("=", 1) for c in args.ckpt]
    for tag, ckpt in spec:
        print(f"\n=== E1 {tag}: {ckpt} ===", flush=True)
        set_seed(args.seed)
        t0 = time.time()
        bb, sm, ck, hashes = load_models(ckpt, device)

        id_ds = make_dataset("cifar10")
        c100_ds = make_dataset("cifar100")
        svhn_ds = make_dataset("svhn")
        f_id, lg_id, y_id = extract(bb, id_ds, device, args.batch, args.limit_id)
        f_100, lg_100, _ = extract(bb, c100_ds, device, args.batch, args.limit_ood)
        f_sv, lg_sv, _ = extract(bb, svhn_ds, device, args.batch, args.limit_ood)
        acc = id_accuracy(lg_id, y_id)
        print(f"features done, ID acc={acc:.4f}, {time.time()-t0:.1f}s", flush=True)

        # preprocessing check on 2k ID images
        pre_check = {}
        if args.pre_check:
            n_chk = min(2000, len(id_ds))
            for name, mean, std in [("imagenet", IM_MEAN, IM_STD), ("cifar", CIFAR_MEAN, CIFAR_STD)]:
                tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
                ds = torch.utils.data.Subset(
                    datasets.CIFAR10(DATA, train=False, download=False, transform=tf),
                    np.arange(n_chk))
                _, lg, yy = extract(bb, ds, device, args.batch)
                pre_check[name] = id_accuracy(lg, yy)
            print(f"preprocessing check {pre_check}", flush=True)

        stats_id = score_stats(sm, f_id, device, args.probe, args.batch)
        stats_100 = score_stats(sm, f_100, device, args.probe, args.batch)
        stats_sv = score_stats(sm, f_sv, device, args.probe, args.batch)

        n = len(f_id)
        cal_idx, ev_idx = id_split(n, calib=min(5000, n // 2), seed=0)
        tr_mean_cal = float(stats_id["tr"][cal_idx].mean())
        sign = 1 if tr_mean_cal < 0 else -1
        print(f"ID mean trJ={tr_mean_cal:.2f} -> global sign epsilon={sign:+d}", flush=True)

        T_id = stats_id["sq"] / np.maximum(-sign * stats_id["tr"], EPS_KAPPA)
        T_100 = stats_100["sq"] / np.maximum(-sign * stats_100["tr"], EPS_KAPPA)
        T_sv = stats_sv["sq"] / np.maximum(-sign * stats_sv["tr"], EPS_KAPPA)
        Tlit_id = np.sign(stats_id["sum_s"]) * stats_id["sq"] / np.maximum(-stats_id["tr"], EPS_KAPPA)
        Tlit_100 = np.sign(stats_100["sum_s"]) * stats_100["sq"] / np.maximum(-stats_100["tr"], EPS_KAPPA)
        Tlit_sv = np.sign(stats_sv["sum_s"]) * stats_sv["sq"] / np.maximum(-stats_sv["tr"], EPS_KAPPA)

        kde_T = KDE1D(T_id[cal_idx], seed=0)
        kde_logT = KDE1D(np.log(np.maximum(T_id[cal_idx], 1e-12)), seed=0)
        kde_Tlit = KDE1D(Tlit_id[cal_idx], seed=0)
        print(f"KDE bw T={kde_T.bw} logT={kde_logT.bw} lit={kde_Tlit.bw}", flush=True)
        ref = {
            "sq": stats_id["sq"][cal_idx],
            "kappa": -stats_id["tr"][cal_idx],
            "T": T_id[cal_idx],
            "Tlit": Tlit_id[cal_idx],
            "T_median": float(np.median(T_id[cal_idx])),
        }

        base_scores = {}
        for nm, (st, T, Tlit, lg) in {
            "id": (stats_id, T_id, Tlit_id, lg_id),
            "cifar100": (stats_100, T_100, Tlit_100, lg_100),
            "svhn": (stats_sv, T_sv, Tlit_sv, lg_sv),
        }.items():
            sc, sq, tr, kap, _ = build_scores(st["sq"], lg, st["tr"], sign=sign)
            # overwrite ratio_T with the sign-corrected T computed above
            sc["ratio_T"] = T
            base_scores[nm] = (sc, sq, tr, kap, T, Tlit, st)

        for nm in ["cifar100", "svhn"]:
            sc, sq, tr, kap, T, Tlit, st = base_scores[nm]
            add_calibrated_scores(sc, sq, kap, T, ref, kde_T, kde_logT,
                                  kde_Tlit, Tlit)
            base_scores[nm] = (sc, sq, tr, kap, T, Tlit, st)
        sc_id, sq_id, tr_id, kap_id, T_id2, Tlit_id2, _ = base_scores["id"]
        add_calibrated_scores(sc_id, sq_id, kap_id, T_id2, ref,
                              kde_T, kde_logT, kde_Tlit, Tlit_id2)

        metrics, probe_stab = {}, {}
        key_scores = ["sm_norm", "sm_sq", "trace_raw", "kappa", "raw_sum",
                      "neg_raw_sum", "abs_delta", "zsum", "zsum_kappa",
                      "ratio_T", "ratio_T_dev", "ratio_T_kde",
                      "ratio_T_logkde", "ratio_T_lit_kde", "energy", "msp"]
        for nm in ["svhn", "cifar100"]:
            sc_ood = base_scores[nm][0]
            r = {}
            for k in key_scores:
                if k not in sc_ood:
                    continue
                r[k] = summarize(sc_id[k][ev_idx], sc_ood[k])
                r[k]["auroc_ci95"] = bootstrap_auc(sc_id[k][ev_idx], sc_ood[k],
                                                   n_boot=args.boot, seed=0)
            metrics[nm] = r
            # probe stability: kappa and T at P=8/16/32/64
            ps = {"kappa": {}, "ratio_T": {}, "delta": {}}
            for p, trp in stats_id["tr_at"].items():
                trp_o = base_scores[nm][6]["tr_at"][p]
                ps["kappa"][str(p)] = auroc(-trp[ev_idx], -trp_o)
                Tp = stats_id["sq"] / np.maximum(-sign * trp, EPS_KAPPA)
                Tp_o = base_scores[nm][6]["sq"] / np.maximum(-sign * trp_o, EPS_KAPPA)
                ps["ratio_T"][str(p)] = auroc(Tp[ev_idx], Tp_o)
                Dp = stats_id["sq"] + trp
                Dp_o = base_scores[nm][6]["sq"] + trp_o
                ps["delta"][str(p)] = auroc(-Dp[ev_idx], -Dp_o)
            probe_stab[nm] = ps

        # paired bootstrap: KDE ratio vs z-score, and vs norm
        diffs = {}
        for nm in ["svhn", "cifar100"]:
            sc_ood = base_scores[nm][0]
            diffs[nm] = {
                "ratio_T_kde_minus_zsum": bootstrap_diff(
                    sc_id["ratio_T_kde"][ev_idx], sc_ood["ratio_T_kde"],
                    sc_id["zsum"][ev_idx], sc_ood["zsum"],
                    n_boot=args.boot, seed=1),
                "ratio_T_minus_zsum": bootstrap_diff(
                    sc_id["ratio_T"][ev_idx], sc_ood["ratio_T"],
                    sc_id["zsum"][ev_idx], sc_ood["zsum"],
                    n_boot=args.boot, seed=1),
                "ratio_T_kde_minus_sm_norm": bootstrap_diff(
                    sc_id["ratio_T_kde"][ev_idx], sc_ood["ratio_T_kde"],
                    sc_id["sm_norm"][ev_idx], sc_ood["sm_norm"],
                    n_boot=args.boot, seed=1),
            }

        model_doc = {
            "ckpt": ckpt,
            "id_acc": acc,
            "n_id": int(n),
            "n_calib": int(len(cal_idx)),
            "n_id_eval": int(len(ev_idx)),
            "n_cifar100": int(len(f_100)),
            "n_svhn": int(len(f_sv)),
            "preprocessing_check_2k": pre_check,
            "client_hashes": hashes,
            "sign": {
                "rule": "epsilon=+1 iff mean_ID(trJ)<0; T=sq/max(-epsilon*trJ,eps)",
                "epsilon": sign,
                "mean_trJ_calib": tr_mean_cal,
                "frac_trJ_positive_calib": float((stats_id["tr"][cal_idx] > 0).mean()),
                "frac_sum_s_negative_calib": float((stats_id["sum_s"][cal_idx] < 0).mean()),
                "frac_T_lit_negative_calib": float((Tlit_id[cal_idx] < 0).mean()),
                "scoped_appendix_D_literal": "T_lit=sign(sum_i s_i)*sq/max(-trJ,eps); reported as sensitivity",
            },
            "fisher": {
                "delta_id_mean": float((stats_id["sq"] + stats_id["tr"])[ev_idx].mean()),
                "delta_id_se": float(((stats_id["sq"] + stats_id["tr"])[ev_idx].std()
                                      / np.sqrt(len(ev_idx)))),
                "sq_id_mean": float(stats_id["sq"][ev_idx].mean()),
                "kappa_id_mean": float(kap_id[ev_idx].mean()),
                "T_id_median": float(np.median(T_id[ev_idx])),
                "T_id_q05": float(np.percentile(T_id[ev_idx], 5)),
                "T_id_q95": float(np.percentile(T_id[ev_idx], 95)),
                "T_id_mean": float(T_id[ev_idx].mean()),
                "fisher_violation_factor_1_over_T_median": float(1.0 / np.median(T_id[ev_idx])),
                "delta_cifar100_mean": float((base_scores["cifar100"][0]["raw_sum"]).mean()),
                "delta_svhn_mean": float((base_scores["svhn"][0]["raw_sum"]).mean()),
                "T_cifar100_median": float(np.median(T_100)),
                "T_svhn_median": float(np.median(T_sv)),
            },
            "trace_estimator": {
                "probe": args.probe,
                "id_tr_se_mean": float(stats_id["tr_se"][ev_idx].mean()),
                "id_tr_se_median": float(np.median(stats_id["tr_se"][ev_idx])),
                "id_tr_sample_std": float(stats_id["tr"][ev_idx].std()),
                "svhn_tr_se_mean": float(stats_sv["tr_se"].mean()),
                "cifar100_tr_se_mean": float(stats_100["tr_se"].mean()),
                "frac_kappa_clamped": float((kap_id <= EPS_KAPPA).mean()),
            },
            "kde": {
                "bandwidth_T": kde_T.bw,
                "bandwidth_logT": kde_logT.bw,
                "bandwidth_T_lit": kde_Tlit.bw,
                "cv_loglik_T": kde_T.cv_table,
            },
            "scores": metrics,
            "probe_stability": probe_stab,
            "paired_bootstrap": diffs,
            "minutes": round((time.time() - t0) / 60, 2),
        }
        doc["models"][tag] = model_doc
        print(f"[{tag}] done in {model_doc['minutes']} min", flush=True)

    doc["meta"]["updated"] = now()
    doc["meta"]["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0
    doc["meta"]["command"] = " ".join(sys.argv)
    dump_json(doc, out_path)
    return doc


# --------------------------------------------------------------------------- #
# E2
# --------------------------------------------------------------------------- #
def run_e2(args):
    device = torch.device(args.device)
    set_seed(args.seed)
    t0 = time.time()
    bb, sm, ck, hashes = load_models(args.ckpt, device)
    print(f"loaded {args.ckpt}, identical={hashes['score_models_all_identical']}", flush=True)

    f_id, lg_id, y_id = extract(bb, make_dataset("cifar10"), device, args.batch, args.limit_id)
    f_sv, lg_sv, _ = extract(bb, make_dataset("svhn"), device, args.batch, args.limit_ood)
    f_100, lg_100, _ = extract(bb, make_dataset("cifar100"), device, args.batch, args.limit_ood)
    cal_idx, ev_idx = id_split(len(f_id), calib=min(4000, len(f_id) // 2), seed=0)

    dim = f_id.shape[1]
    noise_id = _no_grad_noise(len(f_id), dim, seed=1234)
    noise_sv = _no_grad_noise(len(f_sv), dim, seed=1235)
    noise_100 = _no_grad_noise(len(f_100), dim, seed=1236)

    # training noise schedule actually used: anneal_dsm over 100 log-spaced sigmas
    n_sig = 100
    sigmas = np.exp(np.linspace(np.log(0.01), np.log(1.0), n_sig))
    train_meta = {
        "loss_type_from_output_log": "anneal_dsm",
        "sigma_begin": 0.01, "sigma_end": 1.0,
        "n_sigma_levels": n_sig,
        "sigma_schedule": sigmas.tolist(),
        "sigma_rms": float(np.sqrt(np.mean(sigmas ** 2))),
        "sigma_median": float(np.median(sigmas)),
        "anneal_power": 2.0,
        "noise_type": "gaussian",
        "sigma_conditioning": "none (score_model takes only z; no sigma input)",
        "code_note": (
            "anneal_dsm_loss uses x_=x+sigma*v but the loss is ||s+v||^2 * sigma^2, "
            "whose minimizer is s=-v. The true conditional score is -v/sigma, so the "
            "implemented target is sigma x the true score (1/sigma scaling error). "
            "This is reported, not fixed (repo is read-only)."
        ),
    }

    results = {}
    for sg in args.sigmas:
        sg = float(sg)
        st_id = score_stats(sm, f_id, device, args.probe_e2, args.batch,
                            sigma=sg, base_noise=noise_id)
        st_sv = score_stats(sm, f_sv, device, args.probe_e2, args.batch,
                            sigma=sg, base_noise=noise_sv)
        st_100 = score_stats(sm, f_100, device, args.probe_e2, args.batch,
                             sigma=sg, base_noise=noise_100)
        # global sign at this sigma from ID calib
        tr_mean = float(st_id["tr"][cal_idx].mean())
        sign = 1 if tr_mean < 0 else -1
        T_id = st_id["sq"] / np.maximum(-sign * st_id["tr"], EPS_KAPPA)
        T_sv = st_sv["sq"] / np.maximum(-sign * st_sv["tr"], EPS_KAPPA)
        T_100 = st_100["sq"] / np.maximum(-sign * st_100["tr"], EPS_KAPPA)
        kde = KDE1D(T_id[cal_idx], seed=0)
        rec = {
            "sigma": sg,
            "epsilon": sign,
            "id_mean_trJ": tr_mean,
            "id_sq_mean": float(st_id["sq"][ev_idx].mean()),
            "id_kappa_mean": float((-st_id["tr"])[ev_idx].mean()),
            "delta_id_mean": float((st_id["sq"] + st_id["tr"])[ev_idx].mean()),
            "delta_id_se": float((st_id["sq"] + st_id["tr"])[ev_idx].std() / np.sqrt(len(ev_idx))),
            "delta_svhn_mean": float((st_sv["sq"] + st_sv["tr"]).mean()),
            "delta_c100_mean": float((st_100["sq"] + st_100["tr"]).mean()),
            "T_id_mean": float(T_id[ev_idx].mean()),
            "T_id_median": float(np.median(T_id[ev_idx])),
            "T_id_q05": float(np.percentile(T_id[ev_idx], 5)),
            "T_id_q95": float(np.percentile(T_id[ev_idx], 95)),
            "frac_T_in_0.5_2": float(((T_id[ev_idx] >= 0.5) & (T_id[ev_idx] <= 2.0)).mean()),
            "frac_T_in_0.9_1.1": float(((T_id[ev_idx] >= 0.9) & (T_id[ev_idx] <= 1.1)).mean()),
            "sq_over_dim": float(st_id["sq"][ev_idx].mean() / f_id.shape[1]),
            "kappa_over_dim": float((-st_id["tr"])[ev_idx].mean() / f_id.shape[1]),
            "kde_bandwidth": kde.bw,
            "auroc_T_raw": {"svhn": auroc(T_id[ev_idx], T_sv),
                            "cifar100": auroc(T_id[ev_idx], T_100)},
            "auroc_T_kde": {"svhn": auroc(kde.score(T_id[ev_idx]), kde.score(T_sv)),
                            "cifar100": auroc(kde.score(T_id[ev_idx]), kde.score(T_100))},
            "fpr95_T_kde": {"svhn": fpr95(kde.score(T_id[ev_idx]), kde.score(T_sv)),
                            "cifar100": fpr95(kde.score(T_id[ev_idx]), kde.score(T_100))},
            "tr_se_mean": float(st_id["tr_se"][ev_idx].mean()),
            "seconds": st_id["seconds"] + st_sv["seconds"] + st_100["seconds"],
        }
        # Post-hoc test of the 1/sigma scaling error in anneal_dsm_loss:
        # if the network learned s_hat = c * s_true with c ~ sigma, then correcting
        # s -> s/sigma gives sq/sigma^2 + tr/sigma and T/sigma.
        if sg > 0:
            d_scaled = (st_id["sq"][ev_idx].mean() / sg ** 2
                        + st_id["tr"][ev_idx].mean() / sg)
            T_scaled = T_id[ev_idx] / sg
            rec["delta_if_rescaled_1_over_sigma"] = float(d_scaled)
            rec["T_rescaled_median"] = float(np.median(T_scaled))
            rec["T_rescaled_q05"] = float(np.percentile(T_scaled, 5))
            rec["T_rescaled_q95"] = float(np.percentile(T_scaled, 95))
            rec["frac_T_rescaled_in_0.9_1.1"] = float(
                ((T_scaled >= 0.9) & (T_scaled <= 1.1)).mean())
        else:
            rec["delta_if_rescaled_1_over_sigma"] = None
            rec["T_rescaled_median"] = None
            rec["T_rescaled_q05"] = None
            rec["T_rescaled_q95"] = None
            rec["frac_T_rescaled_in_0.9_1.1"] = None
        results[f"{sg:.4f}"] = rec
        print(f"sigma={sg:.4f} Delta={rec['delta_id_mean']:.2f} "
              f"T_med={rec['T_id_median']:.4f} "
              f"AUROC_T_kde svhn={rec['auroc_T_kde']['svhn']:.3f}", flush=True)

    sig_arr = np.array([results[k]["sigma"] for k in results], np.float64)
    d_arr = np.array([results[k]["delta_id_mean"] for k in results], np.float64)
    T_arr = np.array([results[k]["T_id_median"] for k in results], np.float64)
    sig_rms = train_meta["sigma_rms"]
    mask = sig_arr >= 0.05
    slope = float(np.polyfit(np.log(sig_arr[mask]), np.log(T_arr[mask]), 1)[0])
    derived = {
        "sigma_rms_of_training_schedule": sig_rms,
        "delta_at_sigma_rms": float(np.interp(sig_rms, sig_arr, d_arr)),
        "T_median_at_sigma_rms": float(np.interp(sig_rms, sig_arr, T_arr)),
        "delta_at_sigma_0.1": float(np.interp(0.1, sig_arr, d_arr)),
        "T_median_at_sigma_0.1": float(np.interp(0.1, sig_arr, T_arr)),
        "T_sigma_loglog_slope_ge_0.05": slope,
        "gaussian_limit_at_sigma_1": {
            "sq_over_dim": results["1.0000"]["sq_over_dim"],
            "kappa_over_dim": results["1.0000"]["kappa_over_dim"],
            "delta": results["1.0000"]["delta_id_mean"],
            "T_median": results["1.0000"]["T_id_median"],
            "frac_T_in_0.9_1.1": results["1.0000"]["frac_T_in_0.9_1.1"],
        },
        "interpretation": (
            "Delta crosses ~0 only near sigma=1, where sq/dim~=kappa/dim~=1 and T~=1: "
            "this is the isotropic-Gaussian fixed point that any DSM model reaches at "
            "maximum noise, so it is not evidence that the score field is calibrated on "
            "the data manifold. At the sigma^2-weighted effective training noise "
            f"(sigma_rms={sig_rms:.3f}) Delta is ~{np.interp(sig_rms, sig_arr, d_arr):.1f}, "
            "and at sigma=0.1 it is ~"
            f"{np.interp(0.1, sig_arr, d_arr):.1f}. The monotone T(sigma)~sigma^{slope:.2f} is "
            "consistent with the 1/sigma scaling error in anneal_dsm_loss."
        ),
    }

    doc = {
        "experiment": "E2_sigma",
        "meta": {
            "created": now(), "updated": now(), "command": " ".join(sys.argv),
            "ckpt": args.ckpt, "probe": args.probe_e2,
            "seed": args.seed,
            "n_id": int(len(f_id)), "n_calib": int(len(cal_idx)),
            "n_id_eval": int(len(ev_idx)), "n_svhn": int(len(f_sv)),
            "n_c100": int(len(f_100)),
            "noise_injection": "z~ = z + sigma_eval * eps, eps~N(0,I), same eps across sigma (common random numbers); score & trace evaluated at z~",
            "sigma_grid": [float(s) for s in args.sigmas],
            "fisher_identity_note": (
                "E_p_sigma[||s||^2 + trJ]=0 holds for any sigma>0 if s is the exact "
                "score of p_sigma; sigma=0 is singular because features lie on a "
                "low-dimensional manifold. Delta(sigma) therefore tests both the "
                "noise level and the score-field calibration."
            ),
            "client_hashes": hashes,
            "training_noise": train_meta,
        },
        "derived": derived,
        "results": results,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    dump_json(doc, args.out)
    return doc


# --------------------------------------------------------------------------- #
# E3
# --------------------------------------------------------------------------- #
def run_e3(args):
    device = torch.device(args.device)
    set_seed(args.seed)
    t0 = time.time()
    bb, sm, ck, hashes = load_models(args.ckpt, device)
    print(f"loaded {args.ckpt}; identical={hashes['score_models_all_identical']}", flush=True)

    id_ds = make_dataset("cifar10")
    f_id, lg_id, y_id = extract(bb, id_ds, device, args.batch)
    acc = id_accuracy(lg_id, y_id)
    f_sv, lg_sv, _ = extract(bb, make_dataset("svhn"), device, args.batch, args.limit_ood)
    f_100, lg_100, _ = extract(bb, make_dataset("cifar100"), device, args.batch, args.limit_ood)

    stats_id = score_stats(sm, f_id, device, args.probe, args.batch)
    stats_sv = score_stats(sm, f_sv, device, args.probe, args.batch)
    stats_100 = score_stats(sm, f_100, device, args.probe, args.batch)

    cal_idx, ev_idx = id_split(len(f_id), calib=5000, seed=0)
    tr_mean = float(stats_id["tr"][cal_idx].mean())
    sign = 1 if tr_mean < 0 else -1
    T_id = stats_id["sq"] / np.maximum(-sign * stats_id["tr"], EPS_KAPPA)
    T_sv = stats_sv["sq"] / np.maximum(-sign * stats_sv["tr"], EPS_KAPPA)
    T_100 = stats_100["sq"] / np.maximum(-sign * stats_100["tr"], EPS_KAPPA)
    kde = KDE1D(T_id[cal_idx], seed=0)
    a_id = kde.score(T_id)       # global anomaly score, all ID test
    a_sv = kde.score(T_sv)
    a_100 = kde.score(T_100)

    # per-client test partitions (same dirichlet seed/alpha as training)
    targets = np.array(id_ds.targets)
    dist = dirichlet_distribution(args.alpha_partition, 10, 10, 21)
    split = split_by_distribution(targets, dist)
    sizes = {k: int(len(v)) for k, v in split.items()}
    print(f"client sizes {sizes}", flush=True)

    clients = []
    thr = {}
    for k in range(10):
        idx = split[k]
        d_k = stats_id["sq"][idx] + stats_id["tr"][idx]
        a_k = a_id[idx]
        thr[k] = float(np.percentile(a_k, 95))
        clients.append({
            "cid": k,
            "n": int(len(idx)),
            "class_counts": np.bincount(targets[idx], minlength=10).tolist(),
            "delta_mean": float(d_k.mean()),
            "delta_se": float(d_k.std() / np.sqrt(len(idx))),
            "sq_mean": float(stats_id["sq"][idx].mean()),
            "kappa_mean": float((-stats_id["tr"])[idx].mean()),
            "T_median": float(np.median(T_id[idx])),
            "T_q05": float(np.percentile(T_id[idx], 5)),
            "T_q95": float(np.percentile(T_id[idx], 95)),
            "anomaly_mean": float(a_k.mean()),
            "anomaly_q95": thr[k],
            "auroc_svhn": auroc(a_k, a_sv),
            "auroc_cifar100": auroc(a_k, a_100),
            "fpr95_svhn_client_thr": fpr95(a_k, a_sv),
        })

    # threshold transfer matrix: threshold q_j (95th pct of client j) applied to client k
    mat = np.zeros((10, 10))
    for j in range(10):
        q = thr[j]
        for k in range(10):
            mat[j, k] = float(np.mean(a_id[split[k]] > q))
    q_global = float(np.percentile(a_id[cal_idx], 95))
    fpr_global = {k: float(np.mean(a_id[split[k]] > q_global)) for k in range(10)}

    class_delta = {}
    for c in range(10):
        idx = np.where(targets == c)[0]
        class_delta[str(c)] = {
            "n": int(len(idx)),
            "delta_mean": float((stats_id["sq"][idx] + stats_id["tr"][idx]).mean()),
            "T_median": float(np.median(T_id[idx])),
        }

    doc = {
        "experiment": "E3_clients",
        "meta": {
            "created": now(), "updated": now(), "command": " ".join(sys.argv),
            "ckpt": args.ckpt, "probe": args.probe,
            "seed": args.seed,
            "id_acc": acc, "sign_epsilon": sign, "mean_trJ_calib": tr_mean,
            "client_hashes": hashes,
            "local_states_available": bool(not hashes["score_models_all_identical"]),
        },
        "feasibility": {
            "measurable": False,
            "reason": ("ODGServer.fit() overwrites every client with the aggregated global state "
                       "before make_checkpoint() is called (server_foogd.py: lines 90-94). "
                       "All 10 client backbones and score models in the checkpoint are byte-identical."),
            "evidence": {
                "unique_backbone_hashes": len(set(hashes["backbone"])),
                "unique_score_model_hashes": len(set(hashes["score_model"])),
            },
            "minimal_code_change": (
                "In ODGServer.fit(), before the `for client in self.clients:` overwrite loop "
                "(server_foogd.py lines 90-92), store the per-client reports, e.g. "
                "`self.last_local_states = [{'backbone': b, 'score_model': s} for b, s in "
                "zip(client_net_states, client_score_model_states)]` (also keep `active_clients` "
                "ids), and in make_checkpoint() add `'local_clients': self.last_local_states`. "
                "No training change is needed; one round of local states is enough for E3."
            ),
        },
        "surrogate": {
            "definition": (
                "Local states unavailable. This surrogate evaluates the GLOBAL model on each "
                "client's own held-out CIFAR-10 test partition (same Dirichlet(alpha=0.1, "
                "seed=21) split as training/test in FOOGD). It measures data-heterogeneity of "
                "Delta/T, NOT the Delta_k of independently trained local score fields."
            ),
            "alpha_partition": args.alpha_partition,
            "partition_sizes": sizes,
            "clients": clients,
            "delta_across_clients": {
                "mean": float(np.mean([c["delta_mean"] for c in clients])),
                "std": float(np.std([c["delta_mean"] for c in clients])),
                "min": float(np.min([c["delta_mean"] for c in clients])),
                "max": float(np.max([c["delta_mean"] for c in clients])),
            },
            "threshold_transfer": {
                "score": "-log h_global(T), h fit on pooled ID calib",
                "global_threshold_q95": q_global,
                "per_client_thresholds_q95": {str(k): thr[k] for k in range(10)},
                "fpr_at_global_threshold": {str(k): fpr_global[k] for k in range(10)},
                "fpr_matrix_rows_threshold_client_j_cols_eval_client_k": mat.tolist(),
            },
            "class_delta": class_delta,
        },
        "minutes": round((time.time() - t0) / 60, 2),
    }
    dump_json(doc, args.out)
    return doc


# --------------------------------------------------------------------------- #
# E4
# --------------------------------------------------------------------------- #
def run_e4(args):
    t0 = time.time()
    device = torch.device(args.device)
    found = {}
    # explicit overrides: --ckpt ALPHA=PATH (repeatable)
    for spec in (args.ckpt or []):
        a, p = spec.split("=", 1)
        found[float(a)] = p
    for root, dirs, files in os.walk(args.scan_root):
        for fn in files:
            if not fn.startswith("model_") or not fn.endswith(".pt"):
                continue
            m = re.search(r"_([0-9.]+)alpha_", root)
            if not m:
                continue
            alpha = float(m.group(1))
            if alpha == 0.1 and "backup" not in root:
                # alpha=0.1 is supplied explicitly (model_100); do not pick model_20 here
                continue
            if fn != f"model_{args.round}.pt":
                continue
            found.setdefault(alpha, os.path.join(root, fn))
    # fallback only if no explicit alpha=0.1 was given
    if 0.1 not in found and args.alpha01_backup and os.path.exists(args.alpha01_backup):
        found[0.1] = args.alpha01_backup

    results = {}
    for alpha in sorted(found):
        ckpt = found[alpha]
        print(f"=== E4 alpha={alpha}: {ckpt} ===", flush=True)
        set_seed(args.seed)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_id, lg_id, y_id = extract(bb, make_dataset("cifar10"), device, args.batch)
        st = score_stats(sm, f_id, device, args.probe, args.batch)
        delta = st["sq"] + st["tr"]
        mround = re.search(r"model_(\d+)\.pt", os.path.basename(ckpt))
        results[f"{alpha:g}"] = {
            "alpha": alpha,
            "ckpt": ckpt,
            "round": int(mround.group(1)) if mround else None,
            "id_acc": id_accuracy(lg_id, y_id),
            "delta_g_mean": float(delta.mean()),
            "delta_g_se": float(delta.std() / np.sqrt(len(delta))),
            "abs_delta_g": float(abs(delta.mean())),
            "sq_mean": float(st["sq"].mean()),
            "kappa_mean": float((-st["tr"]).mean()),
            "T_median": float(np.median(st["sq"] / np.maximum(-st["tr"], EPS_KAPPA))),
            "n_id": int(len(f_id)),
        }
        print(f"alpha={alpha:g} round={results[f'{alpha:g}']['round']} "
              f"acc={results[f'{alpha:g}']['id_acc']:.4f} "
              f"Delta={results[f'{alpha:g}']['delta_g_mean']:.2f}", flush=True)

    missing = [a for a in args.expect_alphas if f"{a:g}" not in results]
    status = "pending" if missing else "complete"
    if len(results) == 1 and missing:
        status = "partial"
    # monotonicity of |Delta| as alpha decreases: sort alpha descending
    alphas_desc = sorted((r["alpha"] for r in results.values()), reverse=True)
    abs_desc = [abs(results[f"{a:g}"]["abs_delta_g"]) for a in alphas_desc]
    mono = all(abs_desc[i] >= abs_desc[i + 1] for i in range(len(abs_desc) - 1)) if len(abs_desc) > 1 else None
    try:
        from scipy.stats import spearmanr
        rho, pval = spearmanr(alphas_desc, abs_desc)
        spearman = {"rho": float(rho), "p": float(pval)}
    except Exception:
        spearman = None
    doc = {
        "experiment": "E4_alpha",
        "meta": {
            "created": now(), "updated": now(), "command": " ".join(sys.argv),
            "scan_root": args.scan_root, "round": args.round, "probe": args.probe,
            "seed": args.seed,
            "status": status,
            "note": ("alpha=0.1 uses model_100 from the 100-round run; alpha=0.3/0.5/1.0 "
                     "use their 20-round model_20.pt. The alpha trend is therefore confounded "
                     "with training length unless a 20-round alpha=0.1 reference is added."),
        },
        "found_checkpoints": {f"{k:g}": v for k, v in sorted(found.items())},
        "missing_alphas": missing,
        "monotonicity": {
            "criterion": "|Delta_g(alpha)| nondecreasing as alpha decreases, i.e. sorted alpha desc",
            "alphas_desc": alphas_desc,
            "abs_delta_desc": abs_desc,
            "monotone": bool(mono) if mono is not None else None,
            "spearman_alpha_vs_abs_delta": spearman,
        },
        "results": results,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    dump_json(doc, args.out)
    return doc


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--batch", type=int, default=256)
        p.add_argument("--limit-id", type=int, default=None)
        p.add_argument("--limit-ood", type=int, default=None)
        p.add_argument("--seed", type=int, default=0)

    p1 = sub.add_parser("e1")
    common(p1)
    p1.add_argument("--ckpt", action="append", required=True, help="TAG=PATH (repeatable)")
    p1.add_argument("--probe", type=int, default=64)
    p1.add_argument("--boot", type=int, default=300)
    p1.add_argument("--pre-check", action="store_true", default=True)
    p1.add_argument("--append", action="store_true")

    p2 = sub.add_parser("e2")
    common(p2)
    p2.add_argument("--ckpt", required=True)
    p2.add_argument("--probe-e2", type=int, default=32)
    p2.add_argument("--sigmas", type=float, nargs="+",
                    default=[0.0, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1,
                             0.215, 0.359, 0.599, 1.0])

    p3 = sub.add_parser("e3")
    common(p3)
    p3.add_argument("--ckpt", required=True)
    p3.add_argument("--probe", type=int, default=64)
    p3.add_argument("--alpha-partition", type=float, default=0.1)

    p4 = sub.add_parser("e4")
    common(p4)
    p4.add_argument("--ckpt", action="append", help="ALPHA=PATH (repeatable; overrides scan)")
    p4.add_argument("--expect-alphas", type=float, nargs="+", default=[0.3, 0.5, 1.0])
    p4.add_argument("--scan-root", default=os.path.join(REPO, "src", "results"))
    p4.add_argument("--round", type=int, default=20)
    p4.add_argument("--probe", type=int, default=32)
    p4.add_argument("--alpha01-backup",
                    default=os.path.join(REPO, "src", "results",
                                         "cifar10_fourier_aug_0.1alpha_10clients",
                                         "FOOGD_wideresnet_20r_seed0_backup", "model_20.pt"))

    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to CPU", flush=True)
        args.device = "cpu"
    if args.device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"[gpu] free={free/1e9:.2f} GB / total={total/1e9:.2f} GB", flush=True)
        if free < 3e9:
            print("[warn] <3 GB free; falling back to CPU", flush=True)
            args.device = "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(args.seed)

    if args.cmd == "e1":
        run_e1(args)
    elif args.cmd == "e2":
        run_e2(args)
    elif args.cmd == "e3":
        run_e3(args)
    elif args.cmd == "e4":
        run_e4(args)


if __name__ == "__main__":
    main()
