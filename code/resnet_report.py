"""Build results/resnet_generality.md from the assembled JSON."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
d = json.load(open(os.path.join(R, "resnet_generality.json"), encoding="utf-8"))
rep = json.load(open(os.path.join(R, "resnet_representation.json"), encoding="utf-8"))

scores = d["meta"]["scores"]
labels = {s: d["e1"]["resnet"]["svhn"][s]["label"] for s in scores}
tags = ["r0", "r1", "r2"]
wtags = ["w0", "w1", "w2"]


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


L = []
L.append("# ResNet18 generality check: classifier stable, feature geometry not (alpha=0.5, 20r)\n")
L.append("Source: `results/resnet_generality.json` and `results/resnet_representation.json`. "
         "Three ResNet18 runs, alpha=0.5, 20r, paper recipe, redrawn partitions: seed 0/ds21, "
         "seed 1/ds22, seed 2/ds23. WRN reference is the existing three-seed redrawn group "
         "(seed 0/ds21, seed 1/ds22, seed 2/ds23). Inference for all evaluation; no preserved "
         "JSONs modified.\n")

L.append("## 1. Runs and sanity gates\n")
L.append("| model | folder | dataset seed | train avg client acc | clean test acc (ImageNet) | clean test acc (CIFAR norm) |")
L.append("|---|---|---:|---:|---:|---:|")
train_acc = {"r0": 0.8532057459099076, "r1": 0.8441761896983995, "r2": 0.8607956499604229}
for t in tags:
    m = d["models"]["resnet"][t]
    L.append(f"| {t} | {m['folder']} | {m['dataset_seed']} | {train_acc[t]:.4f} | "
             f"{m['clean_acc_imagenet']:.4f} | {m['clean_acc_cifar_norm']:.4f} |")
L.append("")
L.append("- All three runs reached `done.` and saved `model_20.pt`; no NaN; clean test accuracy "
         "0.7716-0.7780, inside the 0.35-0.90 gate.\n")

L.append("### Shape-mismatch record and minimal adaptation\n")
L.append("The first launch failed at the first KSD step with, verbatim:\n")
L.append("```text")
L.append("RuntimeError: The size of tensor a (128) must match the size of tensor b (512) at non-singleton dimension 2")
L.append("```")
L.append("")
L.append("Cause: `MLPScore` hardcoded a 128-d input and a 128-d output, while ResNet18's penultimate "
         "layer and KSD state are 512-d. Minimal adaptations, no change to KSD/training loss/backbone/data:\n")
L.append("- `src/models/score.py`: `MLPScore(in_dim=128)` -> `MLPScore(in_dim)`; first and last "
         "`nn.Linear` use `in_dim` (first 512->1024, last 1024->512 on ResNet; WRN stays 128->1024->128).")
L.append("- `main.py`: `feat_dim = backbone.fc.in_features`; every `MLPScore()` -> "
         "`MLPScore(in_dim=feat_dim)`.")
L.append("- `eval_fisher.py` / `diag_acc.py`: infer ResNet18 from checkpoint keys starting with "
         "`layer1.`; load `MLPScore(in_dim=bb.fc.in_features)`. WRN loading was re-tested and is unchanged.")
L.append("- The score model therefore has the same hidden width (1024) but 512-d input/output on "
         "ResNet and 128-d on WRN; this is a necessary architecture adaptation, not a like-for-like "
         "score-head comparison.\n")

L.append("## 2. E1: AUROC and FPR95\n")
for ood, name in [("svhn", "SVHN (far-OOD)"), ("cifar100", "CIFAR-100 (near-OOD)")]:
    L.append(f"### {name}\n")
    L.append("| score | cat | AUROC s0 / s1 / s2 | AUROC mean +/- std | FPR95 mean +/- std |")
    L.append("|---|---|---|---:|---:|")
    for s in scores:
        x = d["e1"]["resnet"][ood][s]
        vals = " / ".join(f3(v) for v in x["auroc_values"])
        L.append(f"| {labels[s]} | {x['category']} | {vals} | {f3(x['auroc_mean'])} +/- {f3(x['auroc_std'])} | "
                 f"{f3(x['fpr95_mean'])} +/- {f3(x['fpr95_std'])} |")
    L.append("")

L.append("## 3. Sigma table (3 seeds) and the 2x2 mechanism test\n")
L.append("| score | cat | SVHN AUROC mean | SVHN sigma | C100 AUROC mean | C100 sigma |")
L.append("|---|---|---:|---:|---:|---:|")
for s in scores:
    a = d["e1"]["resnet"]["svhn"][s]
    b = d["e1"]["resnet"]["cifar100"][s]
    L.append(f"| {labels[s]} | {a['category']} | {f3(a['auroc_mean'])} | {f3(a['auroc_std'])} | "
             f"{f3(b['auroc_mean'])} | {f3(b['auroc_std'])} |")
L.append("")
L.append("**2x2 category maxima, ResNet next to WRN:**\n")
L.append("| backbone | far SVHN geometry max sigma | far SVHN logit max sigma | far ratio | near C100 geometry max sigma | near C100 logit max sigma | near ratio |")
L.append("|---|---:|---:|---:|---:|---:|---:|")
for b, name in [("wrn", "WRN-40-2"), ("resnet", "ResNet18")]:
    x = d["category_2x2"][b]
    L.append(f"| {name} | {f3(x['svhn']['geometry']['max'])} | {f3(x['svhn']['logit']['max'])} | "
             f"{x['svhn']['ratio_geom_logit']:.1f}x | {f3(x['cifar100']['geometry']['max'])} | "
             f"{f3(x['cifar100']['logit']['max'])} | {x['cifar100']['ratio_geom_logit']:.1f}x |")
L.append("")
L.append("- ResNet geometry max sigma is **0.093 on SVHN** and **0.032 on C100**; logit max sigma is "
         "**0.008** and **0.013**. Geometry is 12.2x logit on far-OOD and 2.5x on near-OOD.")
L.append("- The same ratios on WRN are 11.7x and 2.5x. The absolute ResNet geometry sigma is lower "
         "(0.093 vs 0.169 on SVHN), but the geometry/logit separation replicates almost exactly.")
L.append("- Geometry is also far-OOD specific on ResNet: 0.093 (SVHN) vs 0.032 (C100), a 2.9x gap.\n")

L.append("## 4. Representation analysis (same 1000 ID + 1000 SVHN)\n")
L.append("### 4.1 Representation scores and sigma\n")
L.append("| score | ResNet per-seed oriented AUROC | ResNet mean +/- sigma | WRN mean +/- sigma |")
L.append("|---|---|---:|---:|")
for s in ["feat_norm", "mahal_global", "mahal_class_min", "mahal_class_pred"]:
    rr = d["representation"]["resnet"]["sigma"][s]
    ww = d["representation"]["wrn"]["sigma"][s]
    vals = " / ".join(f3(v) for v in rr["values"])
    L.append(f"| {s} | {vals} | {f3(rr['mean'])} +/- {f3(rr['std'])} | "
             f"{f3(ww['mean'])} +/- {f3(ww['std'])} |")
L.append("")
L.append("- ResNet `feat_norm` sigma 0.073; Mahalanobis global/class-min/class-pred 0.147/0.143/0.144. "
         "WRN `feat_norm` 0.145; Mahalanobis 0.126/0.103/0.107. The geometry instability persists on "
         "ResNet, with Mahalanobis at least as unstable as WRN.")
L.append("- All ResNet `feat_norm` values are below 0.5 (higher norm = ID); Mahalanobis is higher = OOD. "
         "No direction flips.\n")

L.append("### 4.2 Linear CKA and prediction agreement\n")
L.append("CKA matrix (pooled 2k):\n")
L.append("| | r0 | r1 | r2 |")
L.append("|---|---:|---:|---:|")
for t, row in zip(tags, rep["cka"]["matrices"]["pooled"]):
    L.append(f"| {t} | " + " | ".join(f3(v) for v in row) + " |")
L.append("")
L.append("| view | ResNet | WRN |")
L.append("|---|---:|---:|")
for k, name in [("pooled", "pooled 2k"), ("id", "ID only"), ("ood", "OOD only")]:
    L.append(f"| CKA {name} | {f3(d['representation']['resnet']['cka'][k]['mean'])} | "
             f"{f3(d['representation']['wrn']['cka'][k]['mean'])} |")
L.append(f"| Top-1 agreement (10k) | {f3(d['representation']['resnet']['agreement']['full10k']['mean'])} | "
         f"{f3(d['representation']['wrn']['agreement']['full10k']['mean'])} |")
L.append("")
L.append("- ResNet CKA: pooled 0.751, ID 0.784, OOD 0.798. WRN: pooled 0.732, ID 0.889, OOD 0.636.")
L.append("- **The WRN signature CKA(ID) >> CKA(OOD) does not replicate.** ResNet CKA(ID) is slightly "
         "below CKA(OOD) (0.784 vs 0.798); WRN has a +0.253 ID-OOD gap, ResNet -0.014.")
L.append("- Prediction agreement is lower on ResNet (0.818, range 0.809-0.826) than WRN (0.891, "
         "0.870-0.917). ResNet seeds differ more broadly, not only on OOD features.\n")

L.append("### 4.3 Feature statistics\n")
L.append("| seed | mean feature norm | within-class scatter | between-class scatter | Fisher ratio |")
L.append("|---|---:|---:|---:|---:|")
for t in tags:
    fs = d["representation"]["resnet"]["feature_stats"][t]
    L.append(f"| {t} | {fs['mean_norm']:.3f} | {fs['within_scatter']:.2f} | "
             f"{fs['between_scatter']:.2f} | {fs['fisher_ratio']:.3f} |")
L.append("")
L.append("- ResNet mean norm 9.59-12.73, within-class scatter 55.0-92.3, Fisher ratio 0.381-0.454. "
         "WRN: mean norm 7.94-8.48, within 24.4-28.5, Fisher 0.920-1.027. ResNet features have a much "
         "larger scale and within-class spread and lower Fisher ratio, yet still classify at 0.772-0.778. "
         "The absolute geometry is backbone-dependent; the seed instability is not.\n")

L.append("## 5. Decisive comparison and verdict\n")
L.append("| test | WRN | ResNet18 | replicates? |")
L.append("|---|---:|---:|---|")
L.append(f"| SVHN geometry sigma (max) | 0.169 | 0.093 | yes (direction and ~12x ratio) |")
L.append(f"| SVHN logit sigma (max) | 0.014 | 0.008 | yes (stable) |")
L.append(f"| C100 geometry sigma (max) | 0.026 | 0.032 | yes (small, geometry > logit) |")
L.append(f"| C100 logit sigma (max) | 0.011 | 0.013 | yes (stable) |")
L.append(f"| CKA ID | 0.889 | 0.784 | direction not replicated |")
L.append(f"| CKA OOD | 0.636 | 0.798 | direction not replicated |")
L.append(f"| CKA ID - OOD | +0.253 | -0.014 | **no** |")
L.append(f"| Top-1 agreement | 0.891 | 0.818 | lower on ResNet |")
L.append("")
L.append("**Verdict: the core mechanism replicates, but the specific CKA signature is WRN-specific.** "
         "On ResNet18, geometry-score sigma is 12.2x logit sigma on far-OOD SVHN and 2.5x on near-OOD "
         "C100; logit scores (Energy/MSP) are stable to 0.003-0.013. That is the same qualitative "
         "geometry-vs-logit separation as WRN, with almost identical ratios. The far-OOD > near-OOD "
         "instability pattern also replicates (0.093 vs 0.032).\n")
L.append("However, the claim that representation drift is specifically OOD-like, measured by "
         "CKA(ID) >> CKA(OOD), does **not** replicate: ResNet CKA is 0.784 ID and 0.798 OOD, while WRN "
         "is 0.889 ID and 0.636 OOD. ResNet seeds differ more broadly (agreement 0.818 vs 0.891, clean "
         "acc 0.777 vs 0.846), so the drift is not localized to OOD features in the same way. The "
         "backbone-general statement is: **classifier/logit OOD scores are reproducible; feature-geometry "
         "OOD scores are not; the ID-vs-OOD CKA localization is architecture-dependent.**\n")

L.append("## Caveats\n")
L.append("- n=3 per backbone; seed 0 shared with the WRN reference. Std df=2; descriptive.")
L.append("- ResNet18 is weaker than WRN-40-2 (clean 0.772-0.778 vs 0.844-0.846); the comparison is not "
         "accuracy-matched.")
L.append("- The ResNet score model required 512-d input/output adaptation; hidden width is unchanged, "
         "but the score head is not byte-identical to WRN.")
L.append("- Fixed 1000 ID (100/class) + 1000 SVHN for representation analysis; E1 uses the full test sets.")
L.append("- alpha=0.5, 20r, one dataset pair; generalization to other alpha/rounds is unknown.")
L.append("- No training beyond the three approved ResNet runs; no preserved JSONs modified.\n")

L.append("## Files\n")
L.append("- `results/resnet_generality.md`")
L.append("- `results/resnet_generality.json`")
L.append("- `results/resnet_representation.json`")
L.append("- `results/E1_resnet_s{0,1,2}_a0.5_20r.json`")
L.append("- `results/diag_resnet_seed{0,1,2}.json`")
L.append("- `resnet_analysis.py`, `resnet_generality.py`, `resnet_report.py`")
L.append("- Logs: `paper2_resnet_seed{0,1,2}.log|err`")
L.append("- `RETROSPECTIVE_E1.md` Section 29; `RUN_LOG.md` updated.")

open(os.path.join(R, "resnet_generality.md"), "w", encoding="utf-8").write("\n".join(L))
print("wrote resnet_generality.md", len("\n".join(L)), "chars")
