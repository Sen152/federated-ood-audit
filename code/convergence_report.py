"""Write results/convergence_trajectory.md from the trajectory JSON."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
d = json.load(open(os.path.join(R, "convergence_trajectory.json"), encoding="utf-8"))
t = d["trajectories"]
g = d["gaps"]
sig_norm = d["meta"]["sigma_20r_reference"]["svhn_norm"]
sig_energy = d["meta"]["sigma_20r_reference"]["svhn_energy"]


def f3(x):
    return f"{x:.3f}"


def s3(x):
    return f"{x:+.3f}"


L = []
L.append("# Training-budget trajectory: does OOD instability shrink with more rounds?\n")
L.append("Source: `results/convergence_trajectory.json`, built from E1 at every 10-round checkpoint. "
         "Three WRN-40-2 alpha=0.5 trajectories: seed 0 (100r, ds21), seed 3 (60r, ds24), "
         "seed 4 (60r, ds25). E1 uses the full test sets (ID 10k, SVHN 26k, C100 10k), probe=64. "
         "The 20r sigma reference is the original three-seed WRN alpha=0.5 group "
         "(norm 0.164, Energy 0.014).\n")

L.append("## 1. Trajectory table (SVHN)\n")
L.append("| round | s0 acc | s0 norm | s0 Energy | s3 acc | s3 norm | s3 Energy | s4 acc | s4 norm | s4 Energy |")
L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
    cells = []
    for key in ["seed0_100r", "seed3_60r", "seed4_60r"]:
        if str(r) in t[key]:
            x = t[key][str(r)]
            cells += [f3(x["id_acc"]), f3(x["svhn"]["sm_norm"]), f3(x["svhn"]["energy"])]
        else:
            cells += ["-", "-", "-"]
    L.append(f"| {r} | " + " | ".join(cells) + " |")
L.append("")
L.append("- Clean accuracy rises steeply from 10 to 20 rounds, then mostly plateaus. "
         "For seeds 3/4 the remaining gain after 40r is <=1.2 points; seed0 gains ~0.6 points "
         "from 60r to 100r with oscillation.\n")

L.append("## 2. Seed gap at 20 vs 60\n")
L.append("`new2` is the matched seed3/seed4 gap (s3 minus s4); `all3` is max-min across "
         "seed0/seed3/seed4. Negative new2 values mean seed4 is higher.\n")
L.append("| round | norm gap new2 | Energy gap new2 | norm spread all3 | Energy spread all3 |")
L.append("|---:|---:|---:|---:|---:|")
for r in [10, 20, 30, 40, 50, 60]:
    L.append(f"| {r} | {s3(g[str(r)]['new2']['svhn_norm'])} | "
             f"{s3(g[str(r)]['new2']['svhn_energy'])} | "
             f"{f3(g[str(r)]['all3_spread']['svhn_norm'])} | "
             f"{f3(g[str(r)]['all3_spread']['svhn_energy'])} |")
L.append("")
L.append("**The norm gap does not converge monotonically.** For the matched new pair it is "
         f"**{abs(g['20']['new2']['svhn_norm']):.3f}** at 20r, rises to "
         f"**{abs(g['30']['new2']['svhn_norm']):.3f}** at 30r and "
         f"**{abs(g['40']['new2']['svhn_norm']):.3f}** at 40r, then falls to "
         f"**{abs(g['60']['new2']['svhn_norm']):.3f}** at 60r with a sign flip. "
         "The all-three spread is "
         f"{g['20']['all3_spread']['svhn_norm']:.3f} at 20r and "
         f"{g['60']['all3_spread']['svhn_norm']:.3f} at 60r: it is **larger** at 60r. "
         "Seed0 at 60r is 0.760, far below seed3/seed4 (0.909/0.958), so adding the third "
         "trajectory exposes a persistent outlier.\n")

L.append("### All five scores at 20r and 60r (new seeds)\n")
L.append("| OOD | score | s3 r20 | s4 r20 | gap r20 | s3 r60 | s4 r60 | gap r60 |")
L.append("|---|---|---:|---:|---:|---:|---:|---:|")
for ood in ["svhn", "cifar100"]:
    for sc in ["sm_norm", "ratio_T", "zsum_kappa", "energy", "msp"]:
        a20 = t["seed3_60r"]["20"][ood][sc]
        b20 = t["seed4_60r"]["20"][ood][sc]
        a60 = t["seed3_60r"]["60"][ood][sc]
        b60 = t["seed4_60r"]["60"][ood][sc]
        L.append(f"| {ood} | {sc} | {f3(a20)} | {f3(b20)} | {s3(a20 - b20)} | "
                 f"{f3(a60)} | {f3(b60)} | {s3(a60 - b60)} |")
L.append("")
L.append("- Energy and MSP remain high and tightly grouped at both budgets. The geometry "
         "scores (norm, T, z-sum-kappa) remain spread out; the norm gap even changes sign. "
         "C100 geometry gaps are smaller than SVHN but do not vanish.\n")

L.append("## 3. Comparison to the 20r 3-seed sigma\n")
L.append(f"| metric | 20r sigma | new2 gap at 20r | new2 gap at 60r | 60r/20r sigma | all3 spread at 60r |")
L.append("|---|---:|---:|---:|---:|---:|")
L.append(f"| SVHN norm | {sig_norm:.3f} | {abs(g['20']['new2']['svhn_norm']):.3f} | "
         f"{abs(g['60']['new2']['svhn_norm']):.3f} | "
         f"{abs(g['60']['new2']['svhn_norm'])/sig_norm:.2f}x | "
         f"{g['60']['all3_spread']['svhn_norm']:.3f} |")
L.append(f"| SVHN Energy | {sig_energy:.3f} | {abs(g['20']['new2']['svhn_energy']):.3f} | "
         f"{abs(g['60']['new2']['svhn_energy']):.3f} | "
         f"{abs(g['60']['new2']['svhn_energy'])/sig_energy:.2f}x | "
         f"{g['60']['all3_spread']['svhn_energy']:.3f} |")
L.append("")
L.append("- The matched **new2** norm gap is 0.116 at 20r (0.71x the 20r sigma) and 0.049 at 60r "
         "(0.30x); Energy is 0.010 at 20r (0.69x) and 0.002 at 60r (0.11x). "
         "Taken alone, that pair looks closer at 60r.")
L.append("- But the **all3** norm spread at 60r is 0.198, larger than the 0.164 20r sigma, and "
         "the all3 Energy spread is 0.045 (0.014 reference). The 60r apparent narrowing is not "
         "robust to the third trajectory.\n")

L.append("## 4. Clean-accuracy plateau\n")
L.append("| interval | seed0 100r | seed3 60r | seed4 60r |")
L.append("|---|---:|---:|---:|")
for interval in ["10->20", "20->30", "30->40", "40->50", "50->60", "40->60"]:
    a, b = interval.split("->")
    cells = []
    for key in ["seed0_100r", "seed3_60r", "seed4_60r"]:
        if a in t[key] and b in t[key]:
            cells.append(f"{t[key][b]['id_acc'] - t[key][a]['id_acc']:+.3f}")
        else:
            cells.append("-")
    L.append(f"| {interval} | " + " | ".join(cells) + " |")
L.append(f"| 60->100 | {t['seed0_100r']['100']['id_acc'] - t['seed0_100r']['60']['id_acc']:+.3f} | - | - |")
L.append("")
L.append("- The large gains are in 10->20r (+2.7 to +5.8 points). After 30-40r the gains are "
         "<=1.2 points over 20 rounds and are non-monotonic. Accuracy is effectively plateaued "
         "by round 30-40, so the norm instability is not an under-training artifact.\n")

L.append("## 5. Verdict\n")
L.append("**The figure supports 'not an under-training artifact', with a caveat.** Clean accuracy "
         "plateaus by 30-40r, while the SVHN norm AUROC seed gap remains large and non-monotonic: "
         "0.116 at 20r for the matched new pair, 0.243 at 30r, 0.174 at 40r, and 0.049 at 60r "
         "(sign flip). Across all three trajectories the 60r spread is 0.198, larger than the "
         "0.164 20r sigma. The matched pair looks closer at 60r, but the third trajectory "
         "(seed0 at 60r: 0.760 vs 0.909/0.958) remains far away, and seed0 at 100r is still only "
         "0.886. Energy is stable throughout (0.89-0.98; new2 gap <=0.035).\n")
L.append("**One-line verdict:** more rounds improve clean accuracy but do **not** robustly remove "
         "the feature-norm OOD instability; Energy was already stable. This is not an "
         "under-training artifact.\n")

L.append("## Figure\n")
L.append("- `results/fig_training_budget.png`: 2x2, x=10..100 rounds, 300 dpi. "
         "(a) clean acc; (b) SVHN norm AUROC; (c) SVHN Energy AUROC; (d) seed spread "
         "(new2 solid, all3 dashed) with 20r sigma reference bands. The 20r region is shaded.\n")

L.append("## Caveats\n")
L.append("- Seed0 is a 100r run; seeds 3/4 are 60r runs. Early-round checkpoints are comparable, "
         "but seed0's schedule continues to 100r.")
L.append("- The 20r sigma reference comes from the original three-seed 20r group, not from these "
         "three trajectories; the comparison is a scale reference, not a formal test.")
L.append("- E1 uses full test sets and probe=64; AUROC is raw (not direction-corrected).")
L.append("- n=2 new seeds for the matched gap; the all3 spread includes one 100r trajectory.")
L.append("- No training beyond the two approved 60r runs; no preserved JSONs modified.\n")

L.append("## Files\n")
L.append("- `results/convergence_trajectory.md`")
L.append("- `results/convergence_trajectory.json`")
L.append("- `results/fig_training_budget.png`")
L.append("- `results/traj_e1/E1_s0_100r_r*.json`, `E1_s3_r*.json`, `E1_s4_r*.json`")
L.append("- Logs `paper2_traj_seed3.log|err`, `paper2_traj_seed4.log|err`")
L.append("- `RETROSPECTIVE_E1.md` Section 30; `RUN_LOG.md` updated.")

open(os.path.join(R, "convergence_trajectory.md"), "w", encoding="utf-8").write("\n".join(L))
print("wrote convergence_trajectory.md", len("\n".join(L)), "chars")
