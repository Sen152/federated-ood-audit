from pathlib import Path

p = Path("PAPER2_PLAN.md")
s = p.read_text(encoding="utf-8")
lines = s.splitlines()
out = []
changed = []

new138 = (
    "The 14 items of Section 8 of this plan, led by the training-budget question "
    "(now answered by the 60r trajectory). Structure: training budget -> statistical "
    "precision -> mechanism generality -> benchmark breadth -> estimator details."
)
new272 = (
    "| 1 | **\"20 rounds is under-trained; the variance is a short-budget artifact.\"** | "
    "The objection is still worth answering, and ResNet is weaker than WRN (0.772-0.778 vs "
    "0.844-0.846), so budget and backbone are partly confounded. | The 60r trajectory answers it: "
    "clean accuracy plateaus by 30-40r (10->20r gains +2.7 to +5.8 points; after 40r <=1.2 points "
    "over 20 rounds). Across three trajectories, SVHN norm spread is 0.147 at 20r and **0.198 at "
    "60r**, larger than the 20r 3-seed sigma=0.164. The matched new-seed gap is 0.116 at 20r -> "
    "0.242 at 30r -> 0.049 at 60r with a sign flip; Energy gap is <=0.045 throughout (new2 <=0.035) "
    "`(source: results/convergence_trajectory.md)`. The instability is therefore not an "
    "under-training artifact; no 100r run is needed. | **No - answered by the 60r trajectory.** |"
)
new296 = (
    "| 2 | **Training-budget check**: 2 new 60r seeds plus the existing seed0 100r trajectory; "
    "evaluate every 10r | done (2 x ~5.5 h) | Answered the top threat without a 100r run: accuracy "
    "plateaus 30-40r; SVHN norm spread 0.198 at 60r vs 0.164 sigma at 20r; new2 gap 0.116 -> "
    "0.242 -> 0.049; Energy gap <=0.045 | **DONE** `results/convergence_trajectory.md` |"
)
new302 = (
    "| 8 | **Accuracy-matched ResNet control** (longer schedule or stronger recipe to ~0.845) | "
    "~1-2 days | Separates the backbone effect from the convergence effect; the cleanest remaining "
    "control after the 60r trajectory. | Nice-to-have (high value) |"
)

for l in lines:
    if l.startswith("The 14 items of Section 8"):
        out.append(new138)
        changed.append("138")
    elif l.startswith("| 1 | **") and "20 rounds is under-trained" in l:
        out.append(new272)
        changed.append("272")
    elif l.startswith("| 2 | **100r decision**"):
        out.append(new296)
        changed.append("296")
    elif l.startswith("| 8 | **Accuracy-matched ResNet control**"):
        out.append(new302)
        changed.append("302")
    else:
        out.append(l)

p.write_text("\n".join(out) + "\n", encoding="utf-8")
print("changed", changed)
