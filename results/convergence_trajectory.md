# Training-budget trajectory: does OOD instability shrink with more rounds?

Source: `results/convergence_trajectory.json`, built from E1 at every 10-round checkpoint. Three WRN-40-2 alpha=0.5 trajectories: seed 0 (100r, ds21), seed 3 (60r, ds24), seed 4 (60r, ds25). E1 uses the full test sets (ID 10k, SVHN 26k, C100 10k), probe=64. The 20r sigma reference is the original three-seed WRN alpha=0.5 group (norm 0.164, Energy 0.014).

## 1. Trajectory table (SVHN)

| round | s0 acc | s0 norm | s0 Energy | s3 acc | s3 norm | s3 Energy | s4 acc | s4 norm | s4 Energy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.787 | 0.929 | 0.896 | 0.797 | 0.812 | 0.902 | 0.818 | 0.732 | 0.872 |
| 20 | 0.845 | 0.897 | 0.894 | 0.841 | 0.866 | 0.936 | 0.845 | 0.750 | 0.926 |
| 30 | 0.855 | 0.897 | 0.923 | 0.856 | 0.880 | 0.940 | 0.872 | 0.637 | 0.940 |
| 40 | 0.857 | 0.760 | 0.924 | 0.868 | 0.933 | 0.960 | 0.874 | 0.759 | 0.927 |
| 50 | 0.869 | 0.793 | 0.924 | 0.874 | 0.869 | 0.976 | 0.884 | 0.892 | 0.941 |
| 60 | 0.862 | 0.760 | 0.917 | 0.877 | 0.909 | 0.960 | 0.885 | 0.958 | 0.962 |
| 70 | 0.871 | 0.838 | 0.935 | - | - | - | - | - | - |
| 80 | 0.878 | 0.939 | 0.945 | - | - | - | - | - | - |
| 90 | 0.870 | 0.921 | 0.940 | - | - | - | - | - | - |
| 100 | 0.868 | 0.886 | 0.919 | - | - | - | - | - | - |

- Clean accuracy rises steeply from 10 to 20 rounds, then mostly plateaus. For seeds 3/4 the remaining gain after 40r is <=1.2 points; seed0 gains ~0.6 points from 60r to 100r with oscillation.

## 2. Seed gap at 20 vs 60

`new2` is the matched seed3/seed4 gap (s3 minus s4); `all3` is max-min across seed0/seed3/seed4. Negative new2 values mean seed4 is higher.

| round | norm gap new2 | Energy gap new2 | norm spread all3 | Energy spread all3 |
|---:|---:|---:|---:|---:|
| 10 | +0.080 | +0.030 | 0.197 | 0.030 |
| 20 | +0.116 | +0.010 | 0.147 | 0.041 |
| 30 | +0.242 | +0.000 | 0.260 | 0.017 |
| 40 | +0.174 | +0.033 | 0.174 | 0.035 |
| 50 | -0.023 | +0.035 | 0.099 | 0.052 |
| 60 | -0.049 | -0.002 | 0.198 | 0.045 |

**The norm gap does not converge monotonically.** For the matched new pair it is **0.116** at 20r, rises to **0.242** at 30r and **0.174** at 40r, then falls to **0.049** at 60r with a sign flip. The all-three spread is 0.147 at 20r and 0.198 at 60r: it is **larger** at 60r. Seed0 at 60r is 0.760, far below seed3/seed4 (0.909/0.958), so adding the third trajectory exposes a persistent outlier.

### All five scores at 20r and 60r (new seeds)

| OOD | score | s3 r20 | s4 r20 | gap r20 | s3 r60 | s4 r60 | gap r60 |
|---|---|---:|---:|---:|---:|---:|---:|
| svhn | sm_norm | 0.866 | 0.750 | +0.116 | 0.909 | 0.958 | -0.049 |
| svhn | ratio_T | 0.811 | 0.736 | +0.075 | 0.910 | 0.937 | -0.027 |
| svhn | zsum_kappa | 0.841 | 0.675 | +0.166 | 0.866 | 0.955 | -0.089 |
| svhn | energy | 0.936 | 0.926 | +0.010 | 0.960 | 0.962 | -0.002 |
| svhn | msp | 0.916 | 0.919 | -0.004 | 0.955 | 0.955 | +0.000 |
| cifar100 | sm_norm | 0.683 | 0.717 | -0.033 | 0.688 | 0.729 | -0.041 |
| cifar100 | ratio_T | 0.609 | 0.635 | -0.026 | 0.644 | 0.667 | -0.023 |
| cifar100 | zsum_kappa | 0.703 | 0.740 | -0.037 | 0.704 | 0.738 | -0.034 |
| cifar100 | energy | 0.825 | 0.818 | +0.007 | 0.851 | 0.848 | +0.003 |
| cifar100 | msp | 0.821 | 0.811 | +0.010 | 0.852 | 0.843 | +0.009 |

- Energy and MSP remain high and tightly grouped at both budgets. The geometry scores (norm, T, z-sum-kappa) remain spread out; the norm gap even changes sign. C100 geometry gaps are smaller than SVHN but do not vanish.

## 3. Comparison to the 20r 3-seed sigma

| metric | 20r sigma | new2 gap at 20r | new2 gap at 60r | 60r/20r sigma | all3 spread at 60r |
|---|---:|---:|---:|---:|---:|
| SVHN norm | 0.164 | 0.116 | 0.049 | 0.30x | 0.198 |
| SVHN Energy | 0.014 | 0.010 | 0.002 | 0.11x | 0.045 |

- The matched **new2** norm gap is 0.116 at 20r (0.71x the 20r sigma) and 0.049 at 60r (0.30x); Energy is 0.010 at 20r (0.69x) and 0.002 at 60r (0.11x). Taken alone, that pair looks closer at 60r.
- But the **all3** norm spread at 60r is 0.198, larger than the 0.164 20r sigma, and the all3 Energy spread is 0.045 (0.014 reference). The 60r apparent narrowing is not robust to the third trajectory.

## 4. Clean-accuracy plateau

| interval | seed0 100r | seed3 60r | seed4 60r |
|---|---:|---:|---:|
| 10->20 | +0.058 | +0.044 | +0.027 |
| 20->30 | +0.010 | +0.014 | +0.027 |
| 30->40 | +0.002 | +0.013 | +0.002 |
| 40->50 | +0.012 | +0.006 | +0.010 |
| 50->60 | -0.008 | +0.002 | +0.001 |
| 40->60 | +0.004 | +0.008 | +0.011 |
| 60->100 | +0.006 | - | - |

- The large gains are in 10->20r (+2.7 to +5.8 points). After 30-40r the gains are <=1.2 points over 20 rounds and are non-monotonic. Accuracy is effectively plateaued by round 30-40, so the norm instability is not an under-training artifact.

## 5. Verdict

**The figure supports 'not an under-training artifact', with a caveat.** Clean accuracy plateaus by 30-40r, while the SVHN norm AUROC seed gap remains large and non-monotonic: 0.116 at 20r for the matched new pair, 0.243 at 30r, 0.174 at 40r, and 0.049 at 60r (sign flip). Across all three trajectories the 60r spread is 0.198, larger than the 0.164 20r sigma. The matched pair looks closer at 60r, but the third trajectory (seed0 at 60r: 0.760 vs 0.909/0.958) remains far away, and seed0 at 100r is still only 0.886. Energy is stable throughout (0.89-0.98; new2 gap <=0.035).

**One-line verdict:** more rounds improve clean accuracy but do **not** robustly remove the feature-norm OOD instability; Energy was already stable. This is not an under-training artifact.

## Figure

- `results/fig_training_budget.png`: 2x2, x=10..100 rounds, 300 dpi. (a) clean acc; (b) SVHN norm AUROC; (c) SVHN Energy AUROC; (d) seed spread (new2 solid, all3 dashed) with 20r sigma reference bands. The 20r region is shaded.

## Caveats

- Seed0 is a 100r run; seeds 3/4 are 60r runs. Early-round checkpoints are comparable, but seed0's schedule continues to 100r.
- The 20r sigma reference comes from the original three-seed 20r group, not from these three trajectories; the comparison is a scale reference, not a formal test.
- E1 uses full test sets and probe=64; AUROC is raw (not direction-corrected).
- n=2 new seeds for the matched gap; the all3 spread includes one 100r trajectory.
- No training beyond the two approved 60r runs; no preserved JSONs modified.

## Files

- `results/convergence_trajectory.md`
- `results/convergence_trajectory.json`
- `results/fig_training_budget.png`
- `results/traj_e1/E1_s0_100r_r*.json`, `E1_s3_r*.json`, `E1_s4_r*.json`
- Logs `paper2_traj_seed3.log|err`, `paper2_traj_seed4.log|err`
- `RETROSPECTIVE_E1.md` Section 30; `RUN_LOG.md` updated.