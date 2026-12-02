# Clean-accuracy round curve - 100r alpha=0.5 (paper recipe)

Source: `results/round_curve_a0.5_100r.json`. Checkpoints from `src/results/cifar10_fourier_aug_0.5alpha_10clients/FOOGD_wideresnet/model_10..100.pt`. Inference only; CIFAR and ImageNet norms; train-5k is ImageNet norm.

| round | clean test acc (ImageNet) | clean test acc (CIFAR) | clean train-5k (ImageNet) |
|---:|---:|---:|---:|
| 10 | 0.7874 | 0.7852 | 0.8126 |
| 20 | 0.8450 | 0.8370 | 0.8810 |
| 30 | 0.8552 | 0.8483 | 0.8950 |
| 40 | 0.8573 | 0.8520 | 0.9002 |
| 50 | 0.8695 | 0.8633 | 0.9110 |
| 60 | 0.8615 | 0.8565 | 0.9064 |
| 70 | 0.8708 | 0.8661 | 0.9076 |
| 80 | 0.8778 | 0.8755 | 0.9214 |
| 90 | 0.8700 | 0.8662 | 0.9142 |
| 100 | 0.8676 | 0.8637 | 0.9148 |

## Gains and plateau

| interval | gain (ImageNet points) |
|---|---:|
| 10->20 | +5.76 |
| 20->30 | +1.02 |
| 30->40 | +0.21 |
| 40->50 | +1.22 |
| 50->60 | -0.80 |
| 60->70 | +0.93 |
| 70->80 | +0.70 |
| 80->90 | -0.78 |
| 90->100 | -0.24 |

- First 3 consecutive gains <1 point: starts at round **50**.
- Best round: **80** (0.8778); round 100 is 0.8676, round 50 is 0.8695.
- 100r minus 20r (same run): **+2.26 points**; 100r minus 50r: **-0.19 points**.
- The standalone 20r paper-recipe alpha=0.5 model is 0.8464 ImageNet / 0.8416 CIFAR (`alpha_sweep_a0.5.json`); 100r is ~+2.1 points over that.

**Verdict:** the curve mostly saturates by round 30-50; after ~50 it oscillates within ~1 point. 100r is only modestly better than 20r (+2.1 points) and no better than 50r. For alpha=0.5, 100r is not materially necessary for accuracy; the 20r model is already healthy.
