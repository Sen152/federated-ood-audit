# Alpha grid with the paper recipe (20 rounds, 1 seed)

Source: `results/alpha_grid_20r_with_0.3_0.2.json`; alpha=0.3/0.2 newly run, 5.0/1.0/0.5/0.1 from the earlier sweep. Fourier+SAG, 5 local epochs, lr=0.1, momentum=0.9, wd=5e-4, 10 clients, 20 rounds, seed 0.

| alpha | clean test acc (ImageNet) | clean test acc (CIFAR) | clean train-5k | training avg (train-mode) | runtime | healthy >=0.60 |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.8641 | 0.8594 | 0.9018 | 0.8203 | 113.8 min | True |
| 1 | 0.8582 | 0.8537 | 0.8962 | 0.8435 | 111.7 min | True |
| 0.5 | 0.8464 | 0.8416 | 0.8808 | 0.8488 | 110.9 min | True |
| 0.3 | 0.8217 | 0.8185 | 0.8482 | 0.8766 | 112.4 min | True |
| 0.2 | 0.7104 | 0.7063 | 0.7410 | 0.8884 | 112.6 min | True |
| 0.1 | 0.3844 | 0.3749 | 0.3936 | 0.8802 | 114.2 min | False |

## Successive changes (ImageNet)

| interval | acc change (points) |
|---|---:|
| 5->1 | -0.59 |
| 1->0.5 | -1.18 |
| 0.5->0.3 | -2.47 |
| 0.3->0.2 | -11.13 |
| 0.2->0.1 | -32.60 |

**Verdict:** 5.0/1.0/0.5/0.3/0.2 all pass 0.60; 0.1 fails (0.3844). The decline is gradual down to alpha=0.2 (0.8641 -> 0.8582 -> 0.8464 -> 0.8217 -> 0.7104) and then sharp at alpha=0.1. The accuracy cliff is between **0.2 and 0.1**; alpha=0.2 is already degraded (~0.71) but still healthy. Main setting should be 0.5/1.0; 0.2/0.1 is the boundary.
