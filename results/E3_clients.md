# E3 - Per-client Delta_k and threshold transfer

Source: `results/E3_clients.json`. Command: `eval_fisher.py e3 --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_20.pt --out results\E3_clients.json --probe 64 --seed 0`

## Feasibility from this checkpoint

- **Measurable: False.** ODGServer.fit() overwrites every client with the aggregated global state before make_checkpoint() is called (server_foogd.py: lines 90-94). All 10 client backbones and score models in the checkpoint are byte-identical.
- Evidence: unique backbone hashes = 1, unique score-model hashes = 1.
- Minimal code change (not applied; repo is read-only): In ODGServer.fit(), before the `for client in self.clients:` overwrite loop (server_foogd.py lines 90-92), store the per-client reports, e.g. `self.last_local_states = [{'backbone': b, 'score_model': s} for b, s in zip(client_net_states, client_score_model_states)]` (also keep `active_clients` ids), and in make_checkpoint() add `'local_clients': self.last_local_states`. No training change is needed; one round of local states is enough for E3.

## Surrogate: global model evaluated on each client's own held-out partition

Local states unavailable. This surrogate evaluates the GLOBAL model on each client's own held-out CIFAR-10 test partition (same Dirichlet(alpha=0.1, seed=21) split as training/test in FOOGD). It measures data-heterogeneity of Delta/T, NOT the Delta_k of independently trained local score fields.
Partition: Dirichlet alpha=0.1, seed=21; sizes {'0': 751, '1': 1800, '2': 843, '3': 691, '4': 987, '5': 1511, '6': 595, '7': 1091, '8': 464, '9': 1234}.

Across clients: Delta mean=-337.17, std=32.78, range [-396.57, -290.69].

| cid | n | Delta | SE | T med | T q05-q95 | AUROC SVHN | AUROC C100 | anomaly q95 | FPR@global-thr |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 751 | -317.65 | 3.10 | 0.0332 | 0.014-0.062 | 0.6957 | 0.4413 | 3.353 | 0.071 |
| 1 | 1800 | -380.74 | 3.18 | 0.0274 | 0.013-0.052 | 0.7562 | 0.5237 | 2.350 | 0.032 |
| 2 | 843 | -357.19 | 3.93 | 0.0268 | 0.013-0.057 | 0.7527 | 0.5308 | 2.927 | 0.047 |
| 3 | 691 | -291.21 | 3.28 | 0.0304 | 0.015-0.058 | 0.7398 | 0.5018 | 2.932 | 0.046 |
| 4 | 987 | -325.71 | 3.88 | 0.0278 | 0.014-0.067 | 0.7271 | 0.5091 | 3.594 | 0.083 |
| 5 | 1511 | -344.40 | 2.64 | 0.0280 | 0.014-0.063 | 0.7369 | 0.5161 | 3.371 | 0.072 |
| 6 | 595 | -339.05 | 3.85 | 0.0276 | 0.014-0.061 | 0.7453 | 0.5258 | 3.280 | 0.062 |
| 7 | 1091 | -396.57 | 4.12 | 0.0246 | 0.013-0.049 | 0.7965 | 0.5898 | 2.161 | 0.023 |
| 8 | 464 | -290.69 | 4.79 | 0.0315 | 0.014-0.074 | 0.6752 | 0.4470 | 4.163 | 0.129 |
| 9 | 1234 | -328.52 | 2.73 | 0.0273 | 0.014-0.051 | 0.7809 | 0.5597 | 2.182 | 0.022 |

## Threshold-transfer matrix

Rows: threshold = 95th percentile of client j's own anomaly score. Columns: fraction of client k's samples above that threshold. Global threshold (pooled ID calib q95) = 2.954.

| thr\eval | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| client 0 | 0.051 | 0.022 | 0.033 | 0.027 | 0.073 | 0.052 | 0.045 | 0.016 | 0.106 | 0.015 |
| client 1 | 0.096 | 0.050 | 0.071 | 0.071 | 0.118 | 0.104 | 0.094 | 0.034 | 0.181 | 0.038 |
| client 2 | 0.076 | 0.035 | 0.051 | 0.052 | 0.086 | 0.078 | 0.069 | 0.024 | 0.134 | 0.024 |
| client 3 | 0.075 | 0.034 | 0.050 | 0.051 | 0.086 | 0.076 | 0.066 | 0.024 | 0.134 | 0.024 |
| client 4 | 0.033 | 0.011 | 0.020 | 0.019 | 0.051 | 0.036 | 0.027 | 0.008 | 0.075 | 0.010 |
| client 5 | 0.049 | 0.022 | 0.032 | 0.027 | 0.072 | 0.050 | 0.044 | 0.016 | 0.106 | 0.015 |
| client 6 | 0.053 | 0.023 | 0.036 | 0.032 | 0.076 | 0.056 | 0.050 | 0.017 | 0.110 | 0.015 |
| client 7 | 0.128 | 0.072 | 0.101 | 0.090 | 0.137 | 0.124 | 0.119 | 0.050 | 0.216 | 0.056 |
| client 8 | 0.020 | 0.006 | 0.008 | 0.010 | 0.026 | 0.018 | 0.017 | 0.007 | 0.052 | 0.003 |
| client 9 | 0.123 | 0.068 | 0.097 | 0.084 | 0.132 | 0.118 | 0.111 | 0.047 | 0.205 | 0.050 |

## Per-class Delta (CIFAR-10 test)

| class | n | Delta | T med |
|---:|---:|---:|---:|
| 0 | 1000 | -279.81 | 0.0333 |
| 1 | 1000 | -379.98 | 0.0242 |
| 2 | 1000 | -319.10 | 0.0335 |
| 3 | 1000 | -364.23 | 0.0263 |
| 4 | 1000 | -310.74 | 0.0309 |
| 5 | 1000 | -351.06 | 0.0303 |
| 6 | 1000 | -315.04 | 0.0279 |
| 7 | 1000 | -441.05 | 0.0248 |
| 8 | 1000 | -284.53 | 0.0288 |
| 9 | 1000 | -408.33 | 0.0239 |

## Interpretation

- All 10 stored client states are byte-identical, so **true local-model Delta_k is not measurable** from this checkpoint. The table above is a data-heterogeneity surrogate: it uses the global score field on the clients' own held-out Dirichlet partitions.
- Even under the global model, Delta varies by ~100 across clients (std ~30) and the global 95% threshold yields per-client FPRs ranging from ~2% to ~13%. That is consistent with A3 (per-client calibration) being worth testing, but it does **not** establish the local-model Delta_k claim.
- The required fix is to save `client_net_states` / `client_score_model_states` inside `ODGServer.fit()` before the overwrite loop (exact lines in the JSON).
