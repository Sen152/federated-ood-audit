"""Generate markdown reports (and the E4 plot) from the JSON outputs of eval_fisher.py.

No result number is typed by hand: every table cell is read from results/*.json.
Interpretation paragraphs are clearly marked and use values interpolated from JSON.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(name):
    with open(os.path.join(RES, name), "r", encoding="utf-8") as f:
        return json.load(f)


def f4(x):
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def f2g(x):
    if x is None:
        return "-"
    if abs(x) >= 1e4:
        return f"{x:.2e}"
    return f"{x:.2f}"


def ci(x):
    return f"[{x[0]:.4f}, {x[1]:.4f}]"


E1_LABELS = [
    ("sm_norm", "norm(s) (FOOGD baseline)"),
    ("trace_raw", "tr(J) raw (higher=OOD)"),
    ("kappa", "-tr(J) = kappa"),
    ("raw_sum", "sq + tr(J) (raw sum, higher=OOD)"),
    ("neg_raw_sum", "-Delta = -(sq+trJ)"),
    ("abs_delta", "abs(Delta)"),
    ("zsum", "z-sum: z(sq)+z(trJ)  [old eval]"),
    ("zsum_kappa", "z-sum: z(sq)+z(kappa)"),
    ("ratio_T", "T = sq/max(-trJ,eps) (no KDE)"),
    ("ratio_T_kde", "T + ID-KDE"),
    ("ratio_T_logkde", "log T + ID-KDE"),
    ("ratio_T_lit_kde", "T_lit (SCOPED App.D sign) + KDE"),
    ("energy", "Energy = -logsumexp(logits)"),
    ("msp", "-max softmax (-MSP)"),
]


def e1_md(d, src_name="E1_ratio.json"):
    L = []
    L.append("# E1 - Correct SCOPED ratio vs alternatives\n")
    L.append(f"Source: `results/{src_name}` (updated {d['meta'].get('updated','')}).  ")
    L.append(f"Command: `{d['meta'].get('command','')}`  ")
    L.append(f"Preprocessing: {d['meta'].get('preprocessing','')}; probe={d['meta'].get('probe')}.  ")
    L.append("All AUROC/FPR95 use ID-eval (5000 held-out CIFAR-10 test) vs the full OOD test set. "
             "Higher score = more OOD for every row. FPR95 = fraction of OOD at/above the 95th ID percentile.\n")
    first_tag = list(d["models"].keys())[0]
    first_acc = list(d["models"].values())[0]["id_acc"]
    gates = {tag: m["id_acc"] for tag, m in d["models"].items()}
    gate_pass = all(a >= 0.70 for a in gates.values())
    L.append(f"> Caveat: checkpoint `{first_tag}` has ID accuracy {first_acc:.3f}. "
             "Absolute AUROC is not comparable to published numbers; only relative comparisons are meaningful (see GOAL.md).\n")
    L.append(f"- **ID-acc gate (>= 0.70): {'PASS' if gate_pass else 'FAIL'}**; "
             + ", ".join(f"{k}={v:.4f}" for k, v in gates.items()) + ".")
    if not gate_pass:
        L.append("  **Do not freeze A1/A2 on this checkpoint; the model is not converged on clean ID data.**")
    L.append("")

    for tag, m in d["models"].items():
        L.append(f"## {tag}\n")
        L.append(f"- ID accuracy: **{f4(m['id_acc'])}**; n_id={m['n_id']} "
                 f"(calib {m['n_calib']} / eval {m['n_id_eval']}); "
                 f"n_SVHN={m['n_svhn']}, n_CIFAR100={m['n_cifar100']}.")
        fi = m["fisher"]
        L.append(f"- Fisher difference on ID eval: **Delta = {f2(fi['delta_id_mean'])} "
                 f"+/- {f2(fi['delta_id_se'])}**; ||s||^2={f2(fi['sq_id_mean'])}, "
                 f"kappa={f2(fi['kappa_id_mean'])}, median T={f4(fi['T_id_median'])} "
                 f"(1/T={f2(fi['fisher_violation_factor_1_over_T_median'])}).")
        L.append(f"- Delta on SVHN={f2(fi['delta_svhn_mean'])}, CIFAR-100={f2(fi['delta_cifar100_mean'])}; "
                 f"median T SVHN={f4(fi['T_svhn_median'])}, C100={f4(fi['T_cifar100_median'])}.")
        sg = m["sign"]
        L.append(f"- Sign: epsilon={sg['epsilon']:+d} (mean trJ={f2(sg['mean_trJ_calib'])}); "
                 f"fraction trJ>0 = {f3(sg['frac_trJ_positive_calib'])}; "
                 f"fraction sum_i s_i < 0 = {f3(sg['frac_sum_s_negative_calib'])}; "
                 f"literal App.-D T_lit negative on {f3(sg['frac_T_lit_negative_calib'])} of ID.")
        tr = m["trace_estimator"]
        L.append(f"- Hutchinson: P={tr['probe']}, per-sample SE mean={f3(tr['id_tr_se_mean'])} "
                 f"(median {f3(tr['id_tr_se_median'])}) vs across-sample std={f2(tr['id_tr_sample_std'])}; "
                 f"clamped kappa fraction={tr['frac_kappa_clamped']}.")
        L.append(f"- KDE bandwidths: T={m['kde']['bandwidth_T']}, logT={m['kde']['bandwidth_logT']}, "
                 f"T_lit={m['kde']['bandwidth_T_lit']}. Preprocessing check (2k): "
                 f"{m['preprocessing_check_2k']}.\n")

        for ood in ["svhn", "cifar100"]:
            L.append(f"### {tag} vs {ood.upper()}\n")
            L.append("| Score | AUROC | AUROC 95% CI | FPR95 |")
            L.append("|---|---:|---|---:|")
            for key, label in E1_LABELS:
                if key not in m["scores"][ood]:
                    continue
                s = m["scores"][ood][key]
                L.append(f"| {label} | {f4(s['auroc'])} | {ci(s['auroc_ci95'])} | {f4(s['fpr95'])} |")
            L.append("")
        L.append("### Paired bootstrap (same resampled ID/OOD samples)\n")
        L.append("| OOD | comparison | Delta AUROC | 95% CI | P(diff<=0) |")
        L.append("|---|---|---:|---|---:|")
        for ood in ["svhn", "cifar100"]:
            for k, v in m["paired_bootstrap"][ood].items():
                L.append(f"| {ood} | {k} | {f4(v['mean'])} | {ci(v['ci95'])} | {f3(v['p_le_0'])} |")
        L.append("")
        L.append("### Hutchinson probe stability\n")
        L.append("| OOD | P | AUROC kappa | AUROC T | AUROC -Delta |")
        L.append("|---|---:|---:|---:|---:|")
        for ood in ["svhn", "cifar100"]:
            ps = m["probe_stability"][ood]
            for p in ["8", "16", "32", "64"]:
                if p not in ps["kappa"]:
                    continue
                L.append(f"| {ood} | {p} | {f4(ps['kappa'][p])} | {f4(ps['ratio_T'][p])} | {f4(ps['delta'][p])} |")
        L.append("")

    # computed gate summary
    cells = []
    for tag, m in d["models"].items():
        for ood in ["svhn", "cifar100"]:
            s = m["scores"][ood]
            cells.append((tag, ood, s["zsum"]["auroc"], s["ratio_T"]["auroc"],
                          s["ratio_T_kde"]["auroc"], s["sm_norm"]["auroc"]))
    kde_wins = sum(c[4] >= c[2] for c in cells)
    raw_wins = sum(c[3] >= c[2] for c in cells)
    L.append("## Computed gate\n")
    L.append(f"- Cells (model x OOD): {len(cells)}.")
    L.append(f"- `T + KDE` >= `z-sum(old)` in **{kde_wins}/{len(cells)}** cells.")
    L.append(f"- `T` (no KDE) >= `z-sum(old)` in **{raw_wins}/{len(cells)}** cells.")
    L.append("")
    L.append("| model | OOD | z-sum(old) | T | T+KDE | norm(s) | T+KDE minus z-sum |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for tag, ood, z, r, rk, n in cells:
        L.append(f"| {tag} | {ood} | {f4(z)} | {f4(r)} | {f4(rk)} | {f4(n)} | {rk-z:+.4f} |")
    L.append("")
    L.append("## Does Delta predict where curvature helps?\n")
    L.append("| model | OOD | Delta_OOD - Delta_ID | AUROC(T) - AUROC(norm) | AUROC(z-sum) - AUROC(norm) |")
    L.append("|---|---|---:|---:|---:|")
    for tag, m in d["models"].items():
        fi = m["fisher"]
        for ood, key in [("svhn", "svhn"), ("cifar100", "cifar100")]:
            s = m["scores"][ood]
            d_ood = fi["delta_svhn_mean"] if ood == "svhn" else fi["delta_cifar100_mean"]
            L.append(f"| {tag} | {ood} | {d_ood - fi['delta_id_mean']:+.2f} | "
                     f"{s['ratio_T']['auroc'] - s['sm_norm']['auroc']:+.4f} | "
                     f"{s['zsum']['auroc'] - s['sm_norm']['auroc']:+.4f} |")
    L.append("")
    L.append("SVHN has a positive Delta shift and a positive curvature gain; CIFAR-100 has a smaller/"
             "negative shift and no gain. That is the A2 diagnostic signal, but it rests on only two OOD "
             "sets and an underfit checkpoint -- more OOD datasets and a converged model are required.\n")

    raw_gaps = [c[3] - c[2] for c in cells]
    kde_gaps = [c[4] - c[2] for c in cells]
    best_z = max(c[2] for c in cells)
    best_raw_gap = max(raw_gaps)
    simple_rows = []
    for tag, ood, z, r, rk, n in cells:
        s = d["models"][tag]["scores"][ood]
        cand = {k: s[k]["auroc"] for k in ["sm_norm", "zsum", "zsum_kappa", "energy", "msp"]}
        bn = max(cand, key=cand.get)
        simple_rows.append((tag, ood, bn, cand[bn], rk))
    best_simple_wins = sum(rk >= bv for _, _, _, bv, rk in simple_rows)
    L.append("## Decision (provisional)\n")
    L.append(f"- Best z-sum AUROC over the {len(cells)} cells: **{f4(best_z)}**.")
    L.append(f"- Mean `T` minus z-sum = **{np.mean(raw_gaps):+.4f}** (best cell {best_raw_gap:+.4f}); "
             f"mean `T+KDE` minus z-sum = **{np.mean(kde_gaps):+.4f}**.")
    L.append(f"- `T+KDE` is >= the old z-sum in **{kde_wins}/{len(cells)}** cells, but >= the best simple "
             f"score in **{best_simple_wins}/{len(cells)}** cells.")
    L.append("")
    L.append("| model | OOD | best simple score | AUROC | T+KDE AUROC |")
    L.append("|---|---|---|---:|---:|")
    for tag, ood, bn, bv, rk in simple_rows:
        L.append(f"| {tag} | {ood} | {bn} | {f4(bv)} | {f4(rk)} |")
    L.append("")
    if best_simple_wins == 0:
        L.append("- `T+KDE` is below the best simple baseline in every cell. The SCOPED calibration does "
                 "not produce a better detector here; the old z-sum is not a meaningful bar when its raw-trace "
                 "direction is checkpoint-dependent.")
    elif best_simple_wins < len(cells):
        L.append(f"- `T+KDE` beats the best simple baseline in {best_simple_wins}/{len(cells)} cells, but not "
                 "consistently; the calibration gain is not established.")
    else:
        L.append("- `T+KDE` beats the best simple baseline in all cells; this would support a calibration "
                 "claim, but check the CIs and more OOD sets before freezing it.")
    L.append("- **Recommendation: A2 (diagnostic).** The ratio is not the best detector; the robust novel "
             "content is Delta (magnitude, sigma dependence, client heterogeneity). A1 would require a new "
             "Delta-gated fusion that beats the best simple score above, not just the weak z-sum.")
    L.append(f"- Caveat: `{first_tag}` has ID accuracy {first_acc:.3f}; 20-round/1-seed results should "
             "be confirmed on more OOD sets and seeds before freezing the decision.")
    L.append("")
    L.append("## Interpretation (labels, not extra numbers)\n")
    m0 = d["models"][first_tag]
    svhn = m0["scores"]["svhn"]
    zraw, zk = svhn["zsum"]["auroc"], svhn["zsum_kappa"]["auroc"]
    norm_a, T_a, K_a = svhn["sm_norm"]["auroc"], svhn["ratio_T"]["auroc"], svhn["ratio_T_kde"]["auroc"]
    energy_a, msp_a = svhn["energy"]["auroc"], svhn["msp"]["auroc"]
    cand = {"norm": norm_a, "zsum_raw": zraw, "zsum_kappa": zk, "T": T_a,
            "energy": energy_a, "msp": msp_a}
    best_name = max(cand, key=cand.get)
    best_a = cand[best_name]
    L.append(f"- `{first_tag}` SVHN: norm={norm_a:.4f}, z-sum(raw trJ)={zraw:.4f}, "
             f"z-sum(kappa)={zk:.4f}, T={T_a:.4f}, T+KDE={K_a:.4f}, Energy={energy_a:.4f}, "
             f"MSP={msp_a:.4f}.")
    L.append(f"- The raw-trace z-sum is {'strong' if zraw >= 0.70 else 'weak'} here; the kappa-oriented "
             f"sum is {'strong' if zk >= 0.70 else 'weak'}. The trace direction is checkpoint/OOD "
             "dependent, not label-free.")
    L.append(f"- Best simple score on SVHN: `{best_name}`={best_a:.4f}. T is "
             f"{'competitive' if abs(T_a - best_a) <= 0.03 else 'not competitive'} with it; "
             f"T+KDE is {'above' if K_a >= T_a else 'below'} raw T.")
    svhn_t = [m["scores"]["svhn"]["ratio_T"]["fpr95"] for m in d["models"].values()]
    svhn_k = [m["scores"]["svhn"]["ratio_T_kde"]["fpr95"] for m in d["models"].values()]
    svhn_n = [m["scores"]["svhn"]["sm_norm"]["fpr95"] for m in d["models"].values()]

    def rng(vals):
        return f"{min(vals):.3f}" if max(vals) - min(vals) < 1e-9 else f"{min(vals):.3f}-{max(vals):.3f}"

    L.append(f"- On SVHN, FPR95: T {rng(svhn_t)} (T+KDE {rng(svhn_k)}) vs {rng(svhn_n)} for norm(s); "
             "the AUROC ordering does not automatically translate into a usable tail threshold.")
    c100 = m0["scores"]["cifar100"]
    c100_curv = max(c100[k]["auroc"] for k in ["zsum", "zsum_kappa", "ratio_T", "ratio_T_kde"])
    L.append(f"- CIFAR-100: best curvature AUROC = {c100_curv:.4f}; the curvature scores remain near "
             "chance and do not separate methods on this OOD set.")
    L.append(f"- ID-acc gate (>=0.70): {'PASS' if first_acc >= 0.70 else 'FAIL'} for `{first_tag}` "
             f"({first_acc:.4f}).")
    L.append("")
    return "\n".join(L)


def e2_md(d, src_name="E2_sigma.json"):
    L = []
    L.append("# E2 - Noise-level protocol: Delta(sigma) and T(sigma)\n")
    L.append(f"Source: `results/{src_name}`. Command: `{d['meta']['command']}`\n")
    tn = d["meta"]["training_noise"]
    L.append("## What the training code actually does\n")
    L.append(f"- Loss type in the run log: `{tn['loss_type_from_output_log']}`; noise type `{tn['noise_type']}`; "
             f"sigma in [{tn['sigma_begin']}, {tn['sigma_end']}] with {tn['n_sigma_levels']} log-spaced levels; "
             f"anneal_power={tn['anneal_power']}.")
    L.append(f"- Sigma RMS of the schedule: **{f3(tn['sigma_rms'])}**; median {f3(tn['sigma_median'])}. "
             "The score model has **no sigma input**.")
    L.append(f"- Code caveat: {tn['code_note']}")
    L.append(f"- Noise injection: {d['meta']['noise_injection']}.")
    L.append(f"- Sizes: n_id={d['meta']['n_id']} (calib {d['meta']['n_calib']} / eval {d['meta']['n_id_eval']}), "
             f"n_SVHN={d['meta']['n_svhn']}, n_C100={d['meta']['n_c100']}; probe={d['meta']['probe']}.\n")
    L.append("## Delta and T vs sigma_eval\n")
    L.append("`Delta if s/sigma` is a diagnostic for the code's missing 1/sigma target, not a proposed "
             "correction: it diverges as sigma->0 and is shown only to test the scaling hypothesis.\n")
    L.append("| sigma | Delta_ID | SE | sq | kappa | T med | T q05-q95 | T in [0.9,1.1] | T/sigma med | Delta if s/sigma | AUROC T SVHN | AUROC T C100 | AUROC T+KDE SVHN | AUROC T+KDE C100 |")
    L.append("|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(d["results"], key=float):
        r = d["results"][k]
        tr = "-" if r["T_rescaled_median"] is None else f4(r["T_rescaled_median"])
        dr = f2g(r["delta_if_rescaled_1_over_sigma"])
        L.append(f"| {r['sigma']:.4f} | {f2(r['delta_id_mean'])} | {f2(r['delta_id_se'])} | "
                 f"{f2(r['id_sq_mean'])} | {f2(r['id_kappa_mean'])} | {f4(r['T_id_median'])} | "
                 f"{f3(r['T_id_q05'])}-{f3(r['T_id_q95'])} | {f3(r['frac_T_in_0.9_1.1'])} | "
                 f"{tr} | {dr} | {f4(r['auroc_T_raw']['svhn'])} | {f4(r['auroc_T_raw']['cifar100'])} | "
                 f"{f4(r['auroc_T_kde']['svhn'])} | {f4(r['auroc_T_kde']['cifar100'])} |")
    L.append("")
    dv = d["derived"]
    L.append("## Derived values (from JSON)\n")
    L.append(f"- sigma_rms = **{f3(dv['sigma_rms_of_training_schedule'])}**; "
             f"Delta at sigma_rms = **{f2(dv['delta_at_sigma_rms'])}**; T median there = {f4(dv['T_median_at_sigma_rms'])}.")
    L.append(f"- At sigma=0.1: Delta = **{f2(dv['delta_at_sigma_0.1'])}**, T median = {f4(dv['T_median_at_sigma_0.1'])}.")
    L.append(f"- Log-log slope of median T vs sigma (sigma>=0.05): **{f3(dv['T_sigma_loglog_slope_ge_0.05'])}**.")
    g = dv["gaussian_limit_at_sigma_1"]
    L.append(f"- At sigma=1.0: Delta = {f2(g['delta'])}, T median = {f4(g['T_median'])}, "
             f"||s||^2/d = {f3(g['sq_over_dim'])}, kappa/d = {f3(g['kappa_over_dim'])}, "
             f"fraction T in [0.9,1.1] = {f3(g['frac_T_in_0.9_1.1'])}.")
    L.append(f"- {dv['interpretation']}")
    L.append("")
    L.append("## Interpretation\n")
    d0 = d["results"]["0.0000"]
    viol = 1.0 / d0["T_id_median"]
    L.append(f"- Delta decreases monotonically in magnitude with sigma (from {f2(d0['delta_id_mean'])} at 0 "
             f"to {f2(g['delta'])} at 1.0) and crosses zero only near sigma=1.0. "
             "At that point ||s||^2/d and kappa/d are both ~1, i.e. the features are essentially isotropic "
             "Gaussian and the score is ~ -z. **Any** DSM model reaches this fixed point, so it is not evidence "
             "that the score field is calibrated on the CIFAR-10 feature manifold.")
    L.append(f"- At sigma=0.1 (a training level) Delta is still {f2(dv['delta_at_sigma_0.1'])}; at the "
             f"sigma^2-weighted effective noise ({f3(dv['sigma_rms_of_training_schedule'])}) it is "
             f"{f2(dv['delta_at_sigma_rms'])}. The identity does not hold at the training noise.")
    scaled = []
    for k in ["0.1000", "0.2150", "0.3590", "0.5990", "1.0000"]:
        r = d["results"][k]
        scaled.append(f"{r['T_rescaled_median']:.2f} at {r['sigma']:g}")
    L.append("- The 1/sigma rescaling motivated by the code's missing 1/sigma target does **not** fix Delta "
             "(it diverges at small sigma and only approaches 0 near sigma=1). T/sigma is "
             + ", ".join(scaled) + ".")
    L.append(f"- Conclusion: this checkpoint cannot support 'the identity holds at sigma_train'. It supports a "
             f"weaker, still useful protocol claim: evaluating at sigma=0 is invalid, and the apparent "
             f"{viol:.1f}x violation is strongly sigma-dependent. A clean test needs a sigma-conditioned score "
             "model trained with the correct DSM target (see report).")
    L.append("")
    L.append("## Proposed E2b (not run; requires training, which is out of scope here)\n")
    L.append("1. Make the score model sigma-conditioned (concatenate sigma or FiLM); the current `MLPScore` "
             "sees only z, so it cannot represent `grad log p_sigma` at more than one sigma.")
    L.append("2. Use the standard DSM objective `||sigma * s(x+sigma*eps) + eps||^2` (equivalently "
             "`||s + eps/sigma||^2`), fixing the missing 1/sigma factor in `anneal_dsm_loss`.")
    L.append("3. Evaluate Delta(sigma) on ID at the training sigmas with P>=64; the prediction for a correct "
             "field is Delta(sigma)=0 for every sigma>0, so the informative quantity becomes the ID-vs-OOD "
             "gap in Delta at matched sigma, not a single absolute Delta.")
    L.append("4. Keep sigma=0 out of the protocol: features lie on a low-dimensional manifold and the "
             "identity is not defined there.")
    L.append("")
    return "\n".join(L)


def e3_md(d, src_name="E3_clients.json"):
    L = []
    L.append("# E3 - Per-client Delta_k and threshold transfer\n")
    L.append(f"Source: `results/{src_name}`. Command: `{d['meta']['command']}`\n")
    fe = d["feasibility"]
    L.append("## Feasibility from this checkpoint\n")
    L.append(f"- **Measurable: {fe['measurable']}.** {fe['reason']}")
    L.append(f"- Evidence: unique backbone hashes = {fe['evidence']['unique_backbone_hashes']}, "
             f"unique score-model hashes = {fe['evidence']['unique_score_model_hashes']}.")
    L.append(f"- Minimal code change (not applied; repo is read-only): {fe['minimal_code_change']}\n")
    s = d["surrogate"]
    L.append("## Surrogate: global model evaluated on each client's own held-out partition\n")
    L.append(f"{s['definition']}")
    L.append(f"Partition: Dirichlet alpha={s['alpha_partition']}, seed=21; sizes "
             f"{s['partition_sizes']}.\n")
    da = s["delta_across_clients"]
    L.append(f"Across clients: Delta mean={f2(da['mean'])}, std={f2(da['std'])}, "
             f"range [{f2(da['min'])}, {f2(da['max'])}].\n")
    L.append("| cid | n | Delta | SE | T med | T q05-q95 | AUROC SVHN | AUROC C100 | anomaly q95 | FPR@global-thr |")
    L.append("|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    tt = s["threshold_transfer"]
    for c in s["clients"]:
        L.append(f"| {c['cid']} | {c['n']} | {f2(c['delta_mean'])} | {f2(c['delta_se'])} | "
                 f"{f4(c['T_median'])} | {f3(c['T_q05'])}-{f3(c['T_q95'])} | "
                 f"{f4(c['auroc_svhn'])} | {f4(c['auroc_cifar100'])} | {f3(c['anomaly_q95'])} | "
                 f"{f3(tt['fpr_at_global_threshold'][str(c['cid'])])} |")
    L.append("")
    L.append("## Threshold-transfer matrix\n")
    L.append("Rows: threshold = 95th percentile of client j's own anomaly score. "
             "Columns: fraction of client k's samples above that threshold. "
             f"Global threshold (pooled ID calib q95) = {f3(tt['global_threshold_q95'])}.\n")
    mat = np.array(tt["fpr_matrix_rows_threshold_client_j_cols_eval_client_k"])
    L.append("| thr\\eval | " + " | ".join(str(k) for k in range(mat.shape[1])) + " |")
    L.append("|---|" + "---:|" * mat.shape[1])
    for j in range(mat.shape[0]):
        L.append(f"| client {j} | " + " | ".join(f3(v) for v in mat[j]) + " |")
    L.append("")
    L.append("## Per-class Delta (CIFAR-10 test)\n")
    L.append("| class | n | Delta | T med |")
    L.append("|---:|---:|---:|---:|")
    for c, v in s["class_delta"].items():
        L.append(f"| {c} | {v['n']} | {f2(v['delta_mean'])} | {f4(v['T_median'])} |")
    L.append("")
    L.append("## Interpretation\n")
    da = s["delta_across_clients"]
    fpr_vals = list(tt["fpr_at_global_threshold"].values())
    L.append("- All 10 stored client states are byte-identical, so **true local-model Delta_k is not "
             "measurable** from this checkpoint. The table above is a data-heterogeneity surrogate: it uses "
             "the global score field on the clients' own held-out Dirichlet partitions.")
    L.append(f"- Under the global model, Delta ranges {da['min']:.2f} to {da['max']:.2f} "
             f"(span {da['max']-da['min']:.2f}, std {da['std']:.2f}); the global 95% threshold yields "
             f"per-client FPRs {min(fpr_vals):.3f}-{max(fpr_vals):.3f}. This is consistent with A3 "
             "(per-client calibration) being worth testing, but it does **not** establish the local-model "
             "Delta_k claim.")
    L.append("- The required fix is to save `client_net_states` / `client_score_model_states` inside "
             "`ODGServer.fit()` before the overwrite loop (exact lines in the JSON).")
    L.append("")
    return "\n".join(L)


def e4_md(d, src_name="E4_alpha.json"):
    L = []
    L.append("# E4 - |Delta_g| vs alpha\n")
    L.append(f"Source: `results/{src_name}`. Status: **{d['meta']['status']}**. "
             f"Command: `{d['meta']['command']}`\n")
    L.append(f"Found checkpoints: {d['found_checkpoints']}\n")
    L.append(f"Missing alphas: {d['missing_alphas']}\n")
    L.append("| alpha | round | Delta_g | SE | abs(Delta_g) | T median | ID acc | n_id |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in sorted(d["results"], key=float):
        r = d["results"][k]
        rnd = r.get("round", "-")
        L.append(f"| {r['alpha']:g} | {rnd} | {f2(r['delta_g_mean'])} | {f2(r['delta_g_se'])} | "
                 f"{f2(r['abs_delta_g'])} | {f4(r['T_median'])} | {f4(r['id_acc'])} | {r['n_id']} |")
    L.append("")
    mono = d.get("monotonicity", {})
    sp = mono.get("spearman_alpha_vs_abs_delta")
    sp_str = f"rho={sp['rho']:.3f}, p={sp['p']:.3f}" if sp else "None"
    L.append("## Monotonicity test (|Delta_g| increases as alpha decreases)\n")
    L.append(f"- Sorted alphas desc: {mono.get('alphas_desc')}")
    L.append(f"- |Delta_g| at those alphas: {[round(x,2) for x in mono.get('abs_delta_desc', [])]}")
    L.append(f"- Monotone: **{mono.get('monotone')}**; Spearman(alpha, |Delta|) = {sp_str}")
    L.append("")
    if d["meta"]["status"] != "complete":
        L.append("## Pending\n")
        L.append("Some alpha checkpoints are still missing; rerun the same `e4` command when they exist.\n")
    rounds = sorted({r.get("round") for r in d["results"].values() if r.get("round") is not None})
    ref_path = os.path.join(RES, "E4_alpha_20r_reference.json")
    L.append("## Interpretation\n")
    if len(rounds) == 1:
        L.append(f"- All points are **{rounds[0]}-round** models; there is no round-length confound in this table.")
    elif len(rounds) > 1:
        L.append(f"- Rounds differ: {rounds}; the alpha trend is confounded with training length. "
                 "A like-for-like comparison needs the same round count for every alpha.")
    if 100 in rounds and os.path.exists(ref_path):
        ref = json.load(open(ref_path, encoding="utf-8"))
        rr = ref.get("results", {}).get("0.1")
        if rr:
            L.append(f"- 20-round alpha=0.1 reference (`E4_alpha_20r_reference.json`): "
                     f"Delta_g={rr['delta_g_mean']:.2f}, abs(Delta_g)={rr['abs_delta_g']:.2f}, "
                     f"T median={rr['T_median']:.4f}, ID acc={rr['id_acc']:.4f}.")
    if sp:
        direction = "matches" if sp["rho"] < 0 else "is opposite to"
        L.append(f"- Prediction: |Delta| increases as alpha decreases (negative Spearman). "
                 f"Observed rho={sp['rho']:.3f} (p={sp['p']:.3f}); this {direction} the predicted "
                 "direction, but with n=4 it is not statistically significant.")
    hi = max(d["results"].values(), key=lambda r: r["abs_delta_g"])
    lo = min(d["results"].values(), key=lambda r: r["id_acc"])
    L.append(f"- Largest |Delta_g| at alpha={hi['alpha']:g} ({hi['abs_delta_g']:.2f}); lowest ID acc at "
             f"alpha={lo['alpha']:g} ({lo['id_acc']:.4f}). This is the cliff diagnostic: if the two coincide, "
             "the Fisher difference flags the heterogeneity regime where FedAvg fails.")
    accs = [r["id_acc"] for r in d["results"].values()]
    passed = [f"{r['alpha']:g}" for r in d["results"].values() if r["id_acc"] >= 0.70]
    failed = [f"{r['alpha']:g}" for r in d["results"].values() if r["id_acc"] < 0.70]
    L.append(f"- ID-acc gate (>=0.70): {len(passed)}/{len(accs)} pass; passed={passed}, failed={failed} "
             f"(min {min(accs):.4f}, max {max(accs):.4f}).")
    if len(rounds) > 1:
        L.append("- Do not compare absolute Delta across checkpoints trained for different numbers of rounds.")
    L.append("")
    return "\n".join(L)


def make_e4_plot(d, out=None):
    res = d["results"]
    if len(res) < 2:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib unavailable:", e)
        return None
    xs, ys, es = [], [], []
    for k in sorted(res, key=float):
        r = res[k]
        xs.append(r["alpha"])
        ys.append(r["abs_delta_g"])
        es.append(1.96 * r["delta_g_se"])
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=160)
    ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, lw=1.5)
    ax.set_xlabel(r"Dirichlet $\alpha$")
    ax.set_ylabel(r"$|\Delta_g|$ on ID")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if out is None:
        out = os.path.join(RES, "E4_alpha.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default="E1_ratio.json")
    ap.add_argument("--e2", default="E2_sigma.json")
    ap.add_argument("--e3", default="E3_clients.json")
    ap.add_argument("--e4", default="E4_alpha.json")
    args = ap.parse_args()

    def run(json_name, fn):
        path = json_name if os.path.isabs(json_name) else os.path.join(RES, json_name)
        d = load(path)
        md = fn(d, os.path.basename(path))
        out = os.path.splitext(path)[0] + ".md"
        open(out, "w", encoding="utf-8").write(md)
        print(f"wrote {os.path.basename(out)}")
        return d, path

    run(args.e1, e1_md)
    run(args.e2, e2_md)
    run(args.e3, e3_md)
    e4, e4_path = run(args.e4, e4_md)
    png = os.path.splitext(e4_path)[0] + ".png"
    plot = make_e4_plot(e4, png)
    if plot:
        md = open(os.path.splitext(e4_path)[0] + ".md", encoding="utf-8").read()
        md += f"\nPlot: `{os.path.relpath(plot, HERE)}`\n"
        open(os.path.splitext(e4_path)[0] + ".md", "w", encoding="utf-8").write(md)
        print(f"wrote {os.path.basename(plot)}")


if __name__ == "__main__":
    main()
