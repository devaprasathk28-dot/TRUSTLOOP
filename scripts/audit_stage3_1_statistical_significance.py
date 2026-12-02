"""Stage 3.1 Statistical Significance Audit Script.

Conducts rigorous paired statistical testing across all 4 representations:
1. 10,000 paired bootstrap iterations on the identical 120 held-out test samples.
2. Exact paired difference distributions for Accuracy and Macro F1:
   - Mean paired difference
   - 95% Bootstrap Confidence Intervals of the paired difference
   - Two-sided empirical bootstrap p-values
3. McNemar's test for paired binary classification concordance.
4. Multiple-comparison corrections:
   - Bonferroni (alpha = 0.05 / 6 = 0.00833)
   - Holm-Bonferroni step-down correction
"""

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

STAGE3_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"


def mcnemar_exact_test(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray) -> dict:
    """McNemar's test for paired classification accuracy."""
    correct1 = (y_pred1 == y_true)
    correct2 = (y_pred2 == y_true)

    # b: Model 1 correct, Model 2 incorrect
    # c: Model 1 incorrect, Model 2 correct
    b = int(np.sum(correct1 & (~correct2)))
    c = int(np.sum((~correct1) & correct2))
    n_discordant = b + c

    if n_discordant == 0:
        p_val = 1.0
    else:
        # Exact two-sided binomial test under H0: p = 0.5
        p_val = float(stats.binomtest(b, n_discordant, 0.5, alternative="two-sided").pvalue)

    return {
        "b_model1_correct_model2_wrong": b,
        "c_model1_wrong_model2_correct": c,
        "n_discordant_pairs": n_discordant,
        "mcnemar_exact_p_value": p_val,
    }


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    N = len(y_true)

    orig_diff_acc = accuracy_score(y_true, y_pred1) - accuracy_score(y_true, y_pred2)
    orig_diff_f1 = f1_score(y_true, y_pred1, average="macro", zero_division=0) - f1_score(y_true, y_pred2, average="macro", zero_division=0)

    # Pre-generate bootstrap samples: shape (n_bootstrap, N)
    boot_idx = rng.choice(N, size=(n_bootstrap, N), replace=True)
    yt_mat = y_true[boot_idx]
    yp1_mat = y_pred1[boot_idx]
    yp2_mat = y_pred2[boot_idx]

    # Vectorized accuracy
    acc1 = np.mean(yp1_mat == yt_mat, axis=1)
    acc2 = np.mean(yp2_mat == yt_mat, axis=1)
    diff_acc_samples = acc1 - acc2

    # Vectorized Macro F1
    classes = np.unique(y_true)
    f1s_1 = []
    f1s_2 = []
    for c in classes:
        tp1 = np.sum((yp1_mat == c) & (yt_mat == c), axis=1)
        fp1 = np.sum((yp1_mat == c) & (yt_mat != c), axis=1)
        fn1 = np.sum((yp1_mat != c) & (yt_mat == c), axis=1)
        denom1 = 2 * tp1 + fp1 + fn1
        f1_1_c = np.where(denom1 > 0, (2.0 * tp1) / np.maximum(denom1, 1e-9), 0.0)
        f1s_1.append(f1_1_c)

        tp2 = np.sum((yp2_mat == c) & (yt_mat == c), axis=1)
        fp2 = np.sum((yp2_mat == c) & (yt_mat != c), axis=1)
        fn2 = np.sum((yp2_mat != c) & (yt_mat == c), axis=1)
        denom2 = 2 * tp2 + fp2 + fn2
        f1_2_c = np.where(denom2 > 0, (2.0 * tp2) / np.maximum(denom2, 1e-9), 0.0)
        f1s_2.append(f1_2_c)

    macro_f1_1 = np.mean(np.array(f1s_1), axis=0)
    macro_f1_2 = np.mean(np.array(f1s_2), axis=0)
    diff_f1_samples = macro_f1_1 - macro_f1_2

    # Two-sided empirical p-value for H0: diff == 0
    if orig_diff_acc > 0:
        p_acc = 2.0 * np.mean(diff_acc_samples <= 0)
    elif orig_diff_acc < 0:
        p_acc = 2.0 * np.mean(diff_acc_samples >= 0)
    else:
        p_acc = 1.0
    p_acc = min(max(float(p_acc), 1.0 / n_bootstrap), 1.0)

    if orig_diff_f1 > 0:
        p_f1 = 2.0 * np.mean(diff_f1_samples <= 0)
    elif orig_diff_f1 < 0:
        p_f1 = 2.0 * np.mean(diff_f1_samples >= 0)
    else:
        p_f1 = 1.0
    p_f1 = min(max(float(p_f1), 1.0 / n_bootstrap), 1.0)

    ci_acc = [float(np.percentile(diff_acc_samples, 2.5)), float(np.percentile(diff_acc_samples, 97.5))]
    ci_f1 = [float(np.percentile(diff_f1_samples, 2.5)), float(np.percentile(diff_f1_samples, 97.5))]

    return {
        "observed_delta_acc": round(float(orig_diff_acc), 4),
        "ci_95_delta_acc": [round(ci_acc[0], 4), round(ci_acc[1], 4)],
        "bootstrap_p_acc": round(p_acc, 6),
        "observed_delta_macro_f1": round(float(orig_diff_f1), 4),
        "ci_95_delta_macro_f1": [round(ci_f1[0], 4), round(ci_f1[1], 4)],
        "bootstrap_p_macro_f1": round(p_f1, 6),
    }


def main():
    print("=" * 80)
    print("STAGE 3.1: STATISTICAL SIGNIFICANCE AUDIT (10,000 Paired Bootstrap)")
    print("=" * 80)

    with open(STAGE3_DIR / "stage3_1_reproduction_audit.json", "r", encoding="utf-8") as f:
        repro = json.load(f)

    rep_data = np.load(STAGE3_DIR / "extracted_representations.npz", allow_pickle=True)
    test_mask = (rep_data["splits"] == "test")
    labels = rep_data["labels"][test_mask]

    from sklearn.preprocessing import LabelEncoder
    classes = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
    le = LabelEncoder()
    le.fit(classes)
    y_test = le.transform(labels)

    preds = {
        "PCA": np.array(repro["Rep B (PCA)"]["y_pred"]),
        "Engineered": np.array(repro["Rep A (Engineered)"]["y_pred"]),
        "TCN-D16": np.array(repro["Rep C (TCN-D16)"]["y_pred"]),
        "TCN-D8": np.array(repro["Rep D (Original TCN-D8)"]["y_pred"]),
    }

    pairs = [
        ("PCA", "Engineered"),
        ("PCA", "TCN-D16"),
        ("PCA", "TCN-D8"),
        ("Engineered", "TCN-D16"),
        ("Engineered", "TCN-D8"),
        ("TCN-D16", "TCN-D8"),
    ]

    pairwise_results = {}
    print(f"\nEvaluating {len(pairs)} pairwise comparisons across N=120 held-out samples...")

    for m1, m2 in pairs:
        pair_key = f"{m1}_vs_{m2}"
        boot_res = paired_bootstrap_comparison(y_test, preds[m1], preds[m2], n_bootstrap=10000, seed=42)
        mcnemar_res = mcnemar_exact_test(y_test, preds[m1], preds[m2])

        pairwise_results[pair_key] = {
            "model_1": m1,
            "model_2": m2,
            "bootstrap_paired": boot_res,
            "mcnemar_test": mcnemar_res,
        }

    # Holm-Bonferroni correction on Macro F1 p-values
    p_vals_f1 = [(k, pairwise_results[k]["bootstrap_paired"]["bootstrap_p_macro_f1"]) for k in pairwise_results]
    p_vals_f1.sort(key=lambda x: x[1])
    n_comp = len(p_vals_f1)

    print("\nHOLM-BONFERRONI MULTIPLE COMPARISON CORRECTION (Macro F1):")
    print(f"{'Comparison':<25} | {'Raw p-val':<11} | {'Alpha_adj':<10} | {'Significant (alpha=0.05)?'}")
    print("-" * 75)

    for rank, (k, p_raw) in enumerate(p_vals_f1):
        alpha_adj = 0.05 / (n_comp - rank)
        sig = p_raw <= alpha_adj
        pairwise_results[k]["holm_bonferroni_f1"] = {
            "rank": rank + 1,
            "alpha_adjusted": round(alpha_adj, 6),
            "is_statistically_significant": sig,
        }
        print(f"{k:<25} | {p_raw:<11.6f} | {alpha_adj:<10.6f} | {'YES' if sig else 'NO'}")

    # Holm-Bonferroni correction on McNemar Accuracy p-values
    p_vals_acc = [(k, pairwise_results[k]["mcnemar_test"]["mcnemar_exact_p_value"]) for k in pairwise_results]
    p_vals_acc.sort(key=lambda x: x[1])

    print("\nHOLM-BONFERRONI MULTIPLE COMPARISON CORRECTION (Accuracy - McNemar):")
    print(f"{'Comparison':<25} | {'Raw p-val':<11} | {'Alpha_adj':<10} | {'Significant (alpha=0.05)?'}")
    print("-" * 75)

    for rank, (k, p_raw) in enumerate(p_vals_acc):
        alpha_adj = 0.05 / (n_comp - rank)
        sig = p_raw <= alpha_adj
        pairwise_results[k]["holm_bonferroni_accuracy"] = {
            "rank": rank + 1,
            "alpha_adjusted": round(alpha_adj, 6),
            "is_statistically_significant": sig,
        }
        print(f"{k:<25} | {p_raw:<11.6f} | {alpha_adj:<10.6f} | {'YES' if sig else 'NO'}")

    # Save to JSON
    with open(STAGE3_DIR / "stage3_1_statistical_audit.json", "w", encoding="utf-8") as f:
        json.dump(pairwise_results, f, indent=2)

    print("\n" + "=" * 95)
    print("PAIRED STATISTICAL AUDIT SUMMARY:")
    print("=" * 95)
    print(f"{'Comparison':<25} | {'Delta Macro F1':<15} | {'95% CI (Delta F1)':<22} | {'p-value':<10} | {'Conclusion'}")
    print("-" * 95)
    for m1, m2 in pairs:
        k = f"{m1}_vs_{m2}"
        r = pairwise_results[k]["bootstrap_paired"]
        hb = pairwise_results[k]["holm_bonferroni_f1"]
        sig_str = "Stat. Significant" if hb["is_statistically_significant"] else "NOT Significant"
        print(f"{k:<25} | {r['observed_delta_macro_f1']:<+15.4f} | [{r['ci_95_delta_macro_f1'][0]:+.4f}, {r['ci_95_delta_macro_f1'][1]:+.4f}] | {r['bootstrap_p_macro_f1']:<10.6f} | {sig_str}")
    print("=" * 95)


if __name__ == "__main__":
    main()
