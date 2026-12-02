"""Stage 3.1.1 Group-Aware Statistical Validation Script."""

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

STAGE3_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
MANIFEST_CSV = STAGE3_DIR / "track_a_manifest.csv"
REPRO_JSON = STAGE3_DIR / "stage3_1_reproduction_audit.json"


def mcnemar_exact_test(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray) -> dict:
    correct1 = (y_pred1 == y_true)
    correct2 = (y_pred2 == y_true)
    b = int(np.sum(correct1 & (~correct2)))
    c = int(np.sum((~correct1) & correct2))
    n_discordant = b + c
    if n_discordant == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(b, n_discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "b": b,
        "c": c,
        "n_discordant": n_discordant,
        "p_value": p_val,
    }


def compute_fast_macro_f1(yt_mat: np.ndarray, yp_mat: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Vectorized macro F1 calculation across bootstrap samples."""
    f1s = []
    for c in classes:
        tp = np.sum((yp_mat == c) & (yt_mat == c), axis=1)
        fp = np.sum((yp_mat == c) & (yt_mat != c), axis=1)
        fn = np.sum((yp_mat != c) & (yt_mat == c), axis=1)
        denom = 2 * tp + fp + fn
        f1_c = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1e-9), 0.0)
        f1s.append(f1_c)
    return np.mean(np.array(f1s), axis=0)


def paired_experiment_bootstrap(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    N = len(y_true)
    classes = np.unique(y_true)

    orig_diff_f1 = f1_score(y_true, y_pred1, average="macro", zero_division=0) - f1_score(y_true, y_pred2, average="macro", zero_division=0)
    orig_diff_acc = accuracy_score(y_true, y_pred1) - accuracy_score(y_true, y_pred2)

    boot_idx = rng.choice(N, size=(n_bootstrap, N), replace=True)
    yt_mat = y_true[boot_idx]
    yp1_mat = y_pred1[boot_idx]
    yp2_mat = y_pred2[boot_idx]

    acc1 = np.mean(yp1_mat == yt_mat, axis=1)
    acc2 = np.mean(yp2_mat == yt_mat, axis=1)
    diff_acc = acc1 - acc2

    f1_1 = compute_fast_macro_f1(yt_mat, yp1_mat, classes)
    f1_2 = compute_fast_macro_f1(yt_mat, yp2_mat, classes)
    diff_f1 = f1_1 - f1_2

    # Two-sided empirical p-values
    p_f1 = 2.0 * min(np.mean(diff_f1 <= 0), np.mean(diff_f1 >= 0))
    p_f1 = min(max(float(p_f1), 1.0 / n_bootstrap), 1.0)

    p_acc = 2.0 * min(np.mean(diff_acc <= 0), np.mean(diff_acc >= 0))
    p_acc = min(max(float(p_acc), 1.0 / n_bootstrap), 1.0)

    return {
        "observed_delta_f1": float(orig_diff_f1),
        "ci_95_f1": [float(np.percentile(diff_f1, 2.5)), float(np.percentile(diff_f1, 97.5))],
        "p_val_f1": float(p_f1),
        "observed_delta_acc": float(orig_diff_acc),
        "ci_95_acc": [float(np.percentile(diff_acc, 2.5)), float(np.percentile(diff_acc, 97.5))],
        "p_val_acc": float(p_acc),
    }


def cluster_bootstrap_by_subtype(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap resampling by scenario sub_type clusters."""
    rng = np.random.RandomState(seed)
    classes = np.unique(y_true)
    subtypes = df_test["sub_type"].unique()
    n_clusters = len(subtypes)

    cluster_indices = {st: df_test.index[df_test["sub_type"] == st].to_numpy() for st in subtypes}

    orig_diff_f1 = f1_score(y_true, y_pred1, average="macro", zero_division=0) - f1_score(y_true, y_pred2, average="macro", zero_division=0)

    diff_f1_samples = []
    for _ in range(n_bootstrap):
        sampled_clusters = rng.choice(subtypes, size=n_clusters, replace=True)
        boot_idx = np.concatenate([cluster_indices[st] for st in sampled_clusters])

        yt_b = y_true[boot_idx]
        yp1_b = y_pred1[boot_idx]
        yp2_b = y_pred2[boot_idx]

        f1_1 = f1_score(yt_b, yp1_b, average="macro", zero_division=0)
        f1_2 = f1_score(yt_b, yp2_b, average="macro", zero_division=0)
        diff_f1_samples.append(f1_1 - f1_2)

    diff_f1_arr = np.array(diff_f1_samples)
    p_f1 = 2.0 * min(np.mean(diff_f1_arr <= 0), np.mean(diff_f1_arr >= 0))
    p_f1 = min(max(float(p_f1), 1.0 / n_bootstrap), 1.0)

    return {
        "observed_delta_f1": float(orig_diff_f1),
        "ci_95_cluster_f1": [float(np.percentile(diff_f1_arr, 2.5)), float(np.percentile(diff_f1_arr, 97.5))],
        "p_val_cluster_f1": float(p_f1),
        "n_clusters": int(n_clusters),
    }


def main():
    print("=" * 80)
    print("STAGE 3.1.1: GROUP-AWARE STATISTICAL RECONCILIATION")
    print("=" * 80)

    df = pd.read_csv(MANIFEST_CSV)
    print("\n1. MANIFEST STRUCTURE AUDIT:")
    print(f"Total Rows: {len(df)}")
    print(f"Total Unique Experiment IDs: {df['experiment_id'].nunique()}")
    print("Split breakdown (Experiment Groups and Windows):")
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        print(f"  Split '{sp}': {sub['experiment_id'].nunique()} independent experiment groups, {len(sub)} windows (Windows/Group = {len(sub)/sub['experiment_id'].nunique():.1f})")

    tr_exps = set(df[df["split"] == "train"]["experiment_id"])
    va_exps = set(df[df["split"] == "val"]["experiment_id"])
    te_exps = set(df[df["split"] == "test"]["experiment_id"])
    print("\nGroup Partition Disjointness Check:")
    print(f"  Train & Val Overlap : {len(tr_exps & va_exps)} groups")
    print(f"  Train & Test Overlap: {len(tr_exps & te_exps)} groups")
    print(f"  Val & Test Overlap  : {len(va_exps & te_exps)} groups")

    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    classes = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
    le = LabelEncoder()
    le.fit(classes)
    y_test = le.transform(test_df["ground_truth"])

    with open(REPRO_JSON, "r", encoding="utf-8") as f:
        repro = json.load(f)

    preds = {
        "PCA": np.array(repro["Rep B (PCA)"]["y_pred"]),
        "Engineered": np.array(repro["Rep A (Engineered)"]["y_pred"]),
        "TCN-D16": np.array(repro["Rep C (TCN-D16)"]["y_pred"]),
        "TCN-D8": np.array(repro["Rep D (Original TCN-D8)"]["y_pred"]),
    }

    pairs = [
        ("PCA", "TCN-D8"),
        ("Engineered", "TCN-D8"),
        ("PCA", "TCN-D16"),
        ("Engineered", "TCN-D16"),
        ("TCN-D16", "TCN-D8"),
        ("PCA", "Engineered"),
    ]

    print("\n2. GROUP-LEVEL & CLUSTER-LEVEL STATISTICAL EVALUATION:")
    results = {}
    for m1, m2 in pairs:
        pair_key = f"{m1}_vs_{m2}"
        # 1. Experiment-level bootstrap (since windows/exp = 1, each resampled unit is an experiment)
        boot_res = paired_experiment_bootstrap(y_test, preds[m1], preds[m2], n_bootstrap=10000, seed=42)
        # 2. Cluster bootstrap by scenario sub_type (17 clusters)
        clust_res = cluster_bootstrap_by_subtype(test_df, y_test, preds[m1], preds[m2], n_bootstrap=10000, seed=42)
        # 3. McNemar exact test
        mcnemar_res = mcnemar_exact_test(y_test, preds[m1], preds[m2])

        results[pair_key] = {
            "experiment_bootstrap": boot_res,
            "subtype_cluster_bootstrap": clust_res,
            "mcnemar": mcnemar_res,
        }

    # Holm-Bonferroni correction on experiment bootstrap p-values
    p_vals_f1 = [results[f"{m1}_vs_{m2}"]["experiment_bootstrap"]["p_val_f1"] for m1, m2 in pairs]
    sorted_idx = np.argsort(p_vals_f1)
    k = len(pairs)
    print("\n" + "=" * 90)
    print("PAIRWISE STATISTICAL SUMMARY (Experiment Bootstrap & Subtype Cluster Bootstrap):")
    print("=" * 90)
    print(f"{'Comparison':<22} | {'Delta F1':<9} | {'Exp-Level 95% CI':<20} | {'Cluster 95% CI':<20} | {'p-val':<9} | {'Sig?'}")
    print("-" * 90)

    for rank, idx in enumerate(sorted_idx):
        m1, m2 = pairs[idx]
        key = f"{m1}_vs_{m2}"
        r = results[key]
        delta_f1 = r["experiment_bootstrap"]["observed_delta_f1"]
        ci_exp = f"[{r['experiment_bootstrap']['ci_95_f1'][0]:+.4f}, {r['experiment_bootstrap']['ci_95_f1'][1]:+.4f}]"
        ci_clust = f"[{r['subtype_cluster_bootstrap']['ci_95_cluster_f1'][0]:+.4f}, {r['subtype_cluster_bootstrap']['ci_95_cluster_f1'][1]:+.4f}]"
        p_val = r["experiment_bootstrap"]["p_val_f1"]
        alpha_adj = 0.05 / (k - rank)
        sig = "YES" if p_val <= alpha_adj else "NO"
        print(f"{key:<22} | {delta_f1:+.4f}   | {ci_exp:<20} | {ci_clust:<20} | {p_val:.6f} | {sig} (alpha={alpha_adj:.4f})")
    print("=" * 90)

    out_file = STAGE3_DIR / "stage3_1_1_group_statistics_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved group statistics audit to {out_file}")


if __name__ == "__main__":
    main()

