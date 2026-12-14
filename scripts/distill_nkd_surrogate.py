#!/usr/bin/env python3
"""
UUZ §2.5 Offline Non-Neural Knowledge Distillation (NKD) Trainer.

Strictly obeys artist-disjoint firewall:
  - Trains ONLY on rows where `split == "tuning"` (zero holdout leakage!).
  - Evaluates Teacher-Student rank agreement (Spearman rho) and per-pair Top-K recall
    on the completely unseen `split == "holdout"` pairs.
  - Compares three 0-neural-weight Student families (pure NumPy, zero ML framework):
      1. Ridge Linear Regressor (standardized 20-D features)
      2. Shallow Depth-3 Gradient Boosted Regression Trees (16 trees, pure arithmetic)
      3. Hybrid Ridge + Depth-3 GBDT Student (selected on tuning leave-one-pair-out CV)
  - Exports the winning pure-arithmetic Student (~4 KB JSON) for Rust runtime inference.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "dur_norm",
    "exit_rem_norm",
    "entry_norm",
    "beat_synced",
    "is_plateau",
    "is_beatmix",
    "is_ringout",
    "has_bass_swap",
    "has_echo",
    "warp_cost",
    "camelot_risk",
    "texture_opening",
    "phrase_align",
    "virtual_lead_clash",
    "virtual_vocal_clash",
    "virtual_perc_clash",
    "virtual_bass_clash",
    "virtual_energy_step",
    "virtual_energy_dip",
    "pair_score_total",
]


def spearman(xs, ys) -> float:
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if len(xs) < 2:
        return 0.0
    rx = np.argsort(np.argsort(xs)).astype(np.float64)
    ry = np.argsort(np.argsort(ys)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 12.0):
    mean = X.mean(axis=0)
    raw_std = X.std(axis=0)
    # Never divide constant/near-constant features by 1e-6 (prevents out-of-distribution blowup).
    std = np.where(raw_std < 1e-3, 1.0, raw_std)
    Xn = (X - mean) / std
    d = Xn.shape[1]
    A = Xn.T @ Xn + alpha * np.eye(d)
    b = Xn.T @ (y - y.mean())
    w = np.linalg.solve(A, b)
    bias = float(y.mean())
    return bias, w, mean, std


def within_pair_center(rows: list, y: np.ndarray) -> np.ndarray:
    """Subtract per-pair mean Teacher score so NKD focuses on within-pair ranking."""
    sums = defaultdict(float)
    cnts = defaultdict(int)
    for r, val in zip(rows, y):
        sums[r["pair_id"]] += float(val)
        cnts[r["pair_id"]] += 1
    means = {pid: sums[pid] / cnts[pid] for pid in sums}
    global_mean = float(np.mean(y))
    return np.array([float(val) - means[r["pair_id"]] + global_mean for r, val in zip(rows, y)], dtype=np.float64)


def predict_ridge(X: np.ndarray, bias: float, w: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return bias + ((X - mean) / std) @ w


def fit_depth_tree(X: np.ndarray, resid: np.ndarray, max_depth: int = 3, min_leaf: int = 12):
    """Exact greedy CART regression tree in pure NumPy, flattened to Rust `NkdTree` format."""
    nodes = []

    def build(idxs: np.ndarray, depth: int) -> int:
        node_id = len(nodes)
        val = float(np.mean(resid[idxs])) if len(idxs) else 0.0
        nodes.append({"feature": -1, "threshold": 0.0, "value": val, "left": 0, "right": 0})
        if depth >= max_depth or len(idxs) < min_leaf * 2:
            return node_id

        parent_var = float(np.sum((resid[idxs] - val) ** 2))
        best_gain = 1e-7
        best_split = None
        X_sub = X[idxs]
        r_sub = resid[idxs]

        for f in range(X.shape[1]):
            col = X_sub[:, f]
            uniq = np.unique(col)
            if len(uniq) < 2:
                continue
            # Check up to 12 quantile thresholds per feature for fast exact splitting.
            if len(uniq) > 12:
                qs = np.linspace(0.1, 0.9, 12)
                thresholds = np.unique(np.quantile(col, qs))
            else:
                thresholds = 0.5 * (uniq[:-1] + uniq[1:])
            for thr in thresholds:
                left_mask = col <= thr
                n_l = int(np.sum(left_mask))
                n_r = len(idxs) - n_l
                if n_l < min_leaf or n_r < min_leaf:
                    continue
                r_l = r_sub[left_mask]
                r_r = r_sub[~left_mask]
                ml = float(np.mean(r_l))
                mr = float(np.mean(r_r))
                err = float(np.sum((r_l - ml) ** 2) + np.sum((r_r - mr) ** 2))
                gain = parent_var - err
                if gain > best_gain:
                    best_gain = gain
                    best_split = (f, float(thr), idxs[left_mask], idxs[~left_mask])

        if best_split is None:
            return node_id
        f, thr, l_idx, r_idx = best_split
        left_id = build(l_idx, depth + 1)
        right_id = build(r_idx, depth + 1)
        nodes[node_id] = {
            "feature": int(f),
            "threshold": thr,
            "value": val,
            "left": left_id,
            "right": right_id,
        }
        return node_id

    build(np.arange(len(X)), 0)
    return {"nodes": nodes}


def predict_tree(tree: dict, X: np.ndarray) -> np.ndarray:
    nodes = tree["nodes"]
    out = np.empty(len(X), dtype=np.float64)
    for i in range(len(X)):
        idx = 0
        row = X[i]
        for _ in range(16):
            node = nodes[idx]
            f = node["feature"]
            if f < 0:
                out[i] = node["value"]
                break
            idx = node["left"] if row[f] <= node["threshold"] else node["right"]
        else:
            out[i] = nodes[idx]["value"]
    return out


def fit_gbdt(X: np.ndarray, y: np.ndarray, n_trees: int = 16, lr: float = 0.12, max_depth: int = 3, min_leaf: int = 12):
    base = float(np.mean(y))
    pred = np.full(len(y), base, dtype=np.float64)
    trees = []
    for _ in range(n_trees):
        resid = y - pred
        tree = fit_depth_tree(X, resid, max_depth=max_depth, min_leaf=min_leaf)
        trees.append(tree)
        pred += lr * predict_tree(tree, X)
    return base, lr, trees


def predict_gbdt(base: float, lr: float, trees: list, X: np.ndarray) -> np.ndarray:
    pred = np.full(len(X), base, dtype=np.float64)
    for t in trees:
        pred += lr * predict_tree(t, X)
    return pred


def eval_per_pair_metrics(rows: list, preds: np.ndarray, y: np.ndarray):
    by_pair = defaultdict(list)
    for i, r in enumerate(rows):
        by_pair[r["pair_id"]].append((float(preds[i]), float(y[i])))
    rhos = []
    top4_regrets = []
    top8_regrets = []
    for pid, items in sorted(by_pair.items()):
        p_arr = [a for a, _ in items]
        y_arr = [b for _, b in items]
        rhos.append(spearman(p_arr, y_arr))
        true_best = min(y_arr)
        by_pred = sorted(items, key=lambda t: t[0])
        top4_best = min(b for _, b in by_pred[:4])
        top8_best = min(b for _, b in by_pred[:8])
        top4_regrets.append(top4_best - true_best)
        top8_regrets.append(top8_best - true_best)
    return {
        "global_spearman": spearman(preds, y),
        "mean_pair_spearman": float(np.mean(rhos)) if rhos else 0.0,
        "rmse": float(np.sqrt(np.mean((preds - y) ** 2))),
        "mean_top4_regret": float(np.mean(top4_regrets)) if top4_regrets else 0.0,
        "mean_top8_regret": float(np.mean(top8_regrets)) if top8_regrets else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True, help="Path to nkd_dataset.jsonl")
    ap.add_argument("--out", type=Path, default=Path("models/uuz_nkd_student.json"))
    args = ap.parse_args()

    raw_rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [r for r in raw_rows if r.get("safety_passed", True)]
    tune_rows = [r for r in rows if r["split"] == "tuning"]
    hold_rows = [r for r in rows if r["split"] == "holdout"]

    print(
        f"Loaded {len(rows)} safe Teacher rows "
        f"(tuning={len(tune_rows)} across {len(set(r['pair_id'] for r in tune_rows))} pairs, "
        f"holdout={len(hold_rows)} across {len(set(r['pair_id'] for r in hold_rows))} pairs)"
    )

    X_tr = np.array([r["features"] for r in tune_rows], dtype=np.float64)
    y_tr = np.array([r["teacher_j_uuz"] for r in tune_rows], dtype=np.float64)
    # Within-pair centered ranking target (50% absolute + 50% within-pair relative) improves both
    # per-pair candidate ranking AND absolute calibration across unseen artist families.
    y_tr_rank = 0.5 * y_tr + 0.5 * within_pair_center(tune_rows, y_tr)
    X_ho = np.array([r["features"] for r in hold_rows], dtype=np.float64)
    y_ho = np.array([r["teacher_j_uuz"] for r in hold_rows], dtype=np.float64)

    # Leave-one-pair-out CV on TUNING ONLY to pick best blend weight (zero holdout touch!)
    tune_pairs = sorted(set(r["pair_id"] for r in tune_rows))
    cv_preds_lin = np.zeros(len(tune_rows))
    cv_preds_tree = np.zeros(len(tune_rows))
    for val_pid in tune_pairs:
        tr_mask = np.array([r["pair_id"] != val_pid for r in tune_rows])
        va_mask = ~tr_mask
        b_cv, w_cv, m_cv, s_cv = fit_ridge(X_tr[tr_mask], y_tr_rank[tr_mask], alpha=25.0)
        cv_preds_lin[va_mask] = predict_ridge(X_tr[va_mask], b_cv, w_cv, m_cv, s_cv)
        tb_cv, tlr_cv, tr_cv = fit_gbdt(
            X_tr[tr_mask], y_tr_rank[tr_mask], n_trees=16, lr=0.10, max_depth=3, min_leaf=12
        )
        cv_preds_tree[va_mask] = predict_gbdt(tb_cv, tlr_cv, tr_cv, X_tr[va_mask])

    best_blend = 0.0
    best_cv_score = -1e9
    print("\n=== Tuning-Only Leave-One-Pair-Out CV (Zero Holdout Leakage) ===")
    for blend in [0.0, 0.25, 0.50, 0.75, 1.0]:
        cv_p = blend * cv_preds_tree + (1.0 - blend) * cv_preds_lin
        m = eval_per_pair_metrics(tune_rows, cv_p, y_tr)
        score = m["mean_pair_spearman"] - 2.0 * m["mean_top4_regret"]
        print(
            f"  blend_tree={blend:.2f} | pair_rho={m['mean_pair_spearman']:+.3f} "
            f"| global_rho={m['global_spearman']:+.3f} | top4_reg={m['mean_top4_regret']:.4f} "
            f"| rmse={m['rmse']:.4f}"
        )
        if score > best_cv_score:
            best_cv_score = score
            best_blend = blend

    # Fit final non-neural Student strictly on `tuning` split.
    bias, w, mean, std = fit_ridge(X_tr, y_tr_rank, alpha=25.0)
    base, lr, trees = fit_gbdt(X_tr, y_tr_rank, n_trees=16, lr=0.10, max_depth=3, min_leaf=12)

    pred_lin_ho = predict_ridge(X_ho, bias, w, mean, std)
    pred_tree_ho = predict_gbdt(base, lr, trees, X_ho)
    pred_hyb_ho = best_blend * pred_tree_ho + (1.0 - best_blend) * pred_lin_ho

    print("\n=== Unseen Holdout Split Teacher-Student Agreement (Artist-Disjoint!) ===")
    for name, p in [
        ("Static PairScore (baseline)", X_ho[:, 19]),
        ("NKD RidgeLinear Student", pred_lin_ho),
        ("NKD Depth3-GBDT (16 trees)", pred_tree_ho),
        (f"NKD Selected (blend={best_blend:.2f})", pred_hyb_ho),
    ]:
        m = eval_per_pair_metrics(hold_rows, p, y_ho)
        print(
            f"  {name:<30} | pair_rho={m['mean_pair_spearman']:+.3f} "
            f"| global_rho={m['global_spearman']:+.3f} "
            f"| top4_reg={m['mean_top4_regret']:.4f} | top8_reg={m['mean_top8_regret']:.4f} "
            f"| rmse={m['rmse']:.4f}"
        )

    # Print top interpretable linear feature weights
    print("\nTop Ridge Standardized Feature Weights (negative = lowers J_uuz / better):")
    order = np.argsort(np.abs(w))[::-1]
    for idx in order[:10]:
        print(f"  {FEATURE_NAMES[idx]:<22}: {w[idx]:+.4f}")

    model = {
        "version": "uuz_nkd_student_v1_tuning_only",
        "train_split": "tuning",
        "base_score": base,
        "learning_rate": lr,
        "trees": trees,
        "linear_bias": bias,
        "linear_weights": [float(v) for v in w],
        "feature_mean": [float(v) for v in mean],
        "feature_std": [float(v) for v in std],
        "blend_tree_weight": best_blend,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(model, indent=2)
    args.out.write_text(text, encoding="utf-8")
    print(f"\nExported pure-arithmetic NKD Student ({len(text)/1024:.1f} KB, 0 neural weights) to: {args.out}")


if __name__ == "__main__":
    main()
