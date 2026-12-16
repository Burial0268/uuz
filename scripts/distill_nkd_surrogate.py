#!/usr/bin/env python3
"""
UUZ §2.5 Offline Non-Neural Knowledge Distillation (NKD) Trainer.

Prepare artist-disjoint splits in the source manifest before dumping teacher rows.
Supply --manifest to keep pairs with shared artists together in validation folds.
  - Trains only on `split == "tuning"` and checks for overlapping pair IDs.
  - Optionally reports Teacher-Student rank agreement and per-pair Top-K regret
    for `split == "holdout"` pairs after fitting the final student.
  - Compares 0-neural-weight Student families (pure NumPy, zero ML framework):
      1. Ridge linear regressor (20 features for v6, 24 for v7)
      2. Shallow Depth-3 Gradient Boosted Regression Trees (16 trees, pure arithmetic)
      3. Hybrid Ridge + Depth-3 GBDT Student (selected on grouped tuning CV)
      4. Ridge for rendered v6 score plus exact source costs (v7 only)
  - Reports an optional tuning-only ablation on the same folds and rendered target.
  - Exports the selected pure-arithmetic Student as JSON for Rust runtime inference.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import unicodedata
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
V6 = "uuz_v6_full"
V7 = "uuz_v7_continuity"
SCHEMAS = {
    V6: FEATURE_NAMES,
    V7: FEATURE_NAMES + ["intro_loss", "outro_loss", "phrase_cut", "energy_discontinuity"],
}
PAIR_SCORE_INDEX = FEATURE_NAMES.index("pair_score_total")
# Frozen with continuity_objective in src/alice/fitness.rs. Only safe rows enter fitting.
V7_BASE_WEIGHTS = np.array([0.75, 0.08, 0.06, 0.07, 0.04], dtype=np.float64)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Assign tied values the midpoint of their occupied ranks."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts - 1) / 2
    return ranks[inverse]


def spearman(xs, ys) -> float:
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if len(xs) < 2:
        return 0.0
    rx = average_ranks(xs)
    ry = average_ranks(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def kendall_tau_b(xs, ys) -> float:
    """Kendall tau-b with ties, for within-pair candidate rankings."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(xs)):
        dx = np.sign(xs[i + 1:] - xs[i])
        dy = np.sign(ys[i + 1:] - ys[i])
        concordant += int(np.count_nonzero((dx * dy) > 0))
        discordant += int(np.count_nonzero((dx * dy) < 0))
        ties_x += int(np.count_nonzero((dx == 0) & (dy != 0)))
        ties_y += int(np.count_nonzero((dy == 0) & (dx != 0)))
    denom = math.sqrt((concordant + discordant + ties_x) *
                      (concordant + discordant + ties_y))
    return (concordant - discordant) / denom if denom else 0.0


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
    per_pair = {}
    for pid, items in sorted(by_pair.items()):
        p_arr = [a for a, _ in items]
        y_arr = [b for _, b in items]
        true_best = min(y_arr)
        by_pred = sorted(items, key=lambda t: t[0])
        n = len(items)
        pair_metrics = {
            "rows": len(items),
            "spearman": spearman(p_arr, y_arr),
            "kendall_tau_b": kendall_tau_b(p_arr, y_arr),
            "mae": float(np.mean(np.abs(np.asarray(p_arr) - np.asarray(y_arr)))),
        }
        for k in (4, 8):
            selected = by_pred[:min(k, n)]
            true_top = set(sorted(range(n), key=lambda i: (y_arr[i], i))[:min(k, n)])
            pred_top = set(sorted(range(n), key=lambda i: (p_arr[i], i))[:min(k, n)])
            pair_metrics[f"top{k}_regret"] = min(b for _, b in selected) - true_best
            pair_metrics[f"top{k}_recall"] = len(true_top & pred_top) / max(1, len(true_top))
        per_pair[pid] = pair_metrics
    top4 = [p["top4_regret"] for p in per_pair.values()]
    return {
        "global_spearman": spearman(preds, y),
        "mean_pair_spearman": float(np.mean([p["spearman"] for p in per_pair.values()])),
        "mean_pair_kendall_tau_b": float(np.mean([p["kendall_tau_b"] for p in per_pair.values()])),
        "mae": float(np.mean(np.abs(preds - y))),
        "rmse": float(np.sqrt(np.mean((preds - y) ** 2))),
        "mean_top4_regret": float(np.mean(top4)),
        "mean_top4_recall": float(np.mean([p["top4_recall"] for p in per_pair.values()])),
        "p90_top4_regret": float(np.percentile(top4, 90)),
        "mean_top8_regret": float(np.mean([p["top8_regret"] for p in per_pair.values()])),
        "mean_top8_recall": float(np.mean([p["top8_recall"] for p in per_pair.values()])),
        "per_pair": per_pair,
    }


def credited_artists(credit):
    """Same rule as credited_artists in src/patchouli/corpus.rs, for a casefolded credit."""
    names = re.split(r"[,&;、]|\b(?:feat\b\.?|ft\b\.?|featuring\b)", credit)
    return [name.strip() for name in names if name.strip()]


def load_manifest(path: Path):
    """Read pair credits and check the split before using any rows in a fold."""
    pairs = {}
    artist_splits = {}
    for pair in json.loads(path.read_text(encoding="utf-8"))["pairs"]:
        pid, split = pair["pair_id"], pair["split"]
        if not pid or pid in pairs or split not in ("tuning", "holdout"):
            raise ValueError(f"invalid or duplicate manifest pair {pid!r}")
        family = unicodedata.normalize("NFKC", pair["artist_family"]).casefold()
        sides = [credited_artists(side) for side in family.split("__to__")]
        if len(sides) != 2 or not all(sides):
            raise ValueError(f"invalid artist_family for {pid!r}")
        artists = sides[0] + sides[1]
        for artist in artists:
            if artist_splits.setdefault(artist, split) != split:
                raise ValueError(f"artist {artist!r} occurs in both tuning and holdout")
        pairs[pid] = split, artists
    return pairs


def validation_groups(rows, manifest):
    """Keep transitive artist connections together, including A→B, B→C, C→D."""
    tune_pairs = sorted({r["pair_id"] for r in rows})
    if manifest is None:
        return [[pid] for pid in tune_pairs]
    by_artist = defaultdict(list)
    for pid in tune_pairs:
        for artist in manifest[pid][1]:
            by_artist[artist].append(pid)
    groups = []
    seen = set()
    for pid in tune_pairs:
        if pid in seen:
            continue
        group = []
        pending = [pid]
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            group.append(current)
            for artist in manifest[current][1]:
                pending.extend(by_artist.pop(artist, []))
        groups.append(sorted(group))
    if len(groups) < 2:
        raise ValueError("cross-validation requires at least two independent tuning artist groups")
    return groups


def load_dataset(path: Path, manifest=None):
    """Hash original tuning JSONL bytes so optional evaluation rows cannot affect the model."""
    digest = hashlib.sha256()
    pair_splits = {}
    versions = set()
    fitness_version = None
    objective_weights = None
    tune_rows, hold_rows = [], []
    with path.open("rb") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            pair_id, split = row["pair_id"], row["split"]
            if not pair_id or split not in ("tuning", "holdout"):
                raise ValueError(f"invalid pair ID or split on line {line_no}")
            if pair_splits.setdefault(pair_id, split) != split:
                raise ValueError(f"pair ID {pair_id!r} occurs in both tuning and holdout")
            if manifest is not None and (pair_id not in manifest or split != manifest[pair_id][0]):
                raise ValueError(f"pair ID or split disagrees with manifest on line {line_no}")
            versions.add(row.get("analysis_version"))
            # Versionless datasets predate continuity features and always use v6.
            fitness = row.get("fitness_version", V6)
            if fitness not in SCHEMAS:
                raise ValueError(f"unsupported fitness version on line {line_no}: {fitness!r}")
            if fitness_version is not None and fitness != fitness_version:
                raise ValueError(f"mixed fitness versions on line {line_no}")
            fitness_version = fitness
            if fitness == V7:
                # The default weights have changed, so a missing value cannot be guessed.
                if row.get("objective_weights") is None:
                    raise ValueError(f"v7 row without objective_weights on line {line_no}")
                weights = np.asarray(row["objective_weights"], dtype=np.float64)
                if (
                    weights.shape != (5,)
                    or not np.isfinite(weights).all()
                    or np.any(weights < 0)
                    or abs(float(weights.sum()) - 1.0) > 1e-9
                ):
                    raise ValueError(f"invalid v7 objective weights on line {line_no}")
                if objective_weights is not None and not np.allclose(
                    objective_weights, weights, rtol=0, atol=1e-12
                ):
                    raise ValueError("mixed v7 objective weights in teacher dataset")
                objective_weights = weights
            names = SCHEMAS[fitness]
            if row.get("feature_names", names) != names or len(row["features"]) != len(names):
                raise ValueError(f"invalid feature schema for {fitness} on line {line_no}")
            if split == "tuning":
                digest.update(line)
            if not row.get("safety_passed", True):
                continue
            features = np.asarray(row["features"], dtype=np.float64)
            if features.shape != (len(names),) or not np.isfinite(features).all():
                raise ValueError(f"invalid teacher features on line {line_no}")
            if not math.isfinite(row["teacher_j_uuz"]):
                raise ValueError(f"invalid teacher score on line {line_no}")
            (tune_rows if split == "tuning" else hold_rows).append(row)

    pair_count = len({row["pair_id"] for row in tune_rows})
    if pair_count < 2:
        raise ValueError("leave-one-pair-out CV requires at least two safe tuning pairs")
    if len(versions) != 1:
        raise ValueError("mixed analysis versions in teacher dataset")
    metadata = {
        "dataset_sha256": digest.hexdigest(),
        "train_pairs": pair_count,
        "train_rows": len(tune_rows),
    }
    version = versions.pop()
    if version is not None:
        metadata["analysis_version"] = version
    if fitness_version == V7:
        metadata.update(
            fitness_version=V7,
            feature_names=SCHEMAS[V7],
            objective_weights=objective_weights.tolist(),
        )
    return tune_rows, hold_rows, metadata


def training_target(rows: list, y: np.ndarray):
    # Fit both pair and global offsets on exactly the rows visible to this fold.
    return 0.5 * y + 0.5 * within_pair_center(rows, y)


def fit_students(X: np.ndarray, target: np.ndarray):
    ridge = fit_ridge(X, target, alpha=25.0)
    trees = fit_gbdt(X, target, n_trees=16, lr=0.10, max_depth=3, min_leaf=12)
    return ridge, trees


def fit_additive_ridge(rows, X, rendered, objective_weights):
    """Fit J6 and preserve source costs exactly under the requested profile."""
    n = len(FEATURE_NAMES)
    bias, w, mean, std = fit_ridge(X[:, :n], training_target(rows, rendered), alpha=25.0)
    alpha, costs = objective_weights[0], objective_weights[1:]
    return (alpha * bias, np.r_[alpha * w, costs],
            np.r_[mean, np.zeros_like(costs)], np.r_[std, np.ones_like(costs)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True, help="Path to nkd_dataset.jsonl")
    ap.add_argument(
        "--manifest", type=Path, required=True,
        help="Required artist-disjoint source manifest for tuning folds and holdout evaluation",
    )
    ap.add_argument("--out", type=Path, help="Defaults to models/uuz_nkd_student[_v7].json by fitness")
    ap.add_argument("--cv-report", type=Path, help="Write tuning-only per-pair CV diagnostics as JSON")
    ap.add_argument("--holdout-report", type=Path, help="Write frozen-model holdout metrics and per-pair results as JSON")
    ap.add_argument("--provenance", type=Path, help="Write manifest, source, trainer, and model hashes as JSON")
    ap.add_argument(
        "--objective-weights",
        help="v7 weights [J6,intro,outro,phrase,energy] as comma-separated values",
    )
    args = ap.parse_args(argv)
    manifest = load_manifest(args.manifest)
    tune_rows, hold_rows, metadata = load_dataset(args.dataset, manifest)
    manifest_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    trainer_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        source_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        source_revision = None
    fitness = metadata.get("fitness_version", V6)
    names = SCHEMAS[fitness]
    source_objective_weights = np.asarray(
        metadata.get("objective_weights", V7_BASE_WEIGHTS), dtype=np.float64
    )
    objective_weights = source_objective_weights.copy()
    if args.objective_weights:
        try:
            objective_weights = np.asarray(
                [float(part.strip()) for part in args.objective_weights.split(",")],
                dtype=np.float64,
            )
        except ValueError as exc:
            ap.error(f"invalid --objective-weights: {exc}")
        if (
            fitness != V7
            or objective_weights.shape != (5,)
            or not np.isfinite(objective_weights).all()
            or np.any(objective_weights < 0)
            or abs(float(objective_weights.sum()) - 1.0) > 1e-9
        ):
            ap.error("v7 objective weights must be five finite nonnegative values summing to one")
    if args.out is None:
        args.out = Path("models/uuz_nkd_student_v7.json" if fitness == V7 else "models/uuz_nkd_student.json")
    if args.holdout_report is None:
        args.holdout_report = args.out.with_suffix(".holdout.json")
    if args.provenance is None:
        args.provenance = args.out.with_suffix(".provenance.json")
    paths = [p.resolve() for p in (
        args.dataset, args.manifest, args.out, args.cv_report,
        args.holdout_report, args.provenance,
    ) if p is not None]
    if len(set(paths)) != len(paths):
        ap.error("dataset, manifest, student and CV report require distinct paths")

    print(
        f"Loaded {len(tune_rows) + len(hold_rows)} safe Teacher rows "
        f"(tuning={len(tune_rows)} across {metadata['train_pairs']} pairs, "
        f"holdout={len(hold_rows)} across {len(set(r['pair_id'] for r in hold_rows))} pairs)"
    )

    X_tr = np.array([r["features"] for r in tune_rows], dtype=np.float64)
    y_tr = np.array([r["teacher_j_uuz"] for r in tune_rows], dtype=np.float64)
    rendered_target = None
    if fitness == V7:
        # Current safe rows use V7_BASE_WEIGHTS. Recover J6, then compose a
        # preregistered weight profile without touching audio or holdout data.
        if source_objective_weights[0] <= 0.0:
            ap.error("dataset v7 weights must assign positive weight to J6 to recover render labels")
        rendered_target = (
            y_tr - X_tr[:, len(FEATURE_NAMES):] @ source_objective_weights[1:]
        ) / source_objective_weights[0]
        metadata["source_objective_weights"] = source_objective_weights.tolist()
        y_tr = (
            objective_weights[0] * rendered_target
            + X_tr[:, len(FEATURE_NAMES):] @ objective_weights[1:]
        )
        metadata["objective_weights"] = objective_weights.tolist()

    groups = validation_groups(tune_rows, manifest)
    validation = "leave_one_artist_group_out" if manifest is not None else "leave_one_pair_out"
    cv_preds_lin = np.zeros(len(tune_rows))
    cv_preds_tree = np.zeros(len(tune_rows))
    cv_preds_20 = np.zeros(len(tune_rows)) if fitness == V7 else cv_preds_lin
    cv_additive = np.zeros(len(tune_rows)) if fitness == V7 else None
    for group in groups:
        val_pairs = set(group)
        tr_mask = np.array([r["pair_id"] not in val_pairs for r in tune_rows])
        va_mask = ~tr_mask
        fold_rows = [r for r in tune_rows if r["pair_id"] not in val_pairs]
        target = training_target(fold_rows, y_tr[tr_mask])
        ridge, trees = fit_students(X_tr[tr_mask], target)
        cv_preds_lin[va_mask] = predict_ridge(X_tr[va_mask], *ridge)
        cv_preds_tree[va_mask] = predict_gbdt(*trees, X_tr[va_mask])
        if fitness == V7:
            # Only features change in this ablation. Both regressions imitate J_v7.
            legacy_X = X_tr[:, :len(FEATURE_NAMES)]
            ridge_20 = fit_ridge(legacy_X[tr_mask], target, alpha=25.0)
            cv_preds_20[va_mask] = predict_ridge(legacy_X[va_mask], *ridge_20)
            additive = fit_additive_ridge(
                fold_rows, X_tr[tr_mask], rendered_target[tr_mask], objective_weights
            )
            cv_additive[va_mask] = predict_ridge(X_tr[va_mask], *additive)

    best_blend = 0.0
    best_cv_score = -1e9
    print(f"\n=== Tuning CV ({validation}, {len(groups)} folds) ===")
    baseline = eval_per_pair_metrics(tune_rows, X_tr[:, PAIR_SCORE_INDEX], y_tr)
    print(
        f"  static PairScore | pair_rho={baseline['mean_pair_spearman']:+.3f} "
        f"| top4_reg={baseline['mean_top4_regret']:.4f}"
    )
    ridge_20_metrics = eval_per_pair_metrics(tune_rows, cv_preds_20, y_tr)
    if fitness == V7:
        print(
            f"  ridge 20-D       | pair_rho={ridge_20_metrics['mean_pair_spearman']:+.3f} "
            f"| top4_reg={ridge_20_metrics['mean_top4_regret']:.4f}"
        )
    blends = {}
    for blend in [0.0, 0.25, 0.50, 0.75, 1.0]:
        cv_p = blend * cv_preds_tree + (1.0 - blend) * cv_preds_lin
        m = eval_per_pair_metrics(tune_rows, cv_p, y_tr)
        score = m["mean_pair_spearman"] - 2.0 * m["mean_top4_regret"]
        blends[f"{blend:.2f}"] = dict(m, selection_score=score)
        print(
            f"  blend_tree={blend:.2f} | pair_rho={m['mean_pair_spearman']:+.3f} "
            f"| global_rho={m['global_spearman']:+.3f} | top4_reg={m['mean_top4_regret']:.4f} "
            f"| rmse={m['rmse']:.4f}"
        )
        if score > best_cv_score:
            best_cv_score = score
            best_blend = blend

    strategy = "direct"
    selected = blends[f"{best_blend:.2f}"]
    additive_metrics = None
    if fitness == V7:
        m = eval_per_pair_metrics(tune_rows, cv_additive, y_tr)
        score = m["mean_pair_spearman"] - 2.0 * m["mean_top4_regret"]
        additive_metrics = dict(m, selection_score=score)
        print(f"  additive ridge   | pair_rho={m['mean_pair_spearman']:+.3f} "
              f"| top4_reg={m['mean_top4_regret']:.4f}")
        # Prefer the exact additive form when CV utility ties within numerical noise.
        if score >= best_cv_score - 1e-12:
            strategy = "additive_ridge"
            best_blend = 0.0
            selected = additive_metrics
        metadata["training_strategy"] = strategy

    if args.cv_report:
        report = {
            **metadata,
            "trainer_sha256": trainer_sha256,
            "fitness_version": fitness,
            "feature_names": names,
            "split": "tuning",
            "validation": validation,
            "validation_groups": groups,
            "static_pair_score": baseline,
            "ridge_20": ridge_20_metrics,
            "blends": blends,
            "additive_ridge": additive_metrics,
            "selected_blend": best_blend,
            "selected": selected,
        }
        args.cv_report.parent.mkdir(parents=True, exist_ok=True)
        args.cv_report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    # Fit final non-neural Student strictly on `tuning` split.
    (bias, w, mean, std), (base, lr, trees) = fit_students(X_tr, training_target(tune_rows, y_tr))
    if strategy == "additive_ridge":
        bias, w, mean, std = fit_additive_ridge(
            tune_rows, X_tr, rendered_target, objective_weights
        )

    # Print top interpretable linear feature weights
    print(f"\nTop Ridge Weights ({strategy}, negative = lowers J_uuz / better):")
    order = np.argsort(np.abs(w))[::-1]
    for idx in order[:10]:
        print(f"  {names[idx]:<22}: {w[idx]:+.4f}")

    model = {
        "version": "uuz_nkd_student_v3_continuity" if fitness == V7 else "uuz_nkd_student_v2_fold_local",
        "train_split": "tuning",
        **metadata,
        "objective_weights": objective_weights.tolist(),
        "training_strategy": strategy,
        "base_score": base,
        "learning_rate": lr,
        # The Rust predictor takes its linear fast path when the tree weight is zero.
        "trees": trees if best_blend else [],
        "linear_bias": bias,
        "linear_weights": [float(v) for v in w],
        "feature_mean": [float(v) for v in mean],
        "feature_std": [float(v) for v in std],
        "blend_tree_weight": best_blend,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(model, indent=2, allow_nan=False)
    args.out.write_text(text, encoding="utf-8")
    print(f"\nExported pure-arithmetic NKD Student ({len(text)/1024:.1f} KB, 0 neural weights) to: {args.out}")

    holdout_results = {}
    if not hold_rows:
        print("No safe holdout rows supplied. Skipped holdout evaluation.")
        holdout_results = {"status": "no_safe_holdout_rows", "metrics": {}}
    else:
        X_ho = np.array([r["features"] for r in hold_rows], dtype=np.float64)
        y_ho = np.array([r["teacher_j_uuz"] for r in hold_rows], dtype=np.float64)
        if fitness == V7:
            ho_j6 = (
                y_ho - X_ho[:, len(FEATURE_NAMES):] @ source_objective_weights[1:]
            ) / source_objective_weights[0]
            y_ho = (
                objective_weights[0] * ho_j6
                + X_ho[:, len(FEATURE_NAMES):] @ objective_weights[1:]
            )
        pred_lin_ho = predict_ridge(X_ho, bias, w, mean, std)
        pred_tree_ho = predict_gbdt(base, lr, trees, X_ho)
        pred_hyb_ho = best_blend * pred_tree_ho + (1.0 - best_blend) * pred_lin_ho

        print("\n=== Holdout Split Teacher-Student Agreement ===")
        for name, p in [
            ("Static PairScore (baseline)", X_ho[:, PAIR_SCORE_INDEX]),
            ("NKD RidgeLinear Student", pred_lin_ho),
            ("NKD Depth3-GBDT (16 trees)", pred_tree_ho),
            (f"NKD Selected (blend={best_blend:.2f})", pred_hyb_ho),
        ]:
            m = eval_per_pair_metrics(hold_rows, p, y_ho)
            holdout_results[name] = m
            print(
                f"  {name:<30} | pair_rho={m['mean_pair_spearman']:+.3f} "
                f"| tau_b={m['mean_pair_kendall_tau_b']:+.3f} | MAE={m['mae']:.4f} "
                f"| top4_recall={m['mean_top4_recall']:.3f} "
                f"| top4_reg={m['mean_top4_regret']:.4f} "
                f"| top8_recall={m['mean_top8_recall']:.3f} | RMSE={m['rmse']:.4f}"
            )
        holdout_results = {"status": "evaluated_once_after_fit", "metrics": holdout_results}

    holdout_report = {
        "manifest_sha256": manifest_sha256,
        "model_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "dataset_sha256_tuning_only": metadata["dataset_sha256"],
        "fitness_version": fitness,
        "split": "holdout",
        "pair_ids": sorted({r["pair_id"] for r in hold_rows}),
        "row_count": len(hold_rows),
        **holdout_results,
    }
    args.holdout_report.parent.mkdir(parents=True, exist_ok=True)
    args.holdout_report.write_text(
        json.dumps(holdout_report, indent=2, allow_nan=False), encoding="utf-8"
    )
    provenance = {
        "manifest_sha256": manifest_sha256,
        "dataset_sha256_tuning_only": metadata["dataset_sha256"],
        "trainer_sha256": trainer_sha256,
        "source_revision": source_revision,
        "fitness_version": fitness,
        "train_split": "tuning",
        "train_pairs": metadata["train_pairs"],
        "train_rows": metadata["train_rows"],
        "model_path": str(args.out),
        "model_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "cv_report_path": str(args.cv_report) if args.cv_report else None,
        "holdout_report_path": str(args.holdout_report),
        "holdout_report_sha256": hashlib.sha256(args.holdout_report.read_bytes()).hexdigest(),
    }
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.write_text(
        json.dumps(provenance, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
