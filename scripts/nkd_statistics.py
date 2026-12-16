"""Paired holdout inference with songs pairs as the sampling unit.

Rows are first averaged across stochastic seeds within each pair. All methods
are then compared on the same pair IDs. For the default lower-is-better cost,
a negative candidate-minus-reference difference favors the candidate.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def field(row, dotted_path):
    value = row
    for part in dotted_path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, dict) and isinstance(value.get("run"), dict) and part in value["run"]:
            value = value["run"][part]
        else:
            raise ValueError(f"missing metric path {dotted_path!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite metric {dotted_path!r}")
    return value


def load_pair_means(path, method, split, budget, metric):
    values = defaultdict(list)
    with path.open("r", encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            run = row.get("run", {})
            row_method = row.get("method", run.get("method"))
            if row.get("split") != split or row.get("budget_b") != budget or row_method != method:
                continue
            pair_id = row.get("pair_id", run.get("pair_id"))
            if not pair_id:
                raise ValueError(f"missing pair ID on line {line_no}")
            values[pair_id].append(field(row, metric))
    return {pair_id: statistics.fmean(rows) for pair_id, rows in values.items()}


def paired_inference(differences, bootstrap_replicates=20_000, seed=20_261_217):
    if len(differences) < 2:
        raise ValueError("at least two matched holdout pairs are required")
    observed = statistics.fmean(differences)
    rng = random.Random(seed)
    n = len(differences)
    boot = [statistics.fmean(rng.choices(differences, k=n)) for _ in range(bootstrap_replicates)]
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))]
    hi = boot[int(0.975 * (len(boot) - 1))]

    if n <= 16:
        permuted = [
            abs(sum(value * sign for value, sign in zip(differences, signs)) / n)
            for signs in itertools.product((-1.0, 1.0), repeat=n)
        ]
        p_value = sum(value >= abs(observed) - 1e-15 for value in permuted) / len(permuted)
        permutation_mode = "exact_sign_flip"
        permutation_replicates = len(permuted)
    else:
        count = 0
        for _ in range(bootstrap_replicates):
            permuted_mean = sum(value * rng.choice((-1.0, 1.0)) for value in differences) / n
            count += abs(permuted_mean) >= abs(observed) - 1e-15
        p_value = (count + 1) / (bootstrap_replicates + 1)
        permutation_mode = "monte_carlo_sign_flip"
        permutation_replicates = bootstrap_replicates
    return {
        "mean_candidate_minus_reference": observed,
        "bootstrap_ci_95": [lo, hi],
        "paired_permutation_p_two_sided": p_value,
        # Compare this, times the number of tests, with the threshold before running a study.
        "smallest_possible_p": 2 / 2**n if n <= 16 else 1 / (bootstrap_replicates + 1),
        "permutation_mode": permutation_mode,
        "permutation_replicates": permutation_replicates,
        "bootstrap_replicates": bootstrap_replicates,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="paper-bench simple_runs.jsonl")
    parser.add_argument("--candidate", required=True, help="candidate SimpleMethod snake_case name")
    parser.add_argument("--reference", required=True, help="reference SimpleMethod snake_case name")
    parser.add_argument("--budget", type=int, required=True, help="render budget B for this comparison")
    parser.add_argument("--split", default="holdout", choices=("tuning", "holdout"))
    parser.add_argument("--metric", default="best.j_proxy_v2", help="numeric JSON field, defaulting to objective cost")
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_261_217)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.candidate == args.reference:
        parser.error("candidate and reference methods must differ")

    candidate = load_pair_means(args.input, args.candidate, args.split, args.budget, args.metric)
    reference = load_pair_means(args.input, args.reference, args.split, args.budget, args.metric)
    pair_ids = sorted(candidate.keys() & reference.keys())
    differences = [candidate[pair_id] - reference[pair_id] for pair_id in pair_ids]
    inference = paired_inference(differences, args.bootstrap, args.seed)
    report = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "split": args.split,
        "budget_b": args.budget,
        "metric": args.metric,
        "direction": "lower_is_better",
        "candidate_method": args.candidate,
        "reference_method": args.reference,
        "pair_count": len(pair_ids),
        "pair_ids": pair_ids,
        "candidate_seed_mean_by_pair": {pair_id: candidate[pair_id] for pair_id in pair_ids},
        "reference_seed_mean_by_pair": {pair_id: reference[pair_id] for pair_id in pair_ids},
        "paired_difference_by_pair": dict(zip(pair_ids, differences)),
        **inference,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"{args.candidate} - {args.reference} on {len(pair_ids)} {args.split} pairs "
        f"at B={args.budget}: {inference['mean_candidate_minus_reference']:+.6f} "
        f"(95% paired bootstrap CI {inference['bootstrap_ci_95'][0]:+.6f}, "
        f"{inference['bootstrap_ci_95'][1]:+.6f}), "
        f"two-sided paired permutation p={inference['paired_permutation_p_two_sided']:.6f}"
    )


if __name__ == "__main__":
    main()
