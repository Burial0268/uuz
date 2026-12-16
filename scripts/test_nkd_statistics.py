import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import nkd_statistics as stats
else:
    import nkd_statistics as stats


class PairedStatisticsTests(unittest.TestCase):
    def test_pair_is_unit_and_runs_are_averaged_before_pairing(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "simple_runs.jsonl"
            rows = []
            for method, values in [
                ("candidate", {"A": [1.0, 3.0], "B": [5.0]}),
                ("reference", {"A": [4.0], "B": [8.0, 10.0]}),
            ]:
                for pair_id, scores in values.items():
                    for score in scores:
                        rows.append({
                            "split": "holdout",
                            "budget_b": 8,
                            "method": method,
                            "pair_id": pair_id,
                            "best": {"j_proxy_v2": score},
                        })
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            candidate = stats.load_pair_means(path, "candidate", "holdout", 8, "best.j_proxy_v2")
            reference = stats.load_pair_means(path, "reference", "holdout", 8, "best.j_proxy_v2")
            self.assertEqual(candidate, {"A": 2.0, "B": 5.0})
            self.assertEqual(reference, {"A": 4.0, "B": 9.0})
            result = stats.paired_inference([candidate[p] - reference[p] for p in ("A", "B")], 100, 3)
            self.assertEqual(result["mean_candidate_minus_reference"], -3.0)
            self.assertEqual(result["permutation_mode"], "exact_sign_flip")
            self.assertEqual(result["paired_permutation_p_two_sided"], 0.5)

    def test_exact_sign_flip_p_value_and_pair_count_guard(self):
        result = stats.paired_inference([-1.0, -1.0, -1.0], bootstrap_replicates=100, seed=7)
        self.assertAlmostEqual(result["paired_permutation_p_two_sided"], 0.25)
        self.assertEqual(result["smallest_possible_p"], 0.25)
        with self.assertRaisesRegex(ValueError, "at least two"):
            stats.paired_inference([0.0])


if __name__ == "__main__":
    unittest.main()
