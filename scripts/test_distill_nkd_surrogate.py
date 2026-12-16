"""Exercise the NKD trainer with synthetic labels and no local music."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__:
    from . import distill_nkd_surrogate as trainer
else:
    import distill_nkd_surrogate as trainer


def pair_rows(pair_id, offset, split="tuning"):
    return [
        {
            "analysis_version": "test_v4",
            "pair_id": pair_id,
            "split": split,
            "features": [i * 0.1] + [0.0] * (len(trainer.FEATURE_NAMES) - 1),
            "teacher_j_uuz": offset + i * 0.1,
            "safety_passed": True,
        }
        for i in range(3)
    ]


def continuity_rows(pair_id, split="tuning"):
    # All original features are constant. Only the added intro cost can rank these rows.
    return [
        {
            "analysis_version": "test_v4",
            "fitness_version": "uuz_v7_continuity",
            "objective_weights": trainer.V7_BASE_WEIGHTS.tolist(),
            "pair_id": pair_id,
            "split": split,
            "features": [0.0] * 20 + [i / 10, 0.0, 0.0, 0.0],
            "teacher_j_uuz": i / 10,
            "safety_passed": True,
        }
        for i in range(6, 0, -1)
    ]


class DistillationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "teacher.jsonl"
        self.output = Path(temp.name) / "student.json"
        self.report = Path(temp.name) / "diagnostics" / "cv.json"
        self.rows = pair_rows("A", 0.1) + pair_rows("B", 0.7)

    def train(self, rows, report=False, pairs=None):
        self.source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        args = ["--dataset", str(self.source), "--out", str(self.output)]
        if report:
            args += ["--cv-report", str(self.report)]
        if pairs is None:
            pair_splits = {}
            for row in rows:
                pair_splits.setdefault(row["pair_id"], row["split"])
            pairs = [
                (pid, split, f"artist_{index}_a__to__artist_{index}_b")
                for index, (pid, split) in enumerate(sorted(pair_splits.items()))
            ]
        path = self.source.with_name("manifest.json")
        path.write_text(json.dumps({"pairs": [
            dict(pair_id=pid, split=split, artist_family=family) for pid, split, family in pairs
        ]}), encoding="utf-8")
        args += ["--manifest", str(path)]
        with redirect_stdout(io.StringIO()):
            trainer.main(args)
        return json.loads(self.output.read_text(encoding="utf-8"))

    def test_artist_groups_keep_transitive_connections_out_of_each_training_fold(self):
        pairs = [
            ("A", "tuning", "alice__to__Bob"),
            ("B", "tuning", "Carol__to__bob"),
            ("C", "tuning", "dave__to__CAROL"),
            ("D", "tuning", "eve__to__frank"),
        ]
        rows = [row for pid, _, _ in pairs for row in continuity_rows(pid)]
        with patch.object(trainer, "fit_students", wraps=trainer.fit_students) as fit:
            self.train(rows, report=True, pairs=pairs)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(report["validation"], "leave_one_artist_group_out")
        self.assertEqual(report["validation_groups"], [["A", "B", "C"], ["D"]])
        self.assertEqual([len(call.args[0]) for call in fit.call_args_list], [6, 18, 24])

    def test_manifest_rejects_artist_leakage_invalid_groups_and_split_disagreements(self):
        a = ("A", "tuning", "alice__to__bob")
        b = ("B", "tuning", "eve__to__frank")
        for pairs, error in [
            ([a, b, ("C", "holdout", "Bob__to__dave")], "both tuning and holdout"),
            ([a, b, ("C", "holdout", "Zoe feat. Bob & Cy__to__dave")], "both tuning and holdout"),
            ([a, ("B", "tuning", "Bob__to__dave")], "two independent tuning artist groups"),
            ([a, ("B", "holdout", "eve__to__frank")], "disagrees with manifest"),
            ([a], "disagrees with manifest"),
            ([a, b, b], "duplicate manifest pair"),
            ([a, ("B", "tuning", "missing delimiter")], "invalid artist_family"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.train(self.rows, pairs=pairs)
        self.assertFalse(self.output.exists())

    def test_v7_default_output_keeps_existing_v6_model(self):
        rows = continuity_rows("A") + continuity_rows("B")
        self.source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        manifest = self.source.with_name("manifest.json")
        manifest.write_text(json.dumps({"pairs": [
            dict(pair_id=pid, split="tuning", artist_family=f"{pid}_a__to__{pid}_b")
            for pid in ("A", "B")
        ]}), encoding="utf-8")
        with chdir(self.source.parent), redirect_stdout(io.StringIO()):
            existing = Path("models/uuz_nkd_student.json")
            existing.parent.mkdir()
            existing.write_bytes(b"v6")
            trainer.main(["--dataset", str(self.source), "--manifest", str(manifest)])
            self.assertTrue(Path("models/uuz_nkd_student_v7.json").is_file())
            self.assertEqual(existing.read_bytes(), b"v6")

    def test_continuity_features_improve_same_fold_ranking_on_synthetic_target(self):
        model = self.train(continuity_rows("A") + continuity_rows("B"), report=True)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(model["fitness_version"], "uuz_v7_continuity")
        self.assertEqual(model["version"], "uuz_nkd_student_v3_continuity")
        self.assertEqual(len(model["linear_weights"]), 24)
        self.assertEqual(model["feature_names"][:20], trainer.FEATURE_NAMES)
        self.assertEqual(model["feature_names"][20:],
                         ["intro_loss", "outro_loss", "phrase_cut", "energy_discontinuity"])
        self.assertEqual(report["feature_names"], model["feature_names"])
        self.assertEqual(report["selected_blend"], model["blend_tree_weight"])
        self.assertEqual(report["selected"], report["additive_ridge"])
        self.assertEqual(report["static_pair_score"]["mean_pair_spearman"], 0)
        self.assertEqual(report["ridge_20"]["mean_pair_spearman"], 0)
        self.assertAlmostEqual(report["ridge_20"]["mean_top4_regret"], 0.2)
        self.assertAlmostEqual(report["selected"]["mean_pair_spearman"], 1)
        self.assertEqual(report["selected"]["mean_top4_regret"], 0)
        self.assertEqual(report["selected"]["p90_top4_regret"], 0)
        self.assertEqual(set(report["selected"]["per_pair"]), {"A", "B"})

    def test_v7_holdout_rows_cannot_change_cv_diagnostics_or_model(self):
        tuning = continuity_rows("A") + continuity_rows("B")
        model = self.train(tuning, report=True)
        report = self.report.read_bytes()
        self.assertEqual(model, self.train(tuning + continuity_rows("C", "holdout"), report=True))
        self.assertEqual(report, self.report.read_bytes())

    def test_additive_ridge_keeps_known_costs_exact_in_unseen_columns(self):
        rows = continuity_rows("A") + continuity_rows("B")
        for row in rows:
            idx = len(trainer.FEATURE_NAMES) + int(row["pair_id"] == "B")
            value = row["features"][20]
            row["features"][20] = 0.0
            row["features"][idx] = value
            row["teacher_j_uuz"] = float(
                trainer.V7_BASE_WEIGHTS[0] * 0.3
                + trainer.V7_BASE_WEIGHTS[idx - len(trainer.FEATURE_NAMES) + 1] * value
            )
        model = self.train(rows, report=True)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(model["training_strategy"], "additive_ridge")
        self.assertEqual(report["selected"], report["additive_ridge"])
        self.assertEqual(model["trees"], [])
        self.assertEqual(model["linear_weights"][20:], trainer.V7_BASE_WEIGHTS[1:].tolist())
        self.assertEqual(model["feature_mean"][20:], [0.0] * 4)
        self.assertEqual(model["feature_std"][20:], [1.0] * 4)
        self.assertAlmostEqual(model["linear_bias"], trainer.V7_BASE_WEIGHTS[0] * 0.3)
        self.assertAlmostEqual(report["selected"]["rmse"], 0.0)

    def test_weight_profile_reconstructs_j6_and_keeps_analytical_terms_exact(self):
        weights = [0.80, 0.06, 0.05, 0.06, 0.03]
        rows = continuity_rows("A") + continuity_rows("B")
        for row in rows:
            intro = row["features"][20]
            row["teacher_j_uuz"] = float(
                trainer.V7_BASE_WEIGHTS[0] * 0.3 + trainer.V7_BASE_WEIGHTS[1] * intro
            )
        self.source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        args = [
            "--dataset", str(self.source), "--out", str(self.output),
            "--cv-report", str(self.report),
            "--manifest", str(self.source.with_name("manifest.json")),
            "--objective-weights", ",".join(map(str, weights)),
        ]
        Path(args[args.index("--manifest") + 1]).write_text(json.dumps({"pairs": [
            dict(pair_id=pid, split="tuning", artist_family=f"{pid}_a__to__{pid}_b")
            for pid in ("A", "B")
        ]}), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            trainer.main(args)
        model = json.loads(self.output.read_text(encoding="utf-8"))
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(model["objective_weights"], weights)
        self.assertEqual(model["training_strategy"], "additive_ridge")
        self.assertEqual(model["linear_weights"][20:], weights[1:])
        self.assertAlmostEqual(model["linear_bias"], weights[0] * 0.3)
        self.assertEqual(report["objective_weights"], weights)
        self.assertAlmostEqual(report["selected"]["rmse"], 0.0)
        for invalid in ("0.6,0.2", "0.5,0.1,0.1,0.1,0.1", "nan,0.2,0.2,0.2,0.2"):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit):
                trainer.main(args[:-2] + ["--objective-weights", invalid])

    def test_version_and_schema_mismatches_are_rejected_before_training(self):
        v7 = continuity_rows("A") + continuity_rows("B")
        for bad, error in [
            (dict(v7[0], fitness_version="v8"), "unsupported fitness"),
            ({k: v for k, v in v7[0].items() if k != "objective_weights"}, "without objective_weights"),
            (dict(v7[0], features=[0] * 20), "invalid feature schema"),
            (dict(v7[0], feature_names=["wrong"] * 24), "invalid feature schema"),
            (dict(v7[0], features=[0] * 23 + [float("inf")]), "invalid teacher features"),
            (dict(self.rows[0], safety_passed=False), "mixed fitness"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.train(v7 + [bad])
        with self.assertRaisesRegex(ValueError, "invalid feature schema"):
            self.train([dict(r, fitness_version="uuz_v6_full") for r in v7])
        self.assertFalse(self.output.exists())

    def test_explicit_v6_and_legacy_rows_share_the_original_schema(self):
        self.rows[0]["fitness_version"] = "uuz_v6_full"
        model = self.train(self.rows, report=True)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(model["version"], "uuz_nkd_student_v2_fold_local")
        self.assertEqual(len(model["linear_weights"]), 20)
        self.assertEqual(report["fitness_version"], "uuz_v6_full")
        self.assertEqual(report["ridge_20"]["per_pair"], report["blends"]["0.00"]["per_pair"])

    def test_tuning_only_exports_provenance_and_ignores_unsafe_rows(self):
        unsafe = dict(self.rows[0], safety_passed=False, teacher_j_uuz=1000)
        result = self.train(self.rows + [unsafe])
        self.assertEqual(result["train_split"], "tuning")
        self.assertEqual(result["train_pairs"], 2)
        self.assertEqual(result["train_rows"], 6)
        self.assertEqual(result["analysis_version"], "test_v4")
        self.assertEqual(result["dataset_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertAlmostEqual(result["linear_bias"], 0.5)
        self.assertEqual(result["blend_tree_weight"], 0.0)
        self.assertEqual(result["trees"], [])

    def test_each_fold_centers_only_its_training_labels(self):
        with patch.object(trainer, "fit_ridge", wraps=trainer.fit_ridge) as ridge:
            self.train(self.rows)
        # Each fold trains on a single pair, so no centering offset is needed.
        targets = [call.args[1] for call in ridge.call_args_list]
        np.testing.assert_allclose(targets[0], [0.7, 0.8, 0.9])
        np.testing.assert_allclose(targets[1], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(targets[2], [0.25, 0.35, 0.45, 0.55, 0.65, 0.75])

    def test_holdout_does_not_change_exported_student(self):
        expected = self.train(self.rows)
        self.assertEqual(self.train(self.rows + pair_rows("C", 1000, "holdout")), expected)

    def test_ranking_report_includes_error_tau_and_top_k_recall(self):
        rows = pair_rows("A", 0.0)
        metrics = trainer.eval_per_pair_metrics(
            rows, np.array([0.0, 0.1, 0.2]), np.array([0.0, 0.1, 0.2])
        )
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["mean_pair_kendall_tau_b"], 1.0)
        self.assertAlmostEqual(metrics["mean_top4_recall"], 1.0)
        self.assertAlmostEqual(metrics["mean_top8_recall"], 1.0)
        self.assertEqual(metrics["per_pair"]["A"]["top4_recall"], 1.0)

    def test_cli_requires_an_artist_disjoint_manifest(self):
        self.source.write_text("", encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            trainer.main(["--dataset", str(self.source), "--out", str(self.output)])

    def test_legacy_rows_work_but_mixed_versions_fail(self):
        legacy = [dict(row) for row in self.rows]
        for row in legacy:
            del row["analysis_version"]
        self.assertNotIn("analysis_version", self.train(legacy))
        with self.assertRaisesRegex(ValueError, "mixed analysis versions"):
            self.train(legacy + [self.rows[0]])

    def test_overlap_or_insufficient_safe_tuning_pairs_fail(self):
        with self.assertRaisesRegex(ValueError, "both tuning and holdout"):
            self.train(self.rows + pair_rows("A", 0.8, "holdout"))
        unsafe = [dict(row, safety_passed=False) for row in self.rows[3:]]
        with self.assertRaisesRegex(ValueError, "at least two safe tuning pairs"):
            self.train(self.rows[:3] + unsafe)
        self.assertFalse(self.output.exists())

    def test_spearman_uses_average_ranks_for_ties(self):
        self.assertEqual(trainer.spearman([1, 1, 1], [1, 2, 3]), 0.0)
        self.assertAlmostEqual(trainer.spearman([0, 0, 1], [2, 1, 3]), np.sqrt(0.75))


if __name__ == "__main__":
    unittest.main()
