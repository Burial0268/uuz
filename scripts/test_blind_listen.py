"""Offline listening package tests using synthetic files and ballots."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

if __package__:
    from . import blind_listen as ab
else:
    import blind_listen as ab


class ListeningTests(unittest.TestCase):
    def test_draw_excludes_prior_artists_guests_and_duplicate_recordings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old = root / "old.json"
            ab.write(old, {"pairs": [{"track_a_path": "X - Old.mp3", "track_b_path": "Y - V.flac"}]})
            names = [f"{i} - Title.flac" for i in range(8)]
            names += ["0 - Title.mp3", "1 - Other.mp3", "x - New.flac", "Z - T (feat. Y).flac"]
            for name in names:
                (root / name).write_text(name, encoding="utf-8")
            result = ab.sample(root, [old], [], 4, 42)
            self.assertEqual(result, ab.sample(root, [old], [], 4, 42))
            self.assertEqual(result["eligible"], 8)
            paths = [Path(p[f"track_{s}_path"]) for p in result["pairs"] for s in "ab"]
            self.assertEqual({ab.credits(p)[0] for p in paths}, set("01234567"))
            self.assertNotIn("0 - Title.mp3", [p.name for p in paths])

    def test_trials_are_balanced_and_repeats_are_spaced_and_reversed(self):
        for seed in range(20):
            trials = list(ab.schedule(range(8), ["first", "second"], seed))
            self.assertEqual(Counter(t["a"] for t in trials), {"first": 5, "second": 5})
            primary = {}
            for i, t in enumerate(trials):
                if not t["repeat"]:
                    primary[t["pair"]] = (i, t)
                else:
                    j, original = primary[t["pair"]]
                    self.assertGreaterEqual(i - j, 3)
                    self.assertEqual((t["a"], t["b"]), (original["b"], original["a"]))
            self.assertEqual(len(primary), 8)

    def test_repeats_measure_consistency_without_extra_votes(self):
        trials = list(ab.schedule(range(8), ["first", "second"], 42))
        key = dict(session="test", methods=["first", "second"], trials=trials)
        answers = []
        for i, trial in enumerate(trials):
            trial["id"] = str(i)
            choice = "a" if trial["a"] == "first" else "b"
            answers.append(dict(id=str(i), choice=choice))
        ballot = dict(session="test", answers=answers)
        result = ab.score(key, ballot)
        self.assertEqual(result["preferences"], {"first": 8, "second": 0, "tie": 0})
        self.assertEqual(result["repeat_agreements"], 2)
        answers[next(i for i, t in enumerate(trials) if t["repeat"])]["choice"] = "tie"
        self.assertEqual(ab.score(key, ballot)["repeat_agreements"], 1)
        for invalid in (dict(ballot, session="other"), dict(ballot, answers=answers[:-1]),
                        dict(ballot, answers=answers + answers[:1])):
            with self.assertRaises(ValueError):
                ab.score(key, invalid)


if __name__ == "__main__":
    unittest.main()
