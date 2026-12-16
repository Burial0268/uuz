"""Offline listening package tests using synthetic files and ballots."""

import json
import tempfile
import unittest
import wave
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

    def test_credits_name_every_artist(self):
        for stem, names in [("A, B & C - T", ["a", "b", "c"]), ("A feat. B - T", ["a", "b"]),
                            ("A - T (feat. B & C)", ["a", "b", "c"]), ("Daft - Punk", ["daft"])]:
            self.assertEqual(ab.credits(Path(f"{stem}.mp3")), names)

    def test_draw_excludes_prior_audio_hashes_across_multiple_directories(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            reused = first / "0 - NewName.flac"
            reused.write_bytes(b"previous recording bytes")
            (second / "1 - NewTrack.flac").write_bytes(b"new recording bytes 1")
            (first / "2 - Another.flac").write_bytes(b"new recording bytes 2")
            (second / "3 - Third.flac").write_bytes(b"new recording bytes 3")
            (first / "4 - Fourth.flac").write_bytes(b"new recording bytes 4")
            (second / "5 - Fifth.flac").write_bytes(b"new recording bytes 5")
            (first / "6 - Sixth.flac").write_bytes(b"new recording bytes 6")
            (second / "7 - Seventh.flac").write_bytes(b"new recording bytes 7")
            (first / "8 - Eighth.flac").write_bytes(b"new recording bytes 8")
            previous = root / "previous.json"
            ab.write(previous, {"pairs": [{
                "track_a_path": "Old Artist - Old Song.flac",
                "track_b_path": "Alias Artist - New Alias.flac",
                "track_b_sha256": ab.sha256(reused),
            }]})

            manifest = ab.sample([first, second], [previous], [], 4, 9)
            selected = [Path(pair[f"track_{side}_path"]).name
                        for pair in manifest["pairs"] for side in "ab"]
            self.assertNotIn(reused.name, selected)
            self.assertEqual(len(selected), 8)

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

    def report(self, folder, leads, fades, after, sound):
        """Write one clip per pair. `sound` gives the value of every sample after the lead."""
        folder.mkdir()
        clips = []
        for i, (lead, fade, value) in enumerate(zip(leads, fades, sound)):
            path = folder / f"{i}.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((2, 2, 48000, 0, "NONE", ""))
                audio.writeframes(bytes(4 * lead * 48000) + bytes([value] * 4) * (after * 48000))
            clips.append(dict(pair_id=f"p{i}", method="uuz_nkd_heo", wav_path=path.name,
                              wav_sha256=ab.sha256(path), safety_passed=True, lead_secs=lead,
                              fade_secs=fade, total_secs=lead + after))
        ab.write(folder / "r.json", dict(seeds=list(range(10)), budget_b=8, blind_clips=clips))
        return folder / "r.json"

    def test_two_reports_are_cut_to_one_window_and_identical_pairs_get_no_vote(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab.write(root / "m.json", {"pairs": [{"pair_id": f"p{i}"} for i in range(4)]})
            v7 = self.report(root / "v7", [6, 6, 6, 6], [2, 4, 2, 2], 12, [1, 2, 3, 9])
            v6 = self.report(root / "v6", [5, 6, 6, 6], [6, 2, 2, 2], 14, [4, 5, 6, 9])
            ab.pack([v7, v6], root / "m.json", root / "out", None, 7)
            key = json.loads((root / "out/key.json").read_text(encoding="utf-8"))
            self.assertEqual(key["methods"], ["v7/uuz_nkd_heo", "v6/uuz_nkd_heo"])
            html = (root / "out/listen/index.html").read_text(encoding="utf-8")
            self.assertNotIn("v7/", html)
            # Common lead + longer fade + 6 s.
            expected = {"p0": 5 + 6 + 6, "p1": 6 + 4 + 6, "p2": 6 + 2 + 6, "p3": 6 + 2 + 6}
            lengths = Counter()
            for path in (root / "out/listen/clips").iterdir():
                with wave.open(str(path), "rb") as audio:
                    lengths[audio.getnframes() / 48000] += 1
            self.assertEqual(lengths, Counter(
                expected[t["pair"]] for t in key["trials"] for _ in "ab"))
            self.assertEqual({t["pair"] for t in key["trials"] if t["identical"]}, {"p3"})
            ballot = dict(session=key["session"], answers=[
                dict(id=t["id"], choice="a" if t["a"].startswith("v7") else "b")
                for t in key["trials"]])
            result = ab.score(key, ballot)
            self.assertEqual(result["preferences"],
                             {"v7/uuz_nkd_heo": 3, "v6/uuz_nkd_heo": 0, "tie": 0})
            self.assertEqual(result["identical_pairs"], 1)

    def test_two_reports_must_match_and_reach_past_the_longer_fade(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab.write(root / "m.json", {"pairs": [{"pair_id": f"p{i}"} for i in range(4)]})
            v7 = self.report(root / "v7", [6] * 4, [2] * 4, 12, range(1, 5))
            v6 = self.report(root / "v6", [6] * 4, [9] * 4, 15, range(5, 9))
            with self.assertRaisesRegex(ValueError, "--min-window-secs 15"):
                ab.pack([v7, v6], root / "m.json", root / "out", None, 7)
            self.assertFalse((root / "out").exists())
            data = json.loads(v6.read_text(encoding="utf-8"))
            v6.write_text(json.dumps(dict(data, budget_b=4)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same seeds and render budget"):
                ab.pack([v7, v6], root / "m.json", root / "out", None, 7)


if __name__ == "__main__":
    unittest.main()
