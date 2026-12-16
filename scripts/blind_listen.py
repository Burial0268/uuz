"""Sample local tracks, package a blinded A/B test and score one completed ballot."""

import argparse
import hashlib
import json
import math
import random
import re
import secrets
import unicodedata
import wave
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def credits(path):
    """Conservative filename filter for 'Artist - Title' libraries. Review aliases separately."""
    stem = unicodedata.normalize("NFKC", path.stem).casefold()
    artist, sep, title = stem.partition(" - ")
    if not sep or not artist.strip() or not title.strip():
        raise ValueError(f"Expected Artist - Title for {path.name}")
    guests = re.search(r"\b(?:featuring|feat|ft)\b\.?\s*([^)\]]+)", title)
    credit = f"{artist},{guests[1]}" if guests else artist
    names = re.split(r"[,&;、]|\b(?:feat\b\.?|ft\b\.?|featuring\b)", credit)
    return [name.strip() for name in names if name.strip()]


def sample(directories, previous, exclude, count, seed):
    """Pick one recording per artist, then pair by a seeded shuffle without scoring audio."""
    if count < 4 or count % 4:
        raise ValueError("Use a positive multiple of four pairs for 20% repeats")
    if isinstance(directories, (str, Path)):
        directories = [Path(directories)]
    else:
        directories = [Path(path) for path in directories]
    if not directories or any(not path.is_dir() for path in directories):
        raise ValueError("Each music source must be an existing directory")
    rng = random.Random(seed)
    blocked = {unicodedata.normalize("NFKC", a).casefold().strip() for a in exclude}
    blocked_hashes = set()
    for path in previous:
        for pair in read(path)["pairs"]:
            for side in ("a", "b"):
                track_path = Path(pair[f"track_{side}_path"])
                digest = pair.get(f"track_{side}_sha256")
                if digest:
                    blocked_hashes.add(digest)
                elif track_path.is_file():
                    blocked_hashes.add(sha256(track_path))
                try:
                    blocked.update(credits(track_path))
                except ValueError:
                    if not digest and not track_path.is_file():
                        raise ValueError(
                            f"Previous track has neither parseable credits nor a usable hash: {track_path}"
                        )

    # Collapse duplicate encodings before the draw. Prefer lossless copies.
    recordings = {}
    audio_paths = sorted(path for directory in directories for path in directory.rglob("*"))
    for path in audio_paths:
        if path.is_file() and path.suffix.lower() in (".flac", ".mp3"):
            name = unicodedata.normalize("NFKC", path.stem).casefold()
            if name not in recordings or path.suffix.lower() == ".flac":
                recordings[name] = path
    pool = list(recordings.values())
    rng.shuffle(pool)
    eligible = []
    unparsed_candidate_count = 0
    for path in pool:
        try:
            names = credits(path)
        except ValueError:
            unparsed_candidate_count += 1
            continue
        if blocked.isdisjoint(names):
            digest = sha256(path)
            if digest in blocked_hashes:
                continue
            eligible.append((", ".join(names), path.resolve(), digest))
            blocked.update(names)
    if 2 * count > len(eligible):
        raise ValueError(f"Requested {count} pairs from {len(eligible)} eligible artists")
    pairs = []
    hashes = set()
    for i in range(count):
        a, b = eligible[2 * i : 2 * i + 2]
        pair = dict(pair_id=f"random_{i + 1:02}", stratum="random", split="holdout",
                    artist_family=f"{a[0]}__to__{b[0]}")
        for side, (_, path, digest) in zip("ab", (a, b)):
            if digest in hashes:
                raise ValueError(f"Duplicate source bytes at {path}")
            hashes.add(digest)
            pair[f"track_{side}_path"] = str(path)
            pair[f"track_{side}_sha256"] = digest
        pairs.append(pair)
    return dict(version="random_ab_v1", seed=seed, eligible=len(eligible), pairs=pairs,
                excluded_artists=exclude, unparsed_candidate_count=unparsed_candidate_count,
                previous_manifests=[sha256(p) for p in previous])


def schedule(pairs, methods, seed):
    """Balance primary sides and repeat sides separately. One in five trials is a repeat."""
    if len(pairs) < 4 or len(pairs) % 4 or len(set(pairs)) != len(pairs):
        raise ValueError("Use a positive multiple of four distinct pairs for 20% repeats")
    if len(set(methods)) != 2:
        raise ValueError("Choose two distinct methods")
    rng = random.Random(seed)
    primary = list(pairs)
    rng.shuffle(primary)
    arms = dict(zip(primary, [methods, methods[::-1]] * (len(pairs) // 2)))
    repeat_count = len(pairs) // 4
    extra = rng.randrange(2)
    repeats = []
    for side in (0, 1):
        n = repeat_count // 2 + int(repeat_count % 2 and side == extra)
        repeats.extend(rng.sample(primary[side::2], n))
    # Randomize the positions of both encounters. Keep at least two intervening trials.
    order = primary + repeats
    for _ in range(1000):
        rng.shuffle(order)
        if all(order.index(p, order.index(p) + 1) - order.index(p) >= 3 for p in repeats):
            break
    else:
        raise ValueError("Could not space repeat trials")
    seen = set()
    for pair in order:
        repeat = pair in seen
        a, b = arms[pair][::-1] if repeat else arms[pair]
        yield dict(pair=pair, a=a, b=b, repeat=repeat)
        seen.add(pair)


def validate_wav(path, clip):
    if not clip["safety_passed"] or sha256(path) != clip["wav_sha256"]:
        raise ValueError(f"Unsafe or mismatched clip {path}")
    with wave.open(str(path), "rb") as audio:
        fmt = audio.getframerate(), audio.getnchannels(), audio.getsampwidth()
        frames = audio.getnframes()
        if fmt != (48000, 2, 2) or frames != round(clip["total_secs"] * 48000):
            raise ValueError(f"Unexpected audio format or duration for {path}")
    lead = round(clip["lead_secs"] * 48000)
    fade = round(clip["fade_secs"] * 48000)
    if lead <= 0 or fade <= 0 or frames - lead - fade < 6 * 48000:
        raise ValueError(f"Missing listening context for {path}")
    return lead, frames


def pcm_sha256(path, start, frames):
    with wave.open(str(path), "rb") as audio:
        audio.setpos(start)
        return hashlib.sha256(audio.readframes(frames)).hexdigest()


def cut_wav(source, target, start, frames):
    with wave.open(str(source), "rb") as audio:
        audio.setpos(start)
        params, pcm = audio.getparams(), audio.readframes(frames)
    with wave.open(str(target), "wb") as audio:
        audio.setparams(params)
        audio.writeframes(pcm)


def pack(reports, manifest, out, methods, seed):
    """Compare two methods from one report, or one method from each of two reports."""
    if len(reports) > 2:
        raise ValueError("Use one or two reports")
    data = [read(report) for report in reports]
    if any(len(set(d["seeds"])) < 10 for d in data):
        raise ValueError("Use at least ten distinct search seeds")
    if any((d["seeds"], d["budget_b"]) != (data[0]["seeds"], data[0]["budget_b"]) for d in data):
        raise ValueError("Both reports need the same seeds and render budget")
    if len(reports) == 2:
        methods = methods or ["uuz_nkd_heo"] * 2
        # The folder tells the arms apart, because both reports use the same method names.
        arms = [f"{r.resolve().parent.name}/{m}" for r, m in zip(reports, methods)]
    else:
        methods = arms = methods or ["uuz_nkd_heo", "current_planner"]
    pairs = [p["pair_id"] for p in read(manifest)["pairs"]]
    trials = list(schedule(pairs, arms, seed))
    clips = {}
    for i, (arm, method) in enumerate(zip(arms, methods)):
        source = i if len(reports) == 2 else 0
        for clip in data[source]["blind_clips"]:
            if clip["method"] != method:
                continue
            key = clip["pair_id"], arm
            if key in clips:
                raise ValueError(f"Duplicate arm {key}")
            clips[key] = dict(clip, path=reports[source].parent / clip["wav_path"])
    if set(clips) != {(pair, arm) for pair in pairs for arm in arms}:
        raise ValueError("Report does not cover exactly the requested manifest and arms")
    identical = set()
    missing = 0
    for pair in pairs:
        both = [clips[pair, arm] for arm in arms]
        windows = [validate_wav(clip["path"], clip) for clip in both]
        if len(reports) == 1 and len(set(windows)) != 1:
            raise ValueError(f"Different pre-context or duration for {pair}")
        lead = min(w[0] for w in windows)
        after = min(frames - w_lead for w_lead, frames in windows)
        if len(reports) == 2:
            # Both clips end at least 6 s after the longer of the two fades.
            needed = max(round(clip["fade_secs"] * 48000) for clip in both) + 6 * 48000
            if after < needed:
                missing = max(missing, needed)
            after = needed
        for clip, (w_lead, _) in zip(both, windows):
            clip["cut"] = w_lead - lead, lead + after
        if len({pcm_sha256(clip["path"], *clip["cut"]) for clip in both}) == 1:
            identical.add(pair)
    if missing:
        raise ValueError("Clips are too short to compare. Run paper-bench for both reports with "
                         f"--min-window-secs {math.ceil(missing / 48000)} or more")

    public = out / "listen"
    (public / "clips").mkdir(parents=True)
    session = dict(id=secrets.token_hex(8), trials=[])
    for trial in trials:
        trial["id"] = secrets.token_hex(8)
        trial["identical"] = trial["pair"] in identical
        item = dict(id=trial["id"])
        for side in ("a", "b"):
            clip = clips[trial["pair"], trial[side]]
            # Give repeats new file names, too. No labels, plans or scores enter the player.
            item[side] = f"clips/clip_{secrets.token_hex(8)}.wav"
            cut_wav(clip["path"], public / item[side], *clip["cut"])
        session["trials"].append(item)
    write(out / "key.json", dict(session=session["id"], seed=seed, methods=arms,
                                 report_sha256=[sha256(r) for r in reports], trials=trials))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (public / "index.html").write_text(
        template.replace("__SESSION_JSON__", json.dumps(session)), encoding="utf-8"
    )
    print(f"{len(trials)} trials ready at {public / 'index.html'}")
    if identical:
        print(f"{len(identical)} pairs sound identical in both arms and will not count as votes")


def score(key, ballot):
    if ballot["session"] != key["session"]:
        raise ValueError("Different session")
    answers = {row["id"]: row["choice"] for row in ballot["answers"]}
    if len(answers) != len(ballot["answers"]) or set(answers) != {t["id"] for t in key["trials"]}:
        raise ValueError("Missing, duplicate or unknown trial")
    primary = {}
    consistent = []
    for trial in key["trials"]:
        choice = answers[trial["id"]]
        if choice not in ("a", "b", "tie"):
            raise ValueError("Incomplete or invalid ballot")
        decision = "tie" if choice == "tie" else trial[choice]
        if trial.get("identical"):
            # Nothing to prefer, so neither a vote nor a consistency check.
            primary[trial["pair"]] = "identical"
        elif trial["repeat"]:
            consistent.append(decision == primary[trial["pair"]])
        else:
            primary[trial["pair"]] = decision
    counts = Counter(primary.values())
    return dict(preferences={m: counts[m] for m in [*key["methods"], "tie"]},
                identical_pairs=counts["identical"],
                repeat_agreements=sum(consistent), repeat_count=len(consistent), by_pair=primary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    draw = sub.add_parser("sample")
    draw.add_argument("--dir", required=True, type=Path, action="append")
    draw.add_argument("--previous", required=True, type=Path, action="append")
    draw.add_argument("--exclude-artist", action="append", default=[])
    draw.add_argument("--pairs", type=int, default=8)
    build = sub.add_parser("pack")
    build.add_argument("--report", type=Path, required=True, action="append",
                       help="repeat to compare two reports, such as v7 and v6")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--methods", nargs=2,
                       help="two methods of one report, or one method for each report")
    for cmd in (draw, build):
        cmd.add_argument("--seed", type=int, default=secrets.randbits(48))
        cmd.add_argument("--out", type=Path, required=True)
    tally = sub.add_parser("score")
    tally.add_argument("--key", required=True, type=Path)
    tally.add_argument("--answers", required=True, type=Path)
    args = parser.parse_args()
    if args.cmd == "sample":
        result = sample(args.dir, args.previous, args.exclude_artist, args.pairs, args.seed)
        write(args.out / "manifest.json", result)
        print(f"Selected {args.pairs} pairs from {result['eligible']} eligible artists")
    elif args.cmd == "pack":
        pack(args.report, args.manifest, args.out, args.methods, args.seed)
    else:
        print(json.dumps(score(read(args.key), read(args.answers)), indent=2))


if __name__ == "__main__":
    main()
