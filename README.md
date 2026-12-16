# UUZ

UUZ plans and renders the transition between two finished recordings, the way a DJ blends the end of one song into the start of the next. It analyzes both tracks, searches a set of candidate transitions, renders the promising ones, scores the rendered audio, and writes a WAV.

Everything runs offline on the CPU. No neural network is used when planning or rendering. UUZ does not order playlists, separate stems, or play audio live.

This is a research prototype. The results so far show how well the search minimizes its own signal-based objective. They do not show that listeners prefer the output. See the [evidence ledger](docs/PAPER_EVIDENCE_LEDGER.md).

## Build

You need:

- A recent stable Rust toolchain. The code uses let chains, so 1.88 is the minimum. Only 1.100.1 has been tested
- A C++ compiler and libclang, because the `signalsmith-stretch` dependency compiles C++ and generates bindings at build time
- Python 3 with NumPy for the scripts. `blind_listen.py` needs Python 3.11 or later, and `ml_blind_judge.py` also needs `onnxruntime`

```bash
cargo build --release --workspace
cargo test --workspace
python3 -m unittest discover -s scripts -p 'test_*.py'
```

Run the programs from the workspace root. They load the student models in `models/` by relative path. From another directory, v7 uses the copy built into the program, and v6 silently falls back to a hand-set prior.

## Mix two tracks

`youmu` reads MP3, AAC, ALAC, FLAC, Vorbis and WAV files and writes 48 kHz, 16-bit stereo WAV.

```bash
# Show tempo, key, cue points and four candidate plans. Writes no WAV.
./target/release/youmu a.flac b.mp3 --inspect

# Render the transition with 8 s of context on each side
./target/release/youmu a.flac b.mp3 -o preview.wav

# Render both songs in full, joined by the transition
./target/release/youmu a.flac b.mp3 --full -o full_mix.wav

# Choose the transition yourself, and save it
./target/release/youmu a.flac b.mp3 \
  --exit -24 --entry 8 --bars 8 --snap downbeat \
  --style plateau --tempo outgoing --bass-swap \
  --save-plan plan.json -o manual.wav

# Replay a saved plan
./target/release/youmu a.flac b.mp3 --plan plan.json --full -o full_mix.wav
```

Good to know:

- A negative `--exit` counts back from the end of the audible music in track A. Leave room for the overlap: eight bars last 16 s at 120 BPM and 21 s at 90 BPM. A transition that runs past the end of the track is rejected.
- `--bars`, `--tempo outgoing` and `--tempo match` need a detected beat grid.
- `--snap` is skipped with a note if the track has no grid. `--snap downbeat` uses plain beats if the downbeat is unknown.
- Out-of-range times are errors, but `--handoff`, `--together`, `--gain-b`, `--headroom`, `--lead` and `--tail` are clamped to their limits without a message.
- `--planner` selects `uuz` (default), `ga`, `folia`, `splayer`, `melox`, `time` or `manual`. `--budget` sets how many candidates `uuz` and `ga` may render (default 8).
- Expect seconds, not milliseconds. With two synthetic 96 s tracks on a 6-core Haswell virtual machine, planning at the default budget took about 4.5 s and analysis about 1 s. `--inspect` runs the same search, so it takes at least as long.

`youmu --help` lists every option.

### The v6 and v7 objectives

`youmu` uses v7 by default. It adds costs for music that the transition skips, for cuts through a sustained phrase, and for abrupt energy changes. In the recorded tuning runs it started the incoming song much earlier than v6 did, with somewhat larger level steps after the fade. Use `--fitness v6` for the older objective. The research commands still default to v6 or older. [Research log, section 8](docs/RESEARCH_LOG.md#8-v7-keep-more-of-both-songs) has the numbers.

## How it works

1. **Analyze.** `uuz-saa` estimates tempo and beat grids for the first and last 40 s, 4/4 downbeats, key, sections, energy, and rough vocal and lead activity.
2. **List candidates.** Cue points from the end of track A and the start of track B are combined with transition recipes, lengths, tempo treatments and handoff points. Each combination is validated, and duplicates are removed.
3. **Search.** The optimizer may render at most *B* distinct candidates. A small linear model (the "student") ranks candidates so that renders go to the promising ones.
4. **Score.** Each render is measured for spectral and loudness jumps, bass and vocal overlap, key clash, beat alignment, tempo change and limiter activity. Renders that fail a safety check rank below every safe one.
5. **Write.** The best plan is rendered to WAV.

| Path | Contents |
| --- | --- |
| `crates/uuz-saa/` | Signal analysis: `satori` (features), `sakuya` (tempo and beats), `sanae` (sections and bar structure) |
| `crates/youmu/` | Two-track mixing CLI |
| `src/yukari/` | Cue points, the transition genome, and rule-based planners |
| `src/alice/` | Search methods, objectives v1 to v7, and the student model |
| `src/reimu/` | Decoding, resampling, mixing, effects, render metrics and safety checks |
| `src/sakuya/` | Pairwise beat alignment and time stretching |
| `src/patchouli/` | Caches, test corpora, manifests and benchmark reports |
| `src/marisa/` | `MarisaFramework`, the library entry point that `youmu` uses |
| `src/satori/`, `src/sanae/` | Re-exports of the matching `uuz-saa` modules |
| `src/main.rs` | `uuz`, the research CLI |
| `models/` | Student models for v6 and v7 |
| `scripts/` | Student training, waveform audits and blind listening |

## Research workflow

Read the [evaluation protocol](docs/EVALUATION_PROTOCOL.md) before comparing methods. Write all output under `artifacts/`, which Git ignores.

| `uuz` command | Purpose |
| --- | --- |
| `build-manifest --dir DIR` | Analyze a folder of music and choose up to 16 track pairs |
| `analyze-track --audio FILE` | Print one track's analysis as JSON, or write it to the file given by `--out` |
| `paper-bench` | Compare 11 planning methods and export clips with anonymous names (default objective v6) |
| `compare-simple` | The same comparison with the older v2 objective as default |
| `dump-nkd-dataset` | Render candidates and save their scores for training a student |
| `compact-ga-ablation` | Compare two genetic operators on exactly eight tuning pairs |
| `stage0` | Count the candidate space and check that it contains the baseline plans |
| `stage2`, `run-all` | Do the same, then compare the older search methods on the v1 objective |

Commands that take pairs use a synthetic 12-pair corpus if you omit `--manifest`. The exception is `compact-ga-ablation`, which requires one. `uuz` has no `--help`, and running it without a command starts the full `run-all` benchmark.

### Benchmark

```bash
./target/release/uuz build-manifest --dir /path/to/music --pairs 16 --out artifacts/corpus

./target/release/uuz paper-bench --manifest artifacts/corpus/manifest.json \
  --fitness v6 --budget 8 --seeds 11 --out artifacts/bench

python3 scripts/musdb_physical_audit.py audit-clips --report artifacts/bench/simple_comparison.json
python3 scripts/ml_blind_judge.py --report artifacts/bench/simple_comparison.json
```

`build-manifest` scans one folder without recursing and expects names like `Artist - Title.flac`. `ml_blind_judge.py` needs `models/yamnet.onnx` and `models/yamnet_class_map.csv`, which are not in this repository.

### Train a student

Training must use tuning pairs only. `build-manifest` writes both splits to one file, so extract the tuning pairs first:

```bash
mkdir -p artifacts/tuning
python3 - <<'EOF'
import json
m = json.load(open("artifacts/corpus/manifest.json"))
m["pairs"] = [p for p in m["pairs"] if p["split"] == "tuning"]
json.dump(m, open("artifacts/tuning/manifest.json", "w"), indent=2)
EOF

./target/release/uuz dump-nkd-dataset --fitness v7 --budget 128 \
  --manifest artifacts/tuning/manifest.json --out artifacts/teacher

python3 scripts/distill_nkd_surrogate.py \
  --dataset artifacts/teacher/nkd_dataset.jsonl --manifest artifacts/tuning/manifest.json \
  --cv-report artifacts/teacher/cv.json --out artifacts/teacher/student_v7.json
```

Here `--budget` is the number of candidates sampled per pair, with a minimum of 16. Pass the result to `paper-bench` or `youmu` with `--nkd-model`, together with the matching `--fitness`. Without `--out`, the trainer overwrites the checked-in model.

### Blind listening

```bash
python3 scripts/blind_listen.py sample --dir /path/to/music \
  --previous artifacts/corpus/manifest.json --pairs 8 --out artifacts/study

./target/release/uuz paper-bench --manifest artifacts/study/manifest.json \
  --fitness v6 --budget 8 --seeds 11 --out artifacts/study/private

python3 scripts/blind_listen.py pack --manifest artifacts/study/manifest.json \
  --report artifacts/study/private/simple_comparison.json --out artifacts/study/session

python3 scripts/blind_listen.py score --key artifacts/study/session/key.json --answers ballot.json
```

Give `--previous` once for every manifest you have already used. The number of pairs must be a multiple of four, so that repeats are exactly 20% of the trials. Open `artifacts/study/session/listen/index.html` to listen and download a ballot. The player's text is in Chinese. Keep `key.json` away from the listener.

To compare v7 with v6, run `paper-bench` once for each, with the same budget and seeds, and give `pack` both reports:

```bash
for fitness in v7 v6; do
  ./target/release/uuz paper-bench --manifest artifacts/study/manifest.json \
    --fitness $fitness --budget 8 --seeds 11 --min-window-secs 46 --out artifacts/study/$fitness
done

python3 scripts/blind_listen.py pack --manifest artifacts/study/manifest.json \
  --report artifacts/study/v7/simple_comparison.json \
  --report artifacts/study/v6/simple_comparison.json --out artifacts/study/session_v7_v6
```

`--min-window-secs` exports longer clips, so that `pack` can cut both to the same length. If a fade is longer than expected, `pack` names the value to use. The folder names (`v7`, `v6`) label the two sides in the score. Pairs where both sides are the same audio stay in the session but do not count as votes.

## Known limitations

- **Artists can appear in both splits.** `build-manifest` rejects a pair only if *both* artists were already used. Check the split yourself. The trainer notices an overlap only if you give it the full manifest with both splits, and the benchmark never checks.
- **Only 4/4 is modeled.** If no downbeat is found, every beat is offered as a possible bar line, and bar-structure cues assume that the first detected beat starts a bar.
- **Vocal and lead detection is a heuristic**, not source separation. Its accuracy has not been measured on labeled data.
- **Some audio problems are reported but not rejected**, including estimated true peaks above full scale and loudness jumps. See [the safety checks](docs/EVALUATION_PROTOCOL.md#safety-checks).
- **`uuz` does not reject an unknown command.** A misspelled name starts the `run-all` benchmark.
- **`musdb_physical_audit.py audit-vocals` defaults to `target/release/uuz.exe`.** On Linux and macOS, pass `--uuz-bin target/release/uuz`.

## Documentation

| Document | Use it for |
| --- | --- |
| [Next step](docs/NEXT_STEP.md) | The current plan: confirm the J7 listening results and find the reason |
| [Evaluation protocol](docs/EVALUATION_PROTOCOL.md) | Rules, metric definitions and what the tools do not enforce |
| [Evidence ledger](docs/PAPER_EVIDENCE_LEDGER.md) | What each result supports, with hashes |
| [Research log](docs/RESEARCH_LOG.md) | Experiments in order, with all recorded numbers |
| [Paper blueprint](docs/PAPER_BLUEPRINT.md) | Research questions, planned tables and missing experiments |
| [Related work](docs/RELATED_WORK_AND_CLAIM_AUDIT.md) | Prior systems, datasets and limits on novelty claims |
| [Research brainstorm](docs/UUZ-RESEARCH-BRAINSTORM.md) | Ideas for the next experiments. One has been tested so far |
| [Research direction](docs/UUZ-Research-Direction.md) | The original design proposal (Chinese), marked with what exists |

## Origins and licensing

The [LICENSE](LICENSE) file is MIT. However, parts of the code were ported or adapted from projects that GitHub lists under copyleft licenses (checked December 2026):

| Source | License on GitHub | Code here |
| --- | --- | --- |
| [GMPlayer](https://github.com/Burial0268/GMPlayer) | AGPL-3.0 | Current planner, beat alignment, emotional arcs, time stretching, resampler, mixer, limiter, and part of `uuz-saa` |
| [folia-major](https://github.com/chthollyphile/folia-major) | AGPL-3.0 | `src/yukari/folia.rs` |
| [MeloX](https://github.com/youshen2/MeloX) | GPL-3.0 | `src/yukari/melox.rs` |

Source comments credit the first row to SPlayer. The file paths and crate names they give exist in GMPlayer, a modified SPlayer, and not in SPlayer itself. GMPlayer and UUZ share an owner, who can relicense their own work, but not other contributors' work or third-party code.

The exact source revisions are not recorded. The folia-major and MeloX adaptations still conflict with MIT. Offering UUZ under AGPL-3.0 would fit all three sources.
