# UUZ — Resource-Efficient Music Automixing

**UUZ** (*Resource-Efficient Music Automixing via Structural Audio Analysis, Hybrid Evolutionary Optimization, and Non-Neural Knowledge Distillation*) is a pure-CPU, **0 MB neural-runtime** Rust framework and research workbench for automatic music transitions.

---

## Architecture & Module Namespace

UUZ is organized as a three-crate Rust workspace (`uuz-saa` + `uuz` + `youmu`) with an explicit 8-module core architecture:

| Module | Responsibility | Key Components |
| --- | --- | --- |
| `marisa` | Complete AutoMix Framework | End-to-end `MarisaFramework` orchestrator unifying analysis, caching, optimization, and rendering |
| `satori` | Audio Feature Extraction | Loudness/energy/spectral fingerprint, stereo Mid/Side + HPSS foreground salience, Krumhansl-Kessler 24-key & Camelot compatibility, vocal risk, bounded-memory streaming |
| `sanae` | Structural Analysis & Cue Point Detection | Multi-scale Foote novelty sections, bar-synchronous orchestration steps & texture openings, intro/outro & mix-point candidates |
| `sakuya` | Beat Alignment & Time Stretching | Dual-proposal 1x + 4-harmonic autocorrelation tempo, Kick + Chroma dual-evidence median downbeat voting, 12-slot rhythm signatures, `AutoMixStretch`, `beat_plan` |
| `yukari` | Transition Boundary Selection | Typed finite-domain `TransitionGenome` (`decode -> validate -> canonicalize`), `EmotionalArc`, deterministic baselines (`CurrentPlanner`, `FoliaSimple`, `FoliaHybrid`, `MeloXGrid`) |
| `alice` | Genetic Algorithm & Hybrid Evolutionary Optimizer | Structural manifold compression, `CompactGA`, Online KNN-LCB `SurrogateHybridEA`, Non-Neural Knowledge Distillation (`NkdStudentModel`, `UuzNkdHeo`), fitness objectives (`J_uuz`) |
| `reimu` | Real-time / Offline Audio Mixing Engine | 32-tap Kaiser-sinc resampler + Symphonia decode, 64-frame segmented mixer (`Blend`, `Handoff`, `BeatMix`, `RingOut`, `PlateauMix`), `BassSwap`, `BandMorph`, `EchoOut`, `-0.26 dBFS` overlap limiter, rendered DSP audits & safety gates |
| `patchouli` | Feature Cache & Analysis Database | Content-addressed `AnalysisCache` (SHA-256 + version invalidation), `RenderCache`, stratified pilot/real-music corpus manifests, benchmark & blind-listening export |

```text
uuz/
├── Cargo.toml                         # Workspace manifest (`uuz` + `uuz-saa` + `youmu`)
├── crates/
│   ├── uuz-saa/                       # Pure-DSP structural audio analysis crate (0 MB ML, WASM-ready)
│   │   └── src/
│   │       ├── satori/                # Audio feature extraction
│   │       ├── sakuya/                # Beat, tempo, downbeat & rhythm
│   │       └── sanae/                 # Structural & bar-synchronous cue analysis
│   └── youmu/                         # Standalone dual-deck manual & hybrid-auto mixing CLI
│       └── src/
│           └── main.rs                # `youmu` CLI (inspect, preview, manual overrides, full mix)
├── src/
│   ├── marisa/                        # Complete AutoMix Framework orchestrator
│   ├── satori/                        # Feature extraction facade
│   ├── sanae/                         # Structural & cue facade
│   ├── sakuya/                        # Beat alignment & time stretching
│   ├── yukari/                        # Transition boundary & strategy selection
│   ├── alice/                         # Evolutionary optimization & NKD student
│   ├── reimu/                         # Audio mixing & offline rendering engine
│   ├── patchouli/                     # Analysis cache, render cache, corpus & reports
│   ├── lib.rs                         # Crate root & integration tests
│   └── main.rs                        # `uuz` research & benchmark CLI entrypoint
├── models/
│   ├── uuz_nkd_student.json           # Default v6 ridge student
│   └── uuz_nkd_student_v7.json        # Optional v7 continuity student
├── scripts/
│   ├── blind_listen.py / .html        # Local A/B sampling, offline player and ballot scoring
│   ├── distill_nkd_surrogate.py       # Offline artist-disjoint NKD trainer (tuning split only)
│   ├── ml_blind_judge.py              # Strictly external Eval v2 blind WAV judge
│   └── musdb_physical_audit.py        # Offline stereo/dynamics & MUSDB18-HQ ground-truth audit
└── docs/
    ├── UUZ-Research-Direction.md      # Research direction & mathematical formulation
    ├── PAPER_BLUEPRINT.md             # Publication blueprint & experimental tables
    ├── PAPER_EVIDENCE_LEDGER.md       # Claim boundaries and public evidence summary
    ├── RELATED_WORK_AND_CLAIM_AUDIT.md # Related work and novelty-claim checks
    ├── UUZ-RESEARCH-BRAINSTORM.md     # Resource-bounded research priorities
    ├── EVALUATION_PROTOCOL.md         # Zero-leakage independent evaluation firewall
    └── RESEARCH_LOG.md                # Full empirical progression & benchmark records
```

---

## Quick Start

### 1. Run the tests

```bash
cargo test --workspace
python -m unittest discover -s scripts
```

### 2. Build Release Binaries (`uuz` + `youmu`)

```bash
cargo build --workspace --release
```

### 3. Mix Two Tracks Directly with `youmu`

```bash
# Inspect BPM, key/Camelot, cues, and recommended auto plans
./target/release/youmu track_a.flac track_b.mp3 --inspect

# Fast auto transition preview (~30-150 ms) or full seamless two-track mix
./target/release/youmu track_a.flac track_b.mp3 -o preview.wav
./target/release/youmu track_a.flac track_b.mp3 --full -o full_mix.wav

# Manual overrides snapped to downbeats with plan JSON export
./target/release/youmu track_a.flac track_b.mp3 \
  --exit -16 --entry 8.0 --bars 8 --snap downbeat \
  --style plateau --tempo outgoing --bass-swap \
  --save-plan plan.json -o manual_preview.wav
```

### 4. Build a Real-Music Stratified Manifest

```bash
./target/release/uuz build-manifest \
  --dir /path/to/music/library \
  --pairs 16 \
  --out artifacts/real_corpus
```

### 5. Offline Non-Neural Knowledge Distillation (Tuning Split Only)

Use a tuning-only manifest with at least two independent artist groups. Check artist, album and recording families before collecting teacher rows. With `--manifest`, the NumPy trainer holds out each connected group of artists in turn. Without it, validation leaves out one pair at a time.

```bash
./target/release/uuz dump-nkd-dataset \
  --manifest artifacts/tuning/manifest.json \
  --budget 64 \
  --out artifacts/real_corpus/nkd_data

python scripts/distill_nkd_surrogate.py \
  --dataset artifacts/real_corpus/nkd_data/nkd_dataset.jsonl \
  --manifest artifacts/tuning/manifest.json \
  --out models/uuz_nkd_student.json
```

#### Experimental v7 continuity objective

From the workspace root, run `./target/release/youmu track_a.flac track_b.flac --fitness v7 --inspect` to try the bundled model. The default stays at v6. The library exposes `MarisaFramework::default().try_with_fitness(CompactFitnessMode::UuzV7, None)?`. Use `--nkd-model` or the optional path argument to load a matching student elsewhere.

The new objective penalizes omitted audible introductions and endings, cuts through sustained phrases, and abrupt energy changes. It reuses the existing analysis and safety gates. The search evaluates CurrentPlanner within the render budget. At a budget of one, that plan is the only candidate. In `simple_runs.jsonl`, `fitness_version` identifies the objective in the historical `j_proxy_v2` field. The four `continuity_costs` follow the order above.

To reproduce v7 training, use the same tuning manifest in both commands. The trainer compares direct regression with an additive model that keeps the four known costs exact. The bundled model uses the additive version. See [the research log](docs/RESEARCH_LOG.md) for validation and trade-offs.

```bash
./target/release/uuz dump-nkd-dataset --fitness v7 --budget 128 \
  --manifest artifacts/tuning/manifest.json --out artifacts/v7/teacher
python scripts/distill_nkd_surrogate.py \
  --dataset artifacts/v7/teacher/nkd_dataset.jsonl \
  --manifest artifacts/tuning/manifest.json --cv-report artifacts/v7/cv.json \
  --out models/uuz_nkd_student_v7.json
```

For the benchmark and listening commands below, select `--fitness v7` and omit the explicit v6 model path to use the bundled v7 student. Freeze the search settings, model, source and manifest before evaluating new tracks.

### 6. Run Multi-Method Benchmark & Independent Blind Eval v2

```bash
./target/release/uuz paper-bench \
  --manifest artifacts/real_corpus/manifest.json \
  --fitness v6 \
  --budget 8 \
  --seeds 11 \
  --nkd-model models/uuz_nkd_student.json \
  --out artifacts/real_corpus/uuz_v6_b8

python scripts/ml_blind_judge.py \
  --report artifacts/real_corpus/uuz_v6_b8/simple_comparison.json

python scripts/musdb_physical_audit.py audit-clips \
  --report artifacts/real_corpus/uuz_v6_b8/simple_comparison.json
```

---

### 7. Randomized offline A/B listening

Use Python 3.11+ and libraries of `Artist - Title.flac` or `.mp3` files. Repeat `--dir` for multiple source folders and `--previous` for every previously used manifest. The sampler excludes recorded source hashes and filename credits, then collapses duplicate encodings. Review album credits, aliases and alternate recordings separately. Use `--exclude-artist` for additional exclusions. A pair count divisible by four gives exactly 20% repeat trials. Save the draw, model and search configuration before rendering.

```bash
python scripts/blind_listen.py sample --dir /path/to/music-a --dir /path/to/music-b \
  --previous artifacts/real_corpus/manifest.json --pairs 8 --out artifacts/study
./target/release/uuz paper-bench --manifest artifacts/study/manifest.json \
  --fitness v6 --budget 8 --seeds 11 --out artifacts/study/private
python scripts/blind_listen.py pack --manifest artifacts/study/manifest.json \
  --report artifacts/study/private/simple_comparison.json --out artifacts/study/session
```

Open only `session/listen/index.html` in the browser. Keep the adjacent `clips/` directory with it. The default comparison uses UUZ NKD-HEO and CurrentPlanner. Pass `--methods` with two method IDs to choose a different comparison before the experiment. Both sampling and packaging support `--seed`. The key and reports stay outside the player. After the listener downloads a completed ballot, run

```bash
python scripts/blind_listen.py score --key artifacts/study/session/key.json --answers /path/to/ballot.json
```

Each pair counts once. Reversed repeats measure agreement separately. Keep these results out of optimization.

---

## Research focus and current evidence

The central research question is how to spend limited computation and real-render budget on candidates with greater musical relevance. The current priority is testing structure-aware genetic operators, followed by render allocation that adds value beyond the existing student and KNN-LCB mechanisms, quality-diversity archives, and interpretable multi-objective trade-offs. See the [research brainstorm](docs/UUZ-RESEARCH-BRAINSTORM.md) for the staged plan.

A tuning-only `CompactGA` ablation compared numeric and structure-aware proposals on eight pairs, eleven fixed seeds, and `B = 16`. With an active `C = 2 ms` compute cap, mean rendered `J7` was 0.16478 for the numeric operator and 0.16244 for the structure-aware operator. The paired outcomes were 35 structure-aware wins, 40 ties, and 13 numeric wins. These are descriptive tuning-set proxy measurements. They do not establish listener preference or generalization. The [evidence ledger](docs/PAPER_EVIDENCE_LEDGER.md) records the run conditions and limitations.

The full finite reference for that tuning set required 32,487 renderer attempts and about 56.6 minutes of offline rendering. This reference pass is charged separately from the per-search compute and render budgets. The follow-up reused its verified report. Raw listening materials, session mappings, and local audio are excluded from this repository. Small exploratory listening evidence does not demonstrate that UUZ sounds superior.

---

## Historical real-music benchmark (`uuz_v6_full`, before the measured phrase correction)

This earlier v6 result used 16 full-length artist-disjoint audio pairs (8 tuning and 8 holdout) × 5 seeds with the automatic, length-invariant **Eval v2** waveform judge, isolated from the optimizer and NKD teacher. Eval v2 measures signal proxies and does not provide human-preference labels. The result predates the measured-phrase correction and is retained as historical context.

| Method | `B = 4` All / Hold ↑ | `B = 8` All / Hold ↑ | `B = 16` All / Hold ↑ | `B = 16` `TexOp` ↑ | `B = 16` `Warp` ↓ | `B = 16` `LowCl` ↓ | vs `CurrentPlanner` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`uuz_nkd_heo`** | **82.93** / 81.23 | **84.09** / **84.16** | **87.09** / **86.40** | **0.764** | **0.027** | **0.39 s** | **15W / 0T / 1L** |
| `compact_ga` | 75.25 / 70.50 | 81.52 / 81.24 | 85.91 / 83.58 | 0.708 | 0.059 | 0.47 s | 13W / 0T / 3L |
| `surrogate_hybrid_ea` | 69.72 / 74.97 | 79.71 / 82.02 | 82.58 / 82.30 | 0.736 | 0.026 | **0.35 s** | 12W / 0T / 4L |
| `two_stage_top_k` | 72.27 / 75.63 | 73.06 / 76.58 | 81.44 / 83.58 | 0.708 | 0.050 | 0.63 s | 12W / 2T / 2L |
| `folia_simple` (1R) | 67.60 / 71.91 | 67.60 / 71.91 | 67.60 / 71.91 | 0.663 | 0.043 | 1.41 s | 10W / 1T / 5L |
| `melo_x_grid` (1R) | 67.05 / 65.49 | 67.05 / 65.49 | 67.05 / 65.49 | 0.724 | 0.086 | 1.25 s | 8W / 0T / 8L |
| `current_planner` (1R) | 60.51 / 67.59 | 60.51 / 67.59 | 60.51 / 67.59 | 0.724 | 0.017 | 1.21 s | baseline |

See `docs/RESEARCH_LOG.md` and `docs/EVALUATION_PROTOCOL.md` for full experimental details.
