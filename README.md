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
│   └── uuz_nkd_student.json           # Distilled pure-arithmetic Student (~38 KB, 0 neural weights)
├── scripts/
│   ├── distill_nkd_surrogate.py       # Offline artist-disjoint NKD trainer (tuning split only)
│   ├── ml_blind_judge.py              # Strictly external Eval v2 blind WAV judge
│   └── musdb_physical_audit.py        # Offline stereo/dynamics & MUSDB18-HQ ground-truth audit
└── docs/
    ├── UUZ-Research-Direction.md      # Research direction & mathematical formulation
    ├── PAPER_BLUEPRINT.md             # Publication blueprint & experimental tables
    ├── EVALUATION_PROTOCOL.md         # Zero-leakage independent evaluation firewall
    └── RESEARCH_LOG.md                # Full empirical progression & benchmark records
```

---

## Quick Start

### 1. Run Full Test Suite (46 unit & physical-invariant tests)

```bash
cargo test --workspace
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

```bash
./target/release/uuz dump-nkd-dataset \
  --manifest artifacts/real_corpus/manifest.json \
  --budget 64 \
  --out artifacts/real_corpus/nkd_data

python scripts/distill_nkd_surrogate.py \
  --dataset artifacts/real_corpus/nkd_data/nkd_dataset.jsonl \
  --out models/uuz_nkd_student.json
```

### 6. Run Multi-Method Benchmark & Independent Blind Eval v2

```bash
./target/release/uuz paper-bench \
  --manifest artifacts/real_corpus/manifest.json \
  --fitness v6 \
  --budget 8 \
  --seeds 5 \
  --nkd-model models/uuz_nkd_student.json \
  --out artifacts/real_corpus/uuz_v6_b8

python scripts/ml_blind_judge.py \
  --report artifacts/real_corpus/uuz_v6_b8/simple_comparison.json

python scripts/musdb_physical_audit.py audit-clips \
  --report artifacts/real_corpus/uuz_v6_b8/simple_comparison.json
```

---

## Real-Music Benchmark Snapshot (`uuz_v6_full`, 0 MB Neural Runtime)

Evaluated on 16 full-length artist-disjoint FLAC/MP3 pairs (8 `tuning` / 8 unseen `holdout`) × 5 seeds with independent length-invariant **Eval v2** blind WAV scoring (strictly firewall-isolated from optimizer and NKD teacher):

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
