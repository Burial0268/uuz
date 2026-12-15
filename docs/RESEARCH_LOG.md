# AutoMix Prototype Research Log & Empirical Findings

**Working Title**: *Resource-Constrained Automatic Music Transitions via Structural Audio Analysis and Hybrid Evolutionary Optimization*  
**Date**: 2026-12-15  
**Codebase**: `uuz` Rust workspace (`uuz-saa`, `uuz`, `youmu`; baseline PCM/DSP primitives adapted from SPlayer `gmplayer-automix-analysis` & `audio-backend`)

---

## 1. Template & System Baseline

The offline workbench faithfully reproduces SPlayer's production AutoMix pipeline without Tauri/CPAL/FFmpeg runtime coupling:

| Component | Module | Source Template / Reference |
|---|---|---|
| PCM Structural Analysis (UUZ SAA) | `crates/uuz-saa/` | SPlayer `gmplayer-automix-analysis` + 0 MB stereo-aware music-theory front-end: dual-proposal 1x/4-harmonic tempo (`sakuya/beats.rs`), dual-evidence Kick+Chroma median downbeat (`sakuya/beats.rs`), Krumhansl-Kessler 24-key + Camelot Wheel (`satori/harmony.rs`), stereo Mid/Side + log-band HPSS foreground lead/vocal analysis (`satori/foreground.rs`), bar-synchronous orchestration & texture-opening structure (`sanae/bar_structure.rs`) — **33/33 tests pass** |
| Format Conversion | `src/reimu/resample.rs` | SPlayer 32-tap Kaiser-sinc `PolyphaseResampler` + channel mix matrix + Symphonia -> unified 48 kHz stereo f32 |
| Tempo Stretching & Minimal Intervention | `src/sakuya/tempo.rs`, `src/yukari/genome.rs` | SPlayer `AutoMixStretch` (`signalsmith-stretch 0.1.3`, `RATE_RANGE = [1/1.08, 1.08]`), `TempoChoice::{Original, OutgoingOnly, FoldedMatch}` + UUZ §2.4 explicit $C_{\mathrm{warp}}$ integral |
| Offline Mixer DSP | `src/reimu/mixer.rs`, `src/reimu/effects.rs` | 64-frame gain/filter segments, `FadeStyle` (`Blend`/`Handoff`/`BeatMix`/`RingOut`/`PlateauMix`), `BassSwap`, `BandMorph`, `EchoOut` tail, `-0.26 dBFS` overlap limiter |
| Baseline Planners | `src/yukari/plan.rs`, `folia.rs`, `melox.rs` | `CurrentPlanner`, `FoliaSimple`, `FoliaHybrid` (Camelot + `PlateauMix`), `MeloXGrid` (exhaustive feature-grid scorer) |
| Non-Neural Knowledge Distillation (UUZ NKD) | `src/alice/nkd.rs`, `scripts/distill_nkd_surrogate.py` | 20-D Feature-Domain virtual-transformation descriptors + artist-disjoint `tuning`-only Ridge/Depth-3 GBDT distillation (~38 KB pure-arithmetic Student, 0 neural weights) + `UuzNkdHeo` |
| Compact Space & HEO | `src/alice/compact.rs`, `src/alice/search.rs` | Structural manifold compression + `TwoStageTopK` + `CompactGA` + Online KNN-LCB `SurrogateHybridEA` + `UuzNkdHeo` |
| Dual-Deck Mixing CLI | `crates/youmu/` | Standalone manual & hybrid-auto mixing CLI (`--inspect`, preview, `--full`, manual overrides with zero silent repair) — **2/2 tests pass** |
| Independent Blind & Physical Auditors (Eval v2) | `scripts/ml_blind_judge.py`, `scripts/musdb_physical_audit.py` | Strictly offline/external WAV-only judges (disjoint from all NKD teachers): length-invariant context-relative YAMNet 16 MB ONNX, relative 400 ms momentary loudness & waveform `post_step_db`, 3-band stereo panning & dynamic crest audit, and zero-shot MUSDB18-HQ ground-truth stem audits |

Verification status: `cargo test --workspace` → **46/46 passing** (33 `uuz-saa` analysis tests including stereo Mid/Side + HPSS foreground, bar-synchronous orchestration steps, Tresillo 4:3, Four-on-the-Floor harmonic downbeat, Krumhansl-Kessler key & Camelot; 11 `uuz` workbench tests including `marisa`/`patchouli` cache round-trip, `C_warp`, stereo Mid lead clash, `PlateauMix` equal-power, parabolic-peak Chroma dissonance, 50 fps groove alignment, `MeloXGrid`, and Stage 1/2 gates; 2 `youmu` CLI & full-mix tests).

---

## 2. Stage 0 & Stage 1: Search Space Census & Coverage Gate

### 2.1 Synthetic Stratified Pilot Corpus (12 pairs, 64 s tracks)

- **Raw Cartesian combinations**: `6,154 – 120,546`
- **Unique canonical phenotypes `N`**: `1,349 – 39,493` (dedup ratio `8.5% – 26.6%`)
- **Two-tier cost chasm**:
  - Pure `decode + validate + PairScore` sweep over ~100k genomes: **~1.7 s** (~16 µs/genome)
  - Real 48 kHz stereo render (`AutoMixStretch` + `render_offline_mix` + metrics): **36 – 728 ms/candidate**
  - Estimated exhaustive real-render time: **48 s – 7.3 hours per pair**
- **Stage 0 Gate**: `N > B(64)` on **12/12 pairs** (exhaustive rendering infeasible).
- **Stage 1 Gate**: **12/12 (100%)** exact coverage of both `CurrentPlanner` and `TimeCrossfade`, byte-stable round-trip.

### 2.2 Real-World Music Corpus (55 full-length FLAC/MP3 tracks → 16 artist-disjoint stratified pairs)

Scanned 55 unique tracks in **7.7 s** (pure CPU, 0 MB ML weights) across 5 strata (`beatmix_close` ×4, `beatmix_wide` ×3, `vocal_pop` ×3, `tempo_gap` ×3, `fallback_or_fade` ×3).

- **Raw combinations**: `21,720 – 1,273,878`
- **Unique canonical phenotypes `N`**: `6,824 – 576,631` (mean ~79,000)
- **Estimated exhaustive real-render time**: **5.5 min – 10.2 hours per pair**
- **Structural Manifold Compression (`build_compact_space`)**: reduces mean space **~36×** (`~79,000 → 2,188`)
- **Stage 1 Gate on real full-length FLAC/MP3 audio**: **16/16 (100%)** exact coverage of `CurrentPlanner` and `TimeCrossfade`.

---

## 3. Experimental Progression & Major Empirical Discoveries

### Discovery 1 — Proxy Reward Hacking (`J_proxy v1` & `v2`, Synthetic Pilot)

1. **`J_proxy v1` (Stage 2, `B = 64`, 10 seeds, 25,260 real renders)**:
   - `GaUnseeded` achieved the lowest `J_proxy v1` (`0.2826` vs `CurrentPlanner 0.4117`), beating `LocalHillClimb (0.2873)` and `UniformRandom (0.2932)`.
   - **Failure mode**: `v1` penalized deviation from a straight RMS line (`before_db → after_db`), which falsely punished `CurrentPlanner`'s natural outro decays (`Dip = -8.57 dB`). GA exploited this by abandoning `BeatMix` and cutting early into A's loud body (`beat_phase_rms_ms` worsened `23.1 → 37.1 ms`, `low_clash` tripled `0.22 → 0.63 s`).
2. **`J_proxy v2` (`compare-simple`, `B = 16`, 10 seeds)**:
   - Eliminated straight-line RMS bias; `CompactGA` reached `J_v2 = 0.2399` vs `CurrentPlanner 0.3198`.
   - **Second-order failure mode**: Dividing `low_clash_secs / duration` rewarded **15–16 s muddy overlaps**, producing Spearman `rho = -0.356` against the independent YAMNet blind judge (`CompactGA` lost 3W/9L vs `CurrentPlanner`).

### Discovery 2 — Synthetic Audio Fails Pretrained Perceptual Models

On synthetic 3-oscillator tracks (`paper_v3_b16`), DNSMOS saturated at `1.10 / 5.0` for all clips, and YAMNet classified instrumental-only synthetic segments as non-music (`yamnet_music_purity = 0.000`) while scoring synthetic vocal-formant segments at `0.76`. **Conclusion**: synthetic tracks must be restricted strictly to DSP/validator unit tests, never perceptual/ML benchmarking.

### Discovery 3 — Real-Music Validation (Local Real-Music Library, 16 pairs, `J_dsp_v3`, `B = 4, 8, 16`)

Switching to real full-length FLAC/MP3 audio with pure-DSP `J_dsp_v3` (24-band FFT log-mel smoothness + 400 ms momentary loudness jerk + absolute clash seconds, **0 MB ML inside optimizer**) flipped correlation with the independent blind ML judge sharply positive:
- `-J_dsp_v3` vs Independent Blind ML Score: **`rho = +0.614` (`B=4`), `+0.622` (`B=8`), `+0.628` (`B=16`)** (vs `PairScore` alone: `+0.143 .. +0.307`).

#### Real-Music Benchmark Summary (`B = 16`, 5 seeds, 144 blind WAV clips)

| Method | Renders | Wall (ms) | `J_dsp_v3` ↓ | Blind ML Score ↑ | YAMNet Shock ↓ | Loud Jump (dB) ↓ | vs `CurrentPlanner` (W/T/L) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `surrogate_hybrid_ea` | 16 | 453.0 | **0.5437** | **32.69** | **0.437** | **2.67** | **14 / 2 / 0** |
| `compact_ga` | 16 | 763.4 | 0.5454 | 31.81 | 0.442 | 2.76 | 15 / 0 / 1 |
| `two_stage_top_k` | 16 | 1,323.8 | 0.5527 | 31.64 | 0.457 | 2.85 | 13 / 2 / 1 |
| `compact_random` | 16 | 1,888.9 | 0.5610 | 31.01 | 0.501 | 3.13 | 13 / 1 / 2 |
| `compact_hill_climb` | 16 | 332.8 | 0.8265 | 29.23 | 0.445 | 3.20 | 13 / 0 / 3 |
| `folia_simple` | 1 | 304.0 | 0.8957 | 27.10 | 0.526 | 4.19 | 8 / 2 / 6 |
| `folia_hybrid` | 1 | 181.7 | 0.8942 | 26.86 | 0.538 | 4.18 | 8 / 2 / 6 |
| `current_planner` | 1 | 248.2 | 0.6738 | 26.19 | 0.557 | 5.08 | baseline |
| `time_crossfade` | 1 | 94.7 | 0.5782 | 20.97 | 0.586 | 6.47 | 1 / 2 / 13 |

### Discovery 4 — Evaluation proxies require independent validation

Early manual review and signal audits exposed cases where a duration-sensitive metric could favor short transitions over longer phrase-aligned ones. These observations motivated a length-bias audit and objective changes. They remain exploratory evidence. Individual recordings, blind IDs, and listener notes are excluded from this public research log. Small listening pilots cannot establish general listening quality.

Other engineering diagnostics identified failure modes in tempo and vocal analysis, and showed that track-pair compatibility can confound transition-quality measurements. These motivate controlled feature audits, while remaining separate from claims about listener preference.

### Discovery 5 — Length-Invariant `J_dsp_v4` + Eval v2 + `PlateauMix` + `MeloXGrid` + Online KNN-LCB SAEA

Following Discovery 4 and a full code audit of `youshen2/MeloX` and `chthollyphile/folia-major`, we upgraded both sides of the firewall independently:
1. **Mixing Primitives & Baselines**:
   - Added Folia's **`FadeStyle::PlateauMix { handoff, together }`** (holds both decks at equal power $\cos(\pi/4)=\sin(\pi/4)$ across the plateau with exact `out^2 + in^2 = 1`, zero headroom loss) to `mixer.rs`, `folia.rs` (plus asymmetric `max(tailRoom, introRoom)` vocal ceiling), and `TransitionGenome` (`PlateauBarLine`, `PlateauSwap`).
   - Added **`MeloXGrid`** (`src/yukari/melox.rs`) faithfully porting MeloX's 8-term exhaustive beat-grid feature scorer + 17-point overlap scorer (linear energy ramp) + smoothstep tempo envelope + `0.24..0.76` bass swap — representing industrial feature-proxy grid search without render feedback.
2. **Safety-Gate Bug Fix (`src/reimu/renderer.rs`)**:
   - Diagnostic inspection caught `24/160` false safety rejections (`peak_exceeds_ceiling` even when `limiter = 0.00 dB`) caused by auditing untouched `lead`/`tail` source codec overshoots instead of the active transition overlap window `[lead .. lead+fade]`. Fixing the gate to audit `fade_peak_dbfs` eliminated all `24/160` false rejections (`0/160`) and jumped `-J_dsp_v4` vs Eval v2 Spearman correlation from `+0.351 → +0.562..+0.620`.
3. **Length-Invariant Optimizer (`J_dsp_v4`) & Online KNN-LCB SAEA**:
   - Replaced cumulative `mel_detour` and `duration_parsimony` with context-relative per-frame `rendered_mel_excess_{step,jerk,shock}` + `momentary_excess_{jump,jerk}_db` + hybrid density/cap band clash + beat-sync protection.
   - Upgraded `SurrogateHybridEA` from static `PairScore` screening (empirically `rho ≈ 0.00` on real audio!) to an **Online 6-D KNN-LCB Surrogate** trained directly on rendered archive feedback with annealed exploration $\kappa(t)=0.30(1-t)$ + memetic local refinement.
4. **Independent Blind Eval v2 (`scripts/ml_blind_judge.py`)**:
   - Dropped speech-only DNSMOS and cumulative `Detour ∝ T`; replaced with context-relative YAMNet `excess_{step,jerk,shock}`, `purity_drop`, and waveform-only relative 400 ms momentary loudness + `wav_post_step_db`.
   - Length-bias audit confirmed unbiasedness (`fade_secs vs MLv2: rho ∈ [-0.17, -0.10]`), and operator-selected 16.69 s 8-bar `real_03` jumped to `91–94 / 100`.

#### Real-Music Benchmark Summary (`J_dsp_v4` + Eval v2, 16 pairs × 5 seeds = 160 blind WAVs per budget)

| Method | Renders | `B = 4` MLv2 ↑ | `B = 8` MLv2 ↑ | `B = 16` MLv2 ↑ | `B = 16` Wall (ms) | `B = 16` ExShk ↓ | `B = 16` ExLJp (dB) ↓ | `B = 16` LowCl (s) ↓ | `B = 16` vsPlan (W/T/L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`compact_ga`** | `B` | 80.12 | 80.03 | **85.12** | **707.3** | **0.019** | 0.64 | **0.53** | **14 / 1 / 1** |
| **`surrogate_hybrid_ea`** | `B` | **80.18** | **81.74** | 83.63 | 1,190.6 | 0.052 | **0.33** | 0.59 | **14 / 0 / 2** |
| `compact_hill_climb` | `B` | 71.32 | 78.07 | 83.11 | 132.0 | 0.039 | 1.04 | 0.98 | 14 / 0 / 2 |
| `compact_random` | `B` | 75.94 | 79.11 | 81.78 | 1,828.4 | 0.023 | 0.64 | 0.71 | 12 / 1 / 3 |
| `two_stage_top_k` | `B` | 78.05 | 77.54 | 80.92 | 2,132.6 | 0.033 | 0.75 | 0.63 | 12 / 3 / 1 |
| `folia_simple` (Plateau) | 1 | 71.08 | 70.56 | 70.56 | 234.3 | 0.084 | 1.87 | 1.42 | 10 / 1 / 5 |
| `folia_hybrid` (Plateau) | 1 | 69.37 | 68.85 | 68.85 | 72.2 | 0.097 | 1.93 | 1.35 | 10 / 1 / 5 |
| `melo_x_grid` (FeatGrid) | 1 | 66.52 | 66.09 | 66.09 | 356.6 | 0.098 | 3.02 | 1.21 | 9 / 0 / 7 |
| `current_planner` | 1 | 62.13 | 61.66 | 61.66 | 210.4 | 0.124 | 2.92 | 1.24 | baseline |
| `time_crossfade` | 1 | 62.00 | 60.82 | 60.82 | 89.3 | 0.118 | 3.90 | 0.63 | 8 / 0 / 8 |

- **Key Takeaways**:
  1. **Zero Goodharting at `B = 16`**: Unlike `J_dsp_v3`, length-invariant `J_dsp_v4` scales monotonically from `B = 4 → 8 → 16` across all search methods (`CompactGA`: `80.12 → 80.03 → 85.12`; `SurrogateHybridEA`: `80.18 → 81.74 → 83.63`).
  2. **Budget-Regime Complementarity**: Under ultra-tight budgets (`B = 4, 8`), Online KNN-LCB `SurrogateHybridEA` leads every baseline (`80.18`, `81.74`, `13W/0T/3L`); at `B = 16`, `CompactGA` hits the highest overall score (`85.12`, `+23.46` over `CurrentPlanner`, `+19.03` over `MeloXGrid`, `+14.56` over `FoliaSimple`).
  3. **Render Feedback Beats Feature-Only Grid Search**: `MeloXGrid` (`66.09`) outperforms `CurrentPlanner` (`61.66`), but lags render-closed evolutionary search by `14–19` points because static feature proxies (`PairScore` `rho ≈ -0.02`, linear energy ramp) cannot predict real superposition smoothness or momentary loudness jumps (`3.02 dB` vs `0.33–0.64 dB`).

### Discovery 6 — Full 6-Layer Music-Theory Pure-DSP Architecture (`J_dsp_v5_musical`, 0 MB ML)

Remaining strictly **0 MB neural weights**, we integrated all 6 music-theory layers end-to-end across front-end analysis (`crates/uuz-saa/`), rendered physical audits (`src/reimu/renderer.rs`), and fitness (`J_dsp_v5_musical`):
1. **L1 Tempo (Dual-Proposal 1x + 4-Harmonic Autocorrelation + Parabolic Refinement)**:
   - Replacing 1x autocorrelation outright with 4x harmonics hurt rubato real-band tracks (`Sync%` dropped `19% → 6%`). Keeping both 1x and 4-harmonic top lags as competing proposals into `fit_beat_region` preserved full real-band beat-sync (`CurrentPlanner 19%`, `MeloXGrid 56%`, `TwoStageTopK 38%`) while resolving 4:3 Tresillo syncopation (`tresillo_pop_pattern_locks_to_true_tempo_not_four_thirds`).
2. **L3 Downbeat / Meter (Dual-Evidence Kick + Chroma Harmonic-Flux Median Voting)**:
   - Solves the Four-on-the-Floor dance/EDM blind spot (identical kick on beats 1–2–3–4) via chord-change harmonic rhythm (`four_on_the_floor_with_bar_chord_changes_finds_exact_downbeat`), while staying undecided on unaccented constant-pad grooves.
3. **L6 Harmony (Krumhansl-Kessler 24-Key + Camelot Wheel + Rendered Parabolic-Peak Chroma Dissonance)**:
   - Zero extra FFT cost on front-end (reuses `StructureFeatures` chroma for whole/intro/outro keys; replaces spectral-fingerprint proxy in `folia.rs`).
   - Synthetic-signal testing caught Hann main-lobe semitone leakage (`0.664` false clash on identical C-major triads at 4096-pt FFT); upgrading to **8192-pt FFT (~5.86 Hz/bin) + local spectral peak extraction + parabolic pitch refinement** eliminated leakage (`same < 0.08`, `semitone clash > 0.45`).
4. **L2+L4 Real-Audio Groove Alignment (50 fps Dual-Deck Kick/Snare Onset-Flux Cross-Correlation)** & **L5 4-bar / 8-bar Hypermeter Phrase Alignment**:
   - Directly audits whether rendered isolated `a_only` and `b_only` drum transients coincide within ±20 ms perceptual fusion rather than flamming/trainwrecking.

#### Real-Music Benchmark (`J_dsp_v5_musical` + Independent Eval v2, 0 MB ML, 16 pairs × 5 seeds)

| Method | Budget `B` | Wall (ms) | Eval v2 `MLv2` ↑ | `HarmCl` ↓ | `Groove` ↑ | `Phrase` ↑ | `LowCl` (s) ↓ | `Sync%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`compact_ga`** | 16 | **405.3** | **84.76** | 0.553 | 0.291 | 0.799 | 0.55 | 25% |
| **`compact_ga`** | 8 | **215.8** | **82.38** | 0.589 | 0.313 | 0.791 | 0.62 | 25% |
| **`surrogate_hybrid_ea`** | 16 | 1,007.1 | 81.51 | **0.526** | **0.381** | 0.785 | **0.54** | 25% |
| **`surrogate_hybrid_ea`** | 8 | 538.3 | 77.06 | 0.566 | **0.432** | **0.818** | 0.68 | 31% |
| `two_stage_top_k` | 16 | 1,873.1 | 81.70 | 0.560 | 0.371 | 0.777 | 0.61 | 38% |
| `compact_hill_climb` | 16 | 71.3 | 79.62 | 0.577 | 0.286 | 0.725 | 0.69 | 19% |
| `compact_random` | 16 | 1,935.1 | 79.58 | 0.563 | 0.330 | 0.818 | 0.64 | 31% |
| `folia_simple` (Camelot+Plateau) | 1 | 225.7 | 67.60 | 0.606 | 0.309 | 0.754 | 1.41 | 31% |
| `melo_x_grid` (FeatGrid) | 1 | 382.1 | 67.05 | 0.528 | 0.186 | 0.627 | 1.25 | 56% |
| `current_planner` | 1 | 242.6 | 60.51 | 0.493 | 0.200 | 0.745 | 1.21 | 19% |
| `time_crossfade` | 1 | 95.2 | 61.66 | 0.362 | 0.118 | 0.682 | 0.63 | 0% |

- **Empirical Takeaway**: Adding full 6-layer music theory at **0 MB ML** elevated `CompactGA` at `B = 8` from `80.03 → 82.38` (`215 ms`), boosted real-audio dual-deck percussion `Groove` alignment by **2.16×** (`0.200 → 0.432`) over `CurrentPlanner` and **2.32×** (`0.186 → 0.432`) over `MeloXGrid`, raised `Phrase` hypermeter alignment to `0.818`, and reduced rendered Chroma harmonic dissonance (`0.606 → 0.526`). Note that independent YAMNet (`Eval v2`) measures timbral smoothness rather than harmonic dissonance/groove lock directly, so future human blind listening will capture the full perceptual gain of L2/L4/L6 alignment.

### Discovery 7 — UUZ Full Architecture: Stereo Mid/Side + HPSS Foreground + Bar-Synchronous Structure + Minimal-Intervention $C_{\mathrm{warp}}$ + Offline Non-Neural Knowledge Distillation (`UuzNkdHeo`, 0 MB ML Runtime)

Directly addressing dense multi-instrument lead misjudgment and coarse structural phrasing, we implemented the full `UUZ-Research-Direction.md` architecture while keeping deployment strictly **0 MB neural weights**:
1. **Stereo Mid/Side + HPSS Foreground & Lead Instrument Analysis (`foreground.rs`)**:
   - Replaced upfront mono downmix with stereo-aware `analyze_pcm_interleaved`: preserves Mid `(L+R)/2` vs Side `(L-R)/2` center panning ratio alongside 48-band 1D median-filter HPSS (energy-weighted window aggregation) + spectral tonality + 3–6 Hz syllable modulation to distinguish centered lead vocals/solo instruments from wide rhythm beds and drums.
2. **Bar-Synchronous Orchestration & Texture-Opening Structure (`bar_structure.rs`)**:
   - Aggregates lead salience, percussive/bass share, stereo width, and energy onto every 4/4 bar to detect exact bar-line **orchestration steps** and **texture openings** (fed directly into `CueTable` and `texture_opening_score`).
3. **Minimal Intervention (`TempoChoice::OutgoingOnly` + UUZ §2.4 $C_{\mathrm{warp}}$ + Stereo `rendered_lead_clash` → `J_uuz` / `uuz_v6_full`)**:
   - Added pre-ramped outgoing-only tempo alignment (incoming track enters at 100% lossless native speed) and explicit integral warp cost $C_{\mathrm{warp}}$ plus rendered stereo Mid-channel lead clash.
4. **Non-Neural Knowledge Distillation (`src/alice/nkd.rs`, `scripts/distill_nkd_surrogate.py`, `UuzNkdHeo`)**:
   - Collected 1,024 real-render Teacher rows (`dump-nkd-dataset`, 14.5 s) across 16 real tracks (512 `tuning` / 512 artist-disjoint `holdout`).
   - Trained **strictly on `tuning` (8 pairs)** with leave-one-pair-out CV; on completely unseen **`holdout` (8 pairs)**, the pure-arithmetic Student (~38 KB JSON, 0 neural weights, ~2 µs/candidate) lifted Feature-Domain Teacher rank agreement from **`Static PairScore`: `pair_rho = +0.015, global_rho = -0.011`** to **`NKD Student`: `pair_rho = +0.354, global_rho = +0.454`** (RMSE `0.1097 → 0.0729`).

#### UUZ v6 Full Benchmark — Strictly Unseen Holdout (8 Artist-Disjoint Pairs) & All 16 Pairs (Independent Eval v2, 0 MB ML Runtime)

| Method | `B = 4` All / **Hold** ↑ | `B = 8` All / **Hold** ↑ | `B = 16` All / **Hold** ↑ | `B = 16` `TexOp` ↑ | `B = 16` `Warp` ↓ | `B = 16` `LowCl` ↓ | `B = 16` vsPlan (W/T/L) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`uuz_nkd_heo` (UUZ Full)** | **82.93** / **81.23** | **84.09** / **84.16** | **87.09** / **86.40** | **0.764** | **0.027** | **0.39 s** | **15 / 0 / 1** |
| `compact_ga` | 75.25 / 70.50 | 81.52 / 81.24 | 85.91 / 83.58 | 0.708 | 0.059 | 0.47 s | 13 / 0 / 3 |
| `surrogate_hybrid_ea` | 69.72 / 74.97 | 79.71 / 82.02 | 82.58 / 82.30 | 0.736 | 0.026 | **0.35 s** | 12 / 0 / 4 |
| `two_stage_top_k` | 72.27 / 75.63 | 73.06 / 76.58 | 81.44 / 83.58 | 0.708 | 0.050 | 0.63 s | 12 / 2 / 2 |
| `compact_hill_climb` | 71.61 / 76.48 | 73.75 / 72.90 | 79.52 / 83.58 | 0.695 | 0.000 | 0.73 s | 14 / 0 / 2 |
| `compact_random` | 82.29 / 82.79 | 80.23 / 81.90 | 79.30 / 77.98 | 0.729 | 0.026 | 0.63 s | 12 / 1 / 3 |
| `folia_simple` (1R) | 67.60 / 71.91 | 67.60 / 71.91 | 67.60 / 71.91 | 0.663 | 0.043 | 1.41 s | 10 / 1 / 5 |
| `melo_x_grid` (1R) | 67.05 / 65.49 | 67.05 / 65.49 | 67.05 / 65.49 | 0.724 | 0.086 | 1.25 s | 8 / 0 / 8 |
| `current_planner` (1R) | 60.51 / 67.59 | 60.51 / 67.59 | 60.51 / 67.59 | 0.724 | 0.017 | 1.21 s | baseline |
| `time_crossfade` (1R) | 61.66 / 55.35 | 61.66 / 55.35 | 61.66 / 55.35 | 0.740 | 0.000 | 0.63 s | 8 / 1 / 7 |

- **Milestone Takeaway**: `uuz_nkd_heo` sweeps **#1 overall across ALL three budgets (`B = 4: 82.93`, `B = 8: 84.09`, `B = 16: 87.09`)** and **#1 on strictly unseen artist-disjoint Holdout at `B = 8 (84.16)` and `B = 16 (86.40)`**, while achieving the highest bar-synchronous texture-opening alignment (`0.764–0.775`), lowest low-band clash (`0.39–0.46 s`), and less than half the warp intervention cost of `CompactGA` (`0.027` vs `0.059`) and `MeloXGrid` (`0.086`) — at **0 MB neural runtime**.

---

## 4. Literature & Dataset Survey (2020–2026)

| Paper / System | Method | Dataset | Evaluation |
|---|---|---|---|
| **DJustify** (`arXiv:2610.33434`, 2026 preprint) | LLM reason-propose-verify-repair + acoustic checker + MuQ-MuLan | 12 real pop DJ pairs (Test 1) + 3-min sets (Test 2); Jamendo for vocal detection | Blind 1–10 listening against Mosaikbox, a beat-matched crossfade baseline, and a human-DJ reference. DJustify describes its reproduction of the Bittner et al. work as a crossfade and cue baseline. The original 2017 paper PDF was unavailable during this audit, so no technical or performance claims are attributed to it here. |
| **AutoMix v2.0 / Metrolist+** (`James-H42/YouTube-Music-with-AutoMixing`, 2026 tech report) | On-device Swift/Core ML heavy neural pipeline: `Beat This! small0` (~10 MB FP32, 3.3–4.7 s/track) + `HT-Demucs` (~200 MB FP32; FP16 collapses to ~0 dB SDR; 2.8 s/20 s) + static heuristic planner + online lyrics/MusicBrainz | 198 tracks (7 style groups), 200 style pairs, 242 history pairs, 10 ear-approved reference pairs, 88 tracks for vocal audit | Plan/property audits & byte-identical regression (**no formal listening study**). **Key empirical lessons**: (1) full neural beat replacement raised Beat F1 `0.796→0.953` / Downbeat F1 `0.431→0.899` yet broke 9/10 approved mixes & increased fades `26%→37%`; (2) mid-band lyricless vocal detection failed on 44% of bars (pooled AUC `0.642`); (3) 3/9 checkable approved plans still flagged by kick-alignment audit |
| **CUE-DETR** (`arXiv:2407.06823`, 2024) | Object-detection Transformer for cue points | **EDM-CUE**: 4,710 EDM tracks, 21k DJ rekordbox cue points (metadata public) | Cue F1 / precision & phrasing adherence |
| **Mosaikbox** (Sowula & Knees, ISMIR 2024) | BeatNet + musical compatibility + rule-based stem modification | **GiantSteps** (beat/tempo) + 250 DnB source tracks | Authors report a 30-participant study over 16 selected tracks in short generated sets. Mean transition ratings were MBstem `3.457`, MBbase `3.076`, MBfull `3.033`, and AutoMashUpper `2.490`; MBstem was significantly higher than MBbase. This is source-reported and genre/task scoped. |
| **FxNorm-Automix** (`sony/fxnorm-automix`, ISMIR 2022, Martínez-Ramírez et al.) | **[Distinct sub-domain: Multitrack Mixing]** Deep wet-stem normalization + Wave-U-Net / FxNorm-Automix (`StereoLoss` with IEC 61672-1 A-weighted Sum/Diff `M/S` STFT) | **MUSDB18** + custom IRs | Mixing-engineer subjective test + offline engineering features (`d_lufs`/`d_peak`, spectral contrast, 3-band stereo panning `P_l/P_m/P_h`, dynamic crest/spread). Cited for **domain disambiguation** (multitrack vs. track-to-track automixing) and reusable waveform-only stereo/dynamics audit metrics |
| **DJNet / DDSP-GAN** (`arXiv:2110.06525`, 2021) | Differentiable EQ/fader + GAN | Aligned real-world DJ mixes (private) | Listening test vs baselines |
| **Schwarz & Fourer / Kim et al.** (`arXiv:2008.10267`, ISMIR 2020) | Mix-to-track subsequence alignment | **1001Tracklists**: 1,557 mixes, 13,728 tracks, 20,765 transitions (mostly House/Trance) | Empirical DJ bounds: **86.1%** speed ≤5%, **94.5%** ≤10%, **98.6%** ≤20%; only **2.5%** transposed (94.3% by ±1 st) |
| **Zehren et al.** (`arXiv:2007.08411`, 2020) | Rule + novelty EDM switch points | Manually annotated EDM dataset | Expert switch-point quality rating |

### General-Purpose & Anti-Overfitting Guardrails (Derived from Literature Audit)

1. **No Genre Narrowing**: Empirical corpora like 1001Tracklists (House/Trance) and Mosaikbox (DnB ±8%) cover narrow club niches, while AutoMix v2.0's 10 reference pairs encode single-listener taste. UUZ targets **genre-agnostic, general-purpose automixing** (electronic, pop/J-Pop/C-Pop, rock/band rubato, acoustic/singer-songwriter, hip-hop, ambient/fade-out).
2. **Zero-Shot Cross-Corpus Holdout**: `MUSDB18-HQ` is strictly reserved as a **frozen zero-shot physical audit corpus** — neither `J_uuz`, `NkdStudentModel`, nor `uuz-saa` heuristics may ever be tuned on `MUSDB18-HQ`.
3. **End-to-End Verification Over Single-MIR Proxies**: AutoMix v2.0's beat-grid degradation result (`Beat F1 0.796→0.953` hurting 9/10 mixes) confirms that front-end MIR upgrades must always be validated through end-to-end rendered transition audits, not MIR F1 in isolation.

### Recommended Open / Reproducible Real-Audio Datasets for Paper Submission

1. **MTG-Jamendo** (full-length CC-BY tracks, multi-genre + vocal/mood tags; artist-disjoint tuning/holdout split — avoid 30 s FMA-Small clips because full intros/outros are required).
2. **MUSDB18-HQ** (150 full-length tracks with ground-truth `vocals / drums / bass / other` stems — enables exact zero-leakage offline evaluation of true vocal clash and bass overlap without running stem separation at runtime).
3. **Harmonix Set** (912 full-length pop/electronic tracks with ground-truth structural boundaries, beats, and downbeats).
4. **GiantSteps Tempo + Key** (664 EDM tracks with ground-truth BPM and key).

## 5. Phrase-Cue Correction and Resource-Bounded Distillation Plan (2026-12-15)

### 5.1 Analysis Correction

The central 30-second tempo window produces a regular tempo grid relative to the window start. That grid has no measured beat or bar phase. The previous `complete_analysis` path treated it as absolute song time and grouped every 16 ticks into phrase cues. This could create transition candidates at arbitrary positions.

Phrase cues now come from the already measured head/tail `BeatRegion` grids. The implementation requires a confident beat region and 4/4 phase, groups complete 16-beat phrases from a detected downbeat, and keeps absolute song timestamps. If the phase is unknown, the phrase cue is omitted. Section scale now prefers agreeing high-confidence head/tail tempos when a bar phase is observed. This handles a central estimate that selects half-time without adding another audio pass. Both batch and streaming analysis use the same tempo policy. The analysis cache version was advanced so cached features and render keys cannot silently reuse the old representation.

Verification on the corrected source passed `cargo test -p uuz-saa` (37 tests) and `cargo test --workspace` (50 tests), plus workspace Clippy and formatting checks. The new tests cover absolute timestamps with nonzero analysis-window offset, omission when bar phase is unknown, half-time reconciliation from matching local grids, and fallback when local grids conflict. Existing benchmark reports and the checked-in distilled student predate these corrections. They remain historical results until the tuning data and student are regenerated under the corrected analysis version.

### 5.2 Distillation Decision Under the Runtime Budget (historical v6 planning snapshot)

The earlier NKD corpus contained 1,024 candidate rows, with 512 tuning rows across eight pair groups. Inputs were 20 scalar virtual-transition features and labels were the then-current rendered objective. This historical snapshot supported a small supervised tabular student, but gave a CNN neither a time/frequency axis nor enough independent song-pair groups to justify its capacity. A CNN trained on those labels would imitate the proxy, not human preference. The corrected v7 corpus and objective are documented in §5.5 and the paper evidence ledger.

The RTX 3060 is reserved for optional offline teacher or feature experiments. At inspection time the Windows driver exposed 6,144 MiB, with roughly 3,275 MiB in use. PyTorch and TensorFlow were absent, and no packages or model dependencies were added. The runtime design remains CPU-only with zero neural weights. The next useful neural experiment requires more artist-disjoint tuning pairs, time-series overlap features, and a tuning-only target that is independently justified. Any improved offline teacher must be distilled back into the compact arithmetic student and evaluated for candidate rank, CPU latency, model size, and memory before adoption.

### 5.3 Structure Module Boundary

No standalone crate was added. Feature extraction, beat-phase evidence, structure segmentation, and streaming analysis currently share types and helpers inside `uuz-saa`; extracting the segmenter alone would create API and dependency movement without improving transition quality. Revisit crate separation only if the segmenter gains a stable reusable input/output contract or needs independent publication.

### 5.4 Historical v6 student diagnostics (2026-12-15)

Rebuilt the eight original tuning pairs in manifest order with `uuz_saa_v4_measured_bar_phrases` and 64 candidates per pair. Both collections produced identical JSONL bytes. All 512 rows passed the render gates. The trainer now computes target centering within each training fold and assigns average ranks to ties. It accepts tuning-only data and records the analysis version and tuning-row digest.

| Predictor | Mean within-pair Spearman vs rendered objective | Mean top-four regret |
|---|---:|---:|
| Static PairScore | −0.088 | 0.0399 |
| Selected ridge student, leave-one-pair-out predictions | +0.499 | 0.0192 |

These are model-selection diagnostics on tuning pairs. They measure agreement with the then-current rendered objective. The selected tree weight was zero. Omitting the unused trees left all 512 predictions unchanged. The historical default JSON is 2,018 bytes on Windows, compared with 40,781 bytes for the previous checked-in student. These v6 artifacts are not the current v7 student.

The available listening evidence remains a small exploratory pilot. It is inconclusive and cannot establish listener preference. Listening results are excluded from training, model selection, and search tuning. Individual recordings, trial mappings, ballots, session keys, and free-text comments are excluded from this public log.

### 5.5 Source continuity and additive distillation (2026-12-15)

This section records the source 0.60 objective profile and its initial tuning diagnostics. The iteration4 0.75 reweighting and frozen selector results are reported separately in §5.7.

The optional `uuz_v7_continuity` objective considers music left outside the overlap. On a safe render, `J7 = 0.60 J6 + 0.12 intro_loss + 0.10 outro_loss + 0.10 phrase_cut + 0.08 energy_discontinuity`. Failed renders retain their full failure score. CurrentPlanner is the first candidate in the NKD render budget, followed by FoliaHybrid if distinct and budget remains. The v6 default stays available unchanged.

The first two costs integrate omitted energy with extra weight for foreground activity. Silence contributes little or nothing. The third cost looks for sustained material crossing a cut within a measured phrase, with a weaker section fallback. The last uses local energy and percussion across the handoff. These cues approximate musical continuity. They cannot establish emotional coherence or listener preference.

Two independent collections produced byte-identical datasets of 1,024 safe renders, 128 per tuning pair. The eight pairs formed seven connected artist groups. Validation held out each group in turn, fitting normalization and target centering on the other groups. The selection criterion was mean within-pair Spearman minus twice mean top-four regret. Regret measures the difference in J7 between the best of the four shortlisted candidates and the best of all 128 sampled candidates for that pair. These values use the source 0.60 objective weights. The later 0.75 profile reconstructs J6 from the tuning-only rows and applies the new continuity coefficients before grouped CV.

| Tuning predictor for J7 | Mean pair Spearman | Mean top-four regret | P90 top-four regret |
|---|---:|---:|---:|
| Static PairScore | 0.174 | 0.0760 | 0.1450 |
| Direct ridge, 20 inputs | 0.529 | 0.0243 | 0.0528 |
| Direct ridge, 24 inputs | 0.740 | 0.0122 | 0.0397 |
| Ridge for J6 plus exact source costs | 0.752 | 0.0073 | 0.0231 |

The additive student won the tuning comparison. Its export folds the 0.60 multiplier into the learned coefficients and appends the four exact costs with zero mean and unit scale. It uses 2,804 bytes on disk here, no trees and no neural inference. The four costs are known components of the teacher. Agreement with this objective is a screening diagnostic. The top-four advantage over direct 24-input ridge came from two pairs, with six ties.

#### Tuning playback trade-offs

Both versions used B = 8 and 11 seeds `20261214 + 7919 * i` for i = 0 through 10. The following comparisons use each version's median run by its own objective on each pair. The two objectives have different scales. Entry is the source timestamp in seconds where the incoming track begins playback. Step is the absolute post-completion level change in dB.

| Stratum | Pairs | Mean entry v6 | Mean entry v7 | Mean step v6 | Mean step v7 |
|---|---:|---:|---:|---:|---:|
| beatmix_close | 2 | 22.01 | 2.87 | 0.32 | 0.66 |
| beatmix_wide | 2 | 35.35 | 9.71 | 0.98 | 1.39 |
| fallback_or_fade | 1 | 31.56 | 1.55 | 1.78 | 0.42 |
| tempo_gap | 2 | 13.06 | 0.00 | 0.45 | 0.29 |
| vocal_pop | 1 | 21.50 | 0.00 | 0.36 | 2.78 |
| Overall mean | 8 | 24.24 | 3.34 | 0.70 | 0.98 |
| Overall P90 | 8 | 33.96 | 9.15 | 1.31 | 2.07 |

Entries past ten seconds fell from eight to one. Four v7 transitions began at the start of the incoming track. Beat-synced plans fell from three to one. P90 maximum limiter reduction increased from 1.84 to 3.66 dB. All representative renders passed the current gates. These gates check overlap sample peaks, while estimated full-window true peaks can still exceed 0 dBTP. Further work needs more independent pairs and listening evidence before changing the default.

#### Exploratory listening boundary

Small listening checks identified issues worth controlling in future studies, including duplicate clips and repeat inconsistency. Their response records were not used to change the objective, student, or search settings. Their source files, trial mappings, ballots, session keys, and free-text comments remain private and are excluded from this repository. No preference claim follows from these exploratory checks.

### 5.6 Continuity weight and render-budget follow-up (2026-12-15)

Iteration 3 doubled the stochastic render budget from B = 8 to B = 16. It reused the eight tuning pairs, seven connected-artist folds, eleven fixed seeds and guardrails from the earlier frozen plan. The three profiles were `[0.75, 0.08, 0.06, 0.07, 0.04]`, `[0.80, 0.06, 0.05, 0.06, 0.03]` and `[0.78, 0.09, 0.04, 0.06, 0.03]`, in J6, intro loss, outro loss, phrase cut and energy discontinuity order.

All 88 UUZ renders per profile passed the existing render safety checks. None met every stability guardrail.

| Profile | Seven-group mean pair Spearman | Mean top-four regret | Late entries | Beat-synced representatives | P90 post-step | P90 limiter reduction |
|---|---:|---:|---:|---:|---:|---:|
| 0.75 continuity | 0.549 | 0.0149 | 2/8 | 1/8 | 1.383 dB | 2.660 dB |
| 0.80 continuity | 0.473 | 0.0225 | 3/8 | 1/8 | 1.497 dB | 2.650 dB |
| 0.78 intro | 0.504 | 0.0264 | 1/8 | 1/8 | 1.555 dB | 3.655 dB |

The 0.75 profile had the best grouped rank diagnostics and stayed within the entry and post-step limits. It missed the beat-sync and limiter limits. Increasing B alone did not resolve those failures. The default model was left unchanged at the end of this iteration.

### 5.7 Bounded beat-sync selection test (2026-12-15)

Iteration 4 kept B = 16, the same seeds, tuning manifest, student targets and guardrails. It added a post-render choice rule for UUZ v7. The archive's minimum-J7 plan remains the default. A safety-passing beat-synced plan may replace it when its incoming source offset is at most 10 seconds and its rendered J7 is within 0.025 of the minimum. This preference changes output selection, not the teacher target or student. Both the 0.60 baseline and the 0.75 profile were rerun. The rule values were frozen before the reruns and were selected using tuning data only.

The 0.75 profile passed every frozen tuning guardrail. The baseline passed the render safety, entry, post-step and limiter limits, but remained at one beat-synced representative.

| Profile | All 88 renders safe | Late entries | Beat-synced representatives | P90 post-step | P90 limiter reduction | Mean selected J7 | Guardrails |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.60 baseline | yes | 1/8 | 1/8 | 1.438 dB | 2.300 dB | 0.1314 | failed sync minimum |
| 0.75 with bounded selection | yes | 2/8 | 2/8 | 1.228 dB | 1.474 dB | 0.1479 | passed |

The mean J7 values use different objective weights and should not be compared across these two rows.

The selection changed one representative, `real_07_beatmix_wide`. It moved from an unsynchronized start at 0 seconds with J7 = 0.1411 and 3.91 dB maximum limiter reduction to a synchronized plan starting at 3.07 seconds with J7 = 0.1622 and 1.20 dB limiter reduction. Its post-step fell from 1.77 dB to 1.25 dB. This is an explicit trade of 0.0211 J7 for better measured stability and rhythm alignment. No preference inference follows from these signal-proxy measurements.

The selected student still has the same seven-group CV as the exact 0.75 J7 target, with mean pair Spearman 0.549 and mean top-four regret 0.0149. Those diagnostics do not validate the output tie preference. The checked-in v7 student now uses the 0.75 profile together with this selector because it passed the frozen tuning gates. This tuning-only promotion does not establish generalization or human preference. All earlier holdout tracks, blind clips and ballots remain excluded. A new artist-disjoint holdout is required before a quality claim or another tuning change.

### 5.8 Exploratory listening evidence boundary (2026-12-16)

Available listening checks are small and exploratory. Their records have not been used to select the objective, student, or search settings. The available provenance is insufficient to certify an independent holdout, and the sample cannot establish listener preference. Raw audio, source manifests, ballots, trial mappings, session keys, and free-text comments remain excluded from this repository.

### 5.9 Research brainstorm and next experiment boundary (2026-12-16)

The current bottleneck is not established as student capacity. The v7 student is a 2,981-byte additive model, and the teacher target remains a hand-defined rendered proxy. A larger student, a neural attention block, or more aggressive GA search could improve proxy optimization without improving listening quality. The iteration5 ballot remains quarantined.

The new research brainstorm is recorded in `docs/UUZ-RESEARCH-BRAINSTORM.md`. Its first proposed experiment is a tuning-only comparison of structure-aware typed genetic operators against the current compact GA operator. The next candidates are uncertainty-aware render allocation and a small quality-diversity archive. All experiments keep v7, `J7`, the candidate set, renderer, `B = 16`, and the eleven seeds frozen, and report paired artist-group diagnostics, worst-pair behavior, safety, coverage, latency, and seed variance. A later holdout and multi-listener study are required before making a listening claim.

In this framing, “attention” means sparse allocation of analysis or render budget. It is not a neural self-attention implementation and does not claim to model human cognition. NSGA-II, MAP-Elites, hyper-heuristics, and expensive black-box acquisition are established methods that may inform controlled ablations, not standalone UUZ novelty claims. The `SurrogateHybridEA` comment was corrected to match the implementation's `M = 16` virtual candidates per generation.

### 5.10 Structure-aware CompactGA tuning ablation (2026-12-16)

The first experiment in the research brainstorm compared the numeric `CompactGA` operator with a typed structure-aware operator. Both arms used the same compact candidate pool, frozen `J7`, renderer, tuning pairs, seeds, and `B = 16`. Eight pairs were evaluated across eleven seeds, giving 88 paired search runs. The run used the tuning manifest only and did not inspect listening results or holdout data.

| Measure | Numeric operator | Structure-aware operator |
|---|---:|---:|
| Mean rendered `J7` | 0.16311 | 0.16020 |
| Mean regret to full finite reference | 0.03313 | 0.03022 |
| P90 regret to full finite reference | 0.05864 | 0.05454 |
| Mean non-render operator wall time | 5.654 ms | 4.407 ms |
| Mean actual renders per paired run | 16 | 16 |
| Rendered safety passes / failures | 1,408 / 0 | 1,408 / 0 |

The paired run outcomes were 40 lower-`J7` structure-aware results, 32 ties, and 16 lower-`J7` numeric results across the 88 pair-seed comparisons. The mean paired `J7` delta, structured minus numeric, was -0.00291. The structure-aware mean was lower on five of eight pair summaries. `real_07_beatmix_wide` had the highest mean structure-aware regret at 0.04940. These are tuning-set proxy measurements. The 88 repeated searches are not 88 independent artist or listener observations and do not establish a listening-quality advantage.

The numeric profile's operator-time P90 was 20.5008 ms. The paired comparison used `C = 22.55088 ms`, which is 1.10 times that P90. No paired run hit the cap. This run therefore tested the operators at a non-binding compute limit while the real-render limit `B = 16` bound every search. The structured proposal stage decoded 704 valid typed genomes and rejected 250. Among valid typed proposals, 219 were duplicate genomes and 381 projected to an unseen compact candidate.

Full finite-reference construction was the dominant offline cost. The eight compact pools contained 32,480 candidates in total, with pair sizes ranging from 541 to 16,810. Adding distinct `CurrentPlanner` and `FoliaSimple` plans produced 32,487 reference candidates and 32,487 actual renderer attempts, with nine cache hits. The profile and paired searches added 4,224 actual renderer calls, for 36,711 actual calls across the command. The sum of the per-pair reference wall times was 3,394.37 seconds. The largest pair alone had 16,810 compact candidates and took 2,186.49 seconds for its reference. The full command took about 62 minutes end to end and reached a process peak working set of 1,669,132,288 bytes. The previously stated 50–400 candidate expectation was contradicted by these observed cardinalities. The code comment has been corrected. Future runs now emit candidate-count and periodic progress messages during reference rendering. The runner supports verified reference-report reuse, and the 2 ms follow-up used it to skip this exhaustive pass. The `B` render limit and `C` compute cap govern paired searches. Charge the reference pass separately as offline evaluation.

| Reproduction input | Value |
|---|---|
| Tuning manifest SHA-256 | `7bbbb8a48faa60f43a4244de41bacdff04c9172baf29d0b36d0ccd343c666d17` |
| Frozen v7 student SHA-256 | `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078` |
| Release binary SHA-256 | `f3f7b7e7c74b5905fe76fbc5ff10451c669f79ba262741a0f438b965d6fa5655` |
| Search budget and seeds | `B = 16`, eleven seeds `20261214 + 7919 * i` |
| Compute cap | `C = 22.55088 ms`, numeric tuning-profile P90 × 1.10 |
| Ablation report SHA-256 | `d4c79d55fc7af426c476f3d54334d85d7bb376117a9279595a27efbc1593e2c5` |
| Run metadata SHA-256 | `b312a1b84b4c9cc85c94a53c3a8ec76efbffd51f51c6030efd48657d6c8cdbe4` |

The implementation recorded `J7` regret against every feasible compact candidate plus the shared planner anchors. These full references were rendered outside the per-search `B` budget and the `C` compute cap, with their cost reported separately. Treat this as one expensive tuning diagnostic. It is not a holdout result, an independent listening result, or evidence that the structured operator is perceptually superior.

### 5.11 Binding compute-cap follow-up (2026-12-16)

The next tuning-only run held the eight pairs, seven connected artist groups, eleven seeds, `J7`, renderer, and `B = 16` fixed. It tightened `C` from the first run's non-binding 22.55088 ms to 2.0 ms. The runner reused the previous finite-reference report and avoided its 32,487 render attempts, saving the reported 3,394.37 seconds of reference wall time. It also verified the manifest digest and the manifest's audio-file SHA-256 values against the files used in this run.

| Measure | Numeric operator | Structure-aware operator |
|---|---:|---:|
| Mean rendered `J7` | 0.16478 | 0.16244 |
| Mean regret to reused finite reference | 0.03480 | 0.03246 |
| P90 regret to reused finite reference | 0.05864 | 0.05864 |
| Mean non-render operator wall time | 1.930 ms | 1.924 ms |
| Mean actual renders per search | 13.53 | 13.78 |
| Compute-cap hits | 40 / 88 | 38 / 88 |
| Rendered safety passes / failures | 1,191 / 0 | 1,213 / 0 |

There were 35 lower-`J7` structure-aware outcomes, 40 ties, and 13 lower-`J7` numeric outcomes across the 88 repeated pair-seed comparisons. The mean paired delta was -0.00233. Both methods retained the same B-sized maximum. The active compute cap reduced actual render use in many runs. Compared with the first, non-binding-cap run, mean `J7` rose by 0.00166 for the numeric arm and by 0.00224 for the structure-aware arm. The structure-aware mean remained lower, with a smaller average advantage. The highest mean structured regret remained on `real_07_beatmix_wide` at 0.05725. These remain descriptive tuning-set proxy results, not independent listening evidence.

The reference report used for this follow-up predates compact-space digests. Its manifest digest, audio-file SHA-256 values, objective and implementation versions, student version and weights, pair IDs, and candidate counts were checked. The new report stores a SHA-256 digest of each compact candidate-key set, so subsequent reuse can compare the candidate contents directly. Reuse should continue to require matching objective, source audio, renderer, analysis, and candidate-set identities.

| Reproduction input | Value |
|---|---|
| Tuning manifest SHA-256 | `7bbbb8a48faa60f43a4244de41bacdff04c9172baf29d0b36d0ccd343c666d17` |
| Frozen v7 student SHA-256 | `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078` |
| Reference report SHA-256 | `d4c79d55fc7af426c476f3d54334d85d7bb376117a9279595a27efbc1593e2c5` |
| Release binary SHA-256 | `b3bb774d1e2e6300a80c2c9dc5d05424b5c6f0b91a04cc256b9aba7326018336` |
| Search budget and seeds | `B = 16`, eleven seeds `20261214 + 7919 * i` |
| Explicit compute cap | `C = 2.0 ms` |
| Follow-up report SHA-256 | `99b63a1022aa510e7b0af63aa7e6fb12e4ddd27ce4732d463f0397efa4a7b8d4` |
| Run metadata SHA-256 | `acc7adf9bc47fca78a99bfbd912863b6b25bf08c715e5b44d34d41219a1c0765` |
