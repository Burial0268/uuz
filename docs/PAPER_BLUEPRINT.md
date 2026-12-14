# UUZ Paper Blueprint

**Working Title**: *UUZ: Resource-Efficient Music Automixing via Structural Audio Analysis, Hybrid Evolutionary Optimization, and Non-Neural Knowledge Distillation*  
**Companion Direction Doc**: `docs/UUZ-Research-Direction.md`  
**Target Venues**: ISMIR / ICASSP / IEEE-ACM TASLP / ACM MM

---

## 1. Core Thesis & Research Questions

**Scope Disambiguation**: In MIR literature, *Automatic Music Mixing* spans two distinct tasks: (a) **Multitrack Mixing** (combining dry/wet instrument stems into a single stereo master, e.g., `FxNorm-Automix`, Martínez-Ramírez et al., ISMIR 2022) and (b) **Track-to-Track Transition Automixing** (seamlessly chaining two finished recordings). UUZ addresses **general-purpose, genre-agnostic track-to-track automixing** under strict CPU/memory constraints, without overfitting to narrow club genres or single-corpus heuristics.

Existing automatic DJ / track-to-track systems fall into two extremes:
1. **Heavy Neural Pipelines** (MixWeaver with Demucs 4-stem separation; DJustify with LLM + Audio-LM + MuQ-MuLan; Folia desktop with Beat This! 41 MB + htdemucs 92 MB; AutoMix v2.0 / Metrolist+ with Core ML `Beat This! small0` 10 MB FP32 + `HT-Demucs` 200 MB FP32 + online lyrics/API): strong stem control on supported tracks, but require 100–210+ MB weights, FP32 precision, and multi-second per-track/per-overlap compute (and static planners still suffer unverified waveform clashes).
2. **Deterministic Rule Planners** (SPlayer `plan_for_pair`, Liquidsoap autocue, rule-only Folia/MeloX): `< 1 ms` CPU and zero neural weights, but evaluate only static feature proxies without waveform-render feedback and suffer audible dips, vocal/bass clashes, or limiter overloads when structural cues conflict.

**Research Questions**:
- **RQ1 (Representation & Compression)**: Can typed, finite-domain mixing primitives derived from lightweight structural audio analysis cover existing production rule planners (100% coverage, zero silent repair) while compressing the combinatorial space (`~10⁵ → ~10³`) by >30×?
- **RQ2 (Multi-Fidelity Hybrid Search under Tight Budget)**: Under strict CPU/render budgets (`B ∈ {4, 8, 16}`, `< 0.5 s/pair`), does a **Surrogate-Assisted Memetic Hybrid EA** (rule prior warm-start + non-neural distilled surrogate screening + real-render DSP selection + local memetic refinement) outperform deterministic rules, uniform random search, hill climbing, and standard GA — and generalize **zero-shot** across unseen artists, genres, and datasets?
- **RQ3 (Proxy Alignment & Tight-Budget Regularization)**: How do length bias and proxy reward hacking affect evolutionary audio optimization, and can a **length-invariant pure-DSP objective** plus tight-budget regularization align with independent neural music evaluators, ground-truth stem physics (`MUSDB18-HQ`), stereo/dynamic preservation, and human listeners without putting any ML model inside the optimizer?

---

## 2. Proposed Method Architecture

1. **Lightweight Structural Analysis Front-End** (ablation arm A: 0 MB pure-DSP `uuz-saa`, with baseline PCM primitives adapted from SPlayer `gmplayer-automix-analysis`; optional ablation arm B: `< 2 MB` tiny neural beat/vocal evidence such as BeatNet):
   - Extracts head/tail beat regions & downbeats, novelty section boundaries, `body` (decay onset) vs `sounding` (silence end), vocal activity runs, multiband outro/intro energy, and `EmotionalArc` (`Afterglow`/`Lift`/`Sustain`/`Drift`/`Neutral`).
2. **Typed Finite-Domain Mixing Primitives (`TransitionGenome`) & Structural Manifold Compression**:
   - Discrete genes: `Recipe ∈ {BeatMix, Blend, Handoff, RingOut}`, stable `OutgoingCueId` / `IncomingCueId` (raw seconds never mutate), discrete bar/duration slots, handoff slots, folded tempo mode, and mixer-valid DSP presets (`BassSwap`, `[-3, +3] dB` `BandMorph` tilt, `EchoOut`).
   - Deterministic `decode -> validate -> canonicalize` pipeline (strict constraint rejection with stable reason codes, ~10–25% canonical deduplication).
3. **Length-Invariant Pure-DSP Render Objective (`J_dsp`, 0 MB ML)**:
   - Safety hard gates (finite PCM, frame accounting, headroom/limiter bounds).
   - Length-invariant rendered spectral-envelope smoothness (24-band FFT log-mel **excess per-frame step & jerk** relative to pre-A / post-B context — eliminating the `Detour ∝ T` bias discovered on `b_7a97470d.wav`).
   - 400 ms momentary loudness jerk & post-completion step (`|post_step_db|`).
   - Beat phase alignment, low/mid band clash, vocal overlap, and emotional/phrase continuity.
4. **Surrogate-Assisted Memetic Hybrid EA (`SurrogateHybridEA`)**:
   - **Warm-start**: 1 best deterministic prior (`FoliaHybrid` or `CurrentPlanner`) + stratified cross-recipe diverse seeds.
   - **Level-1 Surrogate Screening (~16 µs/cand)**: Generate `M = 24` virtual offspring per generation via tournament selection + recipe-compatible grouped crossover + local cue/bar mutation; pre-screen with cheap feature surrogate (`PairScore` + structural proximity) and render only the Top-2 offspring via real DSP (`AutoMixStretch` + `render_offline_mix`).
   - **Level-2 Memetic Refinement**: Spend the final 2 renders of budget `B` on 1-step structural neighbors around the best rendered plan.

---

## 3. Planned Experimental Tables & Figures

- **Table 1 — Resource Footprint & Search Space Census**: Model size (MB), RAM, analysis time, raw vs. compressed space `N`, single-render cost, and exhaustive-render hours vs. MixWeaver / Folia / AutoMix v2.0 (Metrolist+, ~210 MB FP32 Core ML) / DJustify.
- **Table 2 — Proxy Reward-Hacking & Length-Bias Ablation**: `J_proxy v1` (straight-line RMS hack) → `J_proxy v2` (normalized clash 16 s mud hack) → `J_dsp v3` (`Detour ∝ T` short-cut bias) → `J_dsp v4` (length-invariant excess step/jerk) → `J_uuz v6` (stereo Mid/Side + HPSS + bar structure + minimal-intervention $C_{\mathrm{warp}}$), evaluated on independent Eval v2 (zero leakage).
- **Table 3 — Main Multi-Method & Zero-Shot Generalization Benchmark (Open Real-Music Holdout)**: `TimeCrossfade`, `SPlayer CurrentPlanner`, `FoliaSimple`, `FoliaHybrid`, `MeloXGrid`, `TwoStageTopK`, `CompactRandom`, `CompactHillClimb`, `CompactGA`, `SurrogateHybridEA`, `UuzNkdHeo` on artist-disjoint real holdout, **MTG-Jamendo** (multi-genre + cross-genre strata), and **MUSDB18-HQ** (strictly zero-shot holdout: ground-truth `vocals`/`bass` stem clash + `FxNorm`-inspired 3-band stereo panning continuity & dynamic crest preservation; reporting both mean and P90 tail).
- **Figure 1 — Budget Pareto & Proxy Goodharting Curve (`B ∈ {1, 4, 8, 16, 32}`)**: Shows quality vs. wall-clock latency across budgets and confirms monotonic scaling without Goodharting.
- **Table 4 — Front-End Evidence & Primitive Ablation**: Model-Free DSP analysis (`uuz-saa` 0 MB Stereo Mid/Side + HPSS) vs. Tiny-ML BeatNet (~1.5 MB) — auditing both **MUSDB18-HQ ground-truth vocal detection ROC-AUC** (against AutoMix v2.0's `0.642` mid-band energy reference) and **end-to-end transition quality** (explicitly testing the AutoMix v2.0 finding that higher beat F1 alone does not guarantee better mixes); primitive ablations (cue-only, bars-only, recipe-only, `EmotionalArc` on/off).
- **Table 5 — Blinded Human Listening Study**: Win/Tie/Loss + paired cluster 95% CI + hidden-repeat intra-rater consistency + correlation between Eval v2 ML/physical judges and human preferences.

---

## 4. Immediate Prototype Engineering Queue (Next Iteration)

1. **MUSDB18-HQ Zero-Shot Physical Audit & Waveform Stereo/Dynamics Audit (`scripts/musdb_physical_audit.py` + `uuz analyze-track`)**:
   - Strictly offline, zero-leakage auditor implementing:
     - `audit-clips`: blinded stereo WAV 3-band panning drift (`P_l/P_m/P_h`), M/S width jump, dynamic crest-factor preservation, and IEC 1672 A-weighted M/S spectral excess step (works on any corpus immediately).
     - `audit-vocals`: zero-shot MUSDB18-HQ `uuz-saa` 0 MB vocal/lead ROC-AUC & PR-AUC against ground-truth `vocals.wav` (benchmarked against AutoMix v2.0's `0.642` mid-band reference).
     - `audit-stems`: exact post-hoc ground-truth `vocals.wav` & `bass.wav` simultaneous overlap audit on MUSDB18-HQ transitions.
     - `build-musdb-manifest`: artist-disjoint, `holdout`-only `mixture.wav` manifest builder preventing stem/tuning leakage.
2. **General-Purpose Cross-Corpus Validation (Anti-Overfitting)**:
   - Freeze `J_uuz` and `NkdStudentModel` trained strictly on `tuning` split; run zero-shot benchmarks on unseen multi-genre corpora (**MUSDB18-HQ** and **MTG-Jamendo**) without retuning any threshold or weight.
   - Audit whether `uuz_nkd_heo` exhibits excessive outgoing content truncation or incoming intro skipping across diverse genres before adding any new constraints.
3. **Optional DSP Smoothness Check (UUZ-SET)**:
   - Evaluate quintic easing ($6a^5 - 15a^4 + 10a^3$) for `TempoChoice::OutgoingOnly` pre-overlap ramps and lightweight phase-lock on rubato live-band tracks, keeping only general-purpose improvements that hold across all strata.
