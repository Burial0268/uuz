# UUZ Paper Blueprint

**Working Title**: *UUZ: Resource-Efficient Music Automixing via Structural Audio Analysis, Hybrid Evolutionary Optimization, and Non-Neural Knowledge Distillation*  
**Companion Direction Doc**: `docs/UUZ-Research-Direction.md`  
**Target Venues**: ISMIR / ICASSP / IEEE-ACM TASLP / ACM MM

## 0. Study Scope and Evidence Status

The paper studies resource-constrained **track-to-track transitions**. FxNorm-Automix is a multitrack production-mixing reference and is used only for transferable stereo and dynamics audit ideas.

A source-checked comparison of cue estimation, transition-effect generation, joint DJ planning, and claim limits is recorded in `docs/RELATED_WORK_AND_CLAIM_AUDIT.md`.

The core benchmark covers 16 pairs, with eight tuning pairs and eight holdout pairs. A separate small listening pilot remains exploratory. Its source provenance is insufficient to certify an independent holdout, and its limited size cannot establish human preference. Listening data remain quarantined from tuning and selection. These results do not establish broad cross-corpus generalization or population-level preference. A provenance-verified artist-disjoint study and the MUSDB18-HQ / MTG-Jamendo audits remain future work. Individual tracks, ballots, trial mappings, session keys, and free-text comments are excluded from this repository.

The current student was regenerated on tuning-only rendered candidates analyzed with `uuz_saa_v4_measured_bar_phrases`. It has 24 scalar inputs, uses additive ridge, has no trees, and is 2,981 bytes. The 1,024 rows represent 128 candidates on each of eight tuning pairs, grouped into seven artist-connected folds. Its recorded mean group-CV Spearman of 0.549 and mean Top-4 regret of 0.0149 refer to imitation of the frozen v7 teacher objective. They are tuning-group proxy diagnostics, not human-preference evidence. The frozen model SHA-256 is `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078`.

Use versioned objective names throughout the paper. `J6` denotes `uuz_v6_full`. `J7` denotes `uuz_v7_continuity`, which combines `J6` and four rendered source-continuity costs using the frozen iteration4 weights `[0.75, 0.08, 0.06, 0.07, 0.04]`. The student predicts `J7` for candidate ranking. Avoid unversioned `J_uuz` when a specific target is meant. Teacher agreement measures proxy imitation and candidate-ranking utility. It must not be described as a direct listener-quality target. The deployment target remains CPU-only with no neural inference dependency and a compact arithmetic student.

The previous phrase-cue implementation used a synthetic central-window tempo grid that had no measured bar phase. This could place phrase candidates at arbitrary song times. Phrase cues now derive from measured head/tail beat regions only when the 4/4 phase is confident. Section duration also uses a consistent, phase-checked local tempo when the global estimate selects a half-time value. The analysis cache version has been bumped. Results and distilled targets produced before these corrections are historical snapshots and should be regenerated before reporting them as results for the corrected pipeline.

The checked-in v7 student and its 1,024-row tuning dataset are the regenerated corrected-version artifacts identified above. Earlier model files and reports remain historical and must not be combined with the v7 metrics.

---

## 1. Core Thesis & Research Questions

**Scope Disambiguation**: In MIR literature, *Automatic Music Mixing* spans two distinct tasks: (a) **Multitrack Mixing** (combining dry/wet instrument stems into a single stereo master, e.g., `FxNorm-Automix`, Martínez-Ramírez et al., ISMIR 2022) and (b) **Track-to-Track Transition Automixing** (seamlessly chaining two finished recordings). UUZ addresses **general-purpose, genre-agnostic track-to-track automixing** under strict CPU/memory constraints, without overfitting to narrow club genres or single-corpus heuristics.

Prior automatic DJ systems address different subproblems and deployment targets. DJtransGAN learns EQ and fader controls for fixed track pairs. DJustify jointly plans tracks, cues, overlap, and technique with a 4-bit Qwen3.6-35B-A3B model on a 48 GB GPU, according to its 2026 preprint. Cue-point detectors, rule-based planners, stem-aware mixers, and playlist sequencers have different inputs and outputs. They should not be collapsed into one neural-versus-rules category.

For resource comparisons, report model files, precision, hardware, peak memory, preprocessing, inference latency, API use, and rendered-candidate budget per system. Use primary-source values or matched local measurements. Do not assign a shared weight-size or precision claim to systems with different deployment paths. For deterministic baselines, measure this workspace's exact implementation and state whether planning uses rendered-audio feedback.

**Proposed Research Questions**. These are research aims. Current evidence answers only the named, local portions below and does not establish the generalization claims in RQ2 or RQ3.
- **RQ1 (Representation & Compression)**: Can typed, finite-domain mixing primitives derived from lightweight structural audio analysis cover existing production rule planners (100% coverage, zero silent repair) while compressing the combinatorial space (`~10⁵ → ~10³`) by >30×?
- **RQ2 (Multi-Fidelity Hybrid Search under Tight Budget)**: Under strict CPU/render budgets (`B ∈ {4, 8, 16}`, `< 0.5 s/pair`), does a **Surrogate-Assisted Memetic Hybrid EA** (rule prior warm-start + non-neural distilled surrogate screening + real-render DSP selection + local memetic refinement) outperform deterministic rules, uniform random search, hill climbing, and standard GA — and generalize **zero-shot** across unseen artists, genres, and datasets?
- **RQ3 (Proxy Alignment & Tight-Budget Regularization)**: How do length bias and proxy reward hacking affect evolutionary audio optimization, and how does the length-invariant rendered-DSP target `J7` compare with independent waveform and music-model measurements? Any preference claim requires a separate human study. Independent pretrained judges remain outside the optimizer. The compact arithmetic NKD student may predict tuning-only `J7` scores for candidate ranking.

---

## 2. Proposed Method Architecture

This section describes the intended method, not a claim that every listed ablation or component has been evaluated. The system under the current v7 experiment uses the corrected 0 MB neural-weight structural analyzer and the compact arithmetic NKD student. Optional neural front-end comparisons and the proposed independent beat audit remain future experiments.

1. **Lightweight Structural Analysis Front-End** (current arm: 0 MB neural-weight `uuz-saa`, with baseline PCM primitives adapted from SPlayer `gmplayer-automix-analysis`; optional neural beat or vocal evidence is a future ablation and is not part of v7):
   - Extracts head/tail beat regions & downbeats, novelty section boundaries, `body` (decay onset) vs `sounding` (silence end), vocal activity runs, multiband outro/intro energy, and `EmotionalArc` (`Afterglow`/`Lift`/`Sustain`/`Drift`/`Neutral`).
2. **Typed Finite-Domain Mixing Primitives (`TransitionGenome`) & Structural Manifold Compression**:
   - Discrete genes: `Recipe ∈ {BeatMix, Blend, Handoff, RingOut}`, stable `OutgoingCueId` / `IncomingCueId` (raw seconds never mutate), discrete bar/duration slots, handoff slots, folded tempo mode, and mixer-valid DSP presets (`BassSwap`, `[-3, +3] dB` `BandMorph` tilt, `EchoOut`).
   - Deterministic `decode -> validate -> canonicalize` pipeline (strict constraint rejection with stable reason codes, ~10–25% canonical deduplication).
3. **Length-Invariant Pure-DSP Render Objective (`J7`, zero neural weights)**:
   - Safety hard gates (finite PCM, frame accounting, headroom/limiter bounds).
   - Length-invariant rendered spectral-envelope smoothness (24-band FFT log-mel **excess per-frame step & jerk** relative to pre-A / post-B context, reducing the duration bias found in an earlier proxy).
   - 400 ms momentary loudness jerk & post-completion step (`|post_step_db|`).
   - Beat phase alignment, low/mid band clash, vocal overlap, and emotional/phrase continuity.
4. **Surrogate-Assisted Memetic Hybrid EA (`SurrogateHybridEA`)**:
   - **Warm-start**: 1 best deterministic prior (`FoliaHybrid` or `CurrentPlanner`) + stratified cross-recipe diverse seeds.
   - **Level-1 Surrogate Screening (~16 µs/cand)**: Generate `M = 16` virtual candidates per generation via tournament selection + recipe-compatible grouped crossover + local cue/bar mutation; pre-screen with cheap feature surrogate (`PairScore` + structural proximity) and render only the Top-2 offspring via real DSP (`AutoMixStretch` + `render_offline_mix`).
   - **Level-2 Memetic Refinement**: Spend the final 2 renders of budget `B` on 1-step structural neighbors around the best rendered plan.

---

## 3. Planned Experimental Tables & Figures

The tables below are a manuscript plan. Items involving unrun cross-corpus, human, or matched-baseline comparisons must remain marked as future work until their artifact manifests and results exist. Specific neural model sizes and published baseline metrics require source verification before inclusion.

- **Table 1 — Resource Footprint & Search Space Census**: Report local measured model size, RAM, analysis time, raw and compressed space `N`, single-render cost, and exhaustive-render estimates. Add external systems only when their task, full deployment path, and resource measurements are comparable and source-verified.
- **Table 2 — Proxy Reward-Hacking & Length-Bias Ablation**: Compare the recorded `J_proxy` and `J_dsp` revisions through `J6` using the frozen post-export evaluators. Describe only the locally tested objective revisions and observed artifacts. Do not present metric agreement as listener validation.
- **Table 3 — Main Multi-Method & Zero-Shot Generalization Benchmark**: The local real-music comparisons include `CurrentPlanner`, `FoliaSimple`, `FoliaHybrid`, `MeloXGrid`, `TwoStageTopK`, `CompactRandom`, `CompactHillClimb`, `CompactGA`, `SurrogateHybridEA`, and `UuzNkdHeo` where recorded in the run manifest. Artist-disjoint external-corpus and MUSDB18-HQ results are future work until their frozen runs exist.
- **Figure 1 — Budget Pareto & Proxy Goodharting Curve**: Plot only budgets that have been measured with the same corpus, seeds, and evaluator. The current evidence does not establish monotonic scaling across unrun budgets or the absence of Goodharting.
- **Table 4 — Front-End Evidence & Primitive Ablation**: Model-free `uuz-saa` versus any separately specified neural front-end, with model size and inference cost verified from primary sources or local measurements. MUSDB18-HQ vocal detection should include a same-split mid-band energy baseline, plus end-to-end transition and primitive ablations. This table remains future work until those runs are completed.
- **Table 5 — Blinded Human Preference**: The iteration5 result is an exploratory pilot only. A confirmatory table requires a provenance-verified artist-disjoint set, multiple listeners, a predeclared sample-size analysis, crossed-effects uncertainty, and repeat-reliability reporting.

---

## 4. Outstanding Experiments and Claim Gates

The physical-audit script now contains `audit-clips`, `audit-vocals`, `audit-stems`, and `build-musdb-manifest`. Their presence is not evidence that MUSDB18-HQ results have been run. Independent beat-alignment error remains proposed work. The iteration5 ballot is quarantined and must not influence settings, the student, or the objective.

1. **MUSDB18-HQ Zero-Shot Physical Audit & Waveform Stereo/Dynamics Audit (`scripts/musdb_physical_audit.py` + `uuz analyze-track`)**:
   - Post-hoc offline auditor. Keep its outputs outside tuning and selection, and record the evaluator and WAV hashes:
      - `audit-clips`: blinded stereo WAV 3-band panning drift (`P_l/P_m/P_h`), M/S width jump, dynamic crest-factor preservation, and IEC 61672-1 A-weighted M/S spectral excess step.
      - `audit-vocals`: zero-shot MUSDB18-HQ `uuz-saa` vocal/lead ROC-AUC and PR-AUC against ground-truth `vocals.wav`. Any mid-band baseline must be defined and measured on the same frozen corpus before comparison.
      - `audit-stems`: post-hoc ground-truth `vocals.wav` and `bass.wav` overlap estimates on MUSDB18-HQ transitions.
     - `build-musdb-manifest`: `holdout`-only `mixture.wav` manifest builder with artist-family checks against tuning sources.
2. **General-Purpose Cross-Corpus Validation (Anti-Overfitting)**:
    - Freeze `J7` and the `NkdStudentModel` trained strictly on the `tuning` split, then run zero-shot benchmarks on unseen multi-genre corpora (**MUSDB18-HQ** and **MTG-Jamendo**) without retuning any threshold or weight.
   - Audit whether `uuz_nkd_heo` exhibits excessive outgoing content truncation or incoming intro skipping across diverse genres before adding any new constraints.
3. **Optional DSP Smoothness Check (UUZ-SET)**:
   - Evaluate quintic easing ($6a^5 - 15a^4 + 10a^3$) for `TempoChoice::OutgoingOnly` pre-overlap ramps and lightweight phase-lock on rubato live-band tracks, keeping only general-purpose improvements that hold across all strata.
