# Independent Evaluation Protocol (独立 Eval 规范)

**Purpose**: Define an auditable separation between **what the optimizer minimizes** and **how transition quality is judged**. This protocol reduces circularity and metric leakage when each freeze, manifest, and artifact is recorded and checked. It does not by itself guarantee that a run is leakage-free.

---

## 1. Strict Firewall Principle (优化器与评测器完全隔离)

For the frozen iteration4/5 experiment, `J6` denotes `uuz_v6_full`. `J7` denotes `uuz_v7_continuity`, formed from `J6` and four source-continuity costs with frozen weights `[0.75, 0.08, 0.06, 0.07, 0.04]`. The arithmetic NKD student is trained only on tuning-split `J7` labels and predicts candidate scores. It does not replace the rendered objective or act as an independent evaluator. A different objective or weight vector is a different experiment version.

```text
┌──────────────────────────────────────────────────────────┐
│  OPTIMIZER SIDE (Resource-Constrained Runtime / Offline) │
│  - Inputs: Track A/B audio -> Structural DSP Analysis    │
│  - Search: Rules / TopK / Random / HillClimb / HybridEA  │
│  - Final rendered objective: versioned J7 pure DSP       │
│  - Optional student: CPU arithmetic prediction of J7     │
│  - Output: Rendered 48 kHz Stereo WAV + Blind ID         │
└───────────────────────────┬──────────────────────────────┘
                            │  ONLY raw blinded WAV files
                            │  (+ common clip window) cross
                            │  the firewall! No plan, no
                            │  method name, no J_dsp!
                            ▼
┌──────────────────────────────────────────────────────────┐
│  INDEPENDENT EVALUATION SIDE (External Referees)         │
│  1. Ground-Truth Physical Audit (planned corpus runs)    │
│  2. Independent Pretrained Music-ML Judges (Eval v2)     │
│  3. Blinded Human Pairwise Preference Study              │
└──────────────────────────────────────────────────────────┘
```

### Non-Negotiable Anti-Leakage Rules

1. **Evaluation Firewall**: For a frozen experiment, no independent pretrained judge or human rating from its holdout may affect `J7`, student training, offspring screening, early stopping, or candidate selection. The NKD student is an optimizer-side arithmetic predictor trained on tuning-only `J7` targets. It is not an independent evaluator. A later change informed by holdout results is a new experiment and requires a fresh untouched holdout.
2. **Strict Tuning vs. Holdout Split**:
   - Split strictly by **artist / recording family** (no remasters, acoustic versions, or same-album tracks across splits).
   - Fitness weights, GA hyperparameters, and budget `B` are tuned **only on tuning split**, then frozen (git SHA + config JSON + manifest SHA-256) before touching holdout.
   - Any post-hoc tweak after inspecting holdout results opens a **new experiment version** with a fresh holdout.
3. **Fair Representative Selection (No Cherry-Picking)**:
   - Stochastic search methods run `S >= 10` fixed seeds with identical seed list and unique render budget `B`.
   - Never export "best seed" WAVs for evaluation; export the **median-seed** candidate (or evaluate across multiple seeds and report mean ± std + paired cluster bootstrap CI).
4. **Common Listening Clip Normalization Rule**:
   - All arms for the same track pair share identical pre-context (`lead_seconds`), identical total clip duration (shorter fades padded with steady post-fade Track B playback, never silence), and fixed pair-level loudness baseline — **never** per-candidate loudness normalization, which would mask gain/limiter defects.
5. **Zero-Shot Cross-Corpus & Cross-Genre Generalization Gate (Anti-Overfitting)**:
   - UUZ is a **general-purpose** automixing system; hyperparameters, `J_uuz` weights, `uuz-saa` heuristics, and `NkdStudentModel` must **never** be tuned on `MUSDB18-HQ` or specialized to a single genre (e.g., EDM-only or pop-only).
   - Freeze the full optimizer and NKD student on the tuning split, then run **zero-shot** evaluation on unseen artist-disjoint holdout splits and multi-genre external corpora (`MUSDB18-HQ`, `MTG-Jamendo`).
   - Always report **stratum/genre breakdowns and worst-tail (P90/worst-decile) defect rates** alongside overall means so localized overfitting or fragile failure modes cannot hide behind averages.

---

## 2. Evaluation Suite and Implementation Status

The suite below mixes implemented tools with proposed audits. A script or subcommand existing in the repository does not mean that its corpus evaluation has been run. Manuscript results must cite a completed run and its frozen manifest, configuration, and output hashes.

Lessons from the local Eval v1 and v2 runs are recorded in `docs/RESEARCH_LOG.md`. DNSMOS reached `1.10 / 5.0` on the tested mastered-music clips. In that local comparison, the cumulative embedding detour also varied with transition duration. These observations motivate metric changes for the tested corpus. They are not universal claims about DNSMOS or every embedding metric.

### Eval v2 Pillar A — Length-Invariant Neural Music Continuity (Independent Pretrained Models)

The implemented YAMNet evaluator is `scripts/ml_blind_judge.py`. Its outputs are independent measurements on the evaluated WAVs, not ground truth or listener-quality labels. Any additional embedding model or aesthetic score below is proposed until a versioned implementation and frozen run are recorded. Metrics are computed from blinded waveforms and use context-relative comparisons where specified.

1. **Relative Per-Frame Neural Excess Step & Jerk** (e.g., YAMNet / MERT / Music-CLAP embeddings `e(t)`):
   $$\Delta_{\text{step}} = \max\!\left(0,\; \overline{\text{step}}(\text{seam}) - \frac{\overline{\text{step}}(\text{pre\_A}) + \overline{\text{step}}(\text{post\_B})}{2}\right)$$
   $$\Delta_{\text{jerk}} = \max\!\left(0,\; \text{jerk}(\text{seam}) - \frac{\text{jerk}(\text{pre\_A}) + \text{jerk}(\text{post\_B})}{2}\right)$$
   - Measures whether the transition introduces **excess timbral instability beyond the natural musical movement of Track A and Track B**, completely invariant to 4-bar vs 8-bar vs 16-bar duration.
2. **Peak Seam Cosine Shock**: $\max_{t \in \text{seam}} (1 - \cos(e(t), e(t+1)))$ relative to context 95th percentile (catches abrupt cuts, harsh filter snaps, clipping).
3. **Music Aesthetic Quality** (recommended upgrade for camera-ready paper): **Meta AudioBox Aesthetics** (`PQ`, `CE` at seam vs `pre_A`/`post_B` context) — trained specifically on music/audio rather than noisy speech.

### Eval v2 Pillar B — Independent Acoustic & Ground-Truth Structural Audit

The offline commands `audit-clips`, `audit-vocals`, `audit-stems`, and `build-musdb-manifest` are implemented in `scripts/musdb_physical_audit.py`. They analyze exports and do not feed scores into the optimizer. Actual MUSDB18-HQ results remain unverified until that dataset-specific evaluation is run and recorded. The script's `self-test` only checks code paths on synthetic fixtures.

Proposed audit work, not present in the current script:
1. **Independent Beat Alignment Error (ms)**:
   - Select and version an independent beat tracker, or use ground-truth beat annotations on a licensed corpus, then measure beat/downbeat phase offset across the seam. Report the tracker, weights, preprocessing, and inference cost. This check avoids validating the optimizer's beat estimate against itself.

The following MUSDB18-HQ audits are implemented but still require a frozen corpus run before they can support a result claim.
2. **Ground-Truth Stem Audit (Zero-Shot Holdout Only)**:
   - **Front-End 0 MB Vocal/Lead Detection Audit (`audit-vocals`)**: Run frozen `uuz analyze-track` on `mixture.wav` only (never stems); evaluate `foreground.vocalLikelihood`, `foreground.leadSalience`, and legacy `vocalActivity.risk` against ground-truth `vocals.wav` activity across **0.25 s** and **2.0 s** windows. Report pooled and per-track ROC-AUC and PR-AUC and threshold sensitivity at 2%, 5%, and 10% vocal energy share. If an energy baseline is added, define its frequency range and windowing in advance and compute it on the same frozen corpus.
   - **Ground-Truth Stem Overlap (`audit-stems`)**: Offline post-hoc slicing of ground-truth `vocals.wav` and `bass.wav` over `[start_a, start_a + fade]` and `[entry_b, entry_b + fade]`, weighted by the rendered crossfade gain envelope and the modeled `bass_swap` attenuation. Report the resulting simultaneous vocal and sub-220 Hz bass overlap estimates without running stem separation at runtime.
   - On unseparated real tracks: run independent pretrained singing-voice detection (YAMNet `Singing + Speech` frame probabilities on isolated `a_only`/`b_only` stems).
3. **Waveform-Only Stereo Field & Dynamic Range Preservation Audit (`audit-clips`, inspired by `sony/fxnorm-automix`)**:
   - Strictly computed from **blinded stereo 48 kHz WAVs** in sorted `blind_id` order, completely **length-invariant and context-relative** (`seam` vs `pre_A`/`post_B`):
     - **3-Band Stereo Panning Continuity (`excess_pan_drift_{low,mid,high}`)**: Frame-wise L/R energy balance $P_b(t) = (E_{L,b}(t) - E_{R,b}(t)) / (E_{L,b}(t) + E_{R,b}(t) + \epsilon)$ in low (`<250 Hz`), mid (`250–2500 Hz`), and high (`2500–16000 Hz`) bands; measures excess frame-to-frame panning drift in seam above context.
     - **Mid/Side Stereo Width Continuity (`excess_ms_width_jump`)**: $W(t) = E_{\text{side}}(t) / (E_{\text{mid}}(t) + E_{\text{side}}(t) + \epsilon)$; catches stereo collapse to mono or abrupt spatial jumps during overlap.
     - **Dynamic Crest-Factor Preservation (`excess_crest_drop_db`)**: Frame-wise peak-to-RMS crest factor $C(t) = 20\log_{10}(\text{peak}(t)/\text{rms}(t))$; measures $\max(0, \bar{C}_{\text{ctx}} - \bar{C}_{\text{seam}})$ to detect hidden limiter squashing or dynamic pumping that loudness-smoothness metrics alone miss.
     - **IEC 61672-1 A-Weighted Sum/Diff (`M/S`) Spectral Excess Step (`aw_mid_excess_step_db`, `aw_side_excess_step_db`)**: Context-relative per-frame spectral step on A-weighted `L+R` and `L-R` log-magnitude spectra, adapted from `fxnorm-automix` `StereoLoss` into a reference-free transition smoothness audit.
4. **Safety & Continuity Hard Gates**:
   - Finite PCM, exact source frame accounting, fade-window peak/true-peak headroom, overlap limiter reduction, and ITU-R BS.1770 400 ms momentary loudness jump + post-fade step (`|post_step_db|`).

### Eval v2 Pillar C — Blinded Human Preference Study

- **Primary format**: Blinded A/B pairwise preference with an explicit tie option. ABX is a discrimination test and must be reported separately if used. Optional MUSHRA ratings answer a different question and require their own references, anchors, and analysis plan.
- **Controls**:
  - Randomized blind clip IDs (`clip_xxxxxxxx.wav`) and balanced Left/Right ordering.
  - **20% hidden repeat trials** (with L/R flipped) to quantify intra-rater consistency.
  - Primary prompt: *"Which transition sounds more natural, emotionally coherent, and preferable to listen to?"* (Left / Right / Tie), plus optional defect tags (`rhythm_unstable`, `energy_dip_or_bump`, `low_band_crowded`, `vocal_clash`, `abrupt_cut`, `emotional_break`, `harsh_effect`).
- **Statistics**:
  - Before a confirmatory study, preregister the number of listeners and artist-disjoint pairs, the target effect and power calculation, inclusion and exclusion rules, tie handling, and a minimum repeat-reliability criterion. Do not infer a population preference from a one-listener pilot.
  - Report win, tie, and loss counts. Use a crossed-effects model for listener and track pair, or a bootstrap that resamples both clusters, to estimate uncertainty. State the model and interval method.
  - Report Spearman correlation between **Eval v2 ML Judges** and **Human Preference** separately from **optimizer `J7`** correlation.

---

## 3. Reproducibility & Artifact Manifest Checklist

Every evaluation run must save:
- `manifest.json`: track paths (local only, never redistributed), content SHA-256, artist family, split (`tuning` / `holdout`), stratum.
- `simple_comparison.json` / `stage2_runs.jsonl`: repo commit/version, fitness version, renderer version, budget `B`, seed set, per-run wall time, cache hit rate, canonical key, and full metrics.
- `ml_blind_clips/` + `ml_blind_eval.json`: blinded WAV SHA-256 digests, model filenames/versions, per-clip raw metrics, and de-blinded summary tables.
