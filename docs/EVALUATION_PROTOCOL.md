# Independent Evaluation Protocol (独立 Eval 规范)

**Purpose**: Guarantee zero circularity, zero metric leakage, and strict separation between **what the optimizer minimizes** and **how transition quality is judged** for publishable research.

---

## 1. Strict Firewall Principle (优化器与评测器完全隔离)

```text
┌──────────────────────────────────────────────────────────┐
│  OPTIMIZER SIDE (Resource-Constrained Runtime / Offline) │
│  - Inputs: Track A/B audio -> Structural DSP Analysis    │
│  - Search: Rules / TopK / Random / HillClimb / HybridEA  │
│  - Fitness: J_dsp ONLY (100% pure DSP, 0 ML weights)     │
│  - Output: Rendered 48 kHz Stereo WAV + Blind ID         │
└───────────────────────────┬──────────────────────────────┘
                            │  ONLY raw blinded WAV files
                            │  (+ common clip window) cross
                            │  the firewall! No plan, no
                            │  method name, no J_dsp!
                            ▼
┌──────────────────────────────────────────────────────────┐
│  INDEPENDENT EVALUATION SIDE (External Referees)         │
│  1. Ground-Truth Physical Audit (MUSDB18 / Harmonix)     │
│  2. Independent Pretrained Music-ML Judges (Eval v2)     │
│  3. Blinded Human Listening Study (ABX / MUSHRA)         │
└──────────────────────────────────────────────────────────┘
```

### Non-Negotiable Anti-Leakage Rules

1. **Zero Feedback from Eval to Optimizer**: No pretrained judge model (YAMNet, BeatNet-Eval, AudioBox-Aesthetics, CLAP, or human ratings on holdout) may ever be called inside `J_dsp`, offspring screening, early stopping, or candidate selection.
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

## 2. Independent Evaluation Suite (Eval v2 Design)

Lessons from Eval v1 (`scripts/ml_blind_judge.py`):
- **Drop DNSMOS**: Trained on speech enhancement (DNS Challenge); saturates at `1.10 / 5.0` on real mastered music.
- **Fix `Detour ∝ T` Length Bias**: Cumulative embedding path length (`sum(||e(t+1)-e(t)||) / chord`) grows linearly with transition duration `T`, unfairly punishing musical 8-bar (16 s) beat-mixes (`b_7a97470d.wav`, `Detour = 25.93`) and rewarding abrupt 4 s unsynced fades (`Detour = 5.97`).

### Eval v2 Pillar A — Length-Invariant Neural Music Continuity (Independent Pretrained Models)

All metrics computed **strictly from blinded WAV waveforms** and normalized to be **duration-invariant**:

1. **Relative Per-Frame Neural Excess Step & Jerk** (e.g., YAMNet / MERT / Music-CLAP embeddings `e(t)`):
   $$\Delta_{\text{step}} = \max\!\left(0,\; \overline{\text{step}}(\text{seam}) - \frac{\overline{\text{step}}(\text{pre\_A}) + \overline{\text{step}}(\text{post\_B})}{2}\right)$$
   $$\Delta_{\text{jerk}} = \max\!\left(0,\; \text{jerk}(\text{seam}) - \frac{\text{jerk}(\text{pre\_A}) + \text{jerk}(\text{post\_B})}{2}\right)$$
   - Measures whether the transition introduces **excess timbral instability beyond the natural musical movement of Track A and Track B**, completely invariant to 4-bar vs 8-bar vs 16-bar duration.
2. **Peak Seam Cosine Shock**: $\max_{t \in \text{seam}} (1 - \cos(e(t), e(t+1)))$ relative to context 95th percentile (catches abrupt cuts, harsh filter snaps, clipping).
3. **Music Aesthetic Quality** (recommended upgrade for camera-ready paper): **Meta AudioBox Aesthetics** (`PQ`, `CE` at seam vs `pre_A`/`post_B` context) — trained specifically on music/audio rather than noisy speech.

### Eval v2 Pillar B — Independent Acoustic & Ground-Truth Structural Audit

Implemented offline in `scripts/musdb_physical_audit.py` (strictly zero-leakage, pure `numpy`, zero ML weights inside optimizer):

1. **True Beat Alignment Error (ms)**:
   - Run an **independent** neural beat tracker (**BeatNet** ~1.5 MB or **Beat This!** offline) on rendered isolated `a_only.wav` and `b_only.wav` (or ground-truth beat annotations on Harmonix/GiantSteps) to measure *actual* beat/downbeat phase offset across the seam — eliminating the self-consistent `0.0 ms` illusion of checking a heuristic grid against itself.
   - Note (AutoMix v2.0 lesson): Always pair MIR beat F1 with end-to-end transition audits, since higher grid F1 alone can still degrade downstream transitions if planner assumptions break.
2. **MUSDB18-HQ Ground-Truth Stem Audit (Zero-Shot Holdout Only)**:
   - **Front-End 0 MB Vocal/Lead Detection Audit (`audit-vocals`)**: Run frozen `uuz analyze-track` on `mixture.wav` only (never stems); evaluate `foreground.vocalLikelihood`, `foreground.leadSalience`, and legacy `vocalActivity.risk` against ground-truth `vocals.wav` activity across both **0.25 s windows** and **2.0 s bar-scale windows** (reporting pooled & per-track mean/std/worst-quartile **ROC-AUC** and **PR-AUC**, plus threshold sensitivity at 2%/5%/10% vocal energy share — benchmarked directly against AutoMix v2.0's `0.642` mid-band AUC baseline).
   - **Exact Transition Vocal & Sub-220 Hz Bass Clash (`audit-stems`)**: Offline post-hoc slicing of ground-truth `vocals.wav` and `bass.wav` over `[start_a, start_a + fade]` and `[entry_b, entry_b + fade]` weighted by the rendered crossfade gain envelope (accounting for `bass_swap` high-pass attenuation on outgoing bass) to compute exact simultaneous **ground-truth vocal clash (s & ratio)** and **ground-truth sub-220 Hz bass clash (s & ratio)** without ever running stem separation at runtime.
   - On unseparated real tracks: run independent pretrained singing-voice detection (YAMNet `Singing + Speech` frame probabilities on isolated `a_only`/`b_only` stems).
3. **Waveform-Only Stereo Field & Dynamic Range Preservation Audit (`audit-clips`, inspired by `sony/fxnorm-automix`)**:
   - Strictly computed from **blinded stereo 48 kHz WAVs** in sorted `blind_id` order, completely **length-invariant and context-relative** (`seam` vs `pre_A`/`post_B`):
     - **3-Band Stereo Panning Continuity (`excess_pan_drift_{low,mid,high}`)**: Frame-wise L/R energy balance $P_b(t) = (E_{L,b}(t) - E_{R,b}(t)) / (E_{L,b}(t) + E_{R,b}(t) + \epsilon)$ in low (`<250 Hz`), mid (`250–2500 Hz`), and high (`2500–16000 Hz`) bands; measures excess frame-to-frame panning drift in seam above context.
     - **Mid/Side Stereo Width Continuity (`excess_ms_width_jump`)**: $W(t) = E_{\text{side}}(t) / (E_{\text{mid}}(t) + E_{\text{side}}(t) + \epsilon)$; catches stereo collapse to mono or abrupt spatial jumps during overlap.
     - **Dynamic Crest-Factor Preservation (`excess_crest_drop_db`)**: Frame-wise peak-to-RMS crest factor $C(t) = 20\log_{10}(\text{peak}(t)/\text{rms}(t))$; measures $\max(0, \bar{C}_{\text{ctx}} - \bar{C}_{\text{seam}})$ to detect hidden limiter squashing or dynamic pumping that loudness-smoothness metrics alone miss.
     - **IEC 1672 A-Weighted Sum/Diff (`M/S`) Spectral Excess Step (`aw_mid_excess_step_db`, `aw_side_excess_step_db`)**: Context-relative per-frame spectral step on A-weighted `L+R` and `L-R` log-magnitude spectra (adapted from `fxnorm-automix` `StereoLoss` into a reference-free transition smoothness audit).
4. **Safety & Continuity Hard Gates**:
   - Finite PCM, exact source frame accounting, fade-window peak/true-peak headroom, overlap limiter reduction, and ITU-R BS.1770 400 ms momentary loudness jump + post-fade step (`|post_step_db|`).

### Eval v2 Pillar C — Blinded Human Listening Study (Gold Standard for Paper)

- **Format**: Blinded A/B pairwise preference (plus optional MUSHRA 0–100 on curated 12–20 real-music pairs stratified by genre/tempo-gap/vocal-density).
- **Controls**:
  - Randomized blind clip IDs (`clip_xxxxxxxx.wav`) and balanced Left/Right ordering.
  - **20% hidden repeat trials** (with L/R flipped) to quantify intra-rater consistency.
  - Primary prompt: *"Which transition sounds more natural, emotionally coherent, and preferable to listen to?"* (Left / Right / Tie), plus optional defect tags (`rhythm_unstable`, `energy_dip_or_bump`, `low_band_crowded`, `vocal_clash`, `abrupt_cut`, `emotional_break`, `harsh_effect`).
- **Statistics**:
  - Cluster by `(track_pair, listener)` using paired cluster bootstrap (or mixed-effects Bradley–Terry) for 95% CI on win rate and win/tie/loss counts.
  - Report Spearman correlation between **Eval v2 ML Judges** and **Human Preference** separately from **Optimizer `J_dsp`** correlation.

---

## 3. Reproducibility & Artifact Manifest Checklist

Every evaluation run must save:
- `manifest.json`: track paths (local only, never redistributed), content SHA-256, artist family, split (`tuning` / `holdout`), stratum.
- `simple_comparison.json` / `stage2_runs.jsonl`: repo commit/version, fitness version, renderer version, budget `B`, seed set, per-run wall time, cache hit rate, canonical key, and full metrics.
- `ml_blind_clips/` + `ml_blind_eval.json`: blinded WAV SHA-256 digests, model filenames/versions, per-clip raw metrics, and de-blinded summary tables.
