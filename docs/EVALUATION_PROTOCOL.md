# Evaluation protocol

This document defines what UUZ optimizes, how results must be judged, and which of those rules the tools actually enforce. Following it reduces circular evaluation and data leakage. It does not prove that a given run is free of them.

## Terms

| Term | Meaning |
| --- | --- |
| *B* | Maximum number of distinct candidates a search may render |
| *C* | Optional cap on search time outside rendering (used by `compact-ga-ablation`) |
| J6 | The rendered signal objective `uuz_v6_full`. Lower is better |
| J7 | `uuz_v7_continuity`: J6 plus four costs for skipped or interrupted music. Lower is better |
| Student | A linear model that predicts J6 or J7 from features, without rendering |
| Eval v2 | The waveform judge in `scripts/ml_blind_judge.py`. Higher is better |
| Tuning / holdout | Pairs used to make choices / pairs kept aside for the final check |

Always name the objective version. "J_uuz" in code and old notes can mean J6 or J7.

## The optimizer's objective

### Safety checks

A render is rejected, and scores 2 plus its J6 value, if any of these is true:

- It contains a non-finite sample.
- It consumed the wrong number of source frames, or read outside either track.
- The sample peak inside the fade exceeds +0.5 dBFS.
- The overlap limiter reduced the level by more than 8 dB.

True peak (estimated with 4× interpolation), loudness jumps and the level step after the fade are measured and reported. **They do not cause a rejection.** A clip can therefore pass and still have true peaks above 0 dBTP.

### J6

J6 is a weighted sum of 13 penalties, each limited to the range 0 to 1. The weights add up to 1.

| Penalty | Weight | Measures |
| --- | ---: | --- |
| Spectral step, jerk, shock | 0.11, 0.11, 0.13 | Change between frames in 24 log-mel bands, beyond what the surrounding music shows |
| Momentary loudness | 0.12 | Jumps in 400 ms RMS level. This is plain RMS, not K-weighted LUFS |
| Post-fade step | 0.06 | Level change when the fade ends |
| Low-band and mid-band clash | 0.09, 0.03 | Time when both tracks are strong below 300 Hz, and from 300 to 4,000 Hz |
| Harmonic clash | 0.07 | Dissonance between the two rendered signals, and the distance between their keys |
| Beat and groove | 0.09 | Beat-grid phase error and drum-onset alignment |
| Lead and vocal clash | 0.08 | Overlapping lead sounds in the center of the two rendered signals, and overlapping vocals as estimated by the analyzer |
| Phrase and texture | 0.05 | Distance from bar, phrase and low-density points |
| Tempo change | 0.04 | Size and speed of time stretching |
| Limiter activity | 0.02 | Amount and duration of limiting |

### J7

For a safe render:

```text
J7 = w0·J6 + w1·intro_loss + w2·outro_loss + w3·phrase_cut + w4·energy_discontinuity
```

- **Intro loss and outro loss**: audible music skipped in track B or left unplayed in track A. Passages with lead activity count more, and silence does not count.
- **Phrase cut**: sustained music that continues across an entry or exit point, weighted up inside a phrase or section.
- **Energy discontinuity**: sudden changes in level or percussion across the handoff.

A rejected render keeps its J6 failure score. The current weights are `[0.75, 0.08, 0.06, 0.07, 0.04]`, stored in `models/uuz_nkd_student_v7.json`. Earlier runs used `[0.60, 0.12, 0.10, 0.10, 0.08]`. J7 values from different weight vectors are not comparable.

With v7, `uuz_nkd_heo` does not always return the plan with the lowest J7. It prefers a safe, beat-synced plan whose J7 is within 0.025 of the minimum and whose entry point is at most 10 s into track B.

## Rules

1. **Keep judges out of the optimizer.** Eval v2 scores and listener answers must not affect the objective, the student, the search settings or the choice of candidate.
2. **Split by artist and recording family.** Remasters, live and acoustic versions, and tracks from one album belong in the same split.
3. **Tune on tuning pairs only, then freeze.** Record the commit, settings, model hash and manifest hash before you run the holdout.
4. **A holdout is used once.** If its results lead to a change, that is a new experiment and it needs new holdout pairs.
5. **Use at least 10 fixed seeds** for stochastic methods, with the same seeds and the same *B* for every method.
6. **Export the median run, never the best one.**
7. **Keep clips comparable.** All methods for a pair share the same lead-in and total length. Shorter fades are followed by more of track B, not silence. Never normalize loudness per method, because that hides gain and limiter defects.
8. **Keep MUSDB18-HQ and MTG-Jamendo for the final check.** Do not tune the analyzer, objective or student on either.
9. **Report spread as well as means**: results by stratum or genre, and the worst decile.
10. **Check in advance that the test can pass.** With *n* pairs, the exact two-sided sign-flip test cannot give a *p* below 2/2ⁿ. With Holm correction over *m* tests, *m* × 2/2ⁿ must be below 0.05. Eight tests need at least nine pairs, and more to find a realistic effect. `nkd_statistics.py` reports this limit as `smallest_possible_p`.

## What the tools enforce

| Rule | Status |
| --- | --- |
| Judges separate from the optimizer | By convention. No judge output is read by Rust code, but `simple_comparison.json` contains method names and objective scores next to each clip |
| Artist-disjoint splits | Enforced by `build-manifest`, by every `uuz` command that loads a manifest, and by the trainer. Each name in a joint credit counts. None of them can notice an overlap with a different manifest, so use `--exclude-manifest` |
| Recording families and aliases | Not checked, apart from identical files and track names |
| Training on tuning pairs only | Enforced by the trainer and by `compact-ga-ablation` |
| At least 10 seeds | Enforced by `compact-ga-ablation` and `blind_listen.py pack`, but not by `paper-bench` |
| Median run exported | `paper-bench` and `compare-simple` and `stage2 --export-blind` export the upper median by each method's own score |
| Common clip window | Enforced by `paper-bench` and `compare-simple` within one report, and by `blind_listen.py pack` across two reports |
| Same seeds and budget in two reports | Enforced by `blind_listen.py pack` |
| One-time holdout | Not tracked. Record it yourself |

`paper-bench` uses every pair in the manifest unless you pass `--split tuning` or `--split holdout`.

Each method and seed starts with an empty render cache. Pairs run in parallel, so compare speed by `thread_cpu_ms`, not by `total_wall_ms`. Reports made before 17 December 2026 shared one cache between methods, and their times are not comparable.

Within one search, candidates that need the same stretched audio share it. Commit `1a75ccd` and earlier versions stretched it again for every candidate, so their times and `--compute-ms` results are not comparable with later ones. Results with only a render budget are.

## Judges

### Eval v2: waveform score

`ml_blind_judge.py` reads only each clip's audio and its fade position when it scores. It combines seven penalties into a score from 0 to 100:

```text
score = 100 × (1 − penalty)

penalty = 0.22·step + 0.22·jerk + 0.18·shock      change in YAMNet embeddings
        + 0.12·purity                             drop in YAMNet music probability
        + 0.12·loudness_jump + 0.07·loudness_jerk 400 ms RMS level
        + 0.07·post_step                          level change after the fade
```

Step, jerk, shock and parts of the other terms are measured relative to the audio before and after the fade.

Limits of this score:

- It is not a measure of listener preference. Its weights and scales were set by hand.
- **It is only partly independent of J6.** Both penalize change relative to context, loudness jumps and the post-fade step. A high score for a method that minimizes J6 is partly expected.
- It was revised while the same 16 pairs were in use, so past scores on those pairs are exploratory.
- It has no term for rhythm or harmony.
- Its Spearman correlation does not handle ties.

An earlier version used DNSMOS, a speech-quality model. It returned about 1.10 out of 5 for every clip and was removed. The [research log](RESEARCH_LOG.md#3-synthetic-audio-and-pretrained-models) discusses this.

### Stereo and dynamics audit

`musdb_physical_audit.py audit-clips` works on any `simple_comparison.json` and needs no reference audio. For each clip it reports:

- Drift in left-right balance, in three bands split at 250 and 2,500 Hz
- Jumps in mid/side width, and loss of width
- Loss of crest factor, which can reveal over-limiting
- Spectral steps in A-weighted mid and side signals

All are measured against the audio outside the fade, and the command prints how each one correlates with fade length.

### MUSDB18-HQ audits

These commands exist but have not been run on MUSDB18-HQ. `self-test` checks the calculations on synthetic signals only.

- **`audit-vocals`** runs `uuz analyze-track` on each `mixture.wav` and compares its vocal and lead estimates with the true `vocals.wav`. It reports ROC-AUC and PR-AUC for 0.25 s and 2 s windows, counting a window as vocal at a 2%, 5% or 10% energy share. It looks for `uuz` in `target/` and then on the path. Clear `--cache-dir` after changing the analyzer, because the cache is keyed by file path.
- **`audit-stems`** estimates how long vocals overlap with vocals, and bass with bass, using the true stems. It applies an ideal equal-power fade and a fixed bass swap between 40% and 60% of the fade. **It does not use the gain curve that was rendered**, so treat the result as an approximation. It uses the whole bass stem, with no low-pass filter.
- **`build-musdb-manifest`** writes pairs marked `holdout`. Check them for shared artists.

### Not implemented

- Beat alignment measured with an independent beat tracker or annotated beats. Today the beat score relies on UUZ's own onset analysis.
- Audiobox Aesthetics or other embedding models as a second judge.

## Listening study

`blind_listen.py` runs a blind A/B comparison with a tie option. It randomizes file names, balances left and right, and repeats 20% of trials with the sides swapped. Listeners can mark defects and add notes. It can compare two methods from one report, or one method from each of two reports. The scorer counts preferences per pair and repeat agreement, and leaves out pairs where both clips are identical. It reads one ballot at a time. It does not compute confidence intervals or significance.

Before a study that should support a claim, write down:

- The number of listeners and pairs, with a power calculation
- Who is excluded and why, including a minimum repeat agreement
- How ties are treated
- The analysis, which must account for both listeners and pairs (a crossed-effects model, or a bootstrap over both)

One listener cannot establish a general preference. Keep listener answers out of tuning. Do not commit ballots, session keys, trial mappings or local audio.

## What to save with every run

| Item | Saved automatically? |
| --- | --- |
| Manifest with pairs, splits and paths | Yes, by the manifest commands |
| SHA-256 of each audio file | Yes, except by `build-musdb-manifest` |
| Per-run results, with analysis, renderer and fitness versions | Yes, in `simple_runs.jsonl` |
| Budget, seeds, method summaries and clip hashes | Yes, in `simple_comparison.json` |
| Git commit, dirty flag, and binary, source and model hashes | Yes, by `paper-bench`, `compare-simple`, `stage2` and `compact-ga-ablation`, in a metadata file |
| Judge output | `ml_blind_eval_v2.json` and `physical_stereo_dynamics_audit.json`. Record the YAMNet file hash yourself |
