# Research log

Experiments in the order they were run, 15 to 16 December 2026. For what each result can support in a paper, see the [evidence ledger](PAPER_EVIDENCE_LEDGER.md). For metric definitions, see the [evaluation protocol](EVALUATION_PROTOCOL.md).

**How far to trust this log.** The numbers were copied from local run reports that are not in the repository, so most of them cannot be checked here. The one exception is the synthetic search-space census in section 1, which was rerun on 16 December and matched. Everything else is marked "recorded". An audit that day corrected several conclusions that the recorded numbers did not support. Section 12 lists them.

In the tables, ↑ means higher is better and ↓ means lower is better. W/T/L counts pairs won, tied and lost against `current_planner`.

## 1. Size of the search space

**Synthetic corpus: 12 pairs of 64 s tracks. Reproduced.**

| Measure | Range over pairs |
| --- | --- |
| Raw combinations | 6,154 to 120,546 |
| Distinct valid transitions | 1,349 to 39,493 |
| Duplicates among valid combinations | 8.5% to 26.6% |

All 12 pairs had far more candidates than the default budget of 64, and every space contained both baseline plans (`CurrentPlanner` and the time crossfade). Run `uuz stage0` to repeat this. It took under a minute on a 6-core virtual machine.

**Real music: 16 pairs from 55 local tracks. Recorded.**

| Measure | Value |
| --- | --- |
| Raw combinations | 21,720 to 1,273,878 |
| Distinct valid transitions | 6,824 to 576,631, mean about 79,000 |
| Size after reduction to the compact space | Mean 2,188, about 36 times smaller |
| Estimated time to render everything | 5.5 minutes to 10.2 hours per pair |

All 16 spaces contained both baseline plans.

Most later sections use these 16 pairs, eight marked tuning and eight marked holdout.

## 2. Objectives v1 and v2: the search exploits the score

Both versions were tested on synthetic audio with 10 seeds.

**v1** (*B* = 64) penalized any departure from a straight line in loudness.

| Method | Mean v1 ↓ |
| --- | ---: |
| `GaUnseeded` | 0.2826 |
| `LocalHillClimb` | 0.2873 |
| `UniformRandom` | 0.2932 |
| `CurrentPlanner` | 0.4117 |

The line punished natural fade-outs. The genetic algorithm won by cutting into the loud part of track A. Compared with `CurrentPlanner`, its beat-phase error rose from 23.1 to 37.1 ms and its low-band clash from 0.22 to 0.63 s.

**v2** (*B* = 16) removed the straight line. `CompactGA` scored 0.2399 against 0.3198 for `CurrentPlanner`. But v2 divided bass clash by fade length, so it rewarded muddy fades of 15 to 16 s. Its correlation with the YAMNet judge of the time was −0.356, and `CompactGA` lost to `CurrentPlanner` on 9 of 12 pairs.

**Lesson:** a lower objective did not mean a better transition. Both failures came from how the score treated length or loudness.

## 3. Synthetic audio and pretrained models

On the synthetic tracks, the DNSMOS speech-quality model returned 1.10 out of 5 for every clip. YAMNet gave synthetic instrumental passages a music probability of 0 and passages with vocal-like tones 0.76.

Synthetic audio is therefore used only to test signal processing and validation, not to judge quality. DNSMOS was dropped. The judge's source code says DNSMOS also saturates on mastered music, but this log has no record of that test.

## 4. Objective v3 on real music

v3 uses spectral smoothness, 400 ms loudness changes and clash time. These are results for 16 pairs, *B* = 16 and 5 seeds, scored by the first version of the YAMNet judge.

| Method | Renders | Time (ms) | v3 ↓ | Judge v1 ↑ | YAMNet shock ↓ | Loudness jump (dB) ↓ | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `surrogate_hybrid_ea` | 16 | 453.0 | 0.5437 | 32.69 | 0.437 | 2.67 | 14/2/0 |
| `compact_ga` | 16 | 763.4 | 0.5454 | 31.81 | 0.442 | 2.76 | 15/0/1 |
| `two_stage_top_k` | 16 | 1,323.8 | 0.5527 | 31.64 | 0.457 | 2.85 | 13/2/1 |
| `compact_random` | 16 | 1,888.9 | 0.5610 | 31.01 | 0.501 | 3.13 | 13/1/2 |
| `compact_hill_climb` | 16 | 332.8 | 0.8265 | 29.23 | 0.445 | 3.20 | 13/0/3 |
| `folia_simple` | 1 | 304.0 | 0.8957 | 27.10 | 0.526 | 4.19 | 8/2/6 |
| `folia_hybrid` | 1 | 181.7 | 0.8942 | 26.86 | 0.538 | 4.18 | 8/2/6 |
| `current_planner` | 1 | 248.2 | 0.6738 | 26.19 | 0.557 | 5.08 | baseline |
| `time_crossfade` | 1 | 94.7 | 0.5782 | 20.97 | 0.586 | 6.47 | 1/2/13 |

The correlation between v3 and the judge was +0.614, +0.622 and +0.628 at *B* = 4, 8 and 16. The feature-only `PairScore` reached +0.143 to +0.307.

Two cautions apply to this table:

- The times cannot be compared across methods, because later methods reuse renders cached by earlier ones. This holds for every time column in this log.
- The safety bug described in section 5 was still present. False rejections raise a method's mean v3.

A manual review then found that the score still favored short fades over longer ones aligned to phrases.

## 5. Objective v4, Eval v2, and a safety bug

Four changes were made together, so their effects cannot be separated:

- **v4** measures spectral and loudness change relative to the audio around the fade.
- **Eval v2** replaced the first judge. It uses the same relative approach and drops DNSMOS.
- **New planners and styles**: an equal-power plateau fade, and `MeloXGrid`, a feature-only grid search.
- **`SurrogateHybridEA`** now learns from each render during the search. Its earlier ranking by `PairScore` had almost no correlation with rendered results.

**The bug:** the peak check covered the whole clip, including untouched source audio before and after the fade. It wrongly rejected 24 of 160 renders. Checking only the fade brought that to 0 of 160, and the correlation between v4 and Eval v2 rose from +0.351 to between +0.562 and +0.620.

Results for 16 pairs and 5 seeds. `MLv2` is the Eval v2 score, and the last five columns are for *B* = 16.

| Method | MLv2, *B* = 4 ↑ | *B* = 8 ↑ | *B* = 16 ↑ | Time (ms) | Excess shock ↓ | Excess jump (dB) ↓ | Low clash (s) ↓ | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compact_ga` | 80.12 | 80.03 | 85.12 | 707.3 | 0.019 | 0.64 | 0.53 | 14/1/1 |
| `surrogate_hybrid_ea` | 80.18 | 81.74 | 83.63 | 1,190.6 | 0.052 | 0.33 | 0.59 | 14/0/2 |
| `compact_hill_climb` | 71.32 | 78.07 | 83.11 | 132.0 | 0.039 | 1.04 | 0.98 | 14/0/2 |
| `compact_random` | 75.94 | 79.11 | 81.78 | 1,828.4 | 0.023 | 0.64 | 0.71 | 12/1/3 |
| `two_stage_top_k` | 78.05 | 77.54 | 80.92 | 2,132.6 | 0.033 | 0.75 | 0.63 | 12/3/1 |
| `folia_simple` | 71.08 | 70.56 | 70.56 | 234.3 | 0.084 | 1.87 | 1.42 | 10/1/5 |
| `folia_hybrid` | 69.37 | 68.85 | 68.85 | 72.2 | 0.097 | 1.93 | 1.35 | 10/1/5 |
| `melo_x_grid` | 66.52 | 66.09 | 66.09 | 356.6 | 0.098 | 3.02 | 1.21 | 9/0/7 |
| `current_planner` | 62.13 | 61.66 | 61.66 | 210.4 | 0.124 | 2.92 | 1.24 | baseline |
| `time_crossfade` | 62.00 | 60.82 | 60.82 | 89.3 | 0.118 | 3.90 | 0.63 | 8/0/8 |

What the table shows:

- Every search method scored above every single-plan method at all three budgets, though only just at *B* = 4.
- Scores generally rose with budget, but not always. `compact_ga` and `two_stage_top_k` dipped slightly at *B* = 8.
- At *B* = 16, random search came within 3.4 points of the best method. Having rendered feedback mattered more than which search used it.
- The recorded correlation between fade length and Eval v2 was −0.17 to −0.10, so the judge had little length bias on these clips.

Eval v2 and v4 share the idea of relative change and the same loudness quantities, so their agreement is not independent confirmation.

## 6. Objectives v5 and v6

### v5: rhythm, harmony and phrase terms

v5 added rendered chroma dissonance, key distance, drum-onset alignment and phrase alignment. On the analysis side, tempo detection gained a second autocorrelation method, downbeats gained chord-change evidence, and key estimation was added.

Two implementation lessons were recorded:

- Replacing the original tempo method outright cut the share of synced plans on live-band music from 19% to 6%. Letting both methods compete kept it.
- With a 4,096-point FFT, two identical chords measured 0.664 dissonance because of spectral leakage. An 8,192-point FFT with peak interpolation fixed this.

16 pairs, 5 seeds:

| Method | *B* | Time (ms) | MLv2 ↑ | Harmonic clash ↓ | Groove ↑ | Phrase ↑ | Low clash (s) ↓ | Synced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compact_ga` | 16 | 405.3 | 84.76 | 0.553 | 0.291 | 0.799 | 0.55 | 25% |
| `compact_ga` | 8 | 215.8 | 82.38 | 0.589 | 0.313 | 0.791 | 0.62 | 25% |
| `surrogate_hybrid_ea` | 16 | 1,007.1 | 81.51 | 0.526 | 0.381 | 0.785 | 0.54 | 25% |
| `surrogate_hybrid_ea` | 8 | 538.3 | 77.06 | 0.566 | 0.432 | 0.818 | 0.68 | 31% |
| `two_stage_top_k` | 16 | 1,873.1 | 81.70 | 0.560 | 0.371 | 0.777 | 0.61 | 38% |
| `compact_hill_climb` | 16 | 71.3 | 79.62 | 0.577 | 0.286 | 0.725 | 0.69 | 19% |
| `compact_random` | 16 | 1,935.1 | 79.58 | 0.563 | 0.330 | 0.818 | 0.64 | 31% |
| `folia_simple` | 1 | 225.7 | 67.60 | 0.606 | 0.309 | 0.754 | 1.41 | 31% |
| `melo_x_grid` | 1 | 382.1 | 67.05 | 0.528 | 0.186 | 0.627 | 1.25 | 56% |
| `current_planner` | 1 | 242.6 | 60.51 | 0.493 | 0.200 | 0.745 | 1.21 | 19% |
| `time_crossfade` | 1 | 95.2 | 61.66 | 0.362 | 0.118 | 0.682 | 0.63 | 0% |

Searched plans had better groove alignment than `current_planner` (0.286 to 0.432, against 0.200). They also had **more** harmonic clash than both `current_planner` and `time_crossfade`. Compared with v4, Eval v2 rose for `compact_ga` at *B* = 8 but fell at *B* = 16, and fell for `surrogate_hybrid_ea` at both budgets. So v5 was not a clear improvement by this judge.

### v6: stereo lead detection, bar structure, stretch cost, and the student

v6 is still the default objective. It added:

- Lead and vocal estimates from the stereo center, after separating harmonic and percussive energy
- Bar-by-bar changes in texture
- A cost for time stretching, and a mode that stretches only the outgoing track
- `uuz_nkd_heo`, which ranks candidates with a student model trained on rendered scores

The first student was trained on 512 rows from the tuning pairs and tested on 512 rows from the other eight pairs:

| Predictor of rendered J6 | Mean Spearman within pairs ↑ | Overall Spearman ↑ | RMSE ↓ |
| --- | ---: | ---: | ---: |
| `PairScore` | +0.015 | −0.011 | 0.1097 |
| Student (about 38 KB) | +0.354 | +0.454 | 0.0729 |

Eval v2 for 16 pairs and 5 seeds, shown as "all 16 pairs / eight holdout pairs". The last four columns are for *B* = 16.

| Method | *B* = 4 ↑ | *B* = 8 ↑ | *B* = 16 ↑ | Texture ↑ | Stretch cost ↓ | Low clash (s) ↓ | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uuz_nkd_heo` | 82.93 / 81.23 | 84.09 / 84.16 | 87.09 / 86.40 | 0.764 | 0.027 | 0.39 | 15/0/1 |
| `compact_ga` | 75.25 / 70.50 | 81.52 / 81.24 | 85.91 / 83.58 | 0.708 | 0.059 | 0.47 | 13/0/3 |
| `surrogate_hybrid_ea` | 69.72 / 74.97 | 79.71 / 82.02 | 82.58 / 82.30 | 0.736 | 0.026 | 0.35 | 12/0/4 |
| `two_stage_top_k` | 72.27 / 75.63 | 73.06 / 76.58 | 81.44 / 83.58 | 0.708 | 0.050 | 0.63 | 12/2/2 |
| `compact_hill_climb` | 71.61 / 76.48 | 73.75 / 72.90 | 79.52 / 83.58 | 0.695 | 0.000 | 0.73 | 14/0/2 |
| `compact_random` | 82.29 / 82.79 | 80.23 / 81.90 | 79.30 / 77.98 | 0.729 | 0.026 | 0.63 | 12/1/3 |
| `folia_simple` | 67.60 / 71.91 | 67.60 / 71.91 | 67.60 / 71.91 | 0.663 | 0.043 | 1.41 | 10/1/5 |
| `melo_x_grid` | 67.05 / 65.49 | 67.05 / 65.49 | 67.05 / 65.49 | 0.724 | 0.086 | 1.25 | 8/0/8 |
| `current_planner` | 60.51 / 67.59 | 60.51 / 67.59 | 60.51 / 67.59 | 0.724 | 0.017 | 1.21 | baseline |
| `time_crossfade` | 61.66 / 55.35 | 61.66 / 55.35 | 61.66 / 55.35 | 0.740 | 0.000 | 0.63 | 8/1/7 |

What the table shows:

- `uuz_nkd_heo` had the highest score over all pairs at every budget, and the highest holdout score at *B* = 8 and 16.
- At *B* = 4, random search had the higher holdout score, 82.79 against 81.23, and trailed by only 0.64 over all pairs.
- Random search scored **lower** with more renders. A better J6 did not always mean a better Eval v2 score.
- `surrogate_hybrid_ea` had the least low-band clash.

**These are not clean holdout results.** The same 16 pairs were in use while objectives v3 to v6 and Eval v2 were being revised. The results also predate the correction in section 7, and have not been repeated since.

## 7. Phrase-cue correction

Phrase cues had been placed on a grid built from a 30 s window in the middle of the song. That grid had no measured beat or bar position, so cues could fall at arbitrary times.

Phrase cues now come only from measured beat grids at the start and end of the song, and only when the downbeat is known. Section lengths use the local tempo when the start and end agree, which handles songs whose overall tempo was estimated at half speed. The analysis version became `uuz_saa_v4_measured_bar_phrases`, so older caches are ignored.

The correction is not complete. The bar-structure analysis (`bar_structure.rs`) is a second source of phrase cues, and the search uses it. When the downbeat is unknown, it still assumes that the first detected beat starts a bar.

**Results from sections 1 to 6 on real music came from the earlier analysis. Do not combine them with later results.**

The v6 student was then retrained on the eight tuning pairs, with 64 candidates each. All 512 renders were safe.

| Predictor of J6, leaving out one pair at a time | Mean Spearman within pairs ↑ | Mean top-4 regret ↓ |
| --- | ---: | ---: |
| `PairScore` | −0.088 | 0.0399 |
| Ridge student | +0.499 | 0.0192 |

Top-4 regret is the gap between the best candidate and the best of the student's four favorites. Adding decision trees did not help, so the exported model is purely linear. The file shrank from 40,781 bytes to about 2 KB. This is the v6 model now in `models/`.

Neural students were considered but not tried. Eight tuning pairs are too few, and a larger model would only imitate the same hand-made objective more closely.

## 8. v7: keep more of both songs

J6 ignores music outside the fade, so a plan could skip a long introduction at no cost. v7 adds four costs for that. This section uses the first weights, `[0.60, 0.12, 0.10, 0.10, 0.08]`.

**Student.** 1,024 safe renders, 128 for each of eight tuning pairs. The pairs form seven groups that share no artists, and each group was held out in turn.

| Predictor of J7 | Mean Spearman within pairs ↑ | Mean top-4 regret ↓ | P90 top-4 regret ↓ |
| --- | ---: | ---: | ---: |
| `PairScore` | 0.174 | 0.0760 | 0.1450 |
| Ridge, 20 inputs | 0.529 | 0.0243 | 0.0528 |
| Ridge, 24 inputs | 0.740 | 0.0122 | 0.0397 |
| Ridge for J6 plus the four exact costs | 0.752 | 0.0073 | 0.0231 |

The last model was selected. It is given the four costs directly, and they are part of the target, so its high correlation is partly built in. Its advantage in regret over the 24-input model came from two pairs. The other six tied.

**Effect on plans.** Tuning pairs, *B* = 8, 11 seeds, showing each version's median run. "Entry" is where track B starts, and "step" is the level change after the fade.

| Stratum | Pairs | Entry v6 (s) | Entry v7 (s) | Step v6 (dB) | Step v7 (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `beatmix_close` | 2 | 22.01 | 2.87 | 0.32 | 0.66 |
| `beatmix_wide` | 2 | 35.35 | 9.71 | 0.98 | 1.39 |
| `fallback_or_fade` | 1 | 31.56 | 1.55 | 1.78 | 0.42 |
| `tempo_gap` | 2 | 13.06 | 0.00 | 0.45 | 0.29 |
| `vocal_pop` | 1 | 21.50 | 0.00 | 0.36 | 2.78 |
| Mean | 8 | 24.24 | 3.34 | 0.70 | 0.98 |
| P90 | 8 | 33.96 | 9.15 | 1.31 | 2.07 |

v7 skipped far less of track B. Entries later than 10 s fell from eight to one. The cost was a larger average level step, fewer beat-synced plans (one instead of three), and a higher P90 limiter reduction (3.66 instead of 1.84 dB).

## 9. Continuity weights and beat-sync selection

**Weights.** Three weight vectors were compared at *B* = 16 with the same pairs and seeds. The limits for acceptance were set beforehand. All 88 renders per vector were safe.

| Weights (J6, intro, outro, phrase, energy) | Spearman ↑ | Top-4 regret ↓ | Late entries | Synced | P90 step (dB) | P90 limiter (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.75, 0.08, 0.06, 0.07, 0.04 | 0.549 | 0.0149 | 2/8 | 1/8 | 1.383 | 2.660 |
| 0.80, 0.06, 0.05, 0.06, 0.03 | 0.473 | 0.0225 | 3/8 | 1/8 | 1.497 | 2.650 |
| 0.78, 0.09, 0.04, 0.06, 0.03 | 0.504 | 0.0264 | 1/8 | 1/8 | 1.555 | 3.655 |

None met every limit. The first had the best ranking but failed on synced plans and limiter reduction.

**Selection rule.** The next run added a rule to `uuz_nkd_heo` for v7: choose a safe, beat-synced plan if its J7 is within 0.025 of the best and it enters within 10 s.

| Setup | Late entries | Synced | P90 step (dB) | P90 limiter (dB) | Mean J7 of chosen plan | Met all limits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.60 weights | 1/8 | 1/8 | 1.438 | 2.300 | 0.1314 | No, too few synced |
| 0.75 weights with the rule | 2/8 | 2/8 | 1.228 | 1.474 | 0.1479 | Yes |

The J7 values in this table use different weights and cannot be compared.

The rule changed one pair, `real_07_beatmix_wide`. Its J7 went from 0.1411 to 0.1622, its limiter reduction from 3.91 to 1.20 dB, and its step from 1.77 to 1.25 dB. The "met all limits" result therefore rests on a single pair, and the rule was chosen on the same eight pairs it was tested on.

The 0.75 weights, the matching student and the rule are what `--fitness v7` uses today.

## 10. Structure-aware CompactGA

`CompactGA` creates new candidates by averaging the start time and length of two parents and taking the nearest unseen candidate. The alternative, `CompactGaStructured`, exchanges musical parts of the plan instead: recipe, cue points, length and effects.

Both were run on the eight tuning pairs with 11 seeds, *B* = 16 and the 0.75 weights. That gives 88 paired searches. Every candidate was also rendered once, to find the true best plan in the space. "Regret" is the distance from it.

| Measure | Numeric, *C* = 22.55 ms | Structured, *C* = 22.55 ms | Numeric, *C* = 2 ms | Structured, *C* = 2 ms |
| --- | ---: | ---: | ---: | ---: |
| Mean J7 ↓ | 0.16311 | 0.16020 | 0.16478 | 0.16244 |
| Mean regret ↓ | 0.03313 | 0.03022 | 0.03480 | 0.03246 |
| P90 regret ↓ | 0.05864 | 0.05454 | 0.05864 | 0.05864 |
| Mean search time outside rendering (ms) | 5.654 | 4.407 | 1.930 | 1.924 |
| Mean renders per search | 16 | 16 | 13.53 | 13.78 |
| Searches that hit the time cap | 0/88 | 0/88 | 40/88 | 38/88 |
| Unsafe renders | 0 of 1,408 | 0 of 1,408 | 0 of 1,191 | 0 of 1,213 |

| Paired result | *C* = 22.55 ms | *C* = 2 ms |
| --- | ---: | ---: |
| Structured better / tied / numeric better | 40 / 32 / 16 | 35 / 40 / 13 |
| Mean difference in J7 | −0.00291 | −0.00233 |

The structured operator was slightly better on average in both runs, by about 1.4% to 1.8% of J7. In the first run it was better on five of eight pairs. The 88 searches are repeats on eight pairs, not 88 independent samples, and no significance test was recorded. The largest mean regret was on `real_07_beatmix_wide`, at 0.04940 and 0.05725.

In the first run the structured operator produced 704 valid new plans and 250 invalid ones. Of the valid ones, 219 were duplicates and 381 were moved to the nearest unseen candidate.

**Cost.** Rendering all candidates took 32,487 renders and 3,394 s, because the spaces held between 541 and 16,810 candidates. One pair accounted for 2,186 s of that. The whole first run took about 62 minutes and 1.67 GB of memory at peak. The second run reused the first run's reference through `--reference-report`.

## 11. Listening checks

A few small, informal checks were made by one listener. They turned up problems for future studies to control, such as duplicate clips and inconsistent repeat answers. The origin of the tracks is not documented well enough to call them a holdout.

No conclusion about preference follows from those early checks. They were not used to choose the objective, student or settings. Ballots, notes and session keys are kept out of the repository.

### Blind tests of v7 at home

The author reported two blind tests on 16 December 2026, made by a small group at home with songs that had not been used before. Listeners answered separately. The session files are not in this repository and have not been checked, so these are reported results.

| Test | Trials | Result |
| --- | ---: | --- |
| v7 against v6 | 10, two of them repeats | v7 won all 10 |
| UUZ with v7 against `CurrentPlanner` | 10, two of them repeats | 8 wins, 1 loss, 1 tie |

- **Each test covers eight distinct pairs.** Repeats check consistency and are not extra votes.
- **v7 against v6:** v7 won 8 of 8 pairs (two-sided sign test, *p* = 0.008).
- **v7 against `CurrentPlanner`:** we do not know which trials were repeats. Without them, the result lies between 6 wins, 1 loss and 1 tie (*p* = 0.125) and 8 wins (*p* = 0.008). If both repeats got the same answer as the first time, it is the former.
- **Not recorded yet:** the number of listeners and the counts for each of them. The *p* values treat each test as one answer per pair.
- The listeners know the project and are few. The results favor v7, but they do not show what listeners in general prefer, or why v7 won.

These two tests were used to make v7 the default in `youmu` and the score to continue with. Any confirmation therefore needs new pairs. [Next step](NEXT_STEP.md) has the plan.

### One-listener ballot of 17 December

One listener compared `uuz_nkd_heo` with `CurrentPlanner` on the eight holdout pairs of [section 13](#13-holdout-run-of-17-december-2026), at *B* = 16. The result goes against the home test above.

| Distinct pairs | UUZ preferred | `CurrentPlanner` preferred | Tie | Consistent repeats |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 3 | 4 | 0 of 2 |

This does not show a preference either way (two-sided sign test on the four decided pairs, *p* = 0.625), and the repeat answers were not reliable. Both results must be reported together. Whether v7 beats `CurrentPlanner` is open.

## 12. Corrections made on 16 December 2026

Earlier text in this log said the following. The recorded numbers or the code do not support it.

| Earlier claim | Correction |
| --- | --- |
| v4 showed "zero Goodharting" and improved steadily with budget | `compact_ga` and `two_stage_top_k` dipped from *B* = 4 to 8 |
| v5 reduced harmonic clash | The comparison was with `folia_simple`. `current_planner` and `time_crossfade` had less clash than every searched method |
| v5 raised Eval v2 | For the two evolutionary methods, it did so in one of four comparisons with v4 |
| `uuz_nkd_heo` had the lowest low-band clash | `surrogate_hybrid_ea` did, 0.35 against 0.39 s |
| The holdout was strictly unseen and artist-disjoint | The pairs were in use throughout development, and `build-manifest` does not guarantee disjoint artists |
| Eval v2 is fully independent | It shares several measurements with v4 to v7 |
| The second ablation checked the model weights before reusing the reference | It checked the version name and objective weights, not the model file's hash |
| v7 model size of 2,981 bytes and hash `72afa9be…` | Those belong to the file with Windows line endings. See the [ledger](PAPER_EVIDENCE_LEDGER.md#files-and-hashes) |

The literature survey that used to be here is now in [related work](RELATED_WORK_AND_CLAIM_AUDIT.md).

## 13. Holdout run of 17 December 2026

The numbers are from the [handoff note](../UUZ-Research-Handoff.md). The reports are not in this repository and have not been checked against it. The run used a new manifest with eight tuning and eight holdout pairs, a student trained on the tuning pairs, 10 seeds and J7.

| *B* | `uuz_nkd_heo` | `compact_ga` | `two_stage_top_k` | `current_planner` |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.1510 | 0.1688 | 0.1756 | 0.2268 |
| 8 | 0.1336 | 0.1588 | 0.1756 | 0.2268 |
| 16 | 0.1207 | 0.1513 | 0.1694 | 0.2268 |
| 32 | 0.1172 | 0.1430 | 0.1663 | 0.2268 |

Mean J7, lower is better.

- **Primary comparison**, chosen in advance: `uuz_nkd_heo` minus `compact_ga` at *B* = 16 is −0.0306, with a 95% bootstrap interval of −0.0511 to −0.0122 and *p* = 0.016.
- **Eight secondary comparisons** with `two_stage_top_k` and `current_planner` all have a Holm-adjusted *p* of 0.0625. With eight pairs, that is the lowest value the first of them could reach, so this test could not pass and says nothing about the difference.
- **With a limit of 250 ms of CPU time** per search, the difference to `compact_ga` was −0.0316, with an interval of −0.0591 to −0.0077 and *p* = 0.0625.
- **Eval v2** gave 72.33 to `uuz_nkd_heo`, 63.44 to `compact_ga` and 51.95 to `current_planner`. Across all 88 clips, its correlation with J7 was only 0.05. It also disagreed with the [one listener](#one-listener-ballot-of-17-december).

**Artists.** The tool that built the manifest compared whole credits, so `A, B` and `B` counted as different artists. Check the manifest for joint credits before you call this holdout artist-disjoint.
