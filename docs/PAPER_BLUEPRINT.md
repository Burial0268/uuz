# Paper blueprint

A plan for a paper on UUZ. It lists the questions, what can be written now, and the experiments still missing. For what existing results support, see the [evidence ledger](PAPER_EVIDENCE_LEDGER.md).

**Working title:** *UUZ: Planning Music Transitions on a CPU with Structural Analysis, Evolutionary Search and a Small Linear Surrogate*

**Possible venues:** ISMIR, ICASSP, IEEE/ACM TASLP, ACM MM

**State of the work:** the system exists and runs. Its main benchmark predates a correction to the analyzer, used pairs that were no longer unseen, and has no listener study. The paper cannot yet claim better transitions.

## Scope

UUZ joins two finished recordings chosen by the user. It does not order playlists or mix separate instruments. State this early, because "automatic mixing" covers [several tasks](RELATED_WORK_AND_CLAIM_AUDIT.md#four-different-tasks).

## Thesis

A transition can be written as a small set of musical choices: where to leave, where to enter, how long to overlap and how to blend. That makes the search space finite and checkable. The expensive step is rendering and measuring a candidate, so the problem is how to spend a small number of renders well.

## Research questions

| Question | Evidence today | Still needed |
| --- | --- | --- |
| **RQ1.** Can a typed search space contain what existing rule-based planners produce, and be reduced enough to search? | All 12 synthetic and 16 real spaces contained two baseline plans, the current planner and the time crossfade. The compact space averaged 36 times smaller | The same check for the compact space, which is the one searched, and for the Folia and MeloX planners. Also how much quality the reduction loses, with the current analyzer |
| **RQ2.** With 4 to 16 renders, does surrogate-assisted search beat rules, random search and a plain genetic algorithm? | Earlier runs favor it on average, by a small margin over random search at *B* = 4 | A new holdout, current code, at least 10 seeds, and intervals computed over pairs |
| **RQ3.** When does optimizing a signal-based score stop improving the result? | Objectives v1 and v2 were exploited. In the v6 runs, random search scored lower on Eval v2 as its budget grew | A judge that shares no measurements with the objective, and listeners |

## Method section

Describe the system as it is:

1. **Analysis.** Signal processing only. Beat grids for the first and last 40 s, 4/4 downbeats, key, sections, and heuristic lead and vocal activity.
2. **Search space.** A `TransitionGenome` has one of four recipes (`BeatMix`, `Blend`, `Handoff`, `RingOut`), an exit and an entry cue, a length, and options for handoff, tempo and bass swap. Invalid combinations are rejected with a reason and never repaired. Combinations that produce the same plan are merged.
3. **Objective.** Safety checks, then J6 or J7. See the [protocol](EVALUATION_PROTOCOL.md#the-optimizers-objective).
4. **Student.** A ridge regression with 20 inputs for J6, or 24 for J7.
5. **Search.** `uuz_nkd_heo` works as follows:
   - It sets aside the last one or two renders.
   - About two thirds of the rest go to `FoliaHybrid` (after `CurrentPlanner` for v7), then to the student's favorites that differ enough from what was already rendered.
   - The remaining third goes to candidates chosen by combining the student's prediction with a nearest-neighbor estimate from this run's renders.
   - The renders set aside refine the best plan so far.

Describe `SurrogateHybridEA` separately, because it works differently. It starts from `FoliaHybrid` and a sample across recipes. In each generation it proposes 16 candidates near the average of two parents, ranks them with the nearest-neighbor estimate, and renders two. It does not use the student or typed crossover, and `PairScore` adds only a small term to the ranking.

## Tables and figures

| Item | Content | Status |
| --- | --- | --- |
| Table 1 | Size of the search space, render time, memory and model size | Synthetic counts reproduced. Real-music figures need a rerun |
| Table 2 | How each objective version failed, v1 to v6 | Recorded. Label it as development history |
| Table 3 | All 11 methods on a new holdout | **Needs a new run** |
| Table 4 | Removing one part at a time: student, refinement, foreground analysis, plateau fades, v7 costs | **Not run** |
| Table 5 | Vocal detection on MUSDB18-HQ, with a simple mid-band energy baseline | **Not run**. The baseline is not implemented |
| Table 6 | Listener preference | **Not run** |
| Figure 1 | Score against render budget, with intervals | Needs a new run |
| Figure 2 | Numeric and structured operators | Recorded for tuning pairs only |

Report random search in every comparison. It is the strongest simple baseline at low budgets.

## Experiments to run, in order

1. **Fix the split.** Make `build-manifest` keep artists in one split, and store file hashes.
2. **Freeze** the code, model, settings and seeds in a commit.
3. **Run the main benchmark** on new holdout pairs at *B* = 4, 8 and 16.
4. **Run the ablations** for Table 4.
5. **Run the MUSDB18-HQ audits.** Change `audit-stems` to use the rendered gain curve first, or state that it is an approximation.
6. **Check other genres** on a sample of MTG-Jamendo, chosen in advance.
7. **Add an independent beat-alignment measure.**
8. **Run the listener study**, following the [protocol](EVALUATION_PROTOCOL.md#listening-study).

Step 8 decides whether the paper can say anything about quality. Without it, write about search efficiency and proxy failure.

## Possible improvements to test

Keep these only if they help across strata on tuning pairs:

- A smoother tempo ramp. Ramps use a cubic ease today.
- Tracking small tempo drift in live recordings. Each beat region has one fixed tempo today.
- A limit on how much of either song v6 may skip.

## Before submission

- Resolve the [license question](../README.md#origins-and-licensing) about code ported from GPL and AGPL projects.
- Do not publish local audio, file paths, ballots or session keys.
- Follow the [rules for claims](PAPER_EVIDENCE_LEDGER.md#rules-for-claims).
