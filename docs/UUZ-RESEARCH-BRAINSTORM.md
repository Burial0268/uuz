# Research brainstorm

Ideas for improving the search and the objective. Only idea 1 has been tested. The others are hypotheses, and none of this changes the current models or the [evaluation protocol](EVALUATION_PROTOCOL.md).

## Starting point

UUZ can render only a few candidates, so every idea should answer one question: **does it find better plans with the same renders?** Optimizers, attention layers and archives are familiar tools. Using one is not a contribution by itself.

What already exists, so that it is not proposed again:

- A validated set of typed plans, with duplicates removed
- Rule-based starting points, and sampling across recipes
- A linear student trained offline, and a nearest-neighbor estimate learned during each run
- Exploration that shrinks as the budget is used up, and local refinement at the end
- `CompactGA`, which averages start time and length, and `CompactGaStructured`, which exchanges musical parts of a plan

Two things limit progress more than the search method does. There are only eight tuning pairs, and the objective has not been checked against listeners. A better search may only exploit the objective more efficiently, as happened [with v1 and v2](RESEARCH_LOG.md#2-objectives-v1-and-v2-the-search-exploits-the-score).

## Ideas

### 1. Structure-aware genetic operators (tested on tuning pairs)

**Hypothesis:** exchanging whole musical parts of a plan (recipe, cue points, length, effects) finds better plans per render than averaging numbers.

**Result so far:** slightly lower J7 in two runs on eight pairs. See [log, section 10](RESEARCH_LOG.md#10-structure-aware-compactga). Whether this carries over to other pairs is unknown.

**Next:** run both operators on new tuning pairs, and check whether the gain remains when each pair counts once.

To repeat the experiment:

```bash
./target/release/uuz compact-ga-ablation \
  --manifest artifacts/tuning/manifest.json \
  --budget 16 --seeds 11 --out artifacts/compact_ga_ablation
```

- The manifest must hold exactly eight pairs, all marked `tuning`, each with an `artist_family` in the form `artist a__to__artist b`.
- The command renders **every** candidate of every pair before it starts comparing. This took 57 minutes in the first recorded run. Add `--reference-report PATH` to reuse the result from an earlier run on the same pairs.
- *C* defaults to 1.10 times the P90 search time of the numeric operator. Set it with `--compute-ms`. A proposal in progress is allowed to finish, so a search can slightly exceed the cap.
- The reported peak memory covers the whole process, not one method.

### 2. Choose renders by uncertainty

**Hypothesis:** some renders should go to candidates where the student and the nearest-neighbor estimate disagree, because those teach the most.

`uuz_nkd_heo` and `SurrogateHybridEA` already explore in proportion to the uncertainty of the nearest-neighbor estimate, so the new part is using disagreement and musical evidence such as beat confidence.

**Test:** first check, on tuning pairs, that disagreement predicts the student's error. Stop if it does not. Then compare with the current method at equal *B* and *C*.

### 3. Keep a few different good plans

**Hypothesis:** keeping the best plan of each kind avoids settling early on one region. Kinds could be defined by recipe, beat sync and length.

**Test:** compare with keeping the top *K*, at the same budget. Report variety and the quality of the final choice separately, because more variety is not automatically better. Use few categories, since there are only eight pairs. The method is based on MAP-Elites.

This could also let a user choose between several good transitions.

### 4. Show trade-offs instead of one number

**Hypothesis:** a weighted sum hides serious defects behind unrelated gains.

**Test:** record J6, the four v7 costs and the amount of time stretching separately for each safe plan. Set limits on individual costs, or look at the Pareto front, before choosing. NSGA-II is a standard method for this.

### 5. Adapt the mutations to the pair

**Hypothesis:** the most useful change depends on the pair. Moving a cue may help one, and changing the recipe another.

**Test:** track improvement per render for a small set of changes, and prefer those that work. With 16 renders there is little to learn from in one run, so try this only after ideas 2 and 3.

### 6. Let the user state an intent

**Hypothesis:** listeners agree more on "keep the energy", "build up" or "calm down" than on the emotion of a track.

The planner already labels pairs by energy change (`EmotionalArc`), using acoustic measurements. They do not recognize emotion. Before adding intents to the objective, check with several listeners that people agree on them.

### 7. Longer sets

Remembering the energy, tempo and transition styles of recent songs could avoid repetition over a whole set. This is a different problem from joining one pair and should be a separate project.

## Suggested order

1. Collect more tuning pairs from different artists. Every idea below depends on this.
2. Repeat idea 1 on them.
3. Test idea 2, then idea 3.
4. Use idea 4 to look for weaknesses in J7.
5. Freeze everything and run one new holdout.
6. Run a listener study.

For each experiment, keep the pairs, candidates, objective, seeds, *B* and *C* fixed, and change one thing. Report results per pair, the worst pair, rejected and duplicate proposals, search time and actual renders.

## Methods to cite

- K. Deb, A. Pratap, S. Agarwal and T. Meyarivan. "A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II." *IEEE Transactions on Evolutionary Computation* 6(2), 2002. [doi:10.1109/4235.996017](https://doi.org/10.1109/4235.996017)
- J.-B. Mouret and J. Clune. "Illuminating Search Spaces by Mapping Elites." 2015. [arXiv:1504.04909](https://arxiv.org/abs/1504.04909)
- E. K. Burke et al. "Hyper-heuristics: A Survey of the State of the Art." *Journal of the Operational Research Society* 64(12), 2013. [doi:10.1057/jors.2013.71](https://doi.org/10.1057/jors.2013.71)
- D. R. Jones, M. Schonlau and W. J. Welch. "Efficient Global Optimization of Expensive Black-Box Functions." *Journal of Global Optimization* 13, 1998. [doi:10.1023/A:1008306431147](https://doi.org/10.1023/A:1008306431147)
- B. Shahriari et al. "Taking the Human Out of the Loop: A Review of Bayesian Optimization." *Proceedings of the IEEE* 104(1), 2016. [doi:10.1109/JPROC.2015.2494218](https://doi.org/10.1109/JPROC.2015.2494218)
