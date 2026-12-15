# UUZ Research Brainstorm

**Status**: hypotheses for discussion and tuning-only experiments. Nothing in this document changes the frozen v7 student, `J7`, the iteration5 ballot, or the evaluation protocol.

## 1. A useful framing

UUZ sits between hand-authored music rules and high-capacity learned systems. Its research opportunity is the engineering of a compact decision process that combines musical structure, interpretable constraints, evolutionary proposals, a small number of real renders, and independent listening evidence.

The central question is how to spend limited computation and real-render capacity on candidates with greater musical relevance. The work should measure whether structure-aware proposals, uncertainty-guided evaluation, and preservation of distinct safe strategies improve search under the same resource limits. Adding a familiar optimizer or a neural attention layer is not itself a contribution.

The experiments follow four priorities.

1. **Structure-aware genetic operators** that recombine compatible recipes, cue neighborhoods, beat or phrase positions, durations, and transformation choices.
2. **Uncertainty-aware render allocation** that tests whether disagreement among the student, online KNN, and structural evidence identifies useful candidates beyond existing KNN-LCB and student–archive selection.
3. **A quality-diversity archive** that retains safe, distinct transition strategies and measures its effect on coverage and objective quality.
4. **Multi-objective trade-offs and emotion intent**. First expose trade-offs among measurable objectives. Explore interpretable intents such as maintain, build, or release only as a later, separately validated step.

Treat computation and rendering as separate budgets. Let `C` denote a cap on non-render operator wall time and `B` the maximum number of unique candidates sent through the full audio renderer per search run. Record shared pair preparation, compact-space construction, initial-population cost, operator time, proposal counts, cache hits, planning time, and actual renderer calls and time. Apply the same cache policy to both operators. The current ablation reports process peak working set for the whole experiment process, including pair preparation. It is not an algorithm-specific memory estimate. It records aggregate proposal and typed-decode counts, not a score for every virtual proposal. The default `C` is fixed from a tuning-only numeric-operator profile before the paired comparison. Current local records show positive results on some search and signal measures under their recorded conditions, as summarized in `docs/RESEARCH_LOG.md` and `docs/PAPER_EVIDENCE_LEDGER.md`. The blind-listening evidence remains exploratory and small, so it cannot by itself establish that UUZ sounds superior.

This framing fits the stated project principles. Runtime remains CPU-only and non-neural. Music theory is conditional on evidence and genre context. Transformations have a cost. Safety remains a hard requirement. Listening judgments remain independent from optimizer tuning when they come from a holdout.

## 2. What the current implementation already contains

The current system is more developed than a plain GA or static rule scorer.

- The analysis front end provides beat and downbeat evidence, phrase and section structure, harmony, vocal and lead activity, rhythm, texture, energy, and confidence-related measurements.
- The compact transition space is built from typed, validated, canonical plans. Search already uses rule-based warm starts, recipe-stratified sampling, a compact student, an online KNN-LCB surrogate, annealed exploration, candidate diversity, and local refinement.
- `CompactGA` currently combines start time and duration numerically, inherits a beat-sync preference, and projects the result to the nearest unseen feasible candidate. It does not recombine all typed genes such as recipe, cue identity, bar count, tempo mode, and effect choices as explicit compatible blocks.
- A separate GA path already contains recipe-compatible crossover and structural mutations. The proposed operator study should be a controlled comparison within `CompactGA`, and should distinguish the behavior of these implementations rather than imply that all current UUZ search is structure-agnostic.
- `SurrogateHybridEA` screens generated proposals with an online KNN-LCB render archive, annealed exploration, and local refinement. `UuzNkdHeo` combines offline-student and online-archive estimates while retaining structural diversity. A new allocation method must demonstrate added value against the deployed path and the relevant existing KNN-LCB baseline.
- The checked-in v7 student predicts the rendered-DSP objective `J7`. Its tuning metrics measure imitation of that proxy, not human preference. Its training evidence comes from eight tuning pairs grouped into seven artist-connected folds.

The next ideas should target a demonstrated gap in representation, allocation, or evaluation. Adding familiar GA components, a Transformer block, or biological terminology by itself would not establish a contribution.

## 3. Brainstormed directions

### A. Structure-aware genetic operators

**Hypothesis**: Offspring proposals that preserve meaningful musical blocks will reach better regions of the feasible space per render than numeric interpolation followed by nearest-candidate projection.

Represent a plan in compatible blocks. Possible blocks include transition recipe, outgoing and incoming cue neighborhoods, bar or phrase duration, synchronization mode, tempo treatment, and effect choices. Use crossover only between compatible recipes. Mutate cues by moving among nearby measured beats, downbeats, phrase edges, or section boundaries. Mutate duration in bar-aware steps where a confident grid exists. If phase confidence is low, use broader non-beat-aligned alternatives. Validate and canonicalize every offspring before spending a render.

The first comparison should retain the same candidate pool, `J7`, renderer, compute cap `C`, render budget `B`, and fixed seed set. Change only the `CompactGA` proposal operator. Report typed-genome validation and rejection counts separately from renderer safety outcomes, plus unique candidates, planning time, process peak working set, and actual renders. The reference set includes every feasible compact candidate plus the shared `CurrentPlanner` and `FoliaSimple` plans. The runner evaluates all of them and reports the additional reference renders separately. Regret is measured against this fully rendered finite reference set, not a global optimum. Include pair-level summaries, the pair with the highest mean structured regret, and artist-group summaries. Paired means and win/tie/loss counts summarize repeated searches across pairs and seeds. The pair-by-seed runs are not independent listening observations.

The first tuning-only run found compact-space sizes from 541 to 16,810 candidates across eight pairs. Its full reference required 32,487 actual render attempts and 3,394 seconds summed reference wall time. One pair used 2,186 seconds. This exposed a fixed exhaustive loop in reference construction, bounded by the candidate-pool size. The `B = 16` render limit and `C` compute cap apply to paired searches. Charge full-reference work as a separate offline evaluation expense. For repeat runs on the same data, use the verified report through `--reference-report` so manifest, model, renderer, and candidate-space checks can avoid rendering the reference again. For a new dataset, make exhaustive reference construction an explicit, separately accounted diagnostic step. Keep any bounded-sample reference and its regret measure separate from the full-reference results. The runner prints candidate counts and periodic render progress so this one-time offline cost is visible.

The tuning-only runner is `cargo run --release -p uuz -- compact-ga-ablation --manifest path-to-tuning-only-manifest.json --budget 16 --seeds 11 --fitness v7 --out artifacts/compact_ga_ablation_v1`. It rejects manifests that do not contain exactly eight tuning pairs. It first profiles numeric `CompactGA`, then sets `C` to 1.10 times the tuning-only operator-time P90 unless an explicit `--compute-ms` is supplied. `C` includes structured recipe-index preparation and proposal/selection work. The clock checks around proposal generation, so one in-progress proposal and its evaluation bookkeeping can exceed the nominal cap. Renderer time is reported separately. Without `--reference-report`, the command fully renders the compact space for each pair before the paired search. Reproduce this tuning set with `--reference-report artifacts/compact_ga_ablation_v1/compact_ga_ablation.json` to avoid that offline cost. The runner saves the profile, reference results, paired method runs, objective regrets, safety counts, cache counts, renderer timing, process peak working set, pair/group summaries, and run metadata. The first run did not hit `C` in any paired search. The `C = 2 ms` follow-up hit the cap in 40/88 numeric runs and 38/88 structured runs. Mean `J7` was 0.16478 versus 0.16244, and average renderer calls were 13.53 versus 13.78. These results quantify tuning-set proxy search behavior and motivate further compute-constrained testing. Listening performance remains unevaluated by this command. That follow-up reused the verified full reference, so it avoided a second pass over the candidate pool. No listening data or holdout is used by this command.

This is the strongest next GA experiment because it makes the representation reflect the system's actual musical structure. It is a hypothesis, not an established improvement.

### B. Uncertainty-aware render allocation

**Hypothesis**: Under a fixed render budget, some candidates and regions deserve additional computation because they are simultaneously plausible, structurally meaningful, and uncertain under current evidence.

Here, “attention” means selective allocation of computation. It does not require neural attention or claim to model the brain. Candidate priority could use three separate signals.

- **Potential** from the v7 student or the current structural prior.
- **Uncertainty** from disagreement between student prediction and online KNN residual, distance from previously rendered candidates, or instability under small feature perturbations.
- **Musical relevance** from confidence-weighted beat, phrase, section, foreground, and energy evidence.

Spend renders across distinct roles, such as one strong predicted candidate, one candidate with high expected information value, and one candidate from a structurally different niche. Compare this allocator with the existing KNN-LCB schedule and the deployed student–archive selector. Keep `C`, `B`, the candidate pool, seeds, and objective fixed. On a preregistered audit set shared across methods, measure whether disagreement tracks post-render prediction error or decision regret. Treat disagreement as a heuristic until that relationship is demonstrated. Report search regret, distinct recipe and cue coverage, audit cost, latency, and worst-pair results.

The existing KNN-LCB exploration means uncertainty-based selection is already partly present. The test must show that context-aware allocation adds value beyond it.

### C. Quality-diversity archive

**Hypothesis**: A small collection of safe, distinct transition strategies may be more useful than a population that converges to one narrow region, especially when the score is an imperfect proxy.

Maintain a compact archive over interpretable behavior descriptors. Possible dimensions include recipe, beat synchronization, transition duration band, incoming cue region, and energy trajectory. Each cell retains a safe candidate with low `J7`, subject to a fixed memory and render budget. The archive can also expose alternatives to a later user without asserting that a single scalar score identifies the only good mix.

Compare the archive with ordinary top-K retention at the same `C` and `B`. Report archive coverage, duplicate rate, per-cell objective quality, worst-case defect diagnostics, memory, and time. Separate a gain in archive coverage from a gain in the final selected candidate's objective quality. Test any effect on human choice only after freezing the archive and using a new provenance-verified holdout.

### D. Multiple objectives and non-compensatory constraints

**Hypothesis**: Some transition defects should remain visible instead of being compensated by gains in unrelated score terms.

Keep safety as a hard gate. For safe candidates, record a small objective vector such as rendered `J6`, source-continuity costs, beat and phrase alignment, and intervention cost. Explore an epsilon-constraint or Pareto filter before applying a simple frozen tie-break rule. This can reveal when the `J7` weighted sum trades one quality dimension for another.

Do not increase the number of dimensions until each has a defensible measurement and its own interpretation. The aim is to expose trade-offs, not to create a larger collection of weak proxies. Select weights or tie-break rules using tuning data only, then freeze them before any fresh holdout. Keep the safety gate hard and `J7` frozen for the primary search comparison. Report the objective vector and Pareto trade-offs separately from any final selector result.

### E. Context-adaptive operator choice, later follow-up

**Hypothesis**: The most useful mutation depends on the pair's evidence and on which previous proposals have improved the objective.

Instead of globally increasing population size, choose among a few transparent operators. Examples include cue-neighborhood shift, phrase-boundary shift, duration change, recipe change, synchronization toggle, and effect removal. Track improvement per unique render and feasibility per operator. A small online bandit or discounted improvement table could adjust operator probabilities within a pair. Add confidence gates so weak beat evidence does not overproduce beat-synchronized candidates.

This is a lower-priority hyper-heuristic follow-up after the four main experiments. Compare it with the fixed operator schedule under the same compute and render budgets. Report improvement per unique render, duplicate and rejection rates, paired regret, and worst-pair behavior. Avoid fitting many operator weights to only eight tuning pairs.

### F. Emotion as transition intent, exploratory stage of priority 4

**Hypothesis**: Listeners may respond more consistently to an intended energy or texture trajectory than to a predicted emotion label for each track.

Explore a few explicit intentions such as maintain, build, release, or contrast. Represent them through time-varying acoustic evidence already available to UUZ, including energy, percussion density, brightness, foreground activity, section position, and local tonal stability. A plan can then ask whether its trajectory is coherent with the selected intention. Do not describe these measurements as the listener's true emotion or as valence recognition.

Keep this out of `J7` until the intention categories, prompts, and ratings are validated on tuning material with more than one listener and adequate agreement. A later holdout can test the frozen intention-aware planner. Free-text pilot notes may inspire questions, but the iteration5 ballot must not be used to select settings or update v7.

### G. Set-level memory, as separate future scope

For longer DJ sets, a compact history could track recent energy, tempo, tonal region, and recently used transition styles. That could reduce repetitive transitions and support a deliberate build or release over multiple tracks. The current system and evidence center on one pair at a time, so this is a separate playlist-level research question. It should not be folded into the current pairwise claim.

## 4. Recommended order of experiments

1. Keep v7, its weights, and every existing listening ballot frozen.
2. Reproduce the baseline on all eight tuning pairs with the fixed candidate set, `B = 16`, and the eleven recorded seeds. Set `C` from the baseline profile before comparing methods, and verify metrics against the frozen artifacts.
3. Test typed, structure-aware genetic operators as the first change. Change only the `CompactGA` proposal operator.
4. If that result is stable across artist-connected groups, test uncertainty-aware render allocation. Compare with current KNN-LCB and student–archive selection using the same `C`, `B`, audit set, and seeds.
5. Test a small quality-diversity archive against top-K retention at the same resource limits. Evaluate objective trade-offs after this coverage experiment.
6. Record a small multi-objective vector and Pareto diagnostics with the safety gate and `J7` frozen for the primary comparison.
7. Treat emotion-intent labels as a later data-collection and listening-study phase, with multiple tuning listeners and independent intent validation.
8. Freeze the selected configuration and draw a new artist-disjoint holdout. Existing iteration5 ballots remain exploratory and cannot serve as a fresh confirmatory holdout.
9. Run a multi-listener preference study with a predeclared sample-size rationale, exclusions, tie handling, repeat-reliability criterion, and crossed listener/pair analysis.

For tuning experiments, report paired results across all eight pairs and eleven seeds, plus artist-group summaries, worst-pair regret, unique safe renders, proposal rejection, virtual evaluations, elapsed time, and process-wide peak resident working set when the operating system exposes it. On Windows this is `PeakWorkingSetSize`, and on Linux it is `VmHWM`. This process-level value includes shared preparation and all experiment phases, so it is not attributed to an individual search method. A lower tuning-only `J7` establishes better search against that objective. It does not establish better listening quality. A listening claim requires independent human evaluation.

## 5. Cross-disciplinary ideas and limits

- **Evolutionary computation** can contribute representation-aware operators, adaptive operator selection, and quality-diversity archives. The existence of a GA is not itself a novelty claim.
- **Attention and active computation** can contribute selective analysis and render allocation. A neural attention layer is not required to test this idea.
- **Cognitive and biological analogies** can suggest hierarchical decisions, foreground salience, and limited working memory. They are design inspiration until operationalized and evaluated. Do not present them as evidence that the system reproduces human cognition.
- **Music theory and MIR** can define conditional priors for rhythm, harmony, phrase, and structure. Low confidence should reduce the force of a prior instead of producing false certainty.
- **Perceptual research** should constrain how proxies are named and validated. The energy and affect features in this project are acoustic evidence, not ground-truth emotion or listener preference.

## 6. Sources to verify before a manuscript claim

These are established methods that can inform experiments. Their use would need a specific UUZ adaptation and a matched local evaluation. They are not novelty claims by themselves.

- K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan. “A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II.” *IEEE Transactions on Evolutionary Computation*, 6(2), 2002. [DOI](https://doi.org/10.1109/4235.996017). NSGA-II contributes fast non-dominated sorting, elitism, and crowding-distance diversity. A UUZ test could retain safe trade-offs across `J7`, intervention cost, and structure, with a frozen rule for choosing the final transition. The algorithm itself is established work.
- Jean-Baptiste Mouret and Jeff Clune. “Illuminating Search Spaces by Mapping Elites.” arXiv:1504.04909, 2015. [arXiv](https://arxiv.org/abs/1504.04909). MAP-Elites archives high-performing solutions across predefined behavior descriptors. A small UUZ archive could use recipe, sync status, and coarse duration or entry bands. With only eight tuning pairs, descriptor dimensions and bins should remain few and fixed in advance.
- Edmund K. Burke et al. “Hyper-heuristics: A Survey of the State of the Art.” *Journal of the Operational Research Society*, 64, 2013. [DOI](https://doi.org/10.1057/jors.2013.71). Hyper-heuristics select or generate low-level heuristics. A small operator selector could adapt among cue, phrase, duration, recipe, sync, and effect mutations using within-run improvement and feasibility. The operator set and update policy should be simple enough to assess overhead and generalization.
- Donald R. Jones, Matthias Schonlau, and William J. Welch. “Efficient Global Optimization of Expensive Black-Box Functions.” *Journal of Global Optimization*, 13, 1998. [DOI](https://doi.org/10.1023/A:1008306431147). Expected improvement formalizes selection of costly evaluations. In UUZ, real audio renders are the expensive query. The current KNN uncertainty and student–archive disagreement are a more direct starting point than importing a Gaussian-process optimizer whose uncertainty assumptions have not been validated here.
- Bobak Shahriari et al. “Taking the Human Out of the Loop: A Review of Bayesian Optimization.” *Proceedings of the IEEE*, 104(1), 2016. [DOI](https://doi.org/10.1109/JPROC.2015.2494218). This review provides context for expensive black-box search and acquisition policies. It does not establish that a particular UUZ uncertainty estimate is calibrated.

Suggested description in a paper is “uncertainty-aware render allocation” or “structure-aware candidate allocation.” Attention can be used as an informal design analogy, with an explicit note that the implementation is a sparse engineering policy rather than neural self-attention or a cognitive model.
