//! Stage 2: Fair multi-method search benchmark under identical typed Genome, validator,
//! real renderer, canonical deduplication, content-addressed cache, and unique render budget `B`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::fitness::{FITNESS_VERSION, ProxyWeights, evaluate_proxy_fitness};
use crate::patchouli::cache::{CachedRenderEntry, RenderCache, RenderCacheKey};
use crate::reimu::renderer::{
    ANALYSIS_VERSION, ContextPolicy, OutputFormat, PreparedPairSources, RENDERER_VERSION,
    RenderMetrics, RenderStatus, render_candidate_with,
};
use crate::yukari::genome::{
    BassSwapChoice, BeatMixBars, BlendDuration, CanonicalKey, DecodedCandidate, HandoffSlot,
    IncomingCueId, OutgoingCueId, PairPlanningContext, RecipeKind, RingOutDuration, TempoChoice,
    TransitionGenome, canonicalize_plan, decode_and_validate,
};
use crate::yukari::plan::{
    CrossfadePlan, PairScore, build_time_based_plan, plan_for_pair, score_plan_any_grid,
};

// ─── Deterministic PRNG (SplitMix64 — 100% reproducible across builds) ─

#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

// ─── Pre-registered GA & Search Config ───────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaParams {
    pub population: usize,
    pub tournament_k: usize,
    pub elite: usize,
    pub crossover_prob: f64,
    pub mutation_prob: f64,
    pub early_stop_gens: usize,
    pub max_generations: usize,
}

impl Default for GaParams {
    fn default() -> Self {
        Self {
            population: 32,
            tournament_k: 3,
            elite: 1,
            crossover_prob: 0.8,
            mutation_prob: 0.1,
            early_stop_gens: 3,
            max_generations: 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMethod {
    CurrentPlanner,
    TimeCrossfade,
    Exhaustive,
    UniformRandom,
    LocalHillClimb,
    GaUnseeded,
    GaSeeded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluatedCandidate {
    pub genome: Option<TransitionGenome>,
    pub canonical_key: CanonicalKey,
    pub plan: CrossfadePlan,
    pub pair_score_total: f64,
    pub j_proxy: f64,
    pub status: RenderStatus,
    pub metrics: RenderMetrics,
    pub from_cache: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurvePoint {
    pub unique_renders: usize,
    pub best_j_proxy: f64,
    pub best_pair_score: f64,
    pub best_key: CanonicalKey,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRunReport {
    pub pair_id: String,
    pub stratum: String,
    pub method: SearchMethod,
    pub seed: u64,
    pub budget_b: usize,
    pub feasible_unique_n: usize,
    pub proposals: usize,
    pub valid_proposals: usize,
    pub rejected_proposals: usize,
    pub duplicate_proposals: usize,
    pub unique_rendered: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub rendered_audio_seconds: f64,
    pub renderer_wall_ms: f64,
    pub thread_cpu_ms: Option<f64>,
    pub wall_ms: f64,
    pub early_stopped: bool,
    pub remaining_budget: usize,
    pub best: Option<EvaluatedCandidate>,
    pub top_k: Vec<EvaluatedCandidate>,
    pub curve: Vec<CurvePoint>,
}

/// Deterministic comparison: lower `j_proxy` wins, tie-broken by lexicographical `canonical_key`.
fn cmp_eval(a: &EvaluatedCandidate, b: &EvaluatedCandidate) -> Ordering {
    a.j_proxy
        .total_cmp(&b.j_proxy)
        .then_with(|| a.canonical_key.cmp(&b.canonical_key))
}

// ─── Budgeted Evaluation Harness ─────────────────────────────────────

struct BudgetedEvaluator<'a> {
    sources: &'a PreparedPairSources,
    format: OutputFormat,
    policy: ContextPolicy,
    weights: &'a ProxyWeights,
    cache: &'a mut RenderCache,
    budget_b: usize,
    evaluated_this_run: HashMap<CanonicalKey, EvaluatedCandidate>,
    proposals: usize,
    valid_proposals: usize,
    rejected_proposals: usize,
    duplicate_proposals: usize,
    cache_hits: usize,
    cache_misses: usize,
    best_so_far: Option<EvaluatedCandidate>,
    curve: Vec<CurvePoint>,
}

impl<'a> BudgetedEvaluator<'a> {
    fn new(
        sources: &'a PreparedPairSources,
        format: OutputFormat,
        policy: ContextPolicy,
        weights: &'a ProxyWeights,
        cache: &'a mut RenderCache,
        budget_b: usize,
    ) -> Self {
        Self {
            sources,
            format,
            policy,
            weights,
            cache,
            budget_b,
            evaluated_this_run: HashMap::new(),
            proposals: 0,
            valid_proposals: 0,
            rejected_proposals: 0,
            duplicate_proposals: 0,
            cache_hits: 0,
            cache_misses: 0,
            best_so_far: None,
            curve: Vec::new(),
        }
    }

    fn unique_rendered(&self) -> usize {
        self.evaluated_this_run.len()
    }

    fn budget_exhausted(&self) -> bool {
        self.unique_rendered() >= self.budget_b
    }

    fn record_rejected(&mut self) {
        self.proposals += 1;
        self.rejected_proposals += 1;
    }

    fn evaluate_decoded(&mut self, decoded: &DecodedCandidate) -> Option<EvaluatedCandidate> {
        self.proposals += 1;
        self.valid_proposals += 1;
        if let Some(existing) = self.evaluated_this_run.get(&decoded.canonical_key) {
            self.duplicate_proposals += 1;
            return Some(existing.clone());
        }
        if self.budget_exhausted() {
            return None;
        }
        let eval = self.render_or_cache(
            Some(decoded.genome),
            decoded.canonical_key.clone(),
            &decoded.plan,
            &decoded.pair_score,
        );
        self.insert_eval(eval.clone());
        Some(eval)
    }

    fn evaluate_raw_plan(
        &mut self,
        plan: &CrossfadePlan,
        ctx: &PairPlanningContext<'_>,
    ) -> Option<EvaluatedCandidate> {
        let key = canonicalize_plan(plan);
        self.proposals += 1;
        self.valid_proposals += 1;
        if let Some(existing) = self.evaluated_this_run.get(&key) {
            self.duplicate_proposals += 1;
            return Some(existing.clone());
        }
        if self.budget_exhausted() {
            return None;
        }
        let pair_score = score_plan_any_grid(
            plan,
            ctx.outgoing,
            ctx.incoming,
            ctx.effective_end,
            ctx.config.crossfade_duration,
        );
        let eval = self.render_or_cache(None, key, plan, &pair_score);
        self.insert_eval(eval.clone());
        Some(eval)
    }

    fn render_or_cache(
        &mut self,
        genome: Option<TransitionGenome>,
        canonical_key: CanonicalKey,
        plan: &CrossfadePlan,
        pair_score: &PairScore,
    ) -> EvaluatedCandidate {
        let cache_key = RenderCacheKey {
            source_a_hash: self.sources.source_a_hash.clone(),
            source_b_hash: self.sources.source_b_hash.clone(),
            analysis_version: ANALYSIS_VERSION.to_string(),
            canonical_key: canonical_key.clone(),
            fitness_version: FITNESS_VERSION.to_string(),
            renderer_version: RENDERER_VERSION.to_string(),
            format: self.format,
        };
        if let Some(cached) = self.cache.get(&cache_key).cloned() {
            self.cache_hits += 1;
            return EvaluatedCandidate {
                genome,
                canonical_key,
                plan: plan.clone(),
                pair_score_total: pair_score.total,
                j_proxy: cached.j_proxy,
                status: cached.status,
                metrics: cached.metrics,
                from_cache: true,
            };
        }
        self.cache_misses += 1;
        let rendered = render_candidate_with(
            self.sources,
            plan,
            self.format,
            self.policy,
            &mut self.cache.stretches,
        );
        let breakdown = evaluate_proxy_fitness(
            &rendered.plan_snapshot,
            pair_score,
            &rendered.metrics,
            &rendered.status,
            self.weights,
        );
        self.cache.insert_if_ok(
            cache_key,
            CachedRenderEntry {
                metrics: rendered.metrics.clone(),
                j_proxy: breakdown.j_proxy,
                status: rendered.status.clone(),
            },
        );
        EvaluatedCandidate {
            genome,
            canonical_key,
            plan: rendered.plan_snapshot,
            pair_score_total: pair_score.total,
            j_proxy: breakdown.j_proxy,
            status: rendered.status,
            metrics: rendered.metrics,
            from_cache: false,
        }
    }

    fn insert_eval(&mut self, eval: EvaluatedCandidate) {
        self.evaluated_this_run
            .insert(eval.canonical_key.clone(), eval.clone());
        let improved = match &self.best_so_far {
            None => true,
            Some(prev) => cmp_eval(&eval, prev) == Ordering::Less,
        };
        if improved {
            self.best_so_far = Some(eval);
        }
        if let Some(best) = &self.best_so_far {
            self.curve.push(CurvePoint {
                unique_renders: self.evaluated_this_run.len(),
                best_j_proxy: best.j_proxy,
                best_pair_score: best.pair_score_total,
                best_key: best.canonical_key.clone(),
            });
        }
    }

    fn finish(
        self,
        method: SearchMethod,
        seed: u64,
        feasible_unique_n: usize,
        wall_ms: f64,
        early_stopped: bool,
        top_k_count: usize,
    ) -> SearchRunReport {
        let mut all: Vec<EvaluatedCandidate> = self.evaluated_this_run.into_values().collect();
        all.sort_by(cmp_eval);
        let unique_rendered = all.len();
        let best = all.first().cloned();
        let top_k = all.into_iter().take(top_k_count).collect();
        SearchRunReport {
            pair_id: self.sources.pair_id.clone(),
            stratum: self.sources.stratum.clone(),
            method,
            seed,
            budget_b: self.budget_b,
            feasible_unique_n,
            proposals: self.proposals,
            valid_proposals: self.valid_proposals,
            rejected_proposals: self.rejected_proposals,
            duplicate_proposals: self.duplicate_proposals,
            unique_rendered,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            rendered_audio_seconds: 0.0,
            renderer_wall_ms: 0.0,
            thread_cpu_ms: None,
            wall_ms,
            early_stopped,
            remaining_budget: self.budget_b.saturating_sub(unique_rendered),
            best,
            top_k,
            curve: self.curve,
        }
    }
}

// ─── Public Search Entrypoints ───────────────────────────────────────

#[allow(clippy::too_many_arguments)]
pub fn run_search_method(
    method: SearchMethod,
    sources: &PreparedPairSources,
    ctx: &PairPlanningContext<'_>,
    feasible_map: &BTreeMap<CanonicalKey, DecodedCandidate>,
    budget_b: usize,
    seed: u64,
    ga_params: &GaParams,
    weights: &ProxyWeights,
    policy: ContextPolicy,
    cache: &mut RenderCache,
) -> SearchRunReport {
    let start = Instant::now();
    let cpu_start = crate::patchouli::resources::current_thread_cpu_time_seconds();
    let (audio_seconds_start, renderer_wall_start) =
        (cache.rendered_audio_seconds, cache.renderer_wall_ms);
    let feasible_unique_n = feasible_map.len();
    let mut eval =
        BudgetedEvaluator::new(sources, sources.format, policy, weights, cache, budget_b);
    let mut rng = DeterministicRng::new(seed);
    let mut early_stopped = false;

    match method {
        SearchMethod::CurrentPlanner => {
            let plan = plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
            let key = canonicalize_plan(&plan);
            if let Some(decoded) = feasible_map.get(&key) {
                eval.evaluate_decoded(decoded);
            } else {
                eval.evaluate_raw_plan(&plan, ctx);
            }
        }
        SearchMethod::TimeCrossfade => {
            let plan = build_time_based_plan(ctx.config, f64::from(ctx.outgoing.duration));
            let key = canonicalize_plan(&plan);
            if let Some(decoded) = feasible_map.get(&key) {
                eval.evaluate_decoded(decoded);
            } else {
                eval.evaluate_raw_plan(&plan, ctx);
            }
        }
        SearchMethod::Exhaustive => {
            // Deterministic canonical-key order up to budget_b (covers entire space if N <= B).
            for decoded in feasible_map.values() {
                if eval.budget_exhausted() {
                    break;
                }
                eval.evaluate_decoded(decoded);
            }
        }
        SearchMethod::UniformRandom => {
            let mut pool: Vec<&DecodedCandidate> = feasible_map.values().collect();
            rng.shuffle(&mut pool);
            for decoded in pool {
                if eval.budget_exhausted() {
                    break;
                }
                eval.evaluate_decoded(decoded);
            }
        }
        SearchMethod::LocalHillClimb => {
            early_stopped = run_local_hill_climb(&mut eval, ctx, feasible_map, &mut rng);
        }
        SearchMethod::GaUnseeded => {
            early_stopped = run_ga(&mut eval, ctx, feasible_map, &mut rng, ga_params, false);
        }
        SearchMethod::GaSeeded => {
            early_stopped = run_ga(&mut eval, ctx, feasible_map, &mut rng, ga_params, true);
        }
    }

    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut report = eval.finish(method, seed, feasible_unique_n, wall_ms, early_stopped, 5);
    report.rendered_audio_seconds = cache.rendered_audio_seconds - audio_seconds_start;
    report.renderer_wall_ms = cache.renderer_wall_ms - renderer_wall_start;
    report.thread_cpu_ms = cpu_start
        .zip(crate::patchouli::resources::current_thread_cpu_time_seconds())
        .map(|(start, end)| (end - start) * 1000.0);
    report
}

// ─── Stratified Valid Sampling & Domain-Aware Operators ──────────────

pub(super) fn group_by_recipe<'a>(
    feasible_map: &'a BTreeMap<CanonicalKey, DecodedCandidate>,
) -> BTreeMap<RecipeKind, Vec<&'a DecodedCandidate>> {
    let mut by_recipe: BTreeMap<RecipeKind, Vec<&'a DecodedCandidate>> = BTreeMap::new();
    for cand in feasible_map.values() {
        by_recipe
            .entry(cand.genome.recipe())
            .or_default()
            .push(cand);
    }
    by_recipe
}

fn sample_stratified_init<'a>(
    feasible_map: &'a BTreeMap<CanonicalKey, DecodedCandidate>,
    count: usize,
    rng: &mut DeterministicRng,
) -> Vec<&'a DecodedCandidate> {
    let by_recipe = group_by_recipe(feasible_map);
    let mut selected: Vec<&'a DecodedCandidate> = Vec::with_capacity(count);
    let mut seen: HashSet<&CanonicalKey> = HashSet::new();

    // 1. Stratified coverage across available recipes (at least 1-4 per recipe).
    let recipe_count = by_recipe.len().max(1);
    let per_recipe = (count / (recipe_count * 2)).max(1);
    for group in by_recipe.values() {
        let mut indices: Vec<usize> = (0..group.len()).collect();
        rng.shuffle(&mut indices);
        for idx in indices.into_iter().take(per_recipe) {
            let c = group[idx];
            if seen.insert(&c.canonical_key) {
                selected.push(c);
                if selected.len() >= count {
                    return selected;
                }
            }
        }
    }

    // 2. Fill remaining slots uniformly from valid canonical phenotypes.
    let mut rest: Vec<&'a DecodedCandidate> = feasible_map
        .values()
        .filter(|c| !seen.contains(&c.canonical_key))
        .collect();
    rng.shuffle(&mut rest);
    for c in rest {
        selected.push(c);
        if selected.len() >= count {
            break;
        }
    }
    selected
}

/// Generate legal domain-aware single-locus neighbor genomes for local hill climbing.
fn neighbor_genomes(
    genome: TransitionGenome,
    ctx: &PairPlanningContext<'_>,
) -> Vec<TransitionGenome> {
    let n_out = ctx.cues.outgoing.len();
    let n_in = ctx.cues.incoming.len();
    let mut neighbors = Vec::new();

    let adj_out = |id: OutgoingCueId| -> Vec<OutgoingCueId> {
        let i = id.0 as usize;
        let mut v = Vec::new();
        for delta in [-2isize, -1, 1, 2] {
            let next = i as isize + delta;
            if next >= 0 && (next as usize) < n_out {
                v.push(OutgoingCueId(next as u16));
            }
        }
        v
    };
    let adj_in = |id: IncomingCueId| -> Vec<IncomingCueId> {
        let i = id.0 as usize;
        let mut v = Vec::new();
        for delta in [-2isize, -1, 1, 2] {
            let next = i as isize + delta;
            if next >= 0 && (next as usize) < n_in {
                v.push(IncomingCueId(next as u16));
            }
        }
        v
    };

    match genome {
        TransitionGenome::BeatMix {
            exit_cue,
            entry_cue,
            bars,
            handoff,
            tempo,
        } => {
            for e in adj_out(exit_cue) {
                neighbors.push(TransitionGenome::BeatMix {
                    exit_cue: e,
                    entry_cue,
                    bars,
                    handoff,
                    tempo,
                });
            }
            for e in adj_in(entry_cue) {
                neighbors.push(TransitionGenome::BeatMix {
                    exit_cue,
                    entry_cue: e,
                    bars,
                    handoff,
                    tempo,
                });
            }
            for &b in &BeatMixBars::ALL {
                if b != bars {
                    let h = match handoff {
                        HandoffSlot::BarLine(k) => {
                            HandoffSlot::BarLine(k.min((b.count() as u8).saturating_sub(1)).max(1))
                        }
                        other => other,
                    };
                    neighbors.push(TransitionGenome::BeatMix {
                        exit_cue,
                        entry_cue,
                        bars: b,
                        handoff: h,
                        tempo,
                    });
                }
            }
            for h in HandoffSlot::beatmix_slots_for(bars) {
                if h != handoff {
                    neighbors.push(TransitionGenome::BeatMix {
                        exit_cue,
                        entry_cue,
                        bars,
                        handoff: h,
                        tempo,
                    });
                }
            }
            let alt_tempo = match tempo {
                TempoChoice::Original => TempoChoice::FoldedMatch,
                TempoChoice::FoldedMatch => TempoChoice::OutgoingOnly,
                TempoChoice::OutgoingOnly => TempoChoice::Original,
            };
            neighbors.push(TransitionGenome::BeatMix {
                exit_cue,
                entry_cue,
                bars,
                handoff,
                tempo: alt_tempo,
            });
        }
        TransitionGenome::Blend {
            exit_cue,
            entry_cue,
            duration,
            bass_swap,
        } => {
            for e in adj_out(exit_cue) {
                neighbors.push(TransitionGenome::Blend {
                    exit_cue: e,
                    entry_cue,
                    duration,
                    bass_swap,
                });
            }
            for e in adj_in(entry_cue) {
                neighbors.push(TransitionGenome::Blend {
                    exit_cue,
                    entry_cue: e,
                    duration,
                    bass_swap,
                });
            }
            for &d in &BlendDuration::ALL {
                if d != duration {
                    neighbors.push(TransitionGenome::Blend {
                        exit_cue,
                        entry_cue,
                        duration: d,
                        bass_swap,
                    });
                }
            }
            for &bs in &BassSwapChoice::ALL {
                if bs != bass_swap {
                    neighbors.push(TransitionGenome::Blend {
                        exit_cue,
                        entry_cue,
                        duration,
                        bass_swap: bs,
                    });
                }
            }
        }
        TransitionGenome::Handoff {
            exit_cue,
            entry_cue,
            duration,
            handoff,
        } => {
            for e in adj_out(exit_cue) {
                neighbors.push(TransitionGenome::Handoff {
                    exit_cue: e,
                    entry_cue,
                    duration,
                    handoff,
                });
            }
            for e in adj_in(entry_cue) {
                neighbors.push(TransitionGenome::Handoff {
                    exit_cue,
                    entry_cue: e,
                    duration,
                    handoff,
                });
            }
            for &d in &BlendDuration::ALL {
                if d != duration {
                    neighbors.push(TransitionGenome::Handoff {
                        exit_cue,
                        entry_cue,
                        duration: d,
                        handoff,
                    });
                }
            }
            for &h in &HandoffSlot::HANDOFF_SLOTS {
                if h != handoff {
                    neighbors.push(TransitionGenome::Handoff {
                        exit_cue,
                        entry_cue,
                        duration,
                        handoff: h,
                    });
                }
            }
        }
        TransitionGenome::RingOut {
            drop_cue,
            entry_cue,
            tail,
        } => {
            for e in adj_out(drop_cue) {
                neighbors.push(TransitionGenome::RingOut {
                    drop_cue: e,
                    entry_cue,
                    tail,
                });
            }
            for &t in &RingOutDuration::ALL {
                if t != tail {
                    neighbors.push(TransitionGenome::RingOut {
                        drop_cue,
                        entry_cue,
                        tail: t,
                    });
                }
            }
        }
    }
    neighbors
}

fn run_local_hill_climb(
    eval: &mut BudgetedEvaluator<'_>,
    ctx: &PairPlanningContext<'_>,
    feasible_map: &BTreeMap<CanonicalKey, DecodedCandidate>,
    rng: &mut DeterministicRng,
) -> bool {
    if feasible_map.is_empty() {
        return true;
    }
    // Start from one stratified point per available recipe, pick best start, then hill-climb.
    let by_recipe = group_by_recipe(feasible_map);
    let mut current: Option<EvaluatedCandidate> = None;
    for group in by_recipe.values() {
        if eval.budget_exhausted() {
            break;
        }
        let pick = group[rng.gen_range(group.len())];
        if let Some(ev) = eval.evaluate_decoded(pick)
            && current
                .as_ref()
                .is_none_or(|c| cmp_eval(&ev, c) == Ordering::Less)
        {
            current = Some(ev);
        }
    }

    while !eval.budget_exhausted() {
        let Some(curr) = current.clone() else {
            break;
        };
        let Some(curr_genome) = curr.genome else {
            break;
        };
        let mut neighbors = neighbor_genomes(curr_genome, ctx);
        rng.shuffle(&mut neighbors);

        let mut best_neighbor: Option<EvaluatedCandidate> = None;
        let mut evaluated_in_step = 0usize;
        for g in neighbors {
            if eval.budget_exhausted() || evaluated_in_step >= 12 {
                break;
            }
            match decode_and_validate(g, ctx) {
                Ok(decoded) => {
                    if eval.evaluated_this_run.contains_key(&decoded.canonical_key) {
                        eval.proposals += 1;
                        eval.valid_proposals += 1;
                        eval.duplicate_proposals += 1;
                        continue;
                    }
                    if let Some(ev) = eval.evaluate_decoded(&decoded) {
                        evaluated_in_step += 1;
                        if best_neighbor
                            .as_ref()
                            .is_none_or(|b| cmp_eval(&ev, b) == Ordering::Less)
                        {
                            best_neighbor = Some(ev);
                        }
                    }
                }
                Err(_) => {
                    eval.record_rejected();
                }
            }
        }

        match best_neighbor {
            Some(bn) if cmp_eval(&bn, &curr) == Ordering::Less => {
                current = Some(bn);
            }
            _ => {
                // Local optimum reached — restart from a fresh unvisited feasible point if budget remains.
                let unvisited: Vec<&DecodedCandidate> = feasible_map
                    .values()
                    .filter(|c| !eval.evaluated_this_run.contains_key(&c.canonical_key))
                    .collect();
                if unvisited.is_empty() {
                    return true;
                }
                let restart = unvisited[rng.gen_range(unvisited.len())];
                current = eval.evaluate_decoded(restart);
            }
        }
    }
    false
}

// ─── Genetic Algorithm (Typed Primitives, Grouped Crossover, Elitism) ─

fn tournament_select<'a>(
    pop: &'a [EvaluatedCandidate],
    k: usize,
    rng: &mut DeterministicRng,
) -> &'a EvaluatedCandidate {
    let mut best = &pop[rng.gen_range(pop.len())];
    for _ in 1..k.min(pop.len()) {
        let cand = &pop[rng.gen_range(pop.len())];
        if cmp_eval(cand, best) == Ordering::Less {
            best = cand;
        }
    }
    best
}

/// Recipe-compatible grouped crossover:
/// - Same recipe: exchange cue group, bar/duration group, handoff/effect group.
/// - Cross recipe: exchange shared exit/entry cues while keeping parent A's recipe structure.
pub(super) fn grouped_crossover(
    a: TransitionGenome,
    b: TransitionGenome,
    rng: &mut DeterministicRng,
) -> TransitionGenome {
    match (a, b) {
        (
            TransitionGenome::BeatMix {
                exit_cue: ea,
                entry_cue: ia,
                bars: ba,
                handoff: ha,
                tempo: ta,
            },
            TransitionGenome::BeatMix {
                exit_cue: eb,
                entry_cue: ib,
                bars: bb,
                handoff: hb,
                tempo: tb,
            },
        ) => {
            let exit_cue = if rng.next_f64() < 0.5 { ea } else { eb };
            let entry_cue = if rng.next_f64() < 0.5 { ia } else { ib };
            // Keep (bars, handoff) paired when crossing so BarLine stays compatible.
            let (bars, handoff) = if rng.next_f64() < 0.5 {
                (ba, ha)
            } else {
                (bb, hb)
            };
            let tempo = if rng.next_f64() < 0.5 { ta } else { tb };
            TransitionGenome::BeatMix {
                exit_cue,
                entry_cue,
                bars,
                handoff,
                tempo,
            }
        }
        (
            TransitionGenome::Blend {
                exit_cue: ea,
                entry_cue: ia,
                duration: da,
                bass_swap: sa,
            },
            TransitionGenome::Blend {
                exit_cue: eb,
                entry_cue: ib,
                duration: db,
                bass_swap: sb,
            },
        ) => TransitionGenome::Blend {
            exit_cue: if rng.next_f64() < 0.5 { ea } else { eb },
            entry_cue: if rng.next_f64() < 0.5 { ia } else { ib },
            duration: if rng.next_f64() < 0.5 { da } else { db },
            bass_swap: if rng.next_f64() < 0.5 { sa } else { sb },
        },
        (
            TransitionGenome::Handoff {
                exit_cue: ea,
                entry_cue: ia,
                duration: da,
                handoff: ha,
            },
            TransitionGenome::Handoff {
                exit_cue: eb,
                entry_cue: ib,
                duration: db,
                handoff: hb,
            },
        ) => TransitionGenome::Handoff {
            exit_cue: if rng.next_f64() < 0.5 { ea } else { eb },
            entry_cue: if rng.next_f64() < 0.5 { ia } else { ib },
            duration: if rng.next_f64() < 0.5 { da } else { db },
            handoff: if rng.next_f64() < 0.5 { ha } else { hb },
        },
        (
            TransitionGenome::RingOut {
                drop_cue: da,
                entry_cue: ia,
                tail: ta,
            },
            TransitionGenome::RingOut {
                drop_cue: db,
                entry_cue: ib,
                tail: tb,
            },
        ) => TransitionGenome::RingOut {
            drop_cue: if rng.next_f64() < 0.5 { da } else { db },
            entry_cue: if rng.next_f64() < 0.5 { ia } else { ib },
            tail: if rng.next_f64() < 0.5 { ta } else { tb },
        },
        // Cross-recipe cue exchange (no silent repair — validator checks legality).
        (base, other) => match base {
            TransitionGenome::BeatMix {
                exit_cue,
                entry_cue,
                bars,
                handoff,
                tempo,
            } => TransitionGenome::BeatMix {
                exit_cue: if rng.next_f64() < 0.5 {
                    exit_cue
                } else {
                    other.exit_cue()
                },
                entry_cue: if rng.next_f64() < 0.5 {
                    entry_cue
                } else {
                    other.entry_cue()
                },
                bars,
                handoff,
                tempo,
            },
            TransitionGenome::Blend {
                exit_cue,
                entry_cue,
                duration,
                bass_swap,
            } => TransitionGenome::Blend {
                exit_cue: if rng.next_f64() < 0.5 {
                    exit_cue
                } else {
                    other.exit_cue()
                },
                entry_cue: if rng.next_f64() < 0.5 {
                    entry_cue
                } else {
                    other.entry_cue()
                },
                duration,
                bass_swap,
            },
            TransitionGenome::Handoff {
                exit_cue,
                entry_cue,
                duration,
                handoff,
            } => TransitionGenome::Handoff {
                exit_cue: if rng.next_f64() < 0.5 {
                    exit_cue
                } else {
                    other.exit_cue()
                },
                entry_cue: if rng.next_f64() < 0.5 {
                    entry_cue
                } else {
                    other.entry_cue()
                },
                duration,
                handoff,
            },
            TransitionGenome::RingOut {
                drop_cue,
                entry_cue,
                tail,
            } => TransitionGenome::RingOut {
                drop_cue: if rng.next_f64() < 0.5 {
                    drop_cue
                } else {
                    other.exit_cue()
                },
                entry_cue,
                tail,
            },
        },
    }
}

fn mutate_cue_out(id: OutgoingCueId, n_out: usize, rng: &mut DeterministicRng) -> OutgoingCueId {
    if n_out <= 1 {
        return id;
    }
    let step = if rng.next_f64() < 0.75 {
        // Adjacent cue mutation
        if rng.next_f64() < 0.5 { -1isize } else { 1 }
    } else {
        // Small jump ±2..3
        let mag = 2 + rng.gen_range(2) as isize;
        if rng.next_f64() < 0.5 { -mag } else { mag }
    };
    let next = (id.0 as isize + step).clamp(0, (n_out - 1) as isize) as u16;
    OutgoingCueId(next)
}

fn mutate_cue_in(id: IncomingCueId, n_in: usize, rng: &mut DeterministicRng) -> IncomingCueId {
    if n_in <= 1 {
        return id;
    }
    let step = if rng.next_f64() < 0.75 {
        if rng.next_f64() < 0.5 { -1isize } else { 1 }
    } else {
        let mag = 2 + rng.gen_range(2) as isize;
        if rng.next_f64() < 0.5 { -mag } else { mag }
    };
    let next = (id.0 as isize + step).clamp(0, (n_in - 1) as isize) as u16;
    IncomingCueId(next)
}

pub(super) fn mutate_genome(
    genome: TransitionGenome,
    ctx: &PairPlanningContext<'_>,
    feasible_by_recipe: &BTreeMap<RecipeKind, Vec<&DecodedCandidate>>,
    p_mut: f64,
    rng: &mut DeterministicRng,
) -> TransitionGenome {
    let n_out = ctx.cues.outgoing.len();
    let n_in = ctx.cues.incoming.len();

    // Small chance of discrete recipe jump to another feasible recipe.
    if rng.next_f64() < p_mut * 0.5 && feasible_by_recipe.len() > 1 {
        let keys: Vec<RecipeKind> = feasible_by_recipe.keys().copied().collect();
        let target_recipe = keys[rng.gen_range(keys.len())];
        if target_recipe != genome.recipe() {
            let group = &feasible_by_recipe[&target_recipe];
            return group[rng.gen_range(group.len())].genome;
        }
    }

    match genome {
        TransitionGenome::BeatMix {
            mut exit_cue,
            mut entry_cue,
            mut bars,
            mut handoff,
            mut tempo,
        } => {
            if rng.next_f64() < p_mut {
                exit_cue = mutate_cue_out(exit_cue, n_out, rng);
            }
            if rng.next_f64() < p_mut {
                entry_cue = mutate_cue_in(entry_cue, n_in, rng);
            }
            if rng.next_f64() < p_mut {
                let idx = BeatMixBars::ALL
                    .iter()
                    .position(|&b| b == bars)
                    .unwrap_or(0);
                let delta = if rng.next_f64() < 0.5 { -1isize } else { 1 };
                let next_idx =
                    (idx as isize + delta).clamp(0, (BeatMixBars::ALL.len() - 1) as isize) as usize;
                bars = BeatMixBars::ALL[next_idx];
            }
            if rng.next_f64() < p_mut {
                let slots = HandoffSlot::beatmix_slots_for(bars);
                handoff = slots[rng.gen_range(slots.len())];
            }
            if rng.next_f64() < p_mut {
                tempo = match tempo {
                    TempoChoice::Original => TempoChoice::FoldedMatch,
                    TempoChoice::FoldedMatch => TempoChoice::OutgoingOnly,
                    TempoChoice::OutgoingOnly => TempoChoice::Original,
                };
            }
            TransitionGenome::BeatMix {
                exit_cue,
                entry_cue,
                bars,
                handoff,
                tempo,
            }
        }
        TransitionGenome::Blend {
            mut exit_cue,
            mut entry_cue,
            mut duration,
            mut bass_swap,
        } => {
            if rng.next_f64() < p_mut {
                exit_cue = mutate_cue_out(exit_cue, n_out, rng);
            }
            if rng.next_f64() < p_mut {
                entry_cue = mutate_cue_in(entry_cue, n_in, rng);
            }
            if rng.next_f64() < p_mut {
                duration = BlendDuration::ALL[rng.gen_range(BlendDuration::ALL.len())];
            }
            if rng.next_f64() < p_mut {
                bass_swap = BassSwapChoice::ALL[rng.gen_range(BassSwapChoice::ALL.len())];
            }
            TransitionGenome::Blend {
                exit_cue,
                entry_cue,
                duration,
                bass_swap,
            }
        }
        TransitionGenome::Handoff {
            mut exit_cue,
            mut entry_cue,
            mut duration,
            mut handoff,
        } => {
            if rng.next_f64() < p_mut {
                exit_cue = mutate_cue_out(exit_cue, n_out, rng);
            }
            if rng.next_f64() < p_mut {
                entry_cue = mutate_cue_in(entry_cue, n_in, rng);
            }
            if rng.next_f64() < p_mut {
                duration = BlendDuration::ALL[rng.gen_range(BlendDuration::ALL.len())];
            }
            if rng.next_f64() < p_mut {
                handoff =
                    HandoffSlot::HANDOFF_SLOTS[rng.gen_range(HandoffSlot::HANDOFF_SLOTS.len())];
            }
            TransitionGenome::Handoff {
                exit_cue,
                entry_cue,
                duration,
                handoff,
            }
        }
        TransitionGenome::RingOut {
            mut drop_cue,
            entry_cue,
            mut tail,
        } => {
            if rng.next_f64() < p_mut {
                drop_cue = mutate_cue_out(drop_cue, n_out, rng);
            }
            if rng.next_f64() < p_mut {
                tail = RingOutDuration::ALL[rng.gen_range(RingOutDuration::ALL.len())];
            }
            TransitionGenome::RingOut {
                drop_cue,
                entry_cue,
                tail,
            }
        }
    }
}

fn run_ga(
    eval: &mut BudgetedEvaluator<'_>,
    ctx: &PairPlanningContext<'_>,
    feasible_map: &BTreeMap<CanonicalKey, DecodedCandidate>,
    rng: &mut DeterministicRng,
    params: &GaParams,
    incumbent_seeded: bool,
) -> bool {
    if feasible_map.is_empty() {
        return true;
    }

    let feasible_by_recipe = group_by_recipe(feasible_map);
    // Respect budget B: if B < population, scale down initial population (pre-registration rule).
    let pop_size = params
        .population
        .min(eval.budget_b.max(1))
        .min(feasible_map.len().max(1));

    let mut population: Vec<EvaluatedCandidate> = Vec::with_capacity(pop_size);
    let mut pop_keys: HashSet<CanonicalKey> = HashSet::new();

    if incumbent_seeded {
        // Inject current planner + time crossfade as incumbents.
        for plan in [
            plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming),
            build_time_based_plan(ctx.config, f64::from(ctx.outgoing.duration)),
        ] {
            if eval.budget_exhausted() || population.len() >= pop_size {
                break;
            }
            let key = canonicalize_plan(&plan);
            let ev = if let Some(decoded) = feasible_map.get(&key) {
                eval.evaluate_decoded(decoded)
            } else {
                eval.evaluate_raw_plan(&plan, ctx)
            };
            if let Some(ev) = ev
                && pop_keys.insert(ev.canonical_key.clone())
            {
                population.push(ev);
            }
        }
    }

    let need = pop_size.saturating_sub(population.len());
    for cand in sample_stratified_init(feasible_map, need + 4, rng) {
        if eval.budget_exhausted() || population.len() >= pop_size {
            break;
        }
        if pop_keys.contains(&cand.canonical_key) {
            continue;
        }
        if let Some(ev) = eval.evaluate_decoded(cand)
            && pop_keys.insert(ev.canonical_key.clone())
        {
            population.push(ev);
        }
    }

    if population.is_empty() {
        return true;
    }
    population.sort_by(cmp_eval);

    let mut best_j = population[0].j_proxy;
    let mut stagnant_gens = 0usize;

    for _gen in 0..params.max_generations {
        if eval.budget_exhausted() {
            return false;
        }
        if stagnant_gens >= params.early_stop_gens {
            return true;
        }

        let mut next_pop: Vec<EvaluatedCandidate> = Vec::with_capacity(pop_size);
        let mut next_keys: HashSet<CanonicalKey> = HashSet::new();

        // Elitism: retain top `params.elite` evaluated individuals without consuming extra render budget.
        for elite in population.iter().take(params.elite.min(population.len())) {
            if next_keys.insert(elite.canonical_key.clone()) {
                next_pop.push(elite.clone());
            }
        }

        // Produce offspring until `next_pop` fills OR budget exhausted OR proposal cap hit.
        let max_attempts = pop_size * 12;
        let mut attempts = 0usize;
        let mut new_renders_this_gen = 0usize;

        while next_pop.len() < pop_size && !eval.budget_exhausted() && attempts < max_attempts {
            attempts += 1;
            let p1 = tournament_select(&population, params.tournament_k, rng);
            let p2 = tournament_select(&population, params.tournament_k, rng);
            let Some(g1) = p1.genome else {
                continue;
            };
            let g2 = p2.genome.unwrap_or(g1);

            let child = if rng.next_f64() < params.crossover_prob {
                grouped_crossover(g1, g2, rng)
            } else {
                g1
            };
            let child = mutate_genome(child, ctx, &feasible_by_recipe, params.mutation_prob, rng);

            match decode_and_validate(child, ctx) {
                Ok(decoded) => {
                    if next_keys.contains(&decoded.canonical_key) {
                        eval.proposals += 1;
                        eval.valid_proposals += 1;
                        eval.duplicate_proposals += 1;
                        continue;
                    }
                    let was_new = !eval.evaluated_this_run.contains_key(&decoded.canonical_key);
                    if let Some(ev) = eval.evaluate_decoded(&decoded) {
                        if was_new {
                            new_renders_this_gen += 1;
                        }
                        if next_keys.insert(ev.canonical_key.clone()) {
                            next_pop.push(ev);
                        }
                    }
                }
                Err(_) => {
                    // Invalid genome does NOT consume render budget, but counts in proposals & rejected.
                    eval.record_rejected();
                }
            }
        }

        if next_pop.is_empty() {
            return true;
        }
        next_pop.sort_by(cmp_eval);
        let gen_best = next_pop[0].j_proxy;
        if gen_best + 1e-6 < best_j {
            best_j = gen_best;
            stagnant_gens = 0;
        } else {
            stagnant_gens += 1;
        }
        population = next_pop;

        if new_renders_this_gen == 0 {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod typed_crossover_tests {
    use super::{DeterministicRng, grouped_crossover};
    use crate::yukari::genome::{
        BassSwapChoice, BeatMixBars, BlendDuration, HandoffSlot, IncomingCueId, OutgoingCueId,
        RecipeKind, TempoChoice, TransitionGenome,
    };

    #[test]
    fn beatmix_crossover_keeps_bar_count_and_handoff_paired() {
        let parent_a = TransitionGenome::BeatMix {
            exit_cue: OutgoingCueId(1),
            entry_cue: IncomingCueId(2),
            bars: BeatMixBars::Bars4,
            handoff: HandoffSlot::BarLine(2),
            tempo: TempoChoice::Original,
        };
        let parent_b = TransitionGenome::BeatMix {
            exit_cue: OutgoingCueId(3),
            entry_cue: IncomingCueId(4),
            bars: BeatMixBars::Bars8,
            handoff: HandoffSlot::BarLine(7),
            tempo: TempoChoice::FoldedMatch,
        };

        for seed in 0..64 {
            let child = grouped_crossover(parent_a, parent_b, &mut DeterministicRng::new(seed));
            let TransitionGenome::BeatMix { bars, handoff, .. } = child else {
                panic!("same-recipe crossover changed recipe");
            };
            assert!(
                (bars, handoff) == (BeatMixBars::Bars4, HandoffSlot::BarLine(2))
                    || (bars, handoff) == (BeatMixBars::Bars8, HandoffSlot::BarLine(7)),
                "crossover split the compatible bar/handoff block"
            );
        }
    }

    #[test]
    fn cross_recipe_crossover_keeps_base_recipe_specific_genes() {
        let base = TransitionGenome::Blend {
            exit_cue: OutgoingCueId(1),
            entry_cue: IncomingCueId(2),
            duration: BlendDuration::FixedSeconds(6),
            bass_swap: BassSwapChoice::Middle,
        };
        let other = TransitionGenome::RingOut {
            drop_cue: OutgoingCueId(4),
            entry_cue: IncomingCueId(5),
            tail: crate::yukari::genome::RingOutDuration::Sec2,
        };

        for seed in 0..64 {
            let child = grouped_crossover(base, other, &mut DeterministicRng::new(seed));
            assert_eq!(child.recipe(), RecipeKind::Blend);
            let TransitionGenome::Blend {
                exit_cue,
                entry_cue,
                duration,
                bass_swap,
            } = child
            else {
                panic!("cross-recipe crossover changed the base recipe");
            };
            assert!(exit_cue == OutgoingCueId(1) || exit_cue == OutgoingCueId(4));
            assert!(entry_cue == IncomingCueId(2) || entry_cue == IncomingCueId(5));
            assert_eq!(duration, BlendDuration::FixedSeconds(6));
            assert_eq!(bass_swap, BassSwapChoice::Middle);
        }
    }
}
