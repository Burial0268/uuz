//! Compact structural candidate space, two-stage screener, and tight-budget
//! hybrid evolutionary optimizers (`CompactGA`, `SurrogateHybridEA`, `UuzNkdHeo`).
//!
//! Instead of searching 30,000+ redundant Cartesian combinations:
//! - Outgoing cues are pruned to musical anchors (phrase bar lines, section boundaries,
//!   `body` decay start, `CurrentPlanner` & `FoliaSimple` anchors) -> ~6-14 cues.
//! - Incoming cues are pruned to key entry anchors (track start, first downbeat,
//!   pre-vocal entry, arrival) -> ~2-4 cues.
//! - Redundant recipes are pruned: when BeatMix is valid, don't flood the space with
//!   thousands of unsynced Handoff permutations.
//! - `TwoStageTopK` evaluates the ENTIRE compact space in ~2 ms via pure `PairScore`,
//!   then spends the render budget `B` ONLY on the Top-B highest-potential candidates!

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::continuity::continuity_features;
use super::fitness::{
    FITNESS_V2_VERSION, FITNESS_V3_VERSION, FITNESS_V4_VERSION, FITNESS_V5_VERSION,
    FITNESS_V6_VERSION, FITNESS_V7_VERSION, ProxyWeightsV2, ProxyWeightsV3, ProxyWeightsV4,
    ProxyWeightsV5, ProxyWeightsV6, continuity_objective, evaluate_dsp_fitness_v3,
    evaluate_dsp_fitness_v4, evaluate_dsp_fitness_v5, evaluate_proxy_fitness_v2,
    evaluate_uuz_fitness_v6,
};
use super::nkd::{NkdStudentModel, extract_v7_features, extract_virtual_features};
use super::search::{
    DeterministicRng, GaParams, group_by_recipe, grouped_crossover, mutate_genome,
};
use crate::patchouli::cache::{CachedRenderEntry, RenderCache, RenderCacheKey};
use crate::reimu::mixer::FadeStyle;
use crate::reimu::renderer::{
    ANALYSIS_VERSION, ContextPolicy, PreparedPairSources, RENDERER_VERSION, RenderMetrics,
    RenderStatus, render_candidate_with,
};
use crate::sakuya::beat_plan::MIX_STABILITY;
use crate::yukari::folia::{ends_of, plan_folia_simple, plan_folia_splayer_hybrid};
use crate::yukari::genome::{
    BassSwapChoice, BeatMixBars, BlendBars, BlendDuration, CanonicalKey, DecodedCandidate,
    HandoffSlot, IncomingCueId, IncomingCueSource, OutgoingCueId, OutgoingCueSource,
    PairPlanningContext, RecipeKind, RingOutDuration, TempoChoice, TransitionGenome,
    canonicalize_plan, decode_and_validate,
};
use crate::yukari::melox::plan_melox_grid;
use crate::yukari::plan::{
    CrossfadePlan, PairScore, build_time_based_plan, plan_for_pair, score_plan_any_grid,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimpleMethod {
    TimeCrossfade,
    CurrentPlanner,
    FoliaSimple,
    FoliaHybrid,
    MeloXGrid,
    TwoStageTopK,
    CompactRandom,
    CompactHillClimb,
    CompactGa,
    CompactGaStructured,
    SurrogateHybridEa,
    UuzNkdHeo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactFitnessMode {
    ProxyV2,
    DspV3,
    DspV4,
    DspV5,
    UuzV6,
    UuzV7,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactEval {
    pub canonical_key: CanonicalKey,
    pub plan: CrossfadePlan,
    pub pair_score_total: f64,
    pub j_proxy_v2: f64,
    pub status: RenderStatus,
    pub metrics: RenderMetrics,
    pub genome: Option<TransitionGenome>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactRunResult {
    pub pair_id: String,
    pub stratum: String,
    pub method: SimpleMethod,
    pub seed: u64,
    pub compact_space_n: usize,
    pub unique_rendered: usize,
    pub planning_ms: f64,
    pub total_wall_ms: f64,
    pub best: CompactEval,
    #[serde(default)]
    pub compact_ga_stats: Option<CompactGaProposalStats>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompactGaProposalStats {
    pub offspring_proposals: usize,
    pub offspring_evaluated: usize,
    pub rendered_safety_passes: usize,
    pub rendered_safety_failures: usize,
    pub typed_genomes_valid: usize,
    pub typed_genomes_rejected: usize,
    pub duplicate_genome_proposals: usize,
    pub projected_to_compact_space: usize,
    pub search_non_render_wall_ms: f64,
    pub initialization_non_render_wall_ms: f64,
    pub operator_wall_ms: f64,
    pub renderer_wall_ms: f64,
    pub actual_renderer_calls: usize,
    pub cache_hits: usize,
    pub compute_cap_hit: bool,
}

fn cmp_compact(a: &CompactEval, b: &CompactEval) -> Ordering {
    a.j_proxy_v2
        .total_cmp(&b.j_proxy_v2)
        .then_with(|| a.canonical_key.cmp(&b.canonical_key))
}

const V7_SYNC_SELECTION_MARGIN: f64 = 0.025;
const V7_SYNC_MAX_INCOMING_START: f64 = 10.0;

fn v7_sync_candidate_is_eligible(
    best_score: f64,
    candidate_score: f64,
    safety_passed: bool,
    beat_synced: bool,
    incoming_start: f64,
) -> bool {
    safety_passed
        && beat_synced
        && incoming_start.is_finite()
        && incoming_start <= V7_SYNC_MAX_INCOMING_START
        && best_score.is_finite()
        && candidate_score.is_finite()
        && candidate_score <= best_score + V7_SYNC_SELECTION_MARGIN
}

fn select_v7_archive_index(archive: &[CompactEval]) -> usize {
    let best_index = archive
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| cmp_compact(a, b))
        .map_or(0, |(index, _)| index);
    let Some(best) = archive.get(best_index) else {
        return best_index;
    };

    archive
        .iter()
        .enumerate()
        .filter(|(_, candidate)| {
            v7_sync_candidate_is_eligible(
                best.j_proxy_v2,
                candidate.j_proxy_v2,
                candidate.status == RenderStatus::Ok && candidate.metrics.safety_passed,
                candidate.plan.beat_synced,
                candidate.plan.incoming_start,
            )
        })
        .min_by(|(_, a), (_, b)| cmp_compact(a, b))
        .map_or(best_index, |(index, _)| index)
}

/// Build the musically anchored candidate space from pair-specific cue combinations.
/// Its size scales with the selected outgoing and incoming cue counts.
pub fn build_compact_space(
    ctx: &PairPlanningContext<'_>,
) -> (BTreeMap<CanonicalKey, DecodedCandidate>, f64) {
    let t0 = Instant::now();
    let (_, body_end) = ends_of(ctx.outgoing);

    // 1. Select compact outgoing cues (every 2nd downbeat near outro + section/body/last_line anchors).
    let mut out_ids: Vec<OutgoingCueId> = Vec::new();
    let grid_out: Vec<usize> = ctx
        .cues
        .outgoing
        .iter()
        .enumerate()
        .filter(|(_, c)| c.on_tail_grid)
        .map(|(i, _)| i)
        .collect();
    // Keep phrase-stepped grid cues (step 2 bars) plus the last 4 grid cues.
    for (pos, &idx) in grid_out.iter().enumerate() {
        if pos % 2 == 0 || pos + 4 >= grid_out.len() {
            out_ids.push(OutgoingCueId(idx as u16));
        }
    }
    // Keep non-grid structural anchors (section boundaries, body drop, pre-align baseline).
    for (idx, c) in ctx.cues.outgoing.iter().enumerate() {
        if !c.on_tail_grid
            && ((c.time - body_end).abs() <= 6.0
                || matches!(
                    c.source,
                    OutgoingCueSource::PreAlignBaseline
                        | OutgoingCueSource::DepartureDrop
                        | OutgoingCueSource::SectionBoundary
                ))
        {
            out_ids.push(OutgoingCueId(idx as u16));
        }
    }
    out_ids.sort();
    out_ids.dedup();
    if out_ids.is_empty() {
        out_ids = (0..ctx.cues.outgoing.len())
            .map(|i| OutgoingCueId(i as u16))
            .collect();
    }

    // 2. Select compact incoming cues (track start, first 2 downbeats, pre-vocal downbeat, arrival).
    let mut in_ids: Vec<IncomingCueId> = Vec::new();
    let grid_in: Vec<usize> = ctx
        .cues
        .incoming
        .iter()
        .enumerate()
        .filter(|(_, c)| c.on_head_grid)
        .map(|(i, _)| i)
        .collect();
    for (pos, &idx) in grid_in.iter().enumerate() {
        if pos < 3 || pos % 4 == 0 {
            in_ids.push(IncomingCueId(idx as u16));
        }
    }
    for (idx, c) in ctx.cues.incoming.iter().enumerate() {
        if matches!(
            c.source,
            IncomingCueSource::TrackStart | IncomingCueSource::Arrival
        ) {
            in_ids.push(IncomingCueId(idx as u16));
        }
    }
    in_ids.sort();
    in_ids.dedup();
    if in_ids.is_empty() {
        in_ids = (0..ctx.cues.incoming.len())
            .map(|i| IncomingCueId(i as u16))
            .collect();
    }

    let mut unique: BTreeMap<CanonicalKey, DecodedCandidate> = BTreeMap::new();
    let mut try_add = |g: TransitionGenome| {
        if let Ok(decoded) = decode_and_validate(g, ctx) {
            unique
                .entry(decoded.canonical_key.clone())
                .or_insert(decoded);
        }
    };

    let both_mix_steady = ctx
        .outgoing
        .bpm
        .as_ref()
        .and_then(|b| b.tail.as_ref())
        .is_some_and(|g| g.stability >= MIX_STABILITY)
        && ctx
            .incoming
            .bpm
            .as_ref()
            .and_then(|b| b.head.as_ref())
            .is_some_and(|g| g.stability >= MIX_STABILITY);

    // BeatMix: only musically balanced handoff slots (middle & 3/4 bar lines + MeasuredHold).
    if both_mix_steady {
        for &eo in &out_ids {
            for &ei in &in_ids {
                for &bars in &BeatMixBars::ALL {
                    let mid = ((bars.count() as u8) / 2).max(1);
                    let late = ((bars.count() as u8) * 3 / 4)
                        .min((bars.count() as u8).saturating_sub(1))
                        .max(mid);
                    for handoff in [
                        HandoffSlot::BarLine(mid),
                        HandoffSlot::PlateauBarLine(mid),
                        HandoffSlot::BarLine(late),
                        HandoffSlot::MeasuredHold,
                    ] {
                        for tempo in TempoChoice::ALL_EXTENDED {
                            try_add(TransitionGenome::BeatMix {
                                exit_cue: eo,
                                entry_cue: ei,
                                bars,
                                handoff,
                                tempo,
                            });
                        }
                    }
                }
            }
        }
    }

    // Blend: bar-counted (when grids exist) + BaselineRule + 4s/8s fallback.
    let compact_blend_durs = [
        BlendDuration::Bars(BlendBars::Bars2),
        BlendDuration::Bars(BlendBars::Bars4),
        BlendDuration::Bars(BlendBars::Bars8),
        BlendDuration::BaselineRule,
        BlendDuration::FixedSeconds(4),
        BlendDuration::FixedSeconds(8),
    ];
    for &eo in &out_ids {
        for &ei in &in_ids {
            for &dur in &compact_blend_durs {
                for &bs in &[
                    BassSwapChoice::AutoRule,
                    BassSwapChoice::Middle,
                    BassSwapChoice::PlateauSwap,
                ] {
                    try_add(TransitionGenome::Blend {
                        exit_cue: eo,
                        entry_cue: ei,
                        duration: dur,
                        bass_swap: bs,
                    });
                }
            }
        }
    }

    // Handoff: only MeasuredVocalHold or 0.5/0.7 when vocal hold is relevant.
    if ctx.last_line_a.is_some() {
        for &eo in &out_ids {
            for &ei in &in_ids {
                for &dur in &[
                    BlendDuration::Bars(BlendBars::Bars4),
                    BlendDuration::BaselineRule,
                ] {
                    for &h in &[
                        HandoffSlot::MeasuredVocalHold,
                        HandoffSlot::FractionTenths(5),
                        HandoffSlot::FractionTenths(7),
                    ] {
                        try_add(TransitionGenome::Handoff {
                            exit_cue: eo,
                            entry_cue: ei,
                            duration: dur,
                            handoff: h,
                        });
                    }
                }
            }
        }
    }

    // RingOut: all valid measured / discrete tails.
    for &eo in &out_ids {
        for &ei in &in_ids {
            for &tail in &RingOutDuration::ALL {
                try_add(TransitionGenome::RingOut {
                    drop_cue: eo,
                    entry_cue: ei,
                    tail,
                });
            }
        }
    }

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (unique, ms)
}

#[allow(clippy::too_many_arguments)]
fn eval_plan_cached(
    plan: &CrossfadePlan,
    genome: Option<TransitionGenome>,
    pair_score: &PairScore,
    sources: &PreparedPairSources,
    policy: ContextPolicy,
    mode: CompactFitnessMode,
    weights_v2: &ProxyWeightsV2,
    weights_v3: &ProxyWeightsV3,
    weights_v4: &ProxyWeightsV4,
    weights_v5: &ProxyWeightsV5,
    weights_v6: &ProxyWeightsV6,
    objective_weights: [f64; 5],
    cache: &mut RenderCache,
    render_ms: &Cell<f64>,
) -> CompactEval {
    let key = canonicalize_plan(plan);
    let fit_ver = match mode {
        CompactFitnessMode::ProxyV2 => FITNESS_V2_VERSION.to_string(),
        CompactFitnessMode::DspV3 => FITNESS_V3_VERSION.to_string(),
        CompactFitnessMode::DspV4 => FITNESS_V4_VERSION.to_string(),
        CompactFitnessMode::DspV5 => FITNESS_V5_VERSION.to_string(),
        CompactFitnessMode::UuzV6 => FITNESS_V6_VERSION.to_string(),
        CompactFitnessMode::UuzV7 => format!(
            "{FITNESS_V7_VERSION}:{:016x}:{:016x}:{:016x}:{:016x}:{:016x}",
            objective_weights[0].to_bits(),
            objective_weights[1].to_bits(),
            objective_weights[2].to_bits(),
            objective_weights[3].to_bits(),
            objective_weights[4].to_bits()
        ),
    };
    let cache_key = RenderCacheKey {
        source_a_hash: sources.source_a_hash.clone(),
        source_b_hash: sources.source_b_hash.clone(),
        analysis_version: ANALYSIS_VERSION.to_string(),
        canonical_key: key.clone(),
        fitness_version: fit_ver,
        renderer_version: RENDERER_VERSION.to_string(),
        format: sources.format,
    };
    if let Some(cached) = cache.get(&cache_key).cloned() {
        return CompactEval {
            canonical_key: key,
            plan: plan.clone(),
            pair_score_total: pair_score.total,
            j_proxy_v2: cached.j_proxy,
            status: cached.status,
            metrics: cached.metrics,
            genome,
        };
    }
    let render_started = Instant::now();
    let rendered =
        render_candidate_with(sources, plan, sources.format, policy, &mut cache.stretches);
    let elapsed_render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
    render_ms.set(render_ms.get() + elapsed_render_ms);
    cache.record_render(
        rendered.metrics.rendered_frames,
        sources.format.sample_rate,
        elapsed_render_ms,
    );
    let breakdown = match mode {
        CompactFitnessMode::ProxyV2 => evaluate_proxy_fitness_v2(
            &rendered.plan_snapshot,
            pair_score,
            &rendered.metrics,
            &rendered.status,
            weights_v2,
        ),
        CompactFitnessMode::DspV3 => evaluate_dsp_fitness_v3(
            &rendered.plan_snapshot,
            pair_score,
            &rendered.metrics,
            &rendered.status,
            weights_v3,
        ),
        CompactFitnessMode::DspV4 => evaluate_dsp_fitness_v4(
            &rendered.plan_snapshot,
            pair_score,
            &rendered.metrics,
            &rendered.status,
            weights_v4,
        ),
        CompactFitnessMode::DspV5 => evaluate_dsp_fitness_v5(
            &rendered.plan_snapshot,
            pair_score,
            &rendered.metrics,
            &rendered.status,
            weights_v5,
        ),
        CompactFitnessMode::UuzV6 | CompactFitnessMode::UuzV7 => evaluate_uuz_fitness_v6(
            &rendered.plan_snapshot,
            pair_score,
            &rendered.metrics,
            &rendered.status,
            weights_v6,
        ),
    };
    let objective = if mode == CompactFitnessMode::UuzV7 {
        continuity_objective(
            &breakdown,
            continuity_features(
                &rendered.plan_snapshot,
                &sources.analysis_a,
                &sources.analysis_b,
            ),
            objective_weights,
        )
    } else {
        breakdown.j_proxy
    };
    cache.insert_if_ok(
        cache_key,
        CachedRenderEntry {
            metrics: rendered.metrics.clone(),
            j_proxy: objective,
            status: rendered.status.clone(),
        },
    );
    CompactEval {
        canonical_key: key,
        plan: rendered.plan_snapshot,
        pair_score_total: pair_score.total,
        j_proxy_v2: objective,
        status: rendered.status,
        metrics: rendered.metrics,
        genome,
    }
}

/// Normalized 6-D structural feature embedding of a `CrossfadePlan` for online KNN-LCB
/// surrogate modeling (pure DSP geometry, zero ML weights, deterministic).
fn plan_feature_vec(plan: &CrossfadePlan) -> [f64; 6] {
    [
        plan.start_time / 12.0,
        plan.duration / 6.0,
        plan.incoming_start / 10.0,
        if plan.beat_synced { 1.0 } else { 0.0 },
        if matches!(plan.style, FadeStyle::PlateauMix { .. }) {
            0.9
        } else {
            0.0
        },
        if plan.bass_swap.is_some() { 0.6 } else { 0.0 },
    ]
}

fn feat_dist(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let mut s = 0.0;
    for i in 0..6 {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

/// Online adaptive KNN-LCB surrogate trained strictly on real rendered evaluations in `archive`.
/// Predicts `(mu_hat, sigma_hat)` for an unseen candidate in microseconds (zero ML weights),
/// replacing static heuristic `PairScore` bias with real render-feedback geometry.
fn online_knn_predict(plan: &CrossfadePlan, archive: &[CompactEval]) -> (f64, f64) {
    if archive.is_empty() {
        return (0.5, 0.25);
    }
    let f = plan_feature_vec(plan);
    let mut dists: Vec<(f64, f64)> = archive
        .iter()
        .map(|e| (feat_dist(&f, &plan_feature_vec(&e.plan)), e.j_proxy_v2))
        .collect();
    dists.sort_by(|a, b| a.0.total_cmp(&b.0));
    let k = dists.len().min(4);
    let d_min = dists[0].0;

    let mut w_sum = 0.0;
    let mut mu = 0.0;
    for &(d, j) in &dists[..k] {
        let w = 1.0 / (d + 0.15).powi(2);
        w_sum += w;
        mu += w * j;
    }
    mu /= w_sum.max(1e-12);

    let mut var = 0.0;
    for &(d, j) in &dists[..k] {
        let w = 1.0 / (d + 0.15).powi(2);
        var += w * (j - mu).powi(2);
    }
    var /= w_sum.max(1e-12);
    let dist_unc = 0.05 * d_min.min(4.0);
    let sigma = (var + dist_unc * dist_unc).sqrt();
    (mu, sigma)
}

fn online_lcb_score(cand: &DecodedCandidate, archive: &[CompactEval], kappa: f64) -> f64 {
    let (mu, sigma) = online_knn_predict(&cand.plan, archive);
    let extreme_dur = ((cand.plan.duration - 20.0).max(0.0) / 10.0).clamp(0.0, 1.0);
    mu - kappa * sigma + 0.03 * cand.pair_score.total + 0.04 * extreme_dur
}

/// Fast (~1 us) Level-1 structural prior used by deterministic `TwoStageTopK` (zero render history).
fn cheap_surrogate_score(
    cand: &DecodedCandidate,
    elite_plans: &[&CrossfadePlan],
    mode: CompactFitnessMode,
) -> f64 {
    let base = match mode {
        CompactFitnessMode::DspV4
        | CompactFitnessMode::DspV5
        | CompactFitnessMode::UuzV6
        | CompactFitnessMode::UuzV7 => {
            let extreme_dur = ((cand.plan.duration - 20.0).max(0.0) / 10.0).clamp(0.0, 1.0);
            let sync_bonus = if cand.plan.beat_synced { -0.04 } else { 0.0 };
            (cand.pair_score.total * 0.90 + extreme_dur * 0.10 + sync_bonus).max(0.0)
        }
        CompactFitnessMode::ProxyV2 | CompactFitnessMode::DspV3 => {
            let dur_pen = ((cand.plan.duration - 8.0).max(0.0) / 14.0).clamp(0.0, 1.0);
            cand.pair_score.total * 0.72 + dur_pen * 0.28
        }
    };
    if elite_plans.is_empty() {
        return base;
    }
    let min_dist = elite_plans
        .iter()
        .map(|e| {
            let dt = (cand.plan.start_time - e.start_time).abs() / 12.0;
            let dd = (cand.plan.duration - e.duration).abs() / 8.0;
            let ds = if cand.plan.beat_synced == e.beat_synced {
                0.0
            } else {
                0.35
            };
            (dt + dd + ds).min(2.0)
        })
        .fold(f64::INFINITY, f64::min);
    base + 0.08 * min_dist
}

fn genome_distance(a: TransitionGenome, b: TransitionGenome) -> u16 {
    let shared_cue_distance =
        u16::from(a.exit_cue() != b.exit_cue()) + u16::from(a.entry_cue() != b.entry_cue());
    if a.recipe() != b.recipe() {
        return 100 + shared_cue_distance;
    }

    shared_cue_distance
        + match (a, b) {
            (
                TransitionGenome::BeatMix {
                    bars: bars_a,
                    handoff: handoff_a,
                    tempo: tempo_a,
                    ..
                },
                TransitionGenome::BeatMix {
                    bars: bars_b,
                    handoff: handoff_b,
                    tempo: tempo_b,
                    ..
                },
            ) => {
                u16::from((bars_a, handoff_a) != (bars_b, handoff_b))
                    + u16::from(tempo_a != tempo_b)
            }
            (
                TransitionGenome::Blend {
                    duration: duration_a,
                    bass_swap: swap_a,
                    ..
                },
                TransitionGenome::Blend {
                    duration: duration_b,
                    bass_swap: swap_b,
                    ..
                },
            ) => u16::from(duration_a != duration_b) + u16::from(swap_a != swap_b),
            (
                TransitionGenome::Handoff {
                    duration: duration_a,
                    handoff: handoff_a,
                    ..
                },
                TransitionGenome::Handoff {
                    duration: duration_b,
                    handoff: handoff_b,
                    ..
                },
            ) => u16::from(duration_a != duration_b) + u16::from(handoff_a != handoff_b),
            (
                TransitionGenome::RingOut { tail: tail_a, .. },
                TransitionGenome::RingOut { tail: tail_b, .. },
            ) => u16::from(tail_a != tail_b),
            _ => u16::MAX,
        }
}

fn genome_for_parent(
    parent: &CompactEval,
    compact_space: &BTreeMap<CanonicalKey, DecodedCandidate>,
) -> Option<TransitionGenome> {
    parent.genome.or_else(|| {
        compact_space
            .get(&parent.canonical_key)
            .map(|candidate| candidate.genome)
            .or_else(|| {
                compact_space
                    .values()
                    .min_by(|a, b| {
                        let distance = |candidate: &DecodedCandidate| {
                            (candidate.plan.start_time - parent.plan.start_time).abs()
                                + 0.8 * (candidate.plan.duration - parent.plan.duration).abs()
                                + if candidate.plan.beat_synced == parent.plan.beat_synced {
                                    0.0
                                } else {
                                    2.5
                                }
                        };
                        distance(a)
                            .total_cmp(&distance(b))
                            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
                    })
                    .map(|candidate| candidate.genome)
            })
    })
}

fn project_genome_to_unseen<'a>(
    genome: TransitionGenome,
    compact_space: &'a BTreeMap<CanonicalKey, DecodedCandidate>,
    seen: &HashSet<CanonicalKey>,
) -> Option<&'a DecodedCandidate> {
    compact_space
        .values()
        .filter(|candidate| !seen.contains(&candidate.canonical_key))
        .min_by(|a, b| {
            genome_distance(genome, a.genome)
                .cmp(&genome_distance(genome, b.genome))
                .then_with(|| a.canonical_key.cmp(&b.canonical_key))
        })
}

fn compute_cap_reached(started_cpu_seconds: Option<f64>, compute_cap_ms: Option<f64>) -> bool {
    compute_cap_ms.is_some_and(|cap| {
        started_cpu_seconds
            .zip(crate::patchouli::resources::current_thread_cpu_time_seconds())
            .is_some_and(|(start, end)| (end - start) * 1000.0 >= cap)
    })
}

/// Run one simplified method on a pair under tight budget `budget_b` (e.g. `B = 4, 8, 16`).
#[allow(clippy::too_many_arguments)]
pub fn run_simple_method(
    method: SimpleMethod,
    sources: &PreparedPairSources,
    ctx: &PairPlanningContext<'_>,
    compact_space: &BTreeMap<CanonicalKey, DecodedCandidate>,
    compact_build_ms: f64,
    budget_b: usize,
    seed: u64,
    mode: CompactFitnessMode,
    weights_v2: &ProxyWeightsV2,
    weights_v3: &ProxyWeightsV3,
    weights_v4: &ProxyWeightsV4,
    weights_v5: &ProxyWeightsV5,
    weights_v6: &ProxyWeightsV6,
    nkd_student: &NkdStudentModel,
    policy: ContextPolicy,
    cache: &mut RenderCache,
) -> CompactRunResult {
    run_simple_method_with_compute_cap(
        method,
        sources,
        ctx,
        compact_space,
        compact_build_ms,
        budget_b,
        seed,
        mode,
        weights_v2,
        weights_v3,
        weights_v4,
        weights_v5,
        weights_v6,
        nkd_student,
        policy,
        cache,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_simple_method_with_compute_cap(
    method: SimpleMethod,
    sources: &PreparedPairSources,
    ctx: &PairPlanningContext<'_>,
    compact_space: &BTreeMap<CanonicalKey, DecodedCandidate>,
    compact_build_ms: f64,
    budget_b: usize,
    seed: u64,
    mode: CompactFitnessMode,
    weights_v2: &ProxyWeightsV2,
    weights_v3: &ProxyWeightsV3,
    weights_v4: &ProxyWeightsV4,
    weights_v5: &ProxyWeightsV5,
    weights_v6: &ProxyWeightsV6,
    nkd_student: &NkdStudentModel,
    policy: ContextPolicy,
    cache: &mut RenderCache,
    compute_cap_ms: Option<f64>,
) -> CompactRunResult {
    run_simple_method_impl(
        method,
        sources,
        ctx,
        compact_space,
        compact_build_ms,
        budget_b,
        seed,
        mode,
        weights_v2,
        weights_v3,
        weights_v4,
        weights_v5,
        weights_v6,
        nkd_student,
        policy,
        cache,
        compute_cap_ms,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_simple_method_with_progress(
    method: SimpleMethod,
    sources: &PreparedPairSources,
    ctx: &PairPlanningContext<'_>,
    compact_space: &BTreeMap<CanonicalKey, DecodedCandidate>,
    compact_build_ms: f64,
    budget_b: usize,
    seed: u64,
    mode: CompactFitnessMode,
    weights_v2: &ProxyWeightsV2,
    weights_v3: &ProxyWeightsV3,
    weights_v4: &ProxyWeightsV4,
    weights_v5: &ProxyWeightsV5,
    weights_v6: &ProxyWeightsV6,
    nkd_student: &NkdStudentModel,
    policy: ContextPolicy,
    cache: &mut RenderCache,
    progress: &mut dyn FnMut(usize, usize),
) -> CompactRunResult {
    run_simple_method_impl(
        method,
        sources,
        ctx,
        compact_space,
        compact_build_ms,
        budget_b,
        seed,
        mode,
        weights_v2,
        weights_v3,
        weights_v4,
        weights_v5,
        weights_v6,
        nkd_student,
        policy,
        cache,
        None,
        Some(progress),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_simple_method_impl(
    method: SimpleMethod,
    sources: &PreparedPairSources,
    ctx: &PairPlanningContext<'_>,
    compact_space: &BTreeMap<CanonicalKey, DecodedCandidate>,
    compact_build_ms: f64,
    budget_b: usize,
    seed: u64,
    mode: CompactFitnessMode,
    weights_v2: &ProxyWeightsV2,
    weights_v3: &ProxyWeightsV3,
    weights_v4: &ProxyWeightsV4,
    weights_v5: &ProxyWeightsV5,
    weights_v6: &ProxyWeightsV6,
    nkd_student: &NkdStudentModel,
    policy: ContextPolicy,
    cache: &mut RenderCache,
    compute_cap_ms: Option<f64>,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
) -> CompactRunResult {
    let t_start = Instant::now();
    let compute_cpu_start = crate::patchouli::resources::current_thread_cpu_time_seconds();
    let compute_cap_hit = || compute_cap_reached(compute_cpu_start, compute_cap_ms);
    let n = compact_space.len();
    let render_ms = Cell::new(0.0);

    let score_any = |plan: &CrossfadePlan| {
        score_plan_any_grid(
            plan,
            ctx.outgoing,
            ctx.incoming,
            ctx.effective_end,
            ctx.config.crossfade_duration,
        )
    };
    let eval_one = |plan: &CrossfadePlan,
                    genome: Option<TransitionGenome>,
                    ps: &PairScore,
                    cache: &mut RenderCache| {
        eval_plan_cached(
            plan,
            genome,
            ps,
            sources,
            policy,
            mode,
            weights_v2,
            weights_v3,
            weights_v4,
            weights_v5,
            weights_v6,
            nkd_student.objective_weights,
            cache,
            &render_ms,
        )
    };

    match method {
        SimpleMethod::TimeCrossfade => {
            let tp = Instant::now();
            let plan = build_time_based_plan(ctx.config, f64::from(ctx.outgoing.duration));
            let ps = score_any(&plan);
            let planning_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let best = eval_one(&plan, None, &ps, cache);
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: 1,
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best,
                compact_ga_stats: None,
            }
        }
        SimpleMethod::CurrentPlanner => {
            let tp = Instant::now();
            let plan = plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
            let ps = score_any(&plan);
            let planning_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let best = eval_one(&plan, None, &ps, cache);
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: 1,
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best,
                compact_ga_stats: None,
            }
        }
        SimpleMethod::FoliaSimple => {
            let tp = Instant::now();
            let (plan, _decision) = plan_folia_simple(ctx.config, ctx.outgoing, ctx.incoming);
            let ps = score_any(&plan);
            let planning_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let best = eval_one(&plan, None, &ps, cache);
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: 1,
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best,
                compact_ga_stats: None,
            }
        }
        SimpleMethod::FoliaHybrid => {
            let tp = Instant::now();
            let (plan, _decision) =
                plan_folia_splayer_hybrid(ctx.config, ctx.outgoing, ctx.incoming);
            let ps = score_any(&plan);
            let planning_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let best = eval_one(&plan, None, &ps, cache);
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: 1,
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best,
                compact_ga_stats: None,
            }
        }
        SimpleMethod::MeloXGrid => {
            let tp = Instant::now();
            let plan = plan_melox_grid(ctx.config, ctx.outgoing, ctx.incoming);
            let ps = score_any(&plan);
            let planning_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let best = eval_one(&plan, None, &ps, cache);
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: 1,
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best,
                compact_ga_stats: None,
            }
        }
        SimpleMethod::TwoStageTopK => {
            let tp = Instant::now();
            let mut ranked: Vec<&DecodedCandidate> = Vec::new();
            for candidate in compact_space.values() {
                if !ranked.is_empty() && compute_cap_hit() {
                    break;
                }
                ranked.push(candidate);
            }
            ranked.sort_by(|a, b| {
                cheap_surrogate_score(a, &[], mode)
                    .total_cmp(&cheap_surrogate_score(b, &[], mode))
                    .then_with(|| a.canonical_key.cmp(&b.canonical_key))
            });
            let planning_ms = compact_build_ms + tp.elapsed().as_secs_f64() * 1000.0;

            let mut seen = HashSet::new();
            let mut evals: Vec<CompactEval> = Vec::with_capacity(budget_b);

            let (folia_plan, _) = plan_folia_splayer_hybrid(ctx.config, ctx.outgoing, ctx.incoming);
            let curr_plan = plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
            for p in [folia_plan, curr_plan] {
                if evals.len() >= budget_b {
                    break;
                }
                if !evals.is_empty() && compute_cap_hit() {
                    break;
                }
                let k = canonicalize_plan(&p);
                if seen.insert(k) {
                    let ps = score_any(&p);
                    evals.push(eval_one(&p, None, &ps, cache));
                }
            }
            for cand in ranked {
                if evals.len() >= budget_b {
                    break;
                }
                if !evals.is_empty() && compute_cap_hit() {
                    break;
                }
                if seen.insert(cand.canonical_key.clone()) {
                    evals.push(eval_one(
                        &cand.plan,
                        Some(cand.genome),
                        &cand.pair_score,
                        cache,
                    ));
                }
            }
            evals.sort_by(cmp_compact);
            let unique_rendered = evals.len();
            let best = evals.into_iter().next().unwrap();
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered,
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best,
                compact_ga_stats: None,
            }
        }
        SimpleMethod::CompactRandom => {
            let mut rng = DeterministicRng::new(seed);
            let mut pool: Vec<&DecodedCandidate> = compact_space.values().collect();
            rng.shuffle(&mut pool);
            let mut evals: Vec<CompactEval> = Vec::with_capacity(budget_b);
            let total = pool.len().min(budget_b);
            for (index, cand) in pool.into_iter().take(budget_b).enumerate() {
                if !evals.is_empty() && compute_cap_hit() {
                    break;
                }
                evals.push(eval_one(
                    &cand.plan,
                    Some(cand.genome),
                    &cand.pair_score,
                    cache,
                ));
                if let Some(report_progress) = progress.as_deref_mut() {
                    report_progress(index + 1, total);
                }
            }
            if evals.is_empty() {
                let p = plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
                let ps = score_any(&p);
                evals.push(eval_one(&p, None, &ps, cache));
            }
            evals.sort_by(cmp_compact);
            let unique_rendered = evals.len();
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered,
                planning_ms: compact_build_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best: evals.into_iter().next().unwrap(),
                compact_ga_stats: None,
            }
        }
        SimpleMethod::CompactHillClimb => {
            let mut rng = DeterministicRng::new(seed);
            let mut seen = HashSet::new();
            let mut evals: Vec<CompactEval> = Vec::with_capacity(budget_b);

            let (folia_plan, _) = plan_folia_splayer_hybrid(ctx.config, ctx.outgoing, ctx.incoming);
            let fk = canonicalize_plan(&folia_plan);
            if seen.insert(fk) {
                let ps = score_any(&folia_plan);
                evals.push(eval_one(&folia_plan, None, &ps, cache));
            }

            while evals.len() < budget_b && !compute_cap_hit() {
                evals.sort_by(cmp_compact);
                let anchor_t = evals[0].plan.start_time;
                let anchor_d = evals[0].plan.duration;
                let next_cand = compact_space
                    .values()
                    .filter(|c| !seen.contains(&c.canonical_key))
                    .min_by(|a, b| {
                        let da = (a.plan.start_time - anchor_t).abs()
                            + (a.plan.duration - anchor_d).abs()
                            + rng.next_f64() * 2.0;
                        let db = (b.plan.start_time - anchor_t).abs()
                            + (b.plan.duration - anchor_d).abs()
                            + rng.next_f64() * 2.0;
                        da.total_cmp(&db)
                    });
                let Some(cand) = next_cand else {
                    break;
                };
                seen.insert(cand.canonical_key.clone());
                evals.push(eval_one(
                    &cand.plan,
                    Some(cand.genome),
                    &cand.pair_score,
                    cache,
                ));
            }
            evals.sort_by(cmp_compact);
            let unique_rendered = evals.len();
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered,
                planning_ms: compact_build_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best: evals.into_iter().next().unwrap(),
                compact_ga_stats: None,
            }
        }
        SimpleMethod::CompactGa | SimpleMethod::CompactGaStructured => {
            let structured_operator = method == SimpleMethod::CompactGaStructured;
            let ga_params = GaParams {
                population: (budget_b / 2).clamp(3, 8),
                tournament_k: 3,
                elite: 1,
                crossover_prob: 0.8,
                mutation_prob: 0.25,
                early_stop_gens: 3,
                max_generations: 6,
            };
            let mut rng = DeterministicRng::new(seed);
            let mut seen = HashSet::new();
            let mut pop: Vec<CompactEval> = Vec::with_capacity(ga_params.population);
            let mut proposal_stats = CompactGaProposalStats::default();
            let renderer_calls_before = cache.misses;
            let cache_hits_before = cache.hits;
            let operator_preparation_started = Instant::now();
            let feasible_by_recipe = structured_operator.then(|| group_by_recipe(compact_space));
            let operator_preparation_wall_ms =
                operator_preparation_started.elapsed().as_secs_f64() * 1000.0;

            let (folia_plan, _) = plan_folia_simple(ctx.config, ctx.outgoing, ctx.incoming);
            let curr_plan = plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
            for p in [folia_plan, curr_plan] {
                if pop.len() >= ga_params.population
                    || seen.len() >= budget_b
                    || (!pop.is_empty() && compute_cap_hit())
                {
                    break;
                }
                let k = canonicalize_plan(&p);
                if seen.insert(k) {
                    let ps = score_any(&p);
                    pop.push(eval_one(&p, None, &ps, cache));
                }
            }
            let mut pool: Vec<&DecodedCandidate> = compact_space.values().collect();
            rng.shuffle(&mut pool);
            for cand in pool {
                if pop.len() >= ga_params.population
                    || seen.len() >= budget_b
                    || (!pop.is_empty() && compute_cap_hit())
                {
                    break;
                }
                if seen.insert(cand.canonical_key.clone()) {
                    pop.push(eval_one(
                        &cand.plan,
                        Some(cand.genome),
                        &cand.pair_score,
                        cache,
                    ));
                }
            }
            pop.sort_by(cmp_compact);
            let mut all_evals = pop.clone();
            let operator_started = Instant::now();
            let render_ms_at_operator_start = render_ms.get();

            let mut stagnant = 0usize;
            let mut best_j = pop[0].j_proxy_v2;
            for _gen in 0..ga_params.max_generations {
                if seen.len() >= budget_b || stagnant >= ga_params.early_stop_gens {
                    break;
                }
                let mut next_pop = vec![pop[0].clone()];
                let mut new_in_gen = 0usize;
                let mut attempts = 0usize;
                while next_pop.len() < ga_params.population
                    && seen.len() < budget_b
                    && attempts < 40
                {
                    if compute_cap_hit() {
                        break;
                    }
                    attempts += 1;
                    proposal_stats.offspring_proposals += 1;
                    let pick_parent = |rng: &mut DeterministicRng| -> &CompactEval {
                        let mut b = &pop[rng.gen_range(pop.len())];
                        for _ in 1..ga_params.tournament_k.min(pop.len()) {
                            let c = &pop[rng.gen_range(pop.len())];
                            if cmp_compact(c, b) == Ordering::Less {
                                b = c;
                            }
                        }
                        b
                    };
                    let p1 = pick_parent(&mut rng);
                    let p2 = pick_parent(&mut rng);
                    let proposal = if structured_operator {
                        match (
                            genome_for_parent(p1, compact_space),
                            genome_for_parent(p2, compact_space),
                            feasible_by_recipe.as_ref(),
                        ) {
                            (Some(g1), Some(g2), Some(by_recipe)) => {
                                let crossed = if rng.next_f64() < ga_params.crossover_prob {
                                    grouped_crossover(g1, g2, &mut rng)
                                } else {
                                    g1
                                };
                                let child_genome = mutate_genome(
                                    crossed,
                                    ctx,
                                    by_recipe,
                                    ga_params.mutation_prob,
                                    &mut rng,
                                );
                                match decode_and_validate(child_genome, ctx) {
                                    Ok(decoded) => {
                                        proposal_stats.typed_genomes_valid += 1;
                                        if seen.contains(&decoded.canonical_key) {
                                            proposal_stats.duplicate_genome_proposals += 1;
                                        }
                                        let exact = compact_space
                                            .get(&decoded.canonical_key)
                                            .filter(|c| !seen.contains(&c.canonical_key));
                                        let selected = exact.or_else(|| {
                                            project_genome_to_unseen(
                                                child_genome,
                                                compact_space,
                                                &seen,
                                            )
                                        });
                                        if selected.is_some_and(|c| {
                                            c.canonical_key != decoded.canonical_key
                                        }) {
                                            proposal_stats.projected_to_compact_space += 1;
                                        }
                                        selected
                                    }
                                    Err(_) => {
                                        proposal_stats.typed_genomes_rejected += 1;
                                        None
                                    }
                                }
                            }
                            _ => None,
                        }
                    } else {
                        let target_start = if rng.next_f64() < ga_params.crossover_prob {
                            0.5 * (p1.plan.start_time + p2.plan.start_time)
                        } else {
                            p1.plan.start_time
                        } + (rng.next_f64() - 0.5) * 4.0;
                        let target_dur = if rng.next_f64() < ga_params.crossover_prob {
                            0.5 * (p1.plan.duration + p2.plan.duration)
                        } else {
                            p1.plan.duration
                        } + (rng.next_f64() - 0.5) * 3.0;
                        let prefer_sync = p1.plan.beat_synced || p2.plan.beat_synced;

                        compact_space
                            .values()
                            .filter(|c| !seen.contains(&c.canonical_key))
                            .min_by(|a, b| {
                                let dist = |c: &DecodedCandidate| {
                                    (c.plan.start_time - target_start).abs()
                                        + (c.plan.duration - target_dur).abs() * 0.8
                                        + if c.plan.beat_synced == prefer_sync {
                                            0.0
                                        } else {
                                            2.5
                                        }
                                        + c.pair_score.total * 4.0
                                };
                                dist(a).total_cmp(&dist(b))
                            })
                    };
                    if compute_cap_hit() {
                        break;
                    }
                    let child = proposal;
                    let Some(cand) = child else {
                        if structured_operator
                            && compact_space
                                .values()
                                .any(|candidate| !seen.contains(&candidate.canonical_key))
                        {
                            continue;
                        }
                        break;
                    };
                    seen.insert(cand.canonical_key.clone());
                    let ev = eval_one(&cand.plan, Some(cand.genome), &cand.pair_score, cache);
                    new_in_gen += 1;
                    proposal_stats.offspring_evaluated += 1;
                    all_evals.push(ev.clone());
                    next_pop.push(ev);
                }
                next_pop.sort_by(cmp_compact);
                if next_pop[0].j_proxy_v2 + 1e-6 < best_j {
                    best_j = next_pop[0].j_proxy_v2;
                    stagnant = 0;
                } else {
                    stagnant += 1;
                }
                pop = next_pop;
                if new_in_gen == 0 {
                    break;
                }
            }

            all_evals.sort_by(cmp_compact);
            proposal_stats.rendered_safety_passes = all_evals
                .iter()
                .filter(|evaluation| evaluation.metrics.safety_passed)
                .count();
            proposal_stats.rendered_safety_failures =
                all_evals.len() - proposal_stats.rendered_safety_passes;
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: seen.len(),
                planning_ms: compact_build_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best: all_evals.into_iter().next().unwrap(),
                compact_ga_stats: Some(CompactGaProposalStats {
                    search_non_render_wall_ms: (t_start.elapsed().as_secs_f64() * 1000.0
                        - render_ms.get())
                    .max(0.0),
                    initialization_non_render_wall_ms: (operator_started
                        .duration_since(t_start)
                        .as_secs_f64()
                        * 1000.0
                        - render_ms_at_operator_start
                        - operator_preparation_wall_ms)
                        .max(0.0),
                    operator_wall_ms: operator_preparation_wall_ms
                        + (operator_started.elapsed().as_secs_f64() * 1000.0
                            - (render_ms.get() - render_ms_at_operator_start))
                            .max(0.0),
                    renderer_wall_ms: render_ms.get(),
                    actual_renderer_calls: cache.misses - renderer_calls_before,
                    cache_hits: cache.hits - cache_hits_before,
                    compute_cap_hit: compute_cap_hit(),
                    ..proposal_stats
                }),
            }
        }
        SimpleMethod::SurrogateHybridEa => {
            // Surrogate-Assisted Memetic Hybrid Evolutionary Algorithm (Paper Core Method):
            // Phase 1: Rule-Prior Warm Start (`FoliaHybrid`, `FoliaSimple`, `CurrentPlanner`) +
            //          diverse surrogate-screened structural seeds across recipes.
            // Phase 2: Multi-Fidelity Surrogate Evolution: generate M=16 virtual offspring per gen
            //          via tournament selection + crossover/mutation, screen with cheap Level-1
            //          surrogate (~1 us), and render ONLY the Top-2 offspring via real DSP mixer!
            // Phase 3: Memetic Local Refinement: reserve last 2 renders for 1-step structural
            //          neighbors of the best rendered solution!
            let mut rng = DeterministicRng::new(seed);
            let mut seen = HashSet::new();
            let mut archive: Vec<CompactEval> = Vec::with_capacity(budget_b);

            // Phase 1: Single strongest rule prior (`FoliaHybrid`) + unbiased stratified
            // cross-recipe sampling (avoids truncating by static PairScore which has near-zero
            // correlation on real audio, while giving the online KNN surrogate full recipe coverage).
            let (fh_plan, _) = plan_folia_splayer_hybrid(ctx.config, ctx.outgoing, ctx.incoming);
            let fk = canonicalize_plan(&fh_plan);
            if seen.len() < budget_b && (seen.is_empty() || !compute_cap_hit()) && seen.insert(fk) {
                let ps = score_any(&fh_plan);
                archive.push(eval_one(&fh_plan, None, &ps, cache));
            }

            let all_cands: Vec<&DecodedCandidate> = compact_space.values().collect();
            let memetic_reserve = if budget_b >= 8 { 2 } else { 1 };
            let init_target = ((budget_b.saturating_sub(memetic_reserve)) / 2).clamp(2, 5);
            if seen.len() < init_target && seen.len() < budget_b {
                let mut by_recipe: BTreeMap<RecipeKind, Vec<&DecodedCandidate>> = BTreeMap::new();
                for &c in &all_cands {
                    if !seen.contains(&c.canonical_key) {
                        by_recipe.entry(c.genome.recipe()).or_default().push(c);
                    }
                }
                let recipe_keys: Vec<RecipeKind> = by_recipe.keys().copied().collect();
                let mut round = 0usize;
                while seen.len() < init_target
                    && seen.len() < budget_b
                    && round < 4
                    && !compute_cap_hit()
                {
                    let mut added = false;
                    for rk in &recipe_keys {
                        if seen.len() >= init_target || seen.len() >= budget_b || compute_cap_hit()
                        {
                            break;
                        }
                        let pool: Vec<&DecodedCandidate> = by_recipe[rk]
                            .iter()
                            .copied()
                            .filter(|c| !seen.contains(&c.canonical_key))
                            .collect();
                        if pool.is_empty() {
                            continue;
                        }
                        let cand = pool[rng.gen_range(pool.len())];
                        if seen.insert(cand.canonical_key.clone()) {
                            archive.push(eval_one(
                                &cand.plan,
                                Some(cand.genome),
                                &cand.pair_score,
                                cache,
                            ));
                            added = true;
                        }
                    }
                    if !added {
                        break;
                    }
                    round += 1;
                }
            }

            // Phase 2: Online KNN-LCB Surrogate-Assisted Evolution with annealed exploration.
            // Screens M=16 virtual offspring via fast subsampled matching + online KNN-LCB,
            // rendering ONLY the top 2 per generation (1 exploitation + 1 annealed-LCB).
            let evo_limit = budget_b.saturating_sub(memetic_reserve);
            while seen.len() < evo_limit && !compute_cap_hit() {
                archive.sort_by(cmp_compact);
                let progress = (seen.len() as f64 / evo_limit.max(1) as f64).clamp(0.0, 1.0);
                let annealed_kappa = 0.30 * (1.0 - progress);

                // Subsample up to 256 unseen candidates once per generation for O(1) fast screening.
                let mut sub: Vec<&DecodedCandidate> = all_cands
                    .iter()
                    .copied()
                    .filter(|c| !seen.contains(&c.canonical_key))
                    .collect();
                if sub.is_empty() {
                    break;
                }
                if sub.len() > 256 {
                    rng.shuffle(&mut sub);
                    sub.truncate(256);
                }

                let mut virtual_pool: Vec<&DecodedCandidate> = Vec::with_capacity(16);
                let mut pool_keys: HashSet<&CanonicalKey> = HashSet::new();

                for _ in 0..16 {
                    let pick = |rng: &mut DeterministicRng| -> &CompactEval {
                        let mut b = &archive[rng.gen_range(archive.len())];
                        for _ in 1..3.min(archive.len()) {
                            let c = &archive[rng.gen_range(archive.len())];
                            if cmp_compact(c, b) == Ordering::Less {
                                b = c;
                            }
                        }
                        b
                    };
                    let p1 = pick(&mut rng);
                    let p2 = pick(&mut rng);
                    let t_start_target = if rng.next_f64() < 0.8 {
                        0.5 * (p1.plan.start_time + p2.plan.start_time)
                    } else {
                        p1.plan.start_time
                    } + (rng.next_f64() - 0.5) * 5.0;
                    let t_dur_target = if rng.next_f64() < 0.8 {
                        0.5 * (p1.plan.duration + p2.plan.duration)
                    } else {
                        p1.plan.duration
                    } + (rng.next_f64() - 0.5) * 3.5;
                    let target_sync = if rng.next_f64() < 0.80 {
                        p1.plan.beat_synced
                    } else {
                        p2.plan.beat_synced
                    };

                    if let Some(&cand) = sub
                        .iter()
                        .filter(|c| !pool_keys.contains(&c.canonical_key))
                        .min_by(|a, b| {
                            let d = |c: &DecodedCandidate| {
                                (c.plan.start_time - t_start_target).abs() * 0.6
                                    + (c.plan.duration - t_dur_target).abs() * 0.7
                                    + if c.plan.beat_synced == target_sync {
                                        0.0
                                    } else {
                                        2.0
                                    }
                                    + c.pair_score.total * 0.8
                            };
                            d(a).total_cmp(&d(b))
                        })
                    {
                        pool_keys.insert(&cand.canonical_key);
                        virtual_pool.push(cand);
                    }
                }

                if virtual_pool.is_empty() {
                    break;
                }
                let mut rendered_any = false;
                for kappa in [0.0_f64, annealed_kappa] {
                    if seen.len() >= evo_limit || compute_cap_hit() {
                        break;
                    }
                    let next_pick = virtual_pool
                        .iter()
                        .copied()
                        .filter(|c| !seen.contains(&c.canonical_key))
                        .min_by(|a, b| {
                            online_lcb_score(a, &archive, kappa)
                                .total_cmp(&online_lcb_score(b, &archive, kappa))
                                .then_with(|| a.canonical_key.cmp(&b.canonical_key))
                        });
                    if let Some(cand) = next_pick {
                        seen.insert(cand.canonical_key.clone());
                        archive.push(eval_one(
                            &cand.plan,
                            Some(cand.genome),
                            &cand.pair_score,
                            cache,
                        ));
                        rendered_any = true;
                    }
                }
                if !rendered_any {
                    break;
                }
            }

            // Phase 3: Memetic Local Refinement around the global best rendered candidate using
            // the online KNN surrogate (pure exploitation, kappa = 0.0).
            while seen.len() < budget_b && !compute_cap_hit() {
                archive.sort_by(cmp_compact);
                let best_plan = &archive[0].plan;
                let mut local_neighbors: Vec<&DecodedCandidate> = all_cands
                    .iter()
                    .copied()
                    .filter(|c| {
                        !seen.contains(&c.canonical_key)
                            && (c.plan.start_time - best_plan.start_time).abs() <= 4.0
                            && (c.plan.duration - best_plan.duration).abs() <= 4.0
                    })
                    .collect();
                if local_neighbors.is_empty() {
                    local_neighbors = all_cands
                        .iter()
                        .copied()
                        .filter(|c| !seen.contains(&c.canonical_key))
                        .collect();
                }
                if local_neighbors.is_empty() {
                    break;
                }
                local_neighbors.sort_by(|a, b| {
                    online_lcb_score(a, &archive, 0.0)
                        .total_cmp(&online_lcb_score(b, &archive, 0.0))
                        .then_with(|| a.canonical_key.cmp(&b.canonical_key))
                });
                let pick = local_neighbors[0];
                seen.insert(pick.canonical_key.clone());
                archive.push(eval_one(
                    &pick.plan,
                    Some(pick.genome),
                    &pick.pair_score,
                    cache,
                ));
            }

            archive.sort_by(cmp_compact);
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: seen.len(),
                planning_ms: compact_build_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best: archive.into_iter().next().unwrap(),
                compact_ga_stats: None,
            }
        }
        SimpleMethod::UuzNkdHeo => {
            // UUZ §2.5 & §3 Full Architecture (0 MB neural runtime):
            // Stage 1 (Feature-Domain, 0 PCM renders): Score the entire compact musical space
            //   via the non-neural distilled Student (`NkdStudentModel`, ~2 us/candidate).
            // Stage 2 (Signal-Domain Top-K + Online Residual Correction):
            //   - Budgeted anchors: CurrentPlanner (v7 only), then FoliaHybrid,
            //   - Render diverse high-potential Student-selected candidates across recipes/cues,
            //   - Fuse offline NKD Student (55%) + online KNN render archive (45%) for remaining
            //     renders + 1-2 memetic local refinements around the verified best render.
            let tp = Instant::now();
            let mut scored: Vec<(&DecodedCandidate, f64)> = Vec::new();
            for candidate in compact_space.values() {
                if !scored.is_empty() && compute_cap_hit() {
                    break;
                }
                let score = if mode == CompactFitnessMode::UuzV7 {
                    nkd_student.predict(&extract_v7_features(
                        &candidate.plan,
                        &candidate.pair_score,
                        ctx.outgoing,
                        ctx.incoming,
                        ctx.effective_end,
                    ))
                } else {
                    nkd_student.predict(&extract_virtual_features(
                        &candidate.plan,
                        &candidate.pair_score,
                        ctx.outgoing,
                        ctx.incoming,
                        ctx.effective_end,
                    ))
                };
                scored.push((candidate, score));
            }
            scored.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.0.canonical_key.cmp(&b.0.canonical_key))
            });
            let planning_ms = compact_build_ms + tp.elapsed().as_secs_f64() * 1000.0;

            let mut rng = DeterministicRng::new(seed ^ 0x0000_555A);
            let mut seen = HashSet::new();
            let mut archive: Vec<CompactEval> = Vec::with_capacity(budget_b);

            // In v7 the current planner competes under the same objective and budget.
            // It can win even if its exact plan falls outside the compact space.
            if mode == CompactFitnessMode::UuzV7 {
                let prior = plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
                seen.insert(canonicalize_plan(&prior));
                archive.push(eval_one(&prior, None, &score_any(&prior), cache));
            }
            let (fh_plan, _) = plan_folia_splayer_hybrid(ctx.config, ctx.outgoing, ctx.incoming);
            let fk = canonicalize_plan(&fh_plan);
            if seen.len() < budget_b
                && (archive.is_empty() || !compute_cap_hit())
                && seen.insert(fk)
            {
                let ps = score_any(&fh_plan);
                archive.push(eval_one(&fh_plan, None, &ps, cache));
            }

            // 2. Diverse Feature-Domain Student Top-K selection for first half of budget.
            let memetic_reserve = if budget_b >= 8 { 2 } else { 1 };
            let phase1_target = ((budget_b.saturating_sub(memetic_reserve)) * 2 / 3)
                .max(2)
                .min(budget_b);
            for &(cand, _) in &scored {
                if !archive.is_empty() && compute_cap_hit() {
                    break;
                }
                if seen.len() >= phase1_target || seen.len() >= budget_b {
                    break;
                }
                if seen.contains(&cand.canonical_key) {
                    continue;
                }
                // Enforce structural diversity (distinct cue/duration neighborhood) among Student picks.
                let fc = plan_feature_vec(&cand.plan);
                let too_close = archive
                    .iter()
                    .any(|e| feat_dist(&fc, &plan_feature_vec(&e.plan)) < 0.35);
                if too_close {
                    continue;
                }
                seen.insert(cand.canonical_key.clone());
                archive.push(eval_one(
                    &cand.plan,
                    Some(cand.genome),
                    &cand.pair_score,
                    cache,
                ));
            }

            // 3. Hybrid Online-Residual + NKD Student Evolution over top-192 Student shortlist.
            let evo_limit = budget_b.saturating_sub(memetic_reserve);
            let shortlist_len = scored.len().min(192);
            while seen.len() < evo_limit && !compute_cap_hit() {
                archive.sort_by(cmp_compact);
                let progress = (seen.len() as f64 / evo_limit.max(1) as f64).clamp(0.0, 1.0);
                let kappa = 0.25 * (1.0 - progress);
                // Small stochastic jitter in shortlist window gives controlled multi-seed diversity
                // while keeping all picks strictly inside the high-value NKD manifold.
                let pick = scored[..shortlist_len]
                    .iter()
                    .filter(|(c, _)| !seen.contains(&c.canonical_key))
                    .map(|&(c, nkd_p)| {
                        let (mu, sigma) = online_knn_predict(&c.plan, &archive);
                        let sc =
                            0.55 * nkd_p + 0.45 * (mu - kappa * sigma) + rng.next_f64() * 0.004;
                        (c, sc)
                    })
                    .min_by(|a, b| {
                        a.1.total_cmp(&b.1)
                            .then_with(|| a.0.canonical_key.cmp(&b.0.canonical_key))
                    })
                    .map(|(c, _)| c);
                let Some(cand) = pick else {
                    break;
                };
                seen.insert(cand.canonical_key.clone());
                archive.push(eval_one(
                    &cand.plan,
                    Some(cand.genome),
                    &cand.pair_score,
                    cache,
                ));
            }

            // 4. Memetic Local Refinement around the verified Signal-Domain best render.
            while seen.len() < budget_b && !compute_cap_hit() {
                archive.sort_by(cmp_compact);
                let best_plan = &archive[0].plan;
                let pick = scored
                    .iter()
                    .filter(|(c, _)| {
                        !seen.contains(&c.canonical_key)
                            && (c.plan.start_time - best_plan.start_time).abs() <= 4.0
                            && (c.plan.duration - best_plan.duration).abs() <= 4.0
                    })
                    .min_by(|a, b| {
                        let s = |(c, nkd_p): &(&DecodedCandidate, f64)| {
                            let (mu, _) = online_knn_predict(&c.plan, &archive);
                            0.50 * nkd_p + 0.50 * mu
                        };
                        s(a).total_cmp(&s(b))
                            .then_with(|| a.0.canonical_key.cmp(&b.0.canonical_key))
                    })
                    .or_else(|| {
                        scored
                            .iter()
                            .find(|(c, _)| !seen.contains(&c.canonical_key))
                    });
                let Some(&(cand, _)) = pick else {
                    break;
                };
                seen.insert(cand.canonical_key.clone());
                archive.push(eval_one(
                    &cand.plan,
                    Some(cand.genome),
                    &cand.pair_score,
                    cache,
                ));
            }

            archive.sort_by(cmp_compact);
            let selected_index = if mode == CompactFitnessMode::UuzV7 {
                select_v7_archive_index(&archive)
            } else {
                0
            };
            CompactRunResult {
                pair_id: sources.pair_id.clone(),
                stratum: sources.stratum.clone(),
                method,
                seed,
                compact_space_n: n,
                unique_rendered: seen.len(),
                planning_ms,
                total_wall_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                best: archive.swap_remove(selected_index),
                compact_ga_stats: None,
            }
        }
    }
}

#[cfg(test)]
mod v7_selection_tests {
    use super::v7_sync_candidate_is_eligible;

    #[test]
    fn near_optimal_safe_beat_plan_with_early_entry_is_eligible() {
        assert!(v7_sync_candidate_is_eligible(0.141, 0.162, true, true, 3.1));
    }

    #[test]
    fn sync_selection_rejects_late_unsafe_and_over_margin_plans() {
        assert!(!v7_sync_candidate_is_eligible(
            0.141, 0.162, true, true, 13.2
        ));
        assert!(!v7_sync_candidate_is_eligible(
            0.141, 0.162, false, true, 3.1
        ));
        assert!(!v7_sync_candidate_is_eligible(
            0.141, 0.167, true, true, 3.1
        ));
        assert!(!v7_sync_candidate_is_eligible(
            0.141, 0.141, true, false, 3.1
        ));
    }
}

#[cfg(test)]
mod compact_ga_operator_tests {
    use super::genome_distance;
    use crate::yukari::genome::{
        BeatMixBars, HandoffSlot, IncomingCueId, OutgoingCueId, TempoChoice, TransitionGenome,
    };

    #[test]
    fn typed_projection_treats_bar_count_and_handoff_as_one_block() {
        let genome_a = TransitionGenome::BeatMix {
            exit_cue: OutgoingCueId(1),
            entry_cue: IncomingCueId(2),
            bars: BeatMixBars::Bars4,
            handoff: HandoffSlot::BarLine(2),
            tempo: TempoChoice::Original,
        };
        let genome_b = TransitionGenome::BeatMix {
            exit_cue: OutgoingCueId(1),
            entry_cue: IncomingCueId(2),
            bars: BeatMixBars::Bars8,
            handoff: HandoffSlot::BarLine(7),
            tempo: TempoChoice::Original,
        };

        assert_eq!(genome_distance(genome_a, genome_b), 1);
    }

    #[test]
    fn typed_projection_keeps_recipe_changes_outside_same_recipe_neighborhoods() {
        let beatmix = TransitionGenome::BeatMix {
            exit_cue: OutgoingCueId(1),
            entry_cue: IncomingCueId(2),
            bars: BeatMixBars::Bars4,
            handoff: HandoffSlot::BarLine(2),
            tempo: TempoChoice::Original,
        };
        let blend = TransitionGenome::Blend {
            exit_cue: OutgoingCueId(1),
            entry_cue: IncomingCueId(2),
            duration: crate::yukari::genome::BlendDuration::FixedSeconds(6),
            bass_swap: crate::yukari::genome::BassSwapChoice::Middle,
        };

        assert!(genome_distance(beatmix, blend) > 50);
    }
}
