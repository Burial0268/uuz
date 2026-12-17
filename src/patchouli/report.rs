//! Stage 0 / Stage 1 / Stage 2 experiment runner, JSONL reproducibility logs,
//! latency profiler, and blinded pairwise listening package generator.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::cache::RenderCache;
use crate::alice::compact::{
    CompactFitnessMode, CompactRunResult, SimpleMethod, build_compact_space, run_simple_method,
    run_simple_method_with_compute_cap, run_simple_method_with_progress,
};
use crate::alice::fitness::{
    FITNESS_V2_VERSION, FITNESS_V3_VERSION, FITNESS_V4_VERSION, FITNESS_V5_VERSION,
    FITNESS_V6_VERSION, FITNESS_V7_VERSION, FITNESS_VERSION, ProxyWeights, ProxyWeightsV2,
    ProxyWeightsV3, ProxyWeightsV4, ProxyWeightsV5, ProxyWeightsV6, evaluate_proxy_fitness,
};
use crate::alice::nkd::NkdStudentModel;
use crate::alice::search::{
    DeterministicRng, GaParams, SearchMethod, SearchRunReport, run_search_method,
};
use crate::reimu::renderer::{
    ANALYSIS_VERSION, ContextPolicy, METRICS_VERSION, PreparedPairSources, RENDERER_VERSION,
    RenderMetrics, RenderStatus, render_candidate, write_wav_16bit,
};
use crate::reimu::types::AutoMixConfig;
use crate::yukari::genome::{
    CanonicalKey, DecodedCandidate, PairPlanningContext, SearchSpaceCensus, enumerate_search_space,
};
use crate::yukari::plan::{
    CrossfadePlan, PlannerSnapshot, build_time_based_plan, plan_for_pair_with_diagnostics,
    score_plan_any_grid,
};

// ─── Stage 0 & Stage 1 Reports ───────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairStage0Report {
    pub pair_id: String,
    pub stratum: String,
    pub source_a_hash: String,
    pub source_b_hash: String,
    pub a_native_format: (u32, usize),
    pub b_native_format: (u32, usize),
    pub a_bpm_tail: Option<(f32, f32, usize, Option<u8>)>,
    pub b_bpm_head: Option<(f32, f32, usize, Option<u8>)>,
    pub planner_snapshot: PlannerSnapshot,
    pub planner_render_metrics: RenderMetrics,
    pub planner_render_status: RenderStatus,
    pub planner_j_proxy: f64,
    pub time_crossfade_j_proxy: f64,
    pub census: SearchSpaceCensus,
    pub best_pair_score_in_space: Option<f64>,
    pub planner_pair_score: Option<f64>,
    pub decode_space_ms: f64,
    pub single_render_ms: f64,
    pub estimated_exhaustive_render_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage0Summary {
    pub analysis_version: String,
    pub renderer_version: String,
    pub metrics_version: String,
    pub fitness_version: String,
    pub budget_b: usize,
    pub pairs: Vec<PairStage0Report>,
    pub pairs_enumerable_within_budget: usize,
    pub pairs_exceeding_budget: usize,
    pub all_cover_current_planner: bool,
    pub all_cover_time_crossfade: bool,
}

pub fn run_stage0_and_stage1(
    pairs: &[PreparedPairSources],
    config: &AutoMixConfig,
    weights: &ProxyWeights,
    budget_b: usize,
    out_dir: Option<&Path>,
) -> Result<(Stage0Summary, Vec<BTreeMap<CanonicalKey, DecodedCandidate>>)> {
    let mut reports = Vec::with_capacity(pairs.len());
    let mut feasible_maps = Vec::with_capacity(pairs.len());
    let policy = ContextPolicy {
        keep_pcm: false,
        render_isolated_decks: true,
        ..ContextPolicy::default()
    };

    for pair in pairs {
        let snap = plan_for_pair_with_diagnostics(config, &pair.analysis_a, &pair.analysis_b);
        let ctx = PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);

        let t0 = Instant::now();
        let (census, feasible_map) = enumerate_search_space(&ctx);
        let decode_space_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let rendered = render_candidate(pair, &snap.plan, pair.format, policy);
        let single_render_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let planner_ps = snap.pair_score.unwrap_or_else(|| {
            score_plan_any_grid(
                &snap.plan,
                &pair.analysis_a,
                &pair.analysis_b,
                ctx.effective_end,
                config.crossfade_duration,
            )
        });
        let planner_j = evaluate_proxy_fitness(
            &rendered.plan_snapshot,
            &planner_ps,
            &rendered.metrics,
            &rendered.status,
            weights,
        )
        .j_proxy;

        let time_plan = build_time_based_plan(config, f64::from(pair.analysis_a.duration));
        let time_rendered = render_candidate(pair, &time_plan, pair.format, policy);
        let time_ps = score_plan_any_grid(
            &time_plan,
            &pair.analysis_a,
            &pair.analysis_b,
            ctx.effective_end,
            config.crossfade_duration,
        );
        let time_j = evaluate_proxy_fitness(
            &time_rendered.plan_snapshot,
            &time_ps,
            &time_rendered.metrics,
            &time_rendered.status,
            weights,
        )
        .j_proxy;

        let best_pair_score_in_space = feasible_map
            .values()
            .map(|c| c.pair_score.total)
            .fold(None, |acc: Option<f64>, v| {
                Some(acc.map_or(v, |prev| prev.min(v)))
            });

        let a_bpm_tail = pair
            .analysis_a
            .bpm
            .as_ref()
            .and_then(|b| b.tail.as_ref())
            .map(|r| (60.0 / r.period, r.stability, r.beats.len(), r.downbeat));
        let b_bpm_head = pair
            .analysis_b
            .bpm
            .as_ref()
            .and_then(|b| b.head.as_ref())
            .map(|r| (60.0 / r.period, r.stability, r.beats.len(), r.downbeat));

        let est_exhaustive_secs =
            (census.unique_canonical_phenotypes as f64 * single_render_ms) / 1000.0;

        reports.push(PairStage0Report {
            pair_id: pair.pair_id.clone(),
            stratum: pair.stratum.clone(),
            source_a_hash: pair.source_a_hash.clone(),
            source_b_hash: pair.source_b_hash.clone(),
            a_native_format: (pair.a_native_rate, pair.a_native_channels),
            b_native_format: (pair.b_native_rate, pair.b_native_channels),
            a_bpm_tail,
            b_bpm_head,
            planner_snapshot: snap,
            planner_render_metrics: rendered.metrics,
            planner_render_status: rendered.status,
            planner_j_proxy: planner_j,
            time_crossfade_j_proxy: time_j,
            census,
            best_pair_score_in_space,
            planner_pair_score: Some(planner_ps.total),
            decode_space_ms,
            single_render_ms,
            estimated_exhaustive_render_secs: est_exhaustive_secs,
        });
        feasible_maps.push(feasible_map);
    }

    let pairs_enumerable_within_budget = reports
        .iter()
        .filter(|r| r.census.unique_canonical_phenotypes <= budget_b)
        .count();
    let pairs_exceeding_budget = reports.len() - pairs_enumerable_within_budget;
    let all_cover_current_planner = reports.iter().all(|r| r.census.covers_current_planner);
    let all_cover_time_crossfade = reports.iter().all(|r| r.census.covers_time_crossfade);

    let summary = Stage0Summary {
        analysis_version: ANALYSIS_VERSION.to_string(),
        renderer_version: RENDERER_VERSION.to_string(),
        metrics_version: METRICS_VERSION.to_string(),
        fitness_version: FITNESS_VERSION.to_string(),
        budget_b,
        pairs: reports,
        pairs_enumerable_within_budget,
        pairs_exceeding_budget,
        all_cover_current_planner,
        all_cover_time_crossfade,
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        fs::write(
            dir.join("stage0_stage1_report.json"),
            serde_json::to_string_pretty(&summary)?,
        )?;
    }

    Ok((summary, feasible_maps))
}

// ─── Stage 2 Multi-Seed Fair Benchmark ───────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MethodAggregate {
    pub method: SearchMethod,
    pub runs: usize,
    pub mean_j_proxy: f64,
    pub std_j_proxy: f64,
    pub median_j_proxy: f64,
    pub best_j_proxy: f64,
    pub worst_j_proxy: f64,
    pub mean_unique_renders: f64,
    pub mean_wall_ms: f64,
    pub mean_cache_hit_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairStage2Summary {
    pub pair_id: String,
    pub stratum: String,
    pub feasible_unique_n: usize,
    pub budget_b: usize,
    pub exhaustive_ran: bool,
    pub methods: Vec<MethodAggregate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2BenchmarkReport {
    pub budget_b: usize,
    pub seeds: Vec<u64>,
    pub ga_params: GaParams,
    pub proxy_weights: ProxyWeights,
    pub total_cache_entries: usize,
    pub overall_cache_hit_rate: f64,
    pub pair_summaries: Vec<PairStage2Summary>,
    pub overall_by_method: Vec<MethodAggregate>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_stage2_benchmark(
    pairs: &[PreparedPairSources],
    feasible_maps: &[BTreeMap<CanonicalKey, DecodedCandidate>],
    config: &AutoMixConfig,
    weights: &ProxyWeights,
    ga_params: &GaParams,
    budget_b: usize,
    seeds: &[u64],
    out_dir: Option<&Path>,
    export_blind_package: bool,
) -> Result<(Stage2BenchmarkReport, Vec<SearchRunReport>)> {
    let policy = ContextPolicy {
        keep_pcm: false,
        render_isolated_decks: true,
        ..ContextPolicy::default()
    };

    // Each pair runs on its own worker, and every method/seed gets a fresh cache so render
    // budgets cannot depend on method order or reuse work from a different search run.
    let per_pair_results: Vec<(PairStage2Summary, Vec<SearchRunReport>, usize, usize, usize)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = pairs
                .iter()
                .zip(feasible_maps)
                .map(|(pair, feasible_map)| {
                    scope.spawn(move || {
                        let ctx =
                            PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);
                        let n = feasible_map.len();
                        let mut pair_runs: Vec<SearchRunReport> = Vec::new();
                        let mut pair_cache_entries = 0usize;
                        let mut pair_cache_hits = 0usize;
                        let mut pair_cache_misses = 0usize;

                        for det_method in
                            [SearchMethod::CurrentPlanner, SearchMethod::TimeCrossfade]
                        {
                            let mut cache = RenderCache::default();
                            let r = run_search_method(
                                det_method,
                                pair,
                                &ctx,
                                feasible_map,
                                budget_b,
                                seeds[0],
                                ga_params,
                                weights,
                                policy,
                                &mut cache,
                            );
                            pair_cache_entries += cache.len();
                            pair_cache_hits += cache.hits;
                            pair_cache_misses += cache.misses;
                            pair_runs.push(r);
                        }

                        let exhaustive_ran = n <= budget_b;
                        if exhaustive_ran {
                            let mut cache = RenderCache::default();
                            let r = run_search_method(
                                SearchMethod::Exhaustive,
                                pair,
                                &ctx,
                                feasible_map,
                                budget_b,
                                seeds[0],
                                ga_params,
                                weights,
                                policy,
                                &mut cache,
                            );
                            pair_cache_entries += cache.len();
                            pair_cache_hits += cache.hits;
                            pair_cache_misses += cache.misses;
                            pair_runs.push(r);
                        }

                        for &method in &[
                            SearchMethod::UniformRandom,
                            SearchMethod::LocalHillClimb,
                            SearchMethod::GaUnseeded,
                            SearchMethod::GaSeeded,
                        ] {
                            for &seed in seeds {
                                let mut cache = RenderCache::default();
                                let r = run_search_method(
                                    method,
                                    pair,
                                    &ctx,
                                    feasible_map,
                                    budget_b,
                                    seed,
                                    ga_params,
                                    weights,
                                    policy,
                                    &mut cache,
                                );
                                pair_cache_entries += cache.len();
                                pair_cache_hits += cache.hits;
                                pair_cache_misses += cache.misses;
                                pair_runs.push(r);
                            }
                        }

                        let methods = aggregate_by_method(&pair_runs);
                        let summary = PairStage2Summary {
                            pair_id: pair.pair_id.clone(),
                            stratum: pair.stratum.clone(),
                            feasible_unique_n: n,
                            budget_b,
                            exhaustive_ran,
                            methods,
                        };
                        (
                            summary,
                            pair_runs,
                            pair_cache_entries,
                            pair_cache_hits,
                            pair_cache_misses,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("pair worker panicked"))
                .collect()
        });

    let mut all_runs: Vec<SearchRunReport> = Vec::new();
    let mut pair_summaries: Vec<PairStage2Summary> = Vec::new();
    let mut total_cache_entries = 0usize;
    let mut total_cache_hits = 0usize;
    let mut total_cache_misses = 0usize;
    for (summary, runs, entries, hits, misses) in per_pair_results {
        pair_summaries.push(summary);
        all_runs.extend(runs);
        total_cache_entries += entries;
        total_cache_hits += hits;
        total_cache_misses += misses;
    }

    let overall_cache_hit_rate = if total_cache_hits + total_cache_misses == 0 {
        0.0
    } else {
        total_cache_hits as f64 / (total_cache_hits + total_cache_misses) as f64
    };
    let overall_by_method = aggregate_by_method(&all_runs);
    let report = Stage2BenchmarkReport {
        budget_b,
        seeds: seeds.to_vec(),
        ga_params: ga_params.clone(),
        proxy_weights: *weights,
        total_cache_entries,
        overall_cache_hit_rate,
        pair_summaries,
        overall_by_method,
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        fs::write(
            dir.join("stage2_summary.json"),
            serde_json::to_string_pretty(&report)?,
        )?;
        // Machine-readable JSONL of every run for reproducibility analysis.
        let jsonl_file = File::create(dir.join("stage2_runs.jsonl"))?;
        let mut writer = BufWriter::new(jsonl_file);
        for run in &all_runs {
            serde_json::to_writer(&mut writer, run)?;
            writeln!(writer)?;
        }
        writer.flush()?;

        if export_blind_package {
            generate_blind_listening_package(
                pairs,
                &all_runs,
                &dir.join("blind_package"),
                seeds.first().copied().unwrap_or(42),
            )?;
        }
    }

    Ok((report, all_runs))
}

fn aggregate_by_method(runs: &[SearchRunReport]) -> Vec<MethodAggregate> {
    let order = [
        SearchMethod::TimeCrossfade,
        SearchMethod::CurrentPlanner,
        SearchMethod::Exhaustive,
        SearchMethod::UniformRandom,
        SearchMethod::LocalHillClimb,
        SearchMethod::GaUnseeded,
        SearchMethod::GaSeeded,
    ];
    let mut out = Vec::new();
    for method in order {
        let matching: Vec<&SearchRunReport> = runs.iter().filter(|r| r.method == method).collect();
        if matching.is_empty() {
            continue;
        }
        let mut scores: Vec<f64> = matching
            .iter()
            .filter_map(|r| r.best.as_ref().map(|b| b.j_proxy))
            .collect();
        if scores.is_empty() {
            continue;
        }
        scores.sort_by(f64::total_cmp);
        let n = scores.len() as f64;
        let mean = scores.iter().sum::<f64>() / n;
        let var = scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let median = if scores.len() % 2 == 1 {
            scores[scores.len() / 2]
        } else {
            0.5 * (scores[scores.len() / 2 - 1] + scores[scores.len() / 2])
        };
        let mean_unique = matching
            .iter()
            .map(|r| r.unique_rendered as f64)
            .sum::<f64>()
            / matching.len() as f64;
        let mean_wall = matching.iter().map(|r| r.wall_ms).sum::<f64>() / matching.len() as f64;
        let mean_hit = matching
            .iter()
            .map(|r| {
                let t = r.cache_hits + r.cache_misses;
                if t == 0 {
                    0.0
                } else {
                    r.cache_hits as f64 / t as f64
                }
            })
            .sum::<f64>()
            / matching.len() as f64;

        out.push(MethodAggregate {
            method,
            runs: matching.len(),
            mean_j_proxy: mean,
            std_j_proxy: var.sqrt(),
            median_j_proxy: median,
            best_j_proxy: scores[0],
            worst_j_proxy: *scores.last().unwrap(),
            mean_unique_renders: mean_unique,
            mean_wall_ms: mean_wall,
            mean_cache_hit_rate: mean_hit,
        });
    }
    out
}

// ─── Blinded Pairwise Listening Package Generator (Stage 3 Prep) ─────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindTrialPublic {
    pub trial_id: String,
    pub pair_id: String,
    pub left_wav: String,
    pub right_wav: String,
    pub clip_duration_secs: f64,
    pub preference_prompt: String,
    pub defect_tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindTrialKey {
    pub trial_id: String,
    pub pair_id: String,
    pub left_arm: String,
    pub right_arm: String,
    pub left_canonical_key: CanonicalKey,
    pub right_canonical_key: CanonicalKey,
    pub left_wav_sha256: String,
    pub right_wav_sha256: String,
    pub is_hidden_repeat: bool,
    pub original_trial_id: Option<String>,
}

/// Exports blinded pairwise listening clips (common duration per pair, fixed pair-level loudness,
/// randomized left/right order, plus hidden repeat trials for intra-rater reliability).
pub fn generate_blind_listening_package(
    pairs: &[PreparedPairSources],
    runs: &[SearchRunReport],
    out_dir: &Path,
    seed: u64,
) -> Result<()> {
    fs::create_dir_all(out_dir.join("clips"))?;
    let mut rng = DeterministicRng::new(seed ^ 0x51A9_C0DE);
    let mut public_trials: Vec<BlindTrialPublic> = Vec::new();
    let mut key_trials: Vec<BlindTrialKey> = Vec::new();
    let mut trial_counter = 0usize;

    let defect_tags = vec![
        "rhythm_unstable".to_string(),
        "energy_dip_or_bump".to_string(),
        "low_band_crowded".to_string(),
        "vocal_clash".to_string(),
        "abrupt_cut".to_string(),
        "harsh_effect".to_string(),
    ];

    for pair in pairs {
        let best_of = |method: SearchMethod| -> Option<(CrossfadePlan, CanonicalKey)> {
            let matching: Vec<&SearchRunReport> = runs
                .iter()
                .filter(|r| r.pair_id == pair.pair_id && r.method == method)
                .filter(|r| r.best.is_some())
                .collect();
            let selected = median_index_by_score(&matching, |run| {
                run.best.as_ref().expect("filtered above").j_proxy
            })?;
            let best = matching[selected].best.as_ref()?;
            Some((best.plan.clone(), best.canonical_key.clone()))
        };

        let Some((planner_plan, planner_key)) = best_of(SearchMethod::CurrentPlanner) else {
            continue;
        };
        let Some((time_plan, time_key)) = best_of(SearchMethod::TimeCrossfade) else {
            continue;
        };
        let Some((ga_plan, ga_key)) = best_of(SearchMethod::GaUnseeded) else {
            continue;
        };

        // Best simple search (UniformRandom vs LocalHillClimb).
        let simple = [SearchMethod::UniformRandom, SearchMethod::LocalHillClimb]
            .into_iter()
            .filter_map(|m| {
                let matching: Vec<&SearchRunReport> = runs
                    .iter()
                    .filter(|r| r.pair_id == pair.pair_id && r.method == m)
                    .filter(|r| r.best.is_some())
                    .collect();
                let selected = median_index_by_score(&matching, |run| {
                    run.best.as_ref().expect("filtered above").j_proxy
                })?;
                let best = matching[selected].best.as_ref()?;
                Some((
                    m,
                    best.plan.clone(),
                    best.canonical_key.clone(),
                    best.j_proxy,
                ))
            })
            .min_by(|a, b| a.3.total_cmp(&b.3));

        // Common listening clip duration across all arms of this pair (padded with steady B).
        let mut arm_plans: Vec<(&str, CrossfadePlan, CanonicalKey)> = vec![
            ("current_planner", planner_plan, planner_key),
            ("time_crossfade", time_plan, time_key),
            ("ga_top1", ga_plan, ga_key),
        ];
        if let Some((_, sp, sk, _)) = simple {
            arm_plans.push(("best_simple_search", sp, sk));
        }

        let max_fade = arm_plans
            .iter()
            .map(|(_, p, _)| p.duration)
            .fold(0.0f64, f64::max);
        let common_total_s = (6.0 + max_fade + 6.0).min(40.0);
        let policy = ContextPolicy {
            lead_seconds: 6.0,
            min_tail_seconds: 6.0,
            target_total_seconds: Some(common_total_s),
            render_isolated_decks: false,
            keep_pcm: true,
            ..ContextPolicy::default()
        };

        // Render each unique arm WAV once with blinded clip ID.
        let mut arm_clips: BTreeMap<String, (String, String, CanonicalKey)> = BTreeMap::new();
        for (arm_name, plan, key) in &arm_plans {
            let rendered = render_candidate(pair, plan, pair.format, policy);
            if let Some(pcm) = rendered.pcm {
                let blind_code = format!("clip_{:08x}.wav", rng.next_u64() as u32);
                let rel_path = format!("clips/{blind_code}");
                let sha = write_wav_16bit(
                    &out_dir.join(&rel_path),
                    &pcm,
                    pair.format.sample_rate,
                    pair.format.channels,
                )?;
                arm_clips.insert((*arm_name).to_string(), (rel_path, sha, key.clone()));
            }
        }

        // Pairwise comparisons against GA Top-1:
        let comparisons = [
            ("ga_top1", "current_planner"),
            ("ga_top1", "time_crossfade"),
            ("ga_top1", "best_simple_search"),
        ];
        for (arm_a, arm_b) in comparisons {
            let (Some(ca), Some(cb)) = (arm_clips.get(arm_a), arm_clips.get(arm_b)) else {
                continue;
            };
            trial_counter += 1;
            let trial_id = format!("T{:04}", trial_counter);
            let flip = rng.next_f64() < 0.5;
            let ((l_name, l_clip), (r_name, r_clip)) = if flip {
                ((arm_b, cb), (arm_a, ca))
            } else {
                ((arm_a, ca), (arm_b, cb))
            };
            public_trials.push(BlindTrialPublic {
                trial_id: trial_id.clone(),
                pair_id: pair.pair_id.clone(),
                left_wav: l_clip.0.clone(),
                right_wav: r_clip.0.clone(),
                clip_duration_secs: common_total_s,
                preference_prompt: "哪一个衔接更自然/更愿意听？（左 / 右 / 不确定或无偏好）"
                    .to_string(),
                defect_tags: defect_tags.clone(),
            });
            key_trials.push(BlindTrialKey {
                trial_id: trial_id.clone(),
                pair_id: pair.pair_id.clone(),
                left_arm: l_name.to_string(),
                right_arm: r_name.to_string(),
                left_canonical_key: l_clip.2.clone(),
                right_canonical_key: r_clip.2.clone(),
                left_wav_sha256: l_clip.1.clone(),
                right_wav_sha256: r_clip.1.clone(),
                is_hidden_repeat: false,
                original_trial_id: None,
            });

            // Insert hidden repeat for ~20% of primary (GA vs planner) trials to estimate consistency.
            if arm_b == "current_planner" && trial_counter % 3 == 1 {
                trial_counter += 1;
                let rep_id = format!("T{:04}", trial_counter);
                public_trials.push(BlindTrialPublic {
                    trial_id: rep_id.clone(),
                    pair_id: pair.pair_id.clone(),
                    left_wav: r_clip.0.clone(),
                    right_wav: l_clip.0.clone(),
                    clip_duration_secs: common_total_s,
                    preference_prompt: "哪一个衔接更自然/更愿意听？（左 / 右 / 不确定或无偏好）"
                        .to_string(),
                    defect_tags: defect_tags.clone(),
                });
                key_trials.push(BlindTrialKey {
                    trial_id: rep_id,
                    pair_id: pair.pair_id.clone(),
                    left_arm: r_name.to_string(),
                    right_arm: l_name.to_string(),
                    left_canonical_key: r_clip.2.clone(),
                    right_canonical_key: l_clip.2.clone(),
                    left_wav_sha256: r_clip.1.clone(),
                    right_wav_sha256: l_clip.1.clone(),
                    is_hidden_repeat: true,
                    original_trial_id: Some(trial_id),
                });
            }
        }
    }

    // Randomize trial presentation order.
    let mut indices: Vec<usize> = (0..public_trials.len()).collect();
    rng.shuffle(&mut indices);
    let shuffled_public: Vec<BlindTrialPublic> =
        indices.iter().map(|&i| public_trials[i].clone()).collect();
    let shuffled_keys: Vec<BlindTrialKey> =
        indices.iter().map(|&i| key_trials[i].clone()).collect();

    fs::write(
        out_dir.join("blind_trials_public.json"),
        serde_json::to_string_pretty(&shuffled_public)?,
    )?;
    fs::write(
        out_dir.join("blind_trials_deblind_key.json"),
        serde_json::to_string_pretty(&shuffled_keys)?,
    )?;
    Ok(())
}

fn median_index_by_score<T>(values: &[T], score: impl Fn(&T) -> f64) -> Option<usize> {
    if values.is_empty() {
        return None;
    }
    let mut indexes: Vec<usize> = (0..values.len()).collect();
    indexes.sort_by(|&a, &b| {
        score(&values[a])
            .total_cmp(&score(&values[b]))
            .then(a.cmp(&b))
    });
    Some(indexes[indexes.len() / 2])
}

// ─── Same-Cost Compact Benchmark + Blind ML Eval Export ──────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleArmClip {
    pub pair_id: String,
    pub stratum: String,
    pub method: SimpleMethod,
    #[serde(default)]
    pub seed: u64,
    pub blind_id: String,
    pub wav_path: String,
    pub wav_sha256: String,
    pub lead_secs: f64,
    pub fade_secs: f64,
    pub total_secs: f64,
    pub planning_ms: f64,
    pub unique_rendered: usize,
    pub total_wall_ms: f64,
    pub j_proxy_v2: f64,
    pub pair_score_total: f64,
    pub beat_synced: bool,
    pub beat_phase_rms_ms: f64,
    pub low_clash_secs: f32,
    pub max_dip_db: f32,
    pub max_bump_db: f32,
    pub post_step_db: f32,
    pub limiter_max_reduction_db: f32,
    pub safety_passed: bool,
    pub safety_failures: Vec<String>,
    pub style: String,
    pub rendered_harmonic_clash: f32,
    pub rendered_groove_alignment: f32,
    pub rendered_groove_active: bool,
    pub camelot_relation: String,
    pub phrase_alignment_score: f32,
    pub warp_intervention_cost: f32,
    pub rendered_lead_clash: f32,
    pub texture_opening_score: f32,
    /// Post-hoc offline audit metadata (for zero-leakage MUSDB18-HQ ground-truth stem slicing).
    #[serde(default)]
    pub plan_start_a_secs: f64,
    #[serde(default)]
    pub plan_entry_b_secs: f64,
    #[serde(default = "default_rate_one")]
    pub plan_outgoing_rate: f64,
    #[serde(default = "default_rate_one")]
    pub plan_incoming_rate: f64,
    #[serde(default = "default_rate_one")]
    pub plan_incoming_gain: f64,
    #[serde(default)]
    pub plan_has_bass_swap: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonCacheMode {
    Cold,
    WarmReplay,
}

impl ComparisonCacheMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::WarmReplay => "warm_replay",
        }
    }
}

fn default_rate_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleMethodSummary {
    pub method: SimpleMethod,
    pub cache_mode: ComparisonCacheMode,
    pub runs: usize,
    pub mean_j_proxy_v2: f64,
    pub std_j_proxy_v2: f64,
    pub mean_pair_score: f64,
    pub mean_planning_ms: f64,
    pub mean_wall_ms: f64,
    pub mean_renders: f64,
    pub mean_renderer_invocations: f64,
    pub mean_rendered_audio_seconds: f64,
    pub mean_renderer_wall_ms: f64,
    pub mean_thread_cpu_ms: Option<f64>,
    pub mean_beat_phase_ms: f64,
    pub mean_low_clash_secs: f64,
    pub beat_synced_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleComparisonReport {
    pub budget_b: usize,
    pub seeds: Vec<u64>,
    pub cache_mode: ComparisonCacheMode,
    pub mean_compact_space_n: f64,
    pub method_summaries: Vec<SimpleMethodSummary>,
    pub blind_clips: Vec<SimpleArmClip>,
}

#[derive(Serialize)]
struct SimpleRunRecord {
    budget_b: usize,
    compute_budget_ms: Option<f64>,
    compute_cap_hit: bool,
    split: String,
    analysis_version: &'static str,
    renderer_version: &'static str,
    fitness_version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    continuity_objective_weights: Option<[f64; 5]>,
    cache_mode: ComparisonCacheMode,
    cache_hit_rate: f64,
    cache_hits: usize,
    render_attempts: usize,
    rendered_audio_seconds: f64,
    renderer_wall_ms: f64,
    thread_cpu_ms: Option<f64>,
    warmup_render_attempts: usize,
    warmup_rendered_audio_seconds: f64,
    warmup_renderer_wall_ms: f64,
    warmup_thread_cpu_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    continuity_costs: Option<[f64; 4]>,
    #[serde(flatten)]
    run: CompactRunResult,
}

// Tempo ramps change the rendered lead length. Keep the same number of frames
// around each actual fade onset, without altering the mix or adding silence.
fn aligned_clip(
    pcm: &[f32],
    channels: usize,
    actual_lead: usize,
    common_lead: usize,
    frames_from_onset: usize,
) -> Result<&[f32]> {
    let start = actual_lead
        .checked_sub(common_lead)
        .context("insufficient pre-fade audio")?;
    let end = actual_lead + frames_from_onset;
    pcm.get(start * channels..end * channels)
        .context("insufficient post-fade audio")
}

#[allow(clippy::too_many_arguments)]
pub fn run_simple_comparison(
    pairs: &[PreparedPairSources],
    config: &AutoMixConfig,
    budget_b: usize,
    seeds: &[u64],
    mode: CompactFitnessMode,
    nkd_student: &NkdStudentModel,
    cache_mode: ComparisonCacheMode,
    compute_budget_ms: Option<f64>,
    split_by_pair: &BTreeMap<String, String>,
    min_window_secs: f64,
    out_dir: &Path,
) -> Result<SimpleComparisonReport> {
    ensure!(!seeds.is_empty(), "comparison requires at least one seed");
    ensure!(budget_b > 0, "comparison requires a positive render budget");
    let fitness_version = match mode {
        CompactFitnessMode::ProxyV2 => FITNESS_V2_VERSION,
        CompactFitnessMode::DspV3 => FITNESS_V3_VERSION,
        CompactFitnessMode::DspV4 => FITNESS_V4_VERSION,
        CompactFitnessMode::DspV5 => FITNESS_V5_VERSION,
        CompactFitnessMode::UuzV6 => FITNESS_V6_VERSION,
        CompactFitnessMode::UuzV7 => FITNESS_V7_VERSION,
    };
    let weights_v2 = ProxyWeightsV2::default();
    let weights_v3 = ProxyWeightsV3::default();
    let weights_v4 = ProxyWeightsV4::default();
    let weights_v5 = ProxyWeightsV5::default();
    let weights_v6 = ProxyWeightsV6::default();
    let policy = ContextPolicy {
        keep_pcm: false,
        render_isolated_decks: true,
        ..ContextPolicy::default()
    };

    let per_pair: Vec<(usize, Vec<SimpleRunRecord>)> = std::thread::scope(|scope| {
        let handles: Vec<_> =
            pairs
                .iter()
                .map(|pair| {
                    scope.spawn(move || {
                    let ctx =
                        PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);
                    let pair_split = split_by_pair
                        .get(&pair.pair_id)
                        .cloned()
                        .unwrap_or_else(|| "unknown".to_string());
                    let (compact_space, build_ms) = build_compact_space(&ctx);
                    let compact_n = compact_space.len();
                    let mut runs = Vec::new();
                    let run_once = |method, seed, cache: &mut RenderCache| {
                        let cpu_start =
                            crate::patchouli::resources::current_thread_cpu_time_seconds();
                        let run = run_simple_method_with_compute_cap(
                            method, pair, &ctx, &compact_space, build_ms, budget_b, seed, mode,
                            &weights_v2, &weights_v3, &weights_v4, &weights_v5, &weights_v6,
                            nkd_student, policy, cache, compute_budget_ms,
                        );
                        let cpu_ms = cpu_start
                            .zip(crate::patchouli::resources::current_thread_cpu_time_seconds())
                            .map(|(start, end)| (end - start) * 1000.0);
                        (run, cpu_ms)
                    };
                    let mut record =
                        |method,
                         seed,
                         cache: &mut RenderCache,
                         record_cache_mode: ComparisonCacheMode,
                         warmup: (usize, f64, f64, Option<f64>)| {
                            let (hits_before, calls_before, audio_before, render_wall_before) = (
                                cache.hits,
                                cache.renderer_invocations,
                                cache.rendered_audio_seconds,
                                cache.renderer_wall_ms,
                            );
                            let (run, thread_cpu_ms) = run_once(method, seed, cache);
                            let cache_hits = cache.hits - hits_before;
                            let render_attempts = cache.renderer_invocations - calls_before;
                            let requests = cache_hits + render_attempts;
                            runs.push(SimpleRunRecord {
                                budget_b,
                                compute_budget_ms,
                                compute_cap_hit: compute_budget_ms
                                    .is_some_and(|cap| thread_cpu_ms.is_some_and(|ms| ms >= cap)),
                                split: pair_split.clone(),
                                analysis_version: ANALYSIS_VERSION,
                                renderer_version: RENDERER_VERSION,
                                fitness_version,
                                continuity_objective_weights: (mode == CompactFitnessMode::UuzV7)
                                    .then_some(nkd_student.objective_weights),
                                cache_mode: record_cache_mode,
                                cache_hit_rate: cache_hits as f64 / requests.max(1) as f64,
                                cache_hits,
                                render_attempts,
                                rendered_audio_seconds: cache.rendered_audio_seconds - audio_before,
                                renderer_wall_ms: cache.renderer_wall_ms - render_wall_before,
                                thread_cpu_ms,
                                warmup_render_attempts: warmup.0,
                                warmup_rendered_audio_seconds: warmup.1,
                                warmup_renderer_wall_ms: warmup.2,
                                warmup_thread_cpu_ms: warmup.3,
                                continuity_costs: (mode == CompactFitnessMode::UuzV7).then(|| {
                                    crate::alice::continuity::continuity_features(
                                        &run.best.plan,
                                        ctx.outgoing,
                                        ctx.incoming,
                                    )
                                }),
                                run,
                            });
                        };

                    let mut run_method = |method, seed| {
                        let mut cache = RenderCache::default();
                        if cache_mode == ComparisonCacheMode::Cold {
                            record(
                                method,
                                seed,
                                &mut cache,
                                ComparisonCacheMode::Cold,
                                (0, 0.0, 0.0, None),
                            );
                        } else {
                            let (warmup, warmup_cpu_ms) = run_once(method, seed, &mut cache);
                            let warmup_stats = (
                                cache.renderer_invocations,
                                cache.rendered_audio_seconds,
                                cache.renderer_wall_ms,
                                warmup_cpu_ms,
                            );
                            drop(warmup);
                            record(
                                method,
                                seed,
                                &mut cache,
                                ComparisonCacheMode::WarmReplay,
                                warmup_stats,
                            );
                        }
                    };

                    // Tier 1 deterministic baselines and TwoStageTopK.
                    for det in [
                        SimpleMethod::TimeCrossfade,
                        SimpleMethod::CurrentPlanner,
                        SimpleMethod::FoliaSimple,
                        SimpleMethod::FoliaHybrid,
                        SimpleMethod::MeloXGrid,
                        SimpleMethod::TwoStageTopK,
                    ] {
                        run_method(det, seeds[0]);
                    }

                    // Tier 2 stochastic search under identical small budget B:
                    for stoch in [
                        SimpleMethod::CompactRandom,
                        SimpleMethod::CompactHillClimb,
                        SimpleMethod::CompactGa,
                        SimpleMethod::SurrogateHybridEa,
                        SimpleMethod::UuzNkdHeo,
                    ] {
                        for &seed in seeds {
                            run_method(stoch, seed);
                        }
                    }

                    (compact_n, runs)
                })
                })
                .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mean_compact_space_n =
        per_pair.iter().map(|(n, _)| *n as f64).sum::<f64>() / per_pair.len().max(1) as f64;
    fs::create_dir_all(out_dir)?;
    let mut writer = BufWriter::new(File::create(out_dir.join("simple_runs.jsonl"))?);
    let mut all_runs = Vec::new();
    for record in per_pair.into_iter().flat_map(|(_, r)| r) {
        serde_json::to_writer(&mut writer, &record)?;
        writeln!(writer)?;
        all_runs.push(record);
    }
    writer.flush()?;

    let methods_order = [
        SimpleMethod::TimeCrossfade,
        SimpleMethod::CurrentPlanner,
        SimpleMethod::FoliaSimple,
        SimpleMethod::FoliaHybrid,
        SimpleMethod::MeloXGrid,
        SimpleMethod::TwoStageTopK,
        SimpleMethod::CompactRandom,
        SimpleMethod::CompactHillClimb,
        SimpleMethod::CompactGa,
        SimpleMethod::SurrogateHybridEa,
        SimpleMethod::UuzNkdHeo,
    ];

    let mut method_summaries = Vec::new();
    for m in methods_order {
        let matching: Vec<&SimpleRunRecord> =
            all_runs.iter().filter(|r| r.run.method == m).collect();
        if matching.is_empty() {
            continue;
        }
        let n = matching.len() as f64;
        let mean_j = matching.iter().map(|r| r.run.best.j_proxy_v2).sum::<f64>() / n;
        let var_j = matching
            .iter()
            .map(|r| (r.run.best.j_proxy_v2 - mean_j).powi(2))
            .sum::<f64>()
            / n;
        method_summaries.push(SimpleMethodSummary {
            method: m,
            cache_mode,
            runs: matching.len(),
            mean_j_proxy_v2: mean_j,
            std_j_proxy_v2: var_j.sqrt(),
            mean_pair_score: matching
                .iter()
                .map(|r| r.run.best.pair_score_total)
                .sum::<f64>()
                / n,
            mean_planning_ms: matching.iter().map(|r| r.run.planning_ms).sum::<f64>() / n,
            mean_wall_ms: matching.iter().map(|r| r.run.total_wall_ms).sum::<f64>() / n,
            mean_renders: matching
                .iter()
                .map(|r| r.run.unique_rendered as f64)
                .sum::<f64>()
                / n,
            mean_renderer_invocations: matching
                .iter()
                .map(|r| r.render_attempts as f64)
                .sum::<f64>()
                / n,
            mean_rendered_audio_seconds: matching
                .iter()
                .map(|r| r.rendered_audio_seconds)
                .sum::<f64>()
                / n,
            mean_renderer_wall_ms: matching.iter().map(|r| r.renderer_wall_ms).sum::<f64>() / n,
            mean_thread_cpu_ms: matching
                .iter()
                .filter_map(|r| r.thread_cpu_ms)
                .reduce(|a, b| a + b)
                .map(|sum| sum / n),
            mean_beat_phase_ms: matching
                .iter()
                .map(|r| r.run.best.metrics.beat_phase_error_rms_ms)
                .sum::<f64>()
                / n,
            mean_low_clash_secs: matching
                .iter()
                .map(|r| f64::from(r.run.best.metrics.low_clash_secs))
                .sum::<f64>()
                / n,
            beat_synced_rate: matching
                .iter()
                .filter(|r| r.run.best.plan.beat_synced)
                .count() as f64
                / n,
        });
    }

    // Export a common listening window for all methods on each pair.
    let clips_dir = out_dir.join("ml_blind_clips");
    fs::create_dir_all(&clips_dir)?;
    let mut rng = DeterministicRng::new(2026_1214 ^ 0xF011_A001);
    let mut blind_clips = Vec::new();

    for pair in pairs {
        // Pick the median-performing seed's winner for stochastic methods (fair, NOT cherry-picking best seed!).
        let mut representative: Vec<(SimpleMethod, &CompactRunResult)> = Vec::new();
        for m in methods_order {
            let mut matching: Vec<&CompactRunResult> = all_runs
                .iter()
                .filter(|r| r.run.pair_id == pair.pair_id && r.run.method == m)
                .map(|r| &r.run)
                .collect();
            if matching.is_empty() {
                continue;
            }
            matching.sort_by(|a, b| a.best.j_proxy_v2.total_cmp(&b.best.j_proxy_v2));
            let median_run = matching[matching.len() / 2];
            representative.push((m, median_run));
        }

        let rate = f64::from(pair.format.sample_rate);
        let fade_frames = |plan: &CrossfadePlan| ((plan.duration * rate).round() as usize).max(1);
        let frames_from_onset = representative
            .iter()
            .map(|(_, run)| {
                let tail = run
                    .best
                    .metrics
                    .tail_frames
                    .max((policy.min_tail_seconds * rate).round() as usize);
                fade_frames(&run.best.plan) + tail
            })
            .max()
            .context("no representative runs for blind export")?
            .max((min_window_secs * rate).round() as usize);
        let mut arms = Vec::with_capacity(representative.len());
        let mut common_lead = (policy.lead_seconds * rate).round() as usize;
        for (m, run) in representative {
            // Subtract integer frame counts before converting to seconds. Rounding
            // a floating-point fade and tail separately can change the total by one.
            let tail_frames = frames_from_onset - fade_frames(&run.best.plan);
            let render_policy = ContextPolicy {
                min_tail_seconds: tail_frames as f64 / rate,
                render_isolated_decks: false,
                keep_pcm: true,
                ..policy
            };
            let rendered = render_candidate(pair, &run.best.plan, pair.format, render_policy);
            let metrics = rendered.metrics;
            let pcm = rendered.pcm.with_context(|| {
                format!(
                    "blind export {} {m:?} has no PCM: {:?}",
                    pair.pair_id, rendered.status
                )
            })?;
            ensure!(
                metrics.source_accounting_ok
                    && metrics.b_source_frames_consumed >= frames_from_onset,
                "blind export {} {m:?} has insufficient source audio: {:?}",
                pair.pair_id,
                rendered.status
            );
            common_lead = common_lead.min(metrics.lead_frames);
            arms.push((m, run, metrics, pcm));
        }
        for (m, run, metrics, pcm) in arms {
            let pcm = aligned_clip(
                &pcm,
                pair.format.channels,
                metrics.lead_frames,
                common_lead,
                frames_from_onset,
            )
            .with_context(|| format!("blind export {} {m:?}", pair.pair_id))?;
            let blind_id = format!("b_{:08x}", rng.next_u64() as u32);
            let rel_path = format!("ml_blind_clips/{blind_id}.wav");
            let sha = write_wav_16bit(
                &out_dir.join(&rel_path),
                pcm,
                pair.format.sample_rate,
                pair.format.channels,
            )?;
            let actual_total =
                pcm.len() as f64 / pair.format.channels as f64 / f64::from(pair.format.sample_rate);
            blind_clips.push(SimpleArmClip {
                pair_id: pair.pair_id.clone(),
                stratum: pair.stratum.clone(),
                method: m,
                seed: run.seed,
                blind_id,
                wav_path: rel_path,
                wav_sha256: sha,
                lead_secs: common_lead as f64 / rate,
                fade_secs: metrics.fade_frames as f64 / rate,
                total_secs: actual_total,
                planning_ms: run.planning_ms,
                unique_rendered: run.unique_rendered,
                total_wall_ms: run.total_wall_ms,
                j_proxy_v2: run.best.j_proxy_v2,
                pair_score_total: run.best.pair_score_total,
                beat_synced: run.best.plan.beat_synced,
                beat_phase_rms_ms: run.best.metrics.beat_phase_error_rms_ms,
                low_clash_secs: run.best.metrics.low_clash_secs,
                max_dip_db: run.best.metrics.max_dip_db,
                max_bump_db: run.best.metrics.max_bump_db,
                post_step_db: run.best.metrics.post_completion_step_db,
                limiter_max_reduction_db: run.best.metrics.limiter_max_reduction_db,
                safety_passed: run.best.metrics.safety_passed,
                safety_failures: run.best.metrics.safety_failures.clone(),
                style: format!("{:?}", run.best.plan.style),
                rendered_harmonic_clash: run.best.metrics.rendered_harmonic_clash,
                rendered_groove_alignment: run.best.metrics.rendered_groove_alignment,
                rendered_groove_active: run.best.metrics.rendered_groove_active,
                camelot_relation: format!("{:?}", run.best.metrics.camelot_relation),
                phrase_alignment_score: run.best.metrics.phrase_alignment_score,
                warp_intervention_cost: run.best.metrics.warp_intervention_cost,
                rendered_lead_clash: run.best.metrics.rendered_lead_clash,
                texture_opening_score: run.best.metrics.texture_opening_score,
                plan_start_a_secs: run.best.plan.start_time,
                plan_entry_b_secs: run.best.plan.incoming_start,
                plan_outgoing_rate: run.best.plan.outgoing_rate,
                plan_incoming_rate: run.best.plan.incoming_rate,
                plan_incoming_gain: run.best.plan.incoming_gain_adjustment,
                plan_has_bass_swap: run.best.plan.bass_swap.is_some(),
            });
        }
    }

    let report = SimpleComparisonReport {
        budget_b,
        seeds: seeds.to_vec(),
        cache_mode,
        mean_compact_space_n,
        method_summaries,
        blind_clips,
    };

    fs::write(
        out_dir.join("simple_comparison.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaComputeProfileRun {
    pub pair_id: String,
    pub artist_group_id: String,
    pub seed: u64,
    pub best_j7: f64,
    pub search_non_render_wall_ms: f64,
    pub operator_wall_ms: f64,
    pub actual_renderer_calls: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaPairReference {
    pub pair_id: String,
    pub stratum: String,
    pub artist_group_id: String,
    pub compact_space_n: usize,
    #[serde(default)]
    pub compact_space_sha256: String,
    pub compact_space_build_ms: f64,
    pub reference_candidate_n: usize,
    pub reference_render_attempts: usize,
    pub reference_cache_hits: usize,
    pub reference_wall_ms: f64,
    pub reference_best_j7: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaAblationRun {
    pub pair_id: String,
    pub stratum: String,
    pub artist_group_id: String,
    pub seed: u64,
    pub reference_best_j7: f64,
    pub numeric_regret: f64,
    pub structured_regret: f64,
    pub paired_delta_j7: f64,
    pub numeric: CompactRunResult,
    pub structured: CompactRunResult,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaAblationSummary {
    pub paired_runs: usize,
    pub structured_wins: usize,
    pub ties: usize,
    pub numeric_wins: usize,
    pub mean_numeric_j7: f64,
    pub mean_structured_j7: f64,
    pub mean_paired_delta_j7: f64,
    pub mean_numeric_regret: f64,
    pub mean_structured_regret: f64,
    pub p90_numeric_regret: f64,
    pub p90_structured_regret: f64,
    pub mean_numeric_operator_wall_ms: f64,
    pub mean_structured_operator_wall_ms: f64,
    pub mean_numeric_actual_renderer_calls: f64,
    pub mean_structured_actual_renderer_calls: f64,
    pub numeric_rendered_safety_passes: usize,
    pub numeric_rendered_safety_failures: usize,
    pub structured_rendered_safety_passes: usize,
    pub structured_rendered_safety_failures: usize,
    pub structured_typed_valid: usize,
    pub structured_typed_rejected: usize,
    pub structured_duplicate_proposals: usize,
    pub structured_projected_to_compact_space: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaPairSummary {
    pub pair_id: String,
    pub stratum: String,
    pub artist_group_id: String,
    pub paired_runs: usize,
    pub structured_wins: usize,
    pub ties: usize,
    pub numeric_wins: usize,
    pub mean_numeric_j7: f64,
    pub mean_structured_j7: f64,
    pub mean_paired_delta_j7: f64,
    pub mean_numeric_regret: f64,
    pub mean_structured_regret: f64,
    pub max_numeric_regret: f64,
    pub max_structured_regret: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaArtistGroupSummary {
    pub artist_group_id: String,
    pub pair_n: usize,
    pub paired_runs: usize,
    pub structured_wins: usize,
    pub ties: usize,
    pub numeric_wins: usize,
    pub mean_paired_delta_j7: f64,
    pub mean_numeric_regret: f64,
    pub mean_structured_regret: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGaAblationReport {
    pub experiment: String,
    pub fitness_version: String,
    pub analysis_version: String,
    pub renderer_version: String,
    pub manifest_sha256: String,
    pub student_version: String,
    pub objective_weights: [f64; 5],
    pub budget_b: usize,
    pub compute_cap_ms: f64,
    pub compute_cap_rule: String,
    /// Process-wide OS high-water resident working set in bytes, if available.
    /// Includes shared preparation and all experiment phases, so it is not an
    /// algorithm-specific memory measurement.
    #[serde(default)]
    pub process_peak_working_set_bytes: Option<u64>,
    pub common_pair_preparation_wall_ms: f64,
    pub seeds: Vec<u64>,
    pub tuning_pair_n: usize,
    pub artist_group_n: usize,
    pub profile_runs: Vec<CompactGaComputeProfileRun>,
    pub pair_references: Vec<CompactGaPairReference>,
    #[serde(default)]
    pub reference_total_render_attempts: usize,
    #[serde(default)]
    pub reference_total_cache_hits: usize,
    #[serde(default)]
    pub reference_total_wall_ms: f64,
    #[serde(default)]
    pub reference_reused: bool,
    #[serde(default)]
    pub reference_source_report_sha256: Option<String>,
    #[serde(default)]
    pub reference_render_attempts_avoided: usize,
    #[serde(default)]
    pub reference_wall_ms_avoided: f64,
    pub runs: Vec<CompactGaAblationRun>,
    pub pair_summaries: Vec<CompactGaPairSummary>,
    pub worst_pair_by_mean_structured_regret: Option<String>,
    pub summary: CompactGaAblationSummary,
    pub artist_group_summaries: Vec<CompactGaArtistGroupSummary>,
}

fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

fn percentile(mut values: Vec<f64>, quantile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let rank = (quantile.clamp(0.0, 1.0) * values.len() as f64).ceil() as usize;
    values[rank.saturating_sub(1).min(values.len() - 1)]
}

fn compact_space_sha256(
    compact_space: &BTreeMap<CanonicalKey, DecodedCandidate>,
) -> Result<String> {
    let keys: Vec<&CanonicalKey> = compact_space.keys().collect();
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(&keys)?)))
}

#[allow(clippy::too_many_arguments)]
pub fn run_compact_ga_ablation(
    pairs: &[PreparedPairSources],
    config: &AutoMixConfig,
    budget_b: usize,
    seeds: &[u64],
    mode: CompactFitnessMode,
    nkd_student: &NkdStudentModel,
    manifest_sha256: &str,
    artist_group_ids: &BTreeMap<String, String>,
    requested_compute_cap_ms: Option<f64>,
    common_pair_preparation_wall_ms: f64,
    out_dir: &Path,
    reference_report_path: Option<&Path>,
) -> Result<CompactGaAblationReport> {
    ensure!(
        mode == CompactFitnessMode::UuzV7,
        "CompactGA ablation requires frozen J7"
    );
    ensure!(
        !pairs.is_empty(),
        "CompactGA ablation requires tuning pairs"
    );
    ensure!(
        seeds.len() >= 10,
        "CompactGA ablation requires at least 10 fixed seeds"
    );
    ensure!(
        budget_b > 0,
        "CompactGA ablation requires a positive render budget"
    );
    ensure!(
        requested_compute_cap_ms.is_none_or(|cap| cap.is_finite() && cap > 0.0),
        "compute cap must be finite and positive"
    );
    ensure!(
        pairs
            .iter()
            .all(|pair| artist_group_ids.contains_key(&pair.pair_id)),
        "missing artist group assignment for a tuning pair"
    );

    let cached_reference = if let Some(path) = reference_report_path {
        let bytes = fs::read(path)
            .with_context(|| format!("read full-reference report {}", path.display()))?;
        let cached: CompactGaAblationReport = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse full-reference report {}", path.display()))?;
        ensure!(
            cached.experiment == "compact_ga_numeric_vs_structure_aware_v1"
                && cached.manifest_sha256 == manifest_sha256
                && cached.fitness_version == FITNESS_V7_VERSION
                && cached.analysis_version == ANALYSIS_VERSION
                && cached.renderer_version == RENDERER_VERSION
                && cached.student_version == nkd_student.version
                && cached.objective_weights == nkd_student.objective_weights,
            "full-reference report provenance does not match this run"
        );
        let pair_ids: BTreeSet<_> = pairs.iter().map(|pair| pair.pair_id.as_str()).collect();
        let reference_pair_ids: BTreeSet<_> = cached
            .pair_references
            .iter()
            .map(|reference| reference.pair_id.as_str())
            .collect();
        ensure!(
            pair_ids == reference_pair_ids
                && cached.pair_references.len() == reference_pair_ids.len(),
            "full-reference report pair IDs do not match this tuning manifest"
        );
        let report_sha256 = format!("{:x}", Sha256::digest(bytes));
        Some((cached, report_sha256))
    } else {
        None
    };

    let weights_v2 = ProxyWeightsV2::default();
    let weights_v3 = ProxyWeightsV3::default();
    let weights_v4 = ProxyWeightsV4::default();
    let weights_v5 = ProxyWeightsV5::default();
    let weights_v6 = ProxyWeightsV6::default();
    let policy = ContextPolicy {
        keep_pcm: false,
        render_isolated_decks: true,
        ..ContextPolicy::default()
    };

    let mut profile_runs = Vec::with_capacity(pairs.len() * seeds.len());
    eprintln!(
        "compact-ga-ablation phase=profile pair_n={} seeds_per_pair={}",
        pairs.len(),
        seeds.len()
    );
    for (pair_index, pair) in pairs.iter().enumerate() {
        let ctx = PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);
        let (compact_space, build_ms) = build_compact_space(&ctx);
        ensure!(
            !compact_space.is_empty(),
            "empty compact candidate space for pair {}",
            pair.pair_id
        );
        for &seed in seeds {
            let mut cache = RenderCache::default();
            let run = run_simple_method(
                SimpleMethod::CompactGa,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                budget_b,
                seed,
                mode,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                nkd_student,
                policy,
                &mut cache,
            );
            let stats = run
                .compact_ga_stats
                .as_ref()
                .context("missing CompactGA compute telemetry")?;
            profile_runs.push(CompactGaComputeProfileRun {
                pair_id: pair.pair_id.clone(),
                artist_group_id: artist_group_ids[&pair.pair_id].clone(),
                seed,
                best_j7: run.best.j_proxy_v2,
                search_non_render_wall_ms: stats.search_non_render_wall_ms,
                operator_wall_ms: stats.operator_wall_ms,
                actual_renderer_calls: stats.actual_renderer_calls,
            });
        }
        eprintln!(
            "compact-ga-ablation phase=profile completed_pair={}/{}",
            pair_index + 1,
            pairs.len()
        );
    }

    let (compute_cap_ms, compute_cap_rule) = if let Some(cap) = requested_compute_cap_ms {
        (cap, "explicit command-line value".to_string())
    } else {
        let p90 = percentile(
            profile_runs
                .iter()
                .map(|run| run.operator_wall_ms)
                .collect(),
            0.90,
        );
        (
            (p90 * 1.10).max(0.01),
            "1.10 times the tuning-only numeric CompactGA operator-time P90 profile".to_string(),
        )
    };
    eprintln!(
        "compact-ga-ablation phase=ablation_config compute_cap_ms={compute_cap_ms:.3} seeds={} budget_b={budget_b}",
        seeds.len()
    );

    let mut pair_references = Vec::with_capacity(pairs.len());
    let mut runs = Vec::with_capacity(pairs.len() * seeds.len());
    for (pair_index, pair) in pairs.iter().enumerate() {
        let ctx = PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);
        let (compact_space, build_ms) = build_compact_space(&ctx);
        let compact_space_digest = compact_space_sha256(&compact_space)?;
        let mut reference_cache = RenderCache::default();
        let reference_started = Instant::now();
        let mut reference_progress = |completed: usize, total: usize| {
            if completed.is_multiple_of(250) || completed == total {
                eprintln!(
                    "compact-ga-ablation phase=reference pair={}/{} rendered_candidates={completed}/{total}",
                    pair_index + 1,
                    pairs.len()
                );
            }
        };
        let (
            reference_best_j7,
            reference_candidate_n,
            reference_render_attempts,
            reference_cache_hits,
            reference_wall_ms,
        ) = if let Some((cached, _)) = cached_reference.as_ref() {
            let cached_pair = cached
                .pair_references
                .iter()
                .find(|reference| reference.pair_id == pair.pair_id)
                .context("missing pair in cached full-reference report")?;
            ensure!(
                cached_pair.compact_space_n == compact_space.len()
                    && (cached_pair.compact_space_sha256.is_empty()
                        || cached_pair.compact_space_sha256 == compact_space_digest)
                    && cached_pair.reference_candidate_n >= compact_space.len()
                    && cached_pair.reference_best_j7.is_finite(),
                "cached full-reference candidate space does not match pair {}",
                pair.pair_id
            );
            eprintln!(
                "compact-ga-ablation phase=reference reused_pair={}/{} candidate_n={} source_attempts={}",
                pair_index + 1,
                pairs.len(),
                compact_space.len(),
                cached_pair.reference_render_attempts
            );
            (
                cached_pair.reference_best_j7,
                cached_pair.reference_candidate_n,
                cached_pair.reference_render_attempts,
                cached_pair.reference_cache_hits,
                cached_pair.reference_wall_ms,
            )
        } else {
            eprintln!(
                "compact-ga-ablation phase=reference pair={}/{} candidate_n={}",
                pair_index + 1,
                pairs.len(),
                compact_space.len()
            );
            let compact_reference = run_simple_method_with_progress(
                SimpleMethod::CompactRandom,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                compact_space.len(),
                0,
                mode,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                nkd_student,
                policy,
                &mut reference_cache,
                &mut reference_progress,
            );
            let current_reference = run_simple_method(
                SimpleMethod::CurrentPlanner,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                1,
                0,
                mode,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                nkd_student,
                policy,
                &mut reference_cache,
            );
            let folia_reference = run_simple_method(
                SimpleMethod::FoliaSimple,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                1,
                0,
                mode,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                nkd_student,
                policy,
                &mut reference_cache,
            );
            let reference_best_j7 = compact_reference
                .best
                .j_proxy_v2
                .min(current_reference.best.j_proxy_v2)
                .min(folia_reference.best.j_proxy_v2);
            let mut reference_keys: BTreeSet<_> = compact_space.keys().cloned().collect();
            reference_keys.insert(current_reference.best.canonical_key.clone());
            reference_keys.insert(folia_reference.best.canonical_key.clone());
            let reference_wall_ms = reference_started.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "compact-ga-ablation phase=reference completed_pair={}/{} reference_candidates={} render_attempts={} cache_hits={} wall_s={:.2}",
                pair_index + 1,
                pairs.len(),
                reference_keys.len(),
                reference_cache.misses,
                reference_cache.hits,
                reference_wall_ms / 1000.0
            );
            (
                reference_best_j7,
                reference_keys.len(),
                reference_cache.misses,
                reference_cache.hits,
                reference_wall_ms,
            )
        };
        pair_references.push(CompactGaPairReference {
            pair_id: pair.pair_id.clone(),
            stratum: pair.stratum.clone(),
            artist_group_id: artist_group_ids[&pair.pair_id].clone(),
            compact_space_n: compact_space.len(),
            compact_space_sha256: compact_space_digest,
            compact_space_build_ms: build_ms,
            reference_candidate_n,
            reference_render_attempts,
            reference_cache_hits,
            reference_wall_ms,
            reference_best_j7,
        });

        for (seed_index, &seed) in seeds.iter().enumerate() {
            let mut numeric_cache = RenderCache::default();
            let numeric = run_simple_method_with_compute_cap(
                SimpleMethod::CompactGa,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                budget_b,
                seed,
                mode,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                nkd_student,
                policy,
                &mut numeric_cache,
                Some(compute_cap_ms),
            );
            let mut structured_cache = RenderCache::default();
            let structured = run_simple_method_with_compute_cap(
                SimpleMethod::CompactGaStructured,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                budget_b,
                seed,
                mode,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                nkd_student,
                policy,
                &mut structured_cache,
                Some(compute_cap_ms),
            );
            let numeric_regret = (numeric.best.j_proxy_v2 - reference_best_j7).max(0.0);
            let structured_regret = (structured.best.j_proxy_v2 - reference_best_j7).max(0.0);
            runs.push(CompactGaAblationRun {
                pair_id: pair.pair_id.clone(),
                stratum: pair.stratum.clone(),
                artist_group_id: artist_group_ids[&pair.pair_id].clone(),
                seed,
                reference_best_j7,
                numeric_regret,
                structured_regret,
                paired_delta_j7: structured.best.j_proxy_v2 - numeric.best.j_proxy_v2,
                numeric,
                structured,
            });
            eprintln!(
                "compact-ga-ablation phase=paired_search pair={}/{} seed={}/{}",
                pair_index + 1,
                pairs.len(),
                seed_index + 1,
                seeds.len()
            );
        }
        eprintln!(
            "compact-ga-ablation phase=paired_search completed_pair={}/{} completed_runs={}/{}",
            pair_index + 1,
            pairs.len(),
            runs.len(),
            pairs.len() * seeds.len()
        );
    }

    let numeric_j7: Vec<f64> = runs.iter().map(|run| run.numeric.best.j_proxy_v2).collect();
    let structured_j7: Vec<f64> = runs
        .iter()
        .map(|run| run.structured.best.j_proxy_v2)
        .collect();
    let numeric_regret: Vec<f64> = runs.iter().map(|run| run.numeric_regret).collect();
    let structured_regret: Vec<f64> = runs.iter().map(|run| run.structured_regret).collect();
    let structured_typed_valid = runs
        .iter()
        .filter_map(|run| run.structured.compact_ga_stats.as_ref())
        .map(|stats| stats.typed_genomes_valid)
        .sum();
    let structured_typed_rejected = runs
        .iter()
        .filter_map(|run| run.structured.compact_ga_stats.as_ref())
        .map(|stats| stats.typed_genomes_rejected)
        .sum();
    let structured_duplicate_proposals = runs
        .iter()
        .filter_map(|run| run.structured.compact_ga_stats.as_ref())
        .map(|stats| stats.duplicate_genome_proposals)
        .sum();
    let structured_projected_to_compact_space = runs
        .iter()
        .filter_map(|run| run.structured.compact_ga_stats.as_ref())
        .map(|stats| stats.projected_to_compact_space)
        .sum();
    let mut structured_wins = 0;
    let mut numeric_wins = 0;
    let mut ties = 0;
    for run in &runs {
        match run
            .structured
            .best
            .j_proxy_v2
            .total_cmp(&run.numeric.best.j_proxy_v2)
        {
            Ordering::Less => structured_wins += 1,
            Ordering::Greater => numeric_wins += 1,
            Ordering::Equal => ties += 1,
        }
    }
    let summary = CompactGaAblationSummary {
        paired_runs: runs.len(),
        structured_wins,
        ties,
        numeric_wins,
        mean_numeric_j7: mean(numeric_j7),
        mean_structured_j7: mean(structured_j7),
        mean_paired_delta_j7: mean(runs.iter().map(|run| run.paired_delta_j7)),
        mean_numeric_regret: mean(numeric_regret.iter().copied()),
        mean_structured_regret: mean(structured_regret.iter().copied()),
        p90_numeric_regret: percentile(numeric_regret, 0.90),
        p90_structured_regret: percentile(structured_regret, 0.90),
        mean_numeric_operator_wall_ms: mean(runs.iter().filter_map(|run| {
            run.numeric
                .compact_ga_stats
                .as_ref()
                .map(|stats| stats.operator_wall_ms)
        })),
        mean_structured_operator_wall_ms: mean(runs.iter().filter_map(|run| {
            run.structured
                .compact_ga_stats
                .as_ref()
                .map(|stats| stats.operator_wall_ms)
        })),
        mean_numeric_actual_renderer_calls: mean(runs.iter().filter_map(|run| {
            run.numeric
                .compact_ga_stats
                .as_ref()
                .map(|stats| stats.actual_renderer_calls as f64)
        })),
        mean_structured_actual_renderer_calls: mean(runs.iter().filter_map(|run| {
            run.structured
                .compact_ga_stats
                .as_ref()
                .map(|stats| stats.actual_renderer_calls as f64)
        })),
        numeric_rendered_safety_passes: runs
            .iter()
            .filter_map(|run| run.numeric.compact_ga_stats.as_ref())
            .map(|stats| stats.rendered_safety_passes)
            .sum(),
        numeric_rendered_safety_failures: runs
            .iter()
            .filter_map(|run| run.numeric.compact_ga_stats.as_ref())
            .map(|stats| stats.rendered_safety_failures)
            .sum(),
        structured_rendered_safety_passes: runs
            .iter()
            .filter_map(|run| run.structured.compact_ga_stats.as_ref())
            .map(|stats| stats.rendered_safety_passes)
            .sum(),
        structured_rendered_safety_failures: runs
            .iter()
            .filter_map(|run| run.structured.compact_ga_stats.as_ref())
            .map(|stats| stats.rendered_safety_failures)
            .sum(),
        structured_typed_valid,
        structured_typed_rejected,
        structured_duplicate_proposals,
        structured_projected_to_compact_space,
    };
    let mut grouped_pair_runs: BTreeMap<String, Vec<&CompactGaAblationRun>> = BTreeMap::new();
    for run in &runs {
        grouped_pair_runs
            .entry(run.pair_id.clone())
            .or_default()
            .push(run);
    }
    let pair_summaries: Vec<CompactGaPairSummary> = grouped_pair_runs
        .into_iter()
        .map(|(pair_id, pair_runs)| {
            let first = pair_runs[0];
            let mut pair_wins = 0;
            let mut pair_ties = 0;
            let mut pair_losses = 0;
            for run in &pair_runs {
                match run
                    .structured
                    .best
                    .j_proxy_v2
                    .total_cmp(&run.numeric.best.j_proxy_v2)
                {
                    Ordering::Less => pair_wins += 1,
                    Ordering::Greater => pair_losses += 1,
                    Ordering::Equal => pair_ties += 1,
                }
            }
            CompactGaPairSummary {
                pair_id,
                stratum: first.stratum.clone(),
                artist_group_id: first.artist_group_id.clone(),
                paired_runs: pair_runs.len(),
                structured_wins: pair_wins,
                ties: pair_ties,
                numeric_wins: pair_losses,
                mean_numeric_j7: mean(pair_runs.iter().map(|run| run.numeric.best.j_proxy_v2)),
                mean_structured_j7: mean(
                    pair_runs.iter().map(|run| run.structured.best.j_proxy_v2),
                ),
                mean_paired_delta_j7: mean(pair_runs.iter().map(|run| run.paired_delta_j7)),
                mean_numeric_regret: mean(pair_runs.iter().map(|run| run.numeric_regret)),
                mean_structured_regret: mean(pair_runs.iter().map(|run| run.structured_regret)),
                max_numeric_regret: pair_runs
                    .iter()
                    .map(|run| run.numeric_regret)
                    .max_by(f64::total_cmp)
                    .unwrap_or(0.0),
                max_structured_regret: pair_runs
                    .iter()
                    .map(|run| run.structured_regret)
                    .max_by(f64::total_cmp)
                    .unwrap_or(0.0),
            }
        })
        .collect::<Vec<_>>();
    let worst_pair_by_mean_structured_regret = pair_summaries
        .iter()
        .max_by(|a, b| {
            a.mean_structured_regret
                .total_cmp(&b.mean_structured_regret)
                .then_with(|| b.pair_id.cmp(&a.pair_id))
        })
        .map(|pair| pair.pair_id.clone());
    let mut grouped_pairs: BTreeMap<String, Vec<&CompactGaPairSummary>> = BTreeMap::new();
    for pair in &pair_summaries {
        grouped_pairs
            .entry(pair.artist_group_id.clone())
            .or_default()
            .push(pair);
    }
    let artist_group_summaries = grouped_pairs
        .into_iter()
        .map(
            |(artist_group_id, group_pairs)| CompactGaArtistGroupSummary {
                artist_group_id,
                pair_n: group_pairs.len(),
                paired_runs: group_pairs.iter().map(|pair| pair.paired_runs).sum(),
                structured_wins: group_pairs.iter().map(|pair| pair.structured_wins).sum(),
                ties: group_pairs.iter().map(|pair| pair.ties).sum(),
                numeric_wins: group_pairs.iter().map(|pair| pair.numeric_wins).sum(),
                mean_paired_delta_j7: mean(
                    group_pairs.iter().map(|pair| pair.mean_paired_delta_j7),
                ),
                mean_numeric_regret: mean(group_pairs.iter().map(|pair| pair.mean_numeric_regret)),
                mean_structured_regret: mean(
                    group_pairs.iter().map(|pair| pair.mean_structured_regret),
                ),
            },
        )
        .collect::<Vec<_>>();
    let reference_reused = cached_reference.is_some();
    let reference_render_attempts_avoided = cached_reference.as_ref().map_or(0, |(cached, _)| {
        cached
            .pair_references
            .iter()
            .map(|pair| pair.reference_render_attempts)
            .sum()
    });
    let reference_wall_ms_avoided = cached_reference.as_ref().map_or(0.0, |(cached, _)| {
        cached
            .pair_references
            .iter()
            .map(|pair| pair.reference_wall_ms)
            .sum()
    });
    let report = CompactGaAblationReport {
        experiment: "compact_ga_numeric_vs_structure_aware_v1".to_string(),
        fitness_version: FITNESS_V7_VERSION.to_string(),
        analysis_version: ANALYSIS_VERSION.to_string(),
        renderer_version: RENDERER_VERSION.to_string(),
        manifest_sha256: manifest_sha256.to_string(),
        student_version: nkd_student.version.clone(),
        objective_weights: nkd_student.objective_weights,
        budget_b,
        compute_cap_ms,
        compute_cap_rule,
        process_peak_working_set_bytes: crate::patchouli::resources::process_peak_working_set_bytes(
        ),
        common_pair_preparation_wall_ms,
        seeds: seeds.to_vec(),
        tuning_pair_n: pairs.len(),
        artist_group_n: artist_group_summaries.len(),
        profile_runs,
        reference_total_render_attempts: if reference_reused {
            0
        } else {
            pair_references
                .iter()
                .map(|pair| pair.reference_render_attempts)
                .sum()
        },
        reference_total_cache_hits: if reference_reused {
            0
        } else {
            pair_references
                .iter()
                .map(|pair| pair.reference_cache_hits)
                .sum()
        },
        reference_total_wall_ms: if reference_reused {
            0.0
        } else {
            pair_references
                .iter()
                .map(|pair| pair.reference_wall_ms)
                .sum()
        },
        reference_reused,
        reference_source_report_sha256: cached_reference.as_ref().map(|(_, sha256)| sha256.clone()),
        reference_render_attempts_avoided,
        reference_wall_ms_avoided,
        pair_references,
        runs,
        pair_summaries,
        worst_pair_by_mean_structured_regret,
        summary,
        artist_group_summaries,
    };
    fs::create_dir_all(out_dir)?;
    fs::write(
        out_dir.join("compact_ga_ablation.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::{aligned_clip, median_index_by_score};

    #[test]
    fn blind_export_uses_median_seed_rank_instead_of_the_best_seed() {
        let scores = [0.1, 0.8, 0.2, 0.7, 0.4, 0.3, 0.6, 0.5, 0.9, 0.0];
        let selected = median_index_by_score(&scores, |score| *score).unwrap();
        assert_eq!(scores[selected], 0.5);
    }

    #[test]
    fn common_window_aligns_fade_onsets_and_preserves_stereo_levels() {
        for rate in [44_100, 48_000] {
            let lead = 6 * rate - 241;
            let from_onset = 6 * rate + 27 * rate + 1;
            let mut samples = vec![0.125; (lead + 241 + from_onset) * 2];
            for extra in [0, 241] {
                let onset = lead + extra;
                samples[onset * 2..onset * 2 + 2].copy_from_slice(&[0.375, -0.75]);
                let clip = aligned_clip(&samples, 2, onset, lead, from_onset).unwrap();
                assert_eq!(clip.len(), (lead + from_onset) * 2);
                assert_eq!(&clip[lead * 2..lead * 2 + 2], &[0.375, -0.75]);
                assert_eq!(clip.last(), Some(&0.125));
                samples[onset * 2..onset * 2 + 2].fill(0.125);
            }
        }
    }

    #[test]
    fn common_window_rejects_missing_context_instead_of_padding() {
        let pcm = [0.0; 20];
        assert!(aligned_clip(&pcm, 2, 2, 3, 7).is_err());
        assert!(aligned_clip(&pcm, 2, 3, 3, 8).is_err());
    }
}
