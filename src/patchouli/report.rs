//! Stage 0 / Stage 1 / Stage 2 experiment runner, JSONL reproducibility logs,
//! latency profiler, and blinded pairwise listening package generator.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use super::cache::RenderCache;
use crate::alice::compact::{
    CompactFitnessMode, CompactRunResult, SimpleMethod, build_compact_space, run_simple_method,
};
use crate::alice::fitness::{
    FITNESS_VERSION, ProxyWeights, ProxyWeightsV2, ProxyWeightsV3, ProxyWeightsV4, ProxyWeightsV5,
    ProxyWeightsV6, evaluate_proxy_fitness,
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

    // Pairs are completely independent, so running each pair on its own scoped worker thread
    // with a private RenderCache preserves 100% determinism while utilizing all CPU cores.
    let per_pair_results: Vec<(PairStage2Summary, Vec<SearchRunReport>, usize, usize, usize)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = pairs
                .iter()
                .zip(feasible_maps)
                .map(|(pair, feasible_map)| {
                    scope.spawn(move || {
                        let mut cache = RenderCache::default();
                        let ctx =
                            PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);
                        let n = feasible_map.len();
                        let mut pair_runs: Vec<SearchRunReport> = Vec::new();

                        for det_method in
                            [SearchMethod::CurrentPlanner, SearchMethod::TimeCrossfade]
                        {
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
                            pair_runs.push(r);
                        }

                        let exhaustive_ran = n <= budget_b;
                        if exhaustive_ran {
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
                            pair_runs.push(r);
                        }

                        for &method in &[
                            SearchMethod::UniformRandom,
                            SearchMethod::LocalHillClimb,
                            SearchMethod::GaUnseeded,
                            SearchMethod::GaSeeded,
                        ] {
                            for &seed in seeds {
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
                        (summary, pair_runs, cache.len(), cache.hits, cache.misses)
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
            runs.iter()
                .filter(|r| r.pair_id == pair.pair_id && r.method == method)
                .filter_map(|r| r.best.as_ref())
                .min_by(|a, b| a.j_proxy.total_cmp(&b.j_proxy))
                .map(|b| (b.plan.clone(), b.canonical_key.clone()))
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
                runs.iter()
                    .filter(|r| r.pair_id == pair.pair_id && r.method == m)
                    .filter_map(|r| r.best.as_ref())
                    .min_by(|a, b| a.j_proxy.total_cmp(&b.j_proxy))
                    .map(|b| (m, b.plan.clone(), b.canonical_key.clone(), b.j_proxy))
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

// ─── Same-Cost Compact Benchmark + Blind ML Eval Export ──────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleArmClip {
    pub pair_id: String,
    pub stratum: String,
    pub method: SimpleMethod,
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

fn default_rate_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleMethodSummary {
    pub method: SimpleMethod,
    pub runs: usize,
    pub mean_j_proxy_v2: f64,
    pub std_j_proxy_v2: f64,
    pub mean_pair_score: f64,
    pub mean_planning_ms: f64,
    pub mean_wall_ms: f64,
    pub mean_renders: f64,
    pub mean_beat_phase_ms: f64,
    pub mean_low_clash_secs: f64,
    pub beat_synced_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleComparisonReport {
    pub budget_b: usize,
    pub seeds: Vec<u64>,
    pub mean_compact_space_n: f64,
    pub method_summaries: Vec<SimpleMethodSummary>,
    pub blind_clips: Vec<SimpleArmClip>,
}

pub fn run_simple_comparison(
    pairs: &[PreparedPairSources],
    config: &AutoMixConfig,
    budget_b: usize,
    seeds: &[u64],
    mode: CompactFitnessMode,
    nkd_student: &NkdStudentModel,
    out_dir: &Path,
) -> Result<SimpleComparisonReport> {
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

    let per_pair: Vec<(usize, Vec<CompactRunResult>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = pairs
            .iter()
            .map(|pair| {
                scope.spawn(move || {
                    let ctx =
                        PairPlanningContext::build(config, &pair.analysis_a, &pair.analysis_b);
                    let (compact_space, build_ms) = build_compact_space(&ctx);
                    let compact_n = compact_space.len();
                    let mut cache = RenderCache::default();
                    let mut runs = Vec::new();

                    // Tier 1 (0-search deterministic, ~1 ms, 1 render) + deterministic TwoStageTopK:
                    for det in [
                        SimpleMethod::TimeCrossfade,
                        SimpleMethod::CurrentPlanner,
                        SimpleMethod::FoliaSimple,
                        SimpleMethod::FoliaHybrid,
                        SimpleMethod::MeloXGrid,
                        SimpleMethod::TwoStageTopK,
                    ] {
                        runs.push(run_simple_method(
                            det,
                            pair,
                            &ctx,
                            &compact_space,
                            build_ms,
                            budget_b,
                            seeds[0],
                            mode,
                            &weights_v2,
                            &weights_v3,
                            &weights_v4,
                            &weights_v5,
                            &weights_v6,
                            nkd_student,
                            policy,
                            &mut cache,
                        ));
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
                            runs.push(run_simple_method(
                                stoch,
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
                            ));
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
    let all_runs: Vec<CompactRunResult> = per_pair.into_iter().flat_map(|(_, r)| r).collect();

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
        let matching: Vec<&CompactRunResult> = all_runs.iter().filter(|r| r.method == m).collect();
        if matching.is_empty() {
            continue;
        }
        let n = matching.len() as f64;
        let mean_j = matching.iter().map(|r| r.best.j_proxy_v2).sum::<f64>() / n;
        let var_j = matching
            .iter()
            .map(|r| (r.best.j_proxy_v2 - mean_j).powi(2))
            .sum::<f64>()
            / n;
        method_summaries.push(SimpleMethodSummary {
            method: m,
            runs: matching.len(),
            mean_j_proxy_v2: mean_j,
            std_j_proxy_v2: var_j.sqrt(),
            mean_pair_score: matching
                .iter()
                .map(|r| r.best.pair_score_total)
                .sum::<f64>()
                / n,
            mean_planning_ms: matching.iter().map(|r| r.planning_ms).sum::<f64>() / n,
            mean_wall_ms: matching.iter().map(|r| r.total_wall_ms).sum::<f64>() / n,
            mean_renders: matching
                .iter()
                .map(|r| r.unique_rendered as f64)
                .sum::<f64>()
                / n,
            mean_beat_phase_ms: matching
                .iter()
                .map(|r| r.best.metrics.beat_phase_error_rms_ms)
                .sum::<f64>()
                / n,
            mean_low_clash_secs: matching
                .iter()
                .map(|r| f64::from(r.best.metrics.low_clash_secs))
                .sum::<f64>()
                / n,
            beat_synced_rate: matching.iter().filter(|r| r.best.plan.beat_synced).count() as f64
                / n,
        });
    }

    // Export blinded uniform-length WAV clips for EVERY method on EVERY pair so an independent
    // ML audio judge (YAMNet + DNSMOS + waveform psychoacoustics) can evaluate them blindly!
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
                .filter(|r| r.pair_id == pair.pair_id && r.method == m)
                .collect();
            if matching.is_empty() {
                continue;
            }
            matching.sort_by(|a, b| a.best.j_proxy_v2.total_cmp(&b.best.j_proxy_v2));
            let median_run = matching[matching.len() / 2];
            representative.push((m, median_run));
        }

        let max_fade = representative
            .iter()
            .map(|(_, r)| r.best.plan.duration)
            .fold(0.0f64, f64::max);
        let lead_secs = 6.0;
        let common_total_secs = (lead_secs + max_fade + 6.0).min(38.0);
        let render_policy = ContextPolicy {
            lead_seconds: lead_secs,
            min_tail_seconds: 6.0,
            target_total_seconds: Some(common_total_secs),
            render_isolated_decks: false,
            keep_pcm: true,
        };

        for (m, run) in representative {
            let rendered = render_candidate(pair, &run.best.plan, pair.format, render_policy);
            if let Some(pcm) = rendered.pcm {
                let blind_id = format!("b_{:08x}", rng.next_u64() as u32);
                let rel_path = format!("ml_blind_clips/{blind_id}.wav");
                let sha = write_wav_16bit(
                    &out_dir.join(&rel_path),
                    &pcm,
                    pair.format.sample_rate,
                    pair.format.channels,
                )?;
                let actual_total = pcm.len() as f64
                    / pair.format.channels as f64
                    / f64::from(pair.format.sample_rate);
                blind_clips.push(SimpleArmClip {
                    pair_id: pair.pair_id.clone(),
                    stratum: pair.stratum.clone(),
                    method: m,
                    blind_id,
                    wav_path: rel_path,
                    wav_sha256: sha,
                    lead_secs: rendered.metrics.lead_frames as f64
                        / f64::from(pair.format.sample_rate),
                    fade_secs: rendered.metrics.fade_frames as f64
                        / f64::from(pair.format.sample_rate),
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
    }

    let report = SimpleComparisonReport {
        budget_b,
        seeds: seeds.to_vec(),
        mean_compact_space_n,
        method_summaries,
        blind_clips,
    };

    fs::create_dir_all(out_dir)?;
    fs::write(
        out_dir.join("simple_comparison.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}
