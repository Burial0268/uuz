//! `uuz` — Resource-Efficient Music Automixing via Structural Audio Analysis,
//! Hybrid Evolutionary Optimization, and Non-Neural Knowledge Distillation.
//!
//! Module architecture:
//! - [`marisa`]: Complete AutoMix Framework orchestrator
//! - [`satori`]: Audio Feature Extraction
//! - [`sanae`]: Structural Analysis & Cue Point Detection
//! - [`sakuya`]: Beat Alignment & Time Stretching
//! - [`yukari`]: Transition Boundary Selection
//! - [`alice`]: Genetic Algorithm & Hybrid Evolutionary Optimizer (+ NKD)
//! - [`reimu`]: Real-time / Offline Audio Mixing Engine
//! - [`patchouli`]: Feature Cache & Analysis Database

pub mod alice;
pub mod marisa;
pub mod patchouli;
pub mod reimu;
pub mod sakuya;
pub mod sanae;
pub mod satori;
pub mod yukari;

#[cfg(test)]
mod tests {
    use crate::alice::fitness::ProxyWeights;
    use crate::alice::search::{GaParams, SearchMethod, run_search_method};
    use crate::patchouli::cache::{AnalysisCache, RenderCache};
    use crate::patchouli::corpus::build_pilot_corpus;
    use crate::reimu::renderer::{ContextPolicy, OutputFormat, RenderStatus, render_candidate};
    use crate::reimu::types::AutoMixConfig;
    use crate::yukari::genome::{
        BeatMixBars, HandoffSlot, IncomingCueId, OutgoingCueId, PairPlanningContext, RejectReason,
        TempoChoice, TransitionGenome, canonicalize_plan, decode_and_validate,
        enumerate_search_space,
    };
    use crate::yukari::plan::{build_time_based_plan, plan_for_pair};

    #[test]
    fn stage1_gate_mvp_genome_covers_current_planner_and_time_crossfade_across_all_strata() {
        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("build pilot corpus");
        let config = AutoMixConfig::default();

        for pair in &pairs {
            let ctx = PairPlanningContext::build(&config, &pair.analysis_a, &pair.analysis_b);
            let (census, unique) = enumerate_search_space(&ctx);

            assert!(
                census.covers_current_planner,
                "Stage 1 Gate failed on {} ({}): current planner key {} not covered (unique={})",
                pair.pair_id,
                pair.stratum,
                census.current_planner_key.0,
                census.unique_canonical_phenotypes
            );
            assert!(
                census.covers_time_crossfade,
                "Stage 1 Gate failed on {} ({}): time crossfade key {} not covered",
                pair.pair_id, pair.stratum, census.time_crossfade_key.0
            );

            // Byte-stable round-trip snapshot check: decoding the covering genome twice gives identical JSON.
            let covering = unique
                .get(&census.current_planner_key)
                .expect("covering genome exists");
            let redecoded = decode_and_validate(covering.genome, &ctx).expect("redecode");
            assert_eq!(
                serde_json::to_string(&covering.plan).unwrap(),
                serde_json::to_string(&redecoded.plan).unwrap(),
                "plan snapshot must be byte-stable"
            );
            assert_eq!(covering.canonical_key, redecoded.canonical_key);

            // Check that baseline plan actually matches decoded plan within 1 ms.
            let baseline = plan_for_pair(&config, &pair.analysis_a, &pair.analysis_b);
            assert_eq!(canonicalize_plan(&baseline), covering.canonical_key);
        }
    }

    #[test]
    fn stage1_validator_rejects_invalid_genomes_without_silent_repair() {
        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let config = AutoMixConfig::default();

        // Pair 11 is gridless ambient -> BeatMix must be rejected with GridMissing (not repaired).
        let gridless = pairs
            .iter()
            .find(|p| p.pair_id == "pair_11_gridless_ambient")
            .unwrap();
        let ctx = PairPlanningContext::build(&config, &gridless.analysis_a, &gridless.analysis_b);
        let invalid_beatmix = TransitionGenome::BeatMix {
            exit_cue: OutgoingCueId(0),
            entry_cue: IncomingCueId(0),
            bars: BeatMixBars::Bars4,
            handoff: HandoffSlot::BarLine(2),
            tempo: TempoChoice::FoldedMatch,
        };
        assert_eq!(
            decode_and_validate(invalid_beatmix, &ctx).unwrap_err(),
            RejectReason::GridMissing
        );

        // Out-of-bounds bar line handoff on pair 01 must fail with HandoffInvalid.
        let p01 = &pairs[0];
        let ctx01 = PairPlanningContext::build(&config, &p01.analysis_a, &p01.analysis_b);
        let grid_out = ctx01
            .cues
            .outgoing
            .iter()
            .find(|c| c.on_tail_grid)
            .unwrap()
            .id;
        let grid_in = ctx01
            .cues
            .incoming
            .iter()
            .find(|c| c.on_head_grid)
            .unwrap()
            .id;
        let bad_handoff = TransitionGenome::BeatMix {
            exit_cue: grid_out,
            entry_cue: grid_in,
            bars: BeatMixBars::Bars2,
            handoff: HandoffSlot::BarLine(5),
            tempo: TempoChoice::FoldedMatch,
        };
        assert!(matches!(
            decode_and_validate(bad_handoff, &ctx01),
            Err(RejectReason::HandoffInvalid | RejectReason::OutsideContent)
        ));
    }

    #[test]
    fn stage2_renderer_handles_mixed_sample_rates_and_fails_on_insufficient_pcm() {
        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let config = AutoMixConfig::default();

        // Pair 12 is 44.1 kHz Mono -> 48 kHz Stereo.
        let mixed = pairs
            .iter()
            .find(|p| p.pair_id == "pair_12_mixed_format_44k_mono")
            .unwrap();
        assert_eq!((mixed.a_native_rate, mixed.a_native_channels), (44_100, 1));
        assert_eq!((mixed.b_native_rate, mixed.b_native_channels), (48_000, 2));

        let plan = plan_for_pair(&config, &mixed.analysis_a, &mixed.analysis_b);
        let rendered = render_candidate(mixed, &plan, format, ContextPolicy::default());
        assert_eq!(rendered.status, RenderStatus::Ok);
        assert!(rendered.metrics.pcm_finite);
        assert!(rendered.metrics.source_accounting_ok);

        // Plan demanding PCM far beyond track length MUST fail, never zero-pad as Ok.
        let mut impossible = build_time_based_plan(&config, f64::from(mixed.analysis_a.duration));
        impossible.start_time = f64::from(mixed.analysis_a.duration) + 20.0;
        let bad = render_candidate(mixed, &impossible, format, ContextPolicy::default());
        assert!(matches!(bad.status, RenderStatus::Failed(_)));
    }

    #[test]
    fn stage2_ga_is_strictly_deterministic_for_identical_seed_and_budget() {
        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let pair = &pairs[0];
        let config = AutoMixConfig::default();
        let ctx = PairPlanningContext::build(&config, &pair.analysis_a, &pair.analysis_b);
        let (_, feasible) = enumerate_search_space(&ctx);
        let weights = ProxyWeights::default();
        let ga_params = GaParams {
            population: 12,
            max_generations: 4,
            ..GaParams::default()
        };
        let policy = ContextPolicy::default();

        let mut cache1 = RenderCache::default();
        let r1 = run_search_method(
            SearchMethod::GaUnseeded,
            pair,
            &ctx,
            &feasible,
            16,
            20261214,
            &ga_params,
            &weights,
            policy,
            &mut cache1,
        );
        let mut cache2 = RenderCache::default();
        let r2 = run_search_method(
            SearchMethod::GaUnseeded,
            pair,
            &ctx,
            &feasible,
            16,
            20261214,
            &ga_params,
            &weights,
            policy,
            &mut cache2,
        );

        assert_eq!(r1.unique_rendered, r2.unique_rendered);
        assert!(r1.unique_rendered <= 16);
        assert_eq!(r1.proposals, r2.proposals);
        assert_eq!(
            r1.best.as_ref().map(|b| &b.canonical_key),
            r2.best.as_ref().map(|b| &b.canonical_key)
        );
        assert_eq!(
            r1.curve.iter().map(|c| &c.best_key).collect::<Vec<_>>(),
            r2.curve.iter().map(|c| &c.best_key).collect::<Vec<_>>()
        );
    }

    #[test]
    fn folia_simple_and_hybrid_pass_safety_gates_across_all_strata() {
        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let config = AutoMixConfig::default();

        for pair in &pairs {
            for (name, plan) in [
                (
                    "folia_simple",
                    crate::yukari::folia::plan_folia_simple(
                        &config,
                        &pair.analysis_a,
                        &pair.analysis_b,
                    )
                    .0,
                ),
                (
                    "folia_hybrid",
                    crate::yukari::folia::plan_folia_splayer_hybrid(
                        &config,
                        &pair.analysis_a,
                        &pair.analysis_b,
                    )
                    .0,
                ),
            ] {
                let rendered = render_candidate(pair, &plan, format, ContextPolicy::default());
                assert_eq!(
                    rendered.status,
                    RenderStatus::Ok,
                    "{name} failed safety gate on {}: {:?}",
                    pair.pair_id,
                    rendered.status
                );
                assert!(rendered.metrics.pcm_finite);
                assert!(rendered.metrics.source_accounting_ok);
            }
        }
    }

    #[test]
    fn plateau_mix_preserves_equal_power_across_full_transition() {
        use crate::reimu::mixer::{CrossfadeParams, FadeStyle, fade_gains};
        let params = CrossfadeParams {
            incoming_gain: 1.0,
            outgoing_gain: 1.0,
            overlap_headroom_db: 0.0,
            style: FadeStyle::PlateauMix {
                handoff: 0.5,
                together: 0.55,
            },
            ..CrossfadeParams::default()
        };
        for i in 0..=100 {
            let t = i as f32 / 100.0;
            let (og, ig) = fade_gains(t, params);
            let power = og * og + ig * ig;
            assert!(
                (power - 1.0).abs() < 1e-3,
                "PlateauMix power deviated from 1.0 at t={t}: power={power} (og={og}, ig={ig})"
            );
            // Inside plateau [0.225, 0.775], both tracks hold at cos(pi/4) = sin(pi/4).
            if (0.25..=0.75).contains(&t) {
                let target = std::f32::consts::FRAC_1_SQRT_2;
                assert!(
                    (og - target).abs() < 1e-3 && (ig - target).abs() < 1e-3,
                    "PlateauMix did not hold equal-power plateau at t={t}: og={og}, ig={ig}"
                );
            }
        }
    }

    #[test]
    fn melox_grid_and_dsp_v4_pass_safety_gates_across_all_strata() {
        use crate::alice::fitness::{ProxyWeightsV4, evaluate_dsp_fitness_v4};
        use crate::yukari::plan::score_plan_any_grid;

        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let config = AutoMixConfig::default();
        let w4 = ProxyWeightsV4::default();

        for pair in &pairs {
            let plan =
                crate::yukari::melox::plan_melox_grid(&config, &pair.analysis_a, &pair.analysis_b);
            let rendered = render_candidate(pair, &plan, format, ContextPolicy::default());
            assert_eq!(
                rendered.status,
                RenderStatus::Ok,
                "melox_grid failed safety gate on {}: {:?}",
                pair.pair_id,
                rendered.status
            );
            let eff_end = (f64::from(pair.analysis_a.duration)
                - f64::from(pair.analysis_a.energy.trailing_silence))
            .max(1.0);
            let ps = score_plan_any_grid(
                &plan,
                &pair.analysis_a,
                &pair.analysis_b,
                eff_end,
                config.crossfade_duration,
            );
            let bd = evaluate_dsp_fitness_v4(
                &rendered.plan_snapshot,
                &ps,
                &rendered.metrics,
                &rendered.status,
                &w4,
            );
            assert!(bd.safety_passed);
            assert!(bd.j_proxy.is_finite() && (0.0..=1.0).contains(&bd.j_proxy));
            assert!(rendered.metrics.rendered_mel_excess_step >= 0.0);
            assert!(rendered.metrics.rendered_mel_excess_jerk >= 0.0);
            assert!(rendered.metrics.rendered_mel_excess_shock >= 0.0);
        }
    }

    #[test]
    fn rendered_harmonic_clash_separates_consonant_from_semitone_clash() {
        use crate::reimu::renderer::compute_rendered_harmonic_clash;
        let sr = 48_000u32;
        let frames = sr as usize * 3;
        let synth_triad = |freqs: [f32; 3]| -> Vec<f32> {
            let mut pcm = Vec::with_capacity(frames * 2);
            for i in 0..frames {
                let t = i as f32 / sr as f32;
                let s = 0.25
                    * ((std::f32::consts::TAU * freqs[0] * t).sin()
                        + (std::f32::consts::TAU * freqs[1] * t).sin()
                        + (std::f32::consts::TAU * freqs[2] * t).sin());
                pcm.push(s);
                pcm.push(s);
            }
            pcm
        };
        let c_maj = synth_triad([261.63, 329.63, 392.00]); // C-E-G
        let g_maj = synth_triad([196.00, 246.94, 293.66]); // G-B-D (fifth)
        let cs_maj = synth_triad([277.18, 349.23, 415.30]); // C#-F-G# (minor 2nd clash!)

        let clash_same = compute_rendered_harmonic_clash(&c_maj, &c_maj, sr, 2);
        let clash_fifth = compute_rendered_harmonic_clash(&c_maj, &g_maj, sr, 2);
        let clash_semi = compute_rendered_harmonic_clash(&c_maj, &cs_maj, sr, 2);
        assert!(clash_same < 0.08, "same chord clash too high: {clash_same}");
        assert!(
            clash_semi > clash_fifth + 0.25 && clash_semi > 0.45,
            "semitone clash must strongly exceed fifth: semi={clash_semi}, fifth={clash_fifth}"
        );
    }

    #[test]
    fn rendered_groove_alignment_separates_locked_kicks_from_flamming_beats() {
        use crate::reimu::renderer::compute_rendered_groove_alignment;
        let sr = 48_000u32;
        let seconds = 4usize;
        let frames = sr as usize * seconds;
        let synth_kicks = |offset_s: f64| -> Vec<f32> {
            let mut pcm = vec![0.0f32; frames * 2];
            let beat = 0.5f64; // 120 BPM
            let mut t0 = offset_s;
            while t0 < seconds as f64 {
                let start = (t0 * sr as f64) as usize;
                let len = sr as usize / 10;
                for i in 0..len {
                    if start + i >= frames {
                        break;
                    }
                    let t = i as f32 / sr as f32;
                    let env = (-t * 25.0).exp();
                    let s = 0.7
                        * (std::f32::consts::TAU * (55.0 + 90.0 * (-t * 35.0).exp()) * t).sin()
                        * env;
                    pcm[(start + i) * 2] += s;
                    pcm[(start + i) * 2 + 1] += s;
                }
                t0 += beat;
            }
            pcm
        };
        let a = synth_kicks(0.10);
        let b_locked = synth_kicks(0.105); // 5 ms jitter -> perceptually locked!
        let b_flam = synth_kicks(0.24); // 140 ms flam -> trainwrecking!

        let (align_locked, active_l) = compute_rendered_groove_alignment(&a, &b_locked, sr, 2);
        let (align_flam, active_f) = compute_rendered_groove_alignment(&a, &b_flam, sr, 2);
        assert!(
            active_l && active_f,
            "both percussive tracks must be active"
        );
        assert!(
            align_locked > 0.80 && align_flam < 0.30,
            "locked={align_locked} must clearly beat flamming={align_flam}"
        );
    }

    #[test]
    fn uuz_warp_cost_and_stereo_lead_clash_satisfy_physical_invariants() {
        use crate::reimu::renderer::{compute_rendered_lead_clash, compute_warp_intervention_cost};
        use crate::yukari::plan::build_time_based_plan;

        let config = AutoMixConfig::default();
        let mut p_none = build_time_based_plan(&config, 180.0);
        p_none.outgoing_rate = 1.0;
        p_none.incoming_rate = 1.0;
        let c_none = compute_warp_intervention_cost(&p_none);

        let mut p_out_only = p_none.clone();
        p_out_only.outgoing_rate = 1.06;
        p_out_only.incoming_rate = 1.0;
        p_out_only.tempo_ramp = Some((p_out_only.start_time - 2.0, p_out_only.start_time));
        let c_out = compute_warp_intervention_cost(&p_out_only);

        let mut p_dual = p_none.clone();
        p_dual.outgoing_rate = 1.06;
        p_dual.incoming_rate = 1.0 / 1.06;
        p_dual.tempo_ramp = Some((p_dual.start_time, p_dual.start_time + p_dual.duration));
        let c_dual = compute_warp_intervention_cost(&p_dual);

        assert!(
            c_none < 1e-6,
            "no stretch must have zero warp cost: {c_none}"
        );
        assert!(
            c_out > 0.1 && c_out < 1.0 && c_dual > 0.1,
            "warp costs must be positive and bounded: c_out={c_out}, c_dual={c_dual}"
        );

        // Stereo Mid-channel lead clash: two centered 600 Hz leads vs one centered + one wide side bed.
        let sr = 48_000u32;
        let frames = sr as usize * 2;
        let mut lead_a = Vec::with_capacity(frames * 2);
        let mut lead_b_center = Vec::with_capacity(frames * 2);
        let mut bed_b_wide = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let sa = 0.25 * (std::f32::consts::TAU * 520.0 * t).sin();
            let sb = 0.25 * (std::f32::consts::TAU * 680.0 * t).sin();
            lead_a.push(sa);
            lead_a.push(sa);
            lead_b_center.push(sb);
            lead_b_center.push(sb);
            bed_b_wide.push(sb);
            bed_b_wide.push(-sb);
        }
        let clash_both_mid = compute_rendered_lead_clash(&lead_a, &lead_b_center, sr, 2);
        let clash_mid_vs_side = compute_rendered_lead_clash(&lead_a, &bed_b_wide, sr, 2);
        assert!(
            clash_both_mid > 0.80 && clash_mid_vs_side < 0.05,
            "both centered leads ({clash_both_mid}) must clash strongly while mid vs wide bed ({clash_mid_vs_side}) must not"
        );
    }

    #[test]
    fn v7_budget_includes_planner_and_cache_separates_objectives() {
        use crate::alice::continuity::continuity_features;
        use crate::alice::fitness::{
            ProxyWeightsV6, continuity_objective, evaluate_uuz_fitness_v6,
        };
        use crate::alice::{CompactFitnessMode, SimpleMethod};
        use crate::marisa::MarisaFramework;
        use crate::yukari::plan::score_plan_any_grid;

        let pairs = build_pilot_corpus(OutputFormat::default()).unwrap();
        let pair = &pairs[0];
        let mut fw = MarisaFramework::default();
        let planner = fw.plan_pair(pair, SimpleMethod::CurrentPlanner, 1, 42).best;
        let mut fw = fw
            .try_with_fitness(CompactFitnessMode::UuzV7, None)
            .unwrap();
        let one = fw.plan_pair(pair, SimpleMethod::UuzNkdHeo, 1, 42);
        assert_eq!(one.unique_rendered, 1);
        assert_eq!(one.best.canonical_key, planner.canonical_key);
        assert_eq!(fw.render_cache.len(), 2);
        let ctx = PairPlanningContext::build(&fw.config, &pair.analysis_a, &pair.analysis_b);
        let ps = score_plan_any_grid(
            &planner.plan,
            ctx.outgoing,
            ctx.incoming,
            ctx.effective_end,
            fw.config.crossfade_duration,
        );
        let mut score = evaluate_uuz_fitness_v6(
            &planner.plan,
            &ps,
            &planner.metrics,
            &planner.status,
            &ProxyWeightsV6::default(),
        );
        assert!(score.safety_passed);
        let features = continuity_features(&planner.plan, ctx.outgoing, ctx.incoming);
        assert_eq!(
            one.best.j_proxy_v2,
            continuity_objective(&score, features, fw.nkd_student.objective_weights)
        );
        score.safety_passed = false;
        score.j_proxy = 2.0;
        assert_eq!(
            continuity_objective(&score, [0.0; 4], fw.nkd_student.objective_weights),
            2.0
        );

        for budget in [2, 8] {
            let first = fw.plan_pair(pair, SimpleMethod::UuzNkdHeo, budget, 42);
            let misses = fw.render_cache.misses;
            let second = fw.plan_pair(pair, SimpleMethod::UuzNkdHeo, budget, 42);
            assert_eq!(fw.render_cache.misses, misses);
            assert_eq!(first.unique_rendered, budget);
            assert_eq!(first.best.canonical_key, second.best.canonical_key);
            assert!(first.best.j_proxy_v2 <= one.best.j_proxy_v2);
        }
        let revised_weights = [0.80, 0.06, 0.05, 0.06, 0.03];
        fw.nkd_student.objective_weights = revised_weights;
        fw.nkd_student.linear_weights[20..].copy_from_slice(&revised_weights[1..]);
        let misses = fw.render_cache.misses;
        let revised = fw.plan_pair(pair, SimpleMethod::CurrentPlanner, 1, 42);
        assert_eq!(fw.render_cache.misses, misses + 1);
        assert_ne!(revised.best.j_proxy_v2, planner.j_proxy_v2);
    }

    #[test]
    fn marisa_framework_and_patchouli_analysis_cache_roundtrip() {
        use crate::alice::SimpleMethod;
        use crate::marisa::MarisaFramework;

        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let pair = &pairs[0];

        let mut cache = AnalysisCache::default();
        assert!(cache.is_empty());
        cache.insert("track_a_sha", pair.analysis_a.clone());
        assert_eq!(cache.len(), 1);
        assert!(cache.get("track_a_sha").is_some());
        assert_eq!(cache.hits, 1);

        let mut fw = MarisaFramework::default();
        let res = fw.plan_pair(pair, SimpleMethod::UuzNkdHeo, 4, 2026_1214);
        assert!(res.unique_rendered <= 4);
        assert_eq!(res.best.status, RenderStatus::Ok);
        let rendered = fw.render_plan(pair, &res.best.plan, ContextPolicy::default());
        assert_eq!(rendered.status, RenderStatus::Ok);
    }

    #[test]
    fn compact_ga_operator_arms_share_budget_and_are_seed_deterministic() {
        use crate::alice::compact::{run_simple_method, run_simple_method_with_progress};
        use crate::alice::{CompactFitnessMode, SimpleMethod};
        use crate::patchouli::cache::RenderCache;
        use crate::patchouli::corpus::build_pilot_corpus;
        use crate::reimu::renderer::OutputFormat;
        use crate::yukari::genome::PairPlanningContext;

        let pairs = build_pilot_corpus(OutputFormat::default()).expect("pilot corpus");
        let pair = &pairs[0];
        let fw = crate::marisa::MarisaFramework::default()
            .try_with_fitness(CompactFitnessMode::UuzV7, None)
            .expect("frozen v7 student");
        let ctx = PairPlanningContext::build(&fw.config, &pair.analysis_a, &pair.analysis_b);
        let (compact_space, build_ms) = crate::alice::build_compact_space(&ctx);
        let weights_v2 = crate::alice::ProxyWeightsV2::default();
        let weights_v3 = crate::alice::ProxyWeightsV3::default();
        let weights_v4 = crate::alice::ProxyWeightsV4::default();
        let weights_v5 = crate::alice::ProxyWeightsV5::default();
        let weights_v6 = crate::alice::ProxyWeightsV6::default();
        let policy = ContextPolicy {
            keep_pcm: false,
            render_isolated_decks: true,
            ..ContextPolicy::default()
        };

        let mut outcomes = Vec::new();
        for method in [
            SimpleMethod::CompactGa,
            SimpleMethod::CompactGaStructured,
            SimpleMethod::CompactGaStructured,
        ] {
            let mut cache = RenderCache::default();
            let result = run_simple_method(
                method,
                pair,
                &ctx,
                &compact_space,
                build_ms,
                8,
                2026_1216,
                CompactFitnessMode::UuzV7,
                &weights_v2,
                &weights_v3,
                &weights_v4,
                &weights_v5,
                &weights_v6,
                &fw.nkd_student,
                policy,
                &mut cache,
            );
            let stats = result.compact_ga_stats.as_ref().expect("GA telemetry");
            assert!(result.unique_rendered <= 8);
            assert_eq!(stats.actual_renderer_calls, result.unique_rendered);
            assert_eq!(result.method, method);
            assert_eq!(result.compact_space_n, compact_space.len());
            if method == SimpleMethod::CompactGaStructured {
                assert!(stats.typed_genomes_valid > 0);
                assert!(stats.offspring_evaluated > 0);
            }
            outcomes.push((method, result.best.canonical_key, stats.offspring_proposals));
        }

        assert_eq!(outcomes[1], outcomes[2]);
        assert_eq!(fw.nkd_student.train_split, "tuning");

        let small_space = compact_space
            .iter()
            .take(3)
            .map(|(key, candidate)| (key.clone(), candidate.clone()))
            .collect();
        let mut progress_events = Vec::new();
        let mut progress = |completed, total| progress_events.push((completed, total));
        let mut cache = RenderCache::default();
        let reference = run_simple_method_with_progress(
            SimpleMethod::CompactRandom,
            pair,
            &ctx,
            &small_space,
            build_ms,
            3,
            0,
            CompactFitnessMode::UuzV7,
            &weights_v2,
            &weights_v3,
            &weights_v4,
            &weights_v5,
            &weights_v6,
            &fw.nkd_student,
            policy,
            &mut cache,
            &mut progress,
        );
        assert_eq!(reference.unique_rendered, 3);
        assert_eq!(progress_events, vec![(1, 3), (2, 3), (3, 3)]);
    }
}
