//! Pure transition planning ported faithfully from SPlayer `audio-backend/src/player/automix/plan.rs`.

use serde::{Deserialize, Serialize};
use uuz_saa::{self as automix_analysis, BeatRegion, TrackAnalysis};

use super::emotion::{self, EmotionalArc};
use crate::reimu::mixer::{BandMorph, BassSwap, ECHO_MAX_DELAY, EchoOut, FadeStyle};
use crate::reimu::types::{AutoMixConfig, CrossfadeCurve};
use crate::sakuya::beat_plan::{self, AlignDiagnostic};
use crate::sakuya::tempo::{RATE_RANGE, glide_time};

pub const MIN_CROSSFADE_DURATION: f64 = 2.0;
pub const DEFAULT_OVERLAP_HEADROOM_DB: f64 = -1.2;
pub const VOCAL_BUSY: f32 = 0.5;
pub const VOCAL_CLEAR: f32 = 0.25;
pub const VOCAL_WINDOW_ACTIVE: f32 = 0.55;
pub const BASS_PRESENT: f32 = 0.01;
pub const TAIL_DROP_LU: f32 = 8.0;
pub const LONG_TAIL_DROP_LU: f32 = 20.0;
pub const LONG_TAIL_SECONDS: f64 = 15.0;
pub const LOUD_PAIR_SECONDS: f64 = 4.0;
pub const MIN_LEAD_IN: f64 = 0.5;
pub const ECHO_OUT_ATTACK: f64 = 0.03;
pub const MEET_MAX_TAIL: f64 = 4.0;
pub const FALLBACK_BEAT: f64 = 0.5;
pub const RIDE_CHANGE_PER_BAR: f64 = 0.005;
pub const RIDE_MIN_BARS: f64 = 8.0;
pub const RIDE_MAX_BARS: f64 = 32.0;
pub const RIDE_MIN_CHANGE: f64 = 0.02;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossfadePlan {
    pub start_time: f64,
    pub duration: f64,
    pub incoming_gain_adjustment: f64,
    pub overlap_headroom_db: f64,
    pub curve: CrossfadeCurve,
    pub in_shape: f64,
    pub out_shape: f64,
    pub arc: EmotionalArc,
    pub section_cue: Option<f64>,
    pub outgoing_rate: f64,
    pub tempo_ramp: Option<(f64, f64)>,
    pub incoming_rate: f64,
    pub beat_synced: bool,
    pub bass_swap: Option<BassSwap>,
    pub morph: Option<BandMorph>,
    pub echo: Option<EchoOut>,
    pub style: FadeStyle,
    pub incoming_start: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannerSnapshot {
    pub plan: CrossfadePlan,
    pub align_diagnostic: Option<AlignDiagnostic>,
    pub used_beat_plan: bool,
    pub used_ring_out: bool,
    pub pair_score: Option<PairScore>,
}

pub fn build_time_based_plan(config: &AutoMixConfig, current_duration: f64) -> CrossfadePlan {
    let max_duration = (current_duration / 4.0).max(MIN_CROSSFADE_DURATION);
    let duration = config
        .crossfade_duration
        .clamp(MIN_CROSSFADE_DURATION, max_duration);
    let start_time = (current_duration - duration).max(0.0);

    CrossfadePlan {
        start_time,
        duration,
        incoming_gain_adjustment: 1.0,
        overlap_headroom_db: DEFAULT_OVERLAP_HEADROOM_DB,
        curve: CrossfadeCurve::EqualPower,
        in_shape: 1.0,
        out_shape: 1.0,
        arc: EmotionalArc::Neutral,
        section_cue: None,
        outgoing_rate: 1.0,
        tempo_ramp: None,
        incoming_rate: 1.0,
        beat_synced: false,
        bass_swap: None,
        morph: None,
        echo: None,
        style: FadeStyle::Blend,
        incoming_start: 0.0,
    }
}

pub fn plan_for_pair(
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
) -> CrossfadePlan {
    plan_for_pair_with_diagnostics(config, current, next).plan
}

pub fn plan_for_pair_with_diagnostics(
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
) -> PlannerSnapshot {
    build_analysis_backed_plan_inner(
        config,
        f64::from(current.duration),
        Some(current),
        Some(next),
        1.0,
    )
}

pub fn build_analysis_backed_plan(
    config: &AutoMixConfig,
    current_duration: f64,
    current_analysis: Option<&TrackAnalysis>,
    next_analysis: Option<&TrackAnalysis>,
    outgoing_gain: f64,
) -> CrossfadePlan {
    build_analysis_backed_plan_inner(
        config,
        current_duration,
        current_analysis,
        next_analysis,
        outgoing_gain,
    )
    .plan
}

/// Computes the pre-align baseline plan (loudness placement, section cue, emotional arc,
/// incoming gain, overlap headroom) shared by both the current planner and Genome decoding.
pub fn compute_pre_align_baseline(
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
    outgoing_gain: f64,
) -> (CrossfadePlan, f64, Option<(f64, f64)>) {
    let current_duration = f64::from(current.duration);
    let mut plan = build_time_based_plan(config, current_duration);
    plan.incoming_gain_adjustment = incoming_gain(config, outgoing_gain, Some(current), Some(next));

    let trailing_silence = current.energy.trailing_silence as f64;
    let effective_end = (current_duration - trailing_silence)
        .max(0.0)
        .min(current_duration);
    if effective_end <= MIN_CROSSFADE_DURATION {
        return (plan, effective_end, None);
    }

    plan.duration = choose_analysis_duration(config, current, effective_end);
    plan.curve = choose_analysis_curve(current);
    plan.overlap_headroom_db = choose_overlap_headroom(Some(current), Some(next));

    let measured = loudness_placement(config, current, Some(next), effective_end);
    let baseline_start = match measured {
        Some((start, duration)) => {
            plan.duration = duration;
            start
        }
        None => analysis_baseline_start(current, current_duration, effective_end, plan.duration)
            .unwrap_or(plan.start_time),
    };
    let candidate_start = selected_mix_candidate_start(config, current);
    let start = if let Some(candidate_start) = candidate_start {
        let max_shift = plan.duration.clamp(8.0, 20.0);
        if (candidate_start - baseline_start).abs() <= max_shift {
            candidate_start
        } else {
            baseline_start
        }
    } else {
        baseline_start
    };

    plan.start_time = start;
    if config.emotional_transition {
        apply_section_cue(&mut plan, config, current, baseline_start, effective_end);
    }
    if config.bpm_match
        && config.beat_align
        && !skip_native_beat_align(current)
        && let Some(bpm) = current.bpm.as_ref()
    {
        plan.start_time = align_to_nearest_beat(plan.start_time, bpm);
    }
    if config.emotional_transition {
        let end = plan.start_time + plan.duration;
        apply_emotional_arc(&mut plan, config, current, next, effective_end);
        if measured.is_some() && plan.section_cue.is_none() {
            plan.start_time = end - plan.duration;
        }
    }

    let placed = (measured.is_some() && plan.section_cue.is_none())
        .then(|| (plan.start_time, longest_fade(config, effective_end)));
    (plan, effective_end, placed)
}

fn build_analysis_backed_plan_inner(
    config: &AutoMixConfig,
    current_duration: f64,
    current_analysis: Option<&TrackAnalysis>,
    next_analysis: Option<&TrackAnalysis>,
    outgoing_gain: f64,
) -> PlannerSnapshot {
    let mut plan = build_time_based_plan(config, current_duration);
    plan.incoming_gain_adjustment =
        incoming_gain(config, outgoing_gain, current_analysis, next_analysis);

    let Some(current) = current_analysis else {
        return PlannerSnapshot {
            plan,
            align_diagnostic: None,
            used_beat_plan: false,
            used_ring_out: false,
            pair_score: None,
        };
    };

    let trailing_silence = current.energy.trailing_silence as f64;
    let effective_end = (current_duration - trailing_silence)
        .max(0.0)
        .min(current_duration);
    if effective_end <= MIN_CROSSFADE_DURATION {
        return PlannerSnapshot {
            plan,
            align_diagnostic: None,
            used_beat_plan: false,
            used_ring_out: false,
            pair_score: None,
        };
    }

    plan.duration = choose_analysis_duration(config, current, effective_end);
    plan.curve = choose_analysis_curve(current);
    plan.overlap_headroom_db = choose_overlap_headroom(current_analysis, next_analysis);

    let measured = loudness_placement(config, current, next_analysis, effective_end);
    let baseline_start = match measured {
        Some((start, duration)) => {
            plan.duration = duration;
            start
        }
        None => analysis_baseline_start(current, current_duration, effective_end, plan.duration)
            .unwrap_or(plan.start_time),
    };
    let candidate_start = selected_mix_candidate_start(config, current);
    let start = if let Some(candidate_start) = candidate_start {
        let max_shift = plan.duration.clamp(8.0, 20.0);
        if (candidate_start - baseline_start).abs() <= max_shift {
            candidate_start
        } else {
            baseline_start
        }
    } else {
        baseline_start
    };

    plan.start_time = start;
    if config.emotional_transition {
        apply_section_cue(&mut plan, config, current, baseline_start, effective_end);
    }
    if config.bpm_match
        && config.beat_align
        && !skip_native_beat_align(current)
        && let Some(bpm) = current.bpm.as_ref()
    {
        plan.start_time = align_to_nearest_beat(plan.start_time, bpm);
    }
    if config.emotional_transition
        && let Some(next) = next_analysis
    {
        let end = plan.start_time + plan.duration;
        apply_emotional_arc(&mut plan, config, current, next, effective_end);
        if measured.is_some() && plan.section_cue.is_none() {
            plan.start_time = end - plan.duration;
        }
    }

    let placed = (measured.is_some() && plan.section_cue.is_none())
        .then(|| (plan.start_time, longest_fade(config, effective_end)));
    let mut align_diagnostic = None;
    if let Some(next) = next_analysis.filter(|_| config.bpm_match && config.beat_align) {
        let (aligned, diag) = beat_plan::align_with_diagnostics(
            &plan,
            current,
            next,
            effective_end,
            config.bpm_match,
            config.crossfade_duration,
            placed,
        );
        align_diagnostic = Some(diag);
        if let Some((mut aligned_plan, score)) = aligned {
            aligned_plan.morph = choose_morph(&aligned_plan, current, next);
            aligned_plan.echo = choose_echo(config, current, &aligned_plan);
            return PlannerSnapshot {
                plan: aligned_plan,
                align_diagnostic,
                used_beat_plan: true,
                used_ring_out: false,
                pair_score: Some(score),
            };
        }
    }

    let mut plan = clamp_plan_to_content(plan, effective_end);
    let mut met = None;
    if let Some(next) = next_analysis {
        met = meet_on_arrival(&mut plan, config, current, next, effective_end);
        shape_for_pair(&mut plan, current, next);
        if let Some(meet) = &met {
            plan.bass_swap = plan.bass_swap.map(|_| meet.swap);
        }
    }
    hold_for_last_vocal(&mut plan, current);
    plan.echo = match &met {
        Some(meet) => echo_into_arrival(config, &plan, meet),
        None => choose_echo(config, current, &plan),
    };

    let pair_score = next_analysis.map(|next| {
        score_plan_any_grid(
            &plan,
            current,
            next,
            effective_end,
            config.crossfade_duration,
        )
    });
    PlannerSnapshot {
        plan,
        align_diagnostic,
        used_beat_plan: false,
        used_ring_out: met.is_some(),
        pair_score,
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PairScore {
    pub total: f64,
    pub timing: f64,
    pub phrase: f64,
    pub boundary: f64,
    pub contour: f64,
    pub quiet: f64,
    pub vocal: f64,
    pub low: f64,
    pub spectral: f64,
    pub rhythm: f64,
    pub energy: f64,
    pub loudness: f64,
    pub tempo: f64,
}

/// Score any CrossfadePlan, using real beat grids when present or neutral fallback grid penalty when absent.
pub fn score_plan_any_grid(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    effective_end: f64,
    crossfade_duration: f64,
) -> PairScore {
    let target = (crossfade_duration * 2.0).clamp(beat_plan::MIN_TARGET, beat_plan::MAX_OVERLAP);
    let target_start = plan
        .section_cue
        .unwrap_or_else(|| (effective_end - target).max(0.0));
    let a_vocals = vocal_runs(outgoing, 0.8);
    let b_vocals = vocal_runs(incoming, 0.4);
    let a_ride = plan.outgoing_ride();
    let b_ride = (plan.incoming_rate - 1.0).abs().gt(&1e-6).then_some(Ride {
        from: plan.incoming_start,
        to: plan.incoming_start + plan.incoming_span(),
        start: plan.incoming_rate,
        rate: 1.0,
    });
    let handoff = match plan.style {
        FadeStyle::BeatMix(h)
        | FadeStyle::Handoff(h)
        | FadeStyle::RingOut { handoff: h, .. }
        | FadeStyle::PlateauMix { handoff: h, .. } => f64::from(h),
        FadeStyle::Blend => 0.5,
    };
    let audible = plan.duration * (handoff + 0.7 * (1.0 - handoff));
    let clash = beat_plan::vocal_clash(
        &a_vocals,
        &b_vocals,
        |tau| Ride::source_after(a_ride.as_ref(), plan.start_time, tau),
        |tau| Ride::source_after(b_ride.as_ref(), plan.incoming_start, tau),
        audible,
    );
    let empty_grid = BeatRegion {
        beats: Vec::new(),
        phase: 0.0,
        period: 0.5,
        stability: 0.0,
        coverage: 0.0,
        confidence: 0.0,
        meter_confidence: 0.0,
        downbeat: None,
    };
    let out_grid = outgoing
        .bpm
        .as_ref()
        .and_then(|b| b.tail.as_ref())
        .unwrap_or(&empty_grid);
    let in_grid = incoming
        .bpm
        .as_ref()
        .and_then(|b| b.head.as_ref())
        .unwrap_or(&empty_grid);
    score_pair_candidate(
        plan,
        outgoing,
        incoming,
        out_grid,
        in_grid,
        target_start,
        clash,
    )
}

pub fn score_pair_candidate(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    outgoing_grid: &BeatRegion,
    incoming_grid: &BeatRegion,
    target_start: f64,
    vocal_clash_seconds: f64,
) -> PairScore {
    let timing =
        (plan.start_time - target_start).abs() / plan.duration.max(12.0).mul_add(1.75, 0.0);
    let phrase = (phrase_penalty(outgoing_grid, plan.start_time)
        + phrase_penalty(incoming_grid, plan.incoming_start))
        * 0.5;
    let boundary = 1.0
        - (boundary_strength(outgoing, plan.start_time)
            + boundary_strength(incoming, plan.incoming_start))
            * 0.5;
    let (outgoing_window, incoming_window) = overlap_windows(plan);
    let outgoing_contour = contour_penalty(outgoing, outgoing_window.0);
    let incoming_contour = incoming_contour_penalty(incoming, incoming_window.0);
    let contour = (outgoing_contour + incoming_contour) * 0.5;
    let quiet = (quiet_penalty(outgoing, outgoing_window.0, 0.12)
        + quiet_penalty(incoming, incoming_window.0, 0.20))
        * 0.5;
    let vocal = (vocal_clash_seconds / 1.0).clamp(0.0, 1.0);
    let overlap = overlap_signal_score(plan, outgoing, incoming);
    let rhythm = rhythm_penalty(plan, outgoing, incoming, outgoing_grid, incoming_grid);
    let tempo = ((plan.outgoing_rate - 1.0).abs() + (plan.incoming_rate - 1.0).abs())
        / (2.0 * (RATE_RANGE.end() - 1.0).max(0.001));
    let total = timing * 0.16
        + phrase * 0.08
        + boundary * 0.11
        + contour * 0.10
        + quiet * 0.06
        + vocal * 0.15
        + overlap.low * 0.10
        + overlap.spectral * 0.07
        + rhythm * 0.06
        + overlap.loudness * 0.06
        + overlap.continuity * 0.02
        + overlap.energy_stability * 0.04
        + tempo.clamp(0.0, 1.0) * 0.03;
    PairScore {
        total: total.clamp(0.0, 1.0),
        timing: timing.clamp(0.0, 1.0),
        phrase: phrase.clamp(0.0, 1.0),
        boundary: boundary.clamp(0.0, 1.0),
        contour: contour.clamp(0.0, 1.0),
        quiet: quiet.clamp(0.0, 1.0),
        vocal,
        low: overlap.low,
        spectral: overlap.spectral,
        rhythm,
        energy: overlap.energy_stability,
        loudness: overlap.loudness,
        tempo: tempo.clamp(0.0, 1.0),
    }
}

#[derive(Debug, Clone, Copy)]
struct OverlapSignalScore {
    continuity: f64,
    low: f64,
    spectral: f64,
    energy_stability: f64,
    loudness: f64,
}

fn phrase_penalty(grid: &BeatRegion, time: f64) -> f64 {
    let Some((index, _)) = grid
        .beats
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| {
            (f64::from(**left) - time)
                .abs()
                .total_cmp(&(f64::from(**right) - time).abs())
        })
    else {
        return 1.0;
    };
    let remainder = index % 16;
    (remainder.min(16 - remainder) as f64 / 8.0).clamp(0.0, 1.0)
}

fn boundary_strength(track: &TrackAnalysis, time: f64) -> f64 {
    let novelty = track
        .outro
        .as_ref()
        .and_then(|outro| {
            let origin = f64::from(track.duration - track.energy.trailing_silence)
                - f64::from(outro.spectral_flux.len() as u32) * 0.25;
            let index = ((time - origin) / 0.25).round() as isize;
            (index >= 0)
                .then(|| outro.spectral_flux.get(index as usize))
                .flatten()
                .copied()
        })
        .unwrap_or(0.0);
    let section = track.sections.as_ref().and_then(|sections| {
        sections
            .sections
            .iter()
            .filter_map(|section| {
                let distance = (time - f64::from(section.start)).abs();
                (distance <= 0.8).then_some(
                    f64::from(section.confidence * section.mix_suitability)
                        * (1.0 - distance / 0.8),
                )
            })
            .max_by(f64::total_cmp)
    });
    (f64::from(novelty) * 0.75 + section.unwrap_or(0.0) * 0.25).clamp(0.0, 1.0)
}

fn contour_penalty(track: &TrackAnalysis, time: f64) -> f64 {
    let before = mean_energy_window(track, time - 2.0, 2.0).unwrap_or(0.0);
    let after = mean_energy_window(track, time, 2.0).unwrap_or(0.0);
    ((after - before) / before.max(0.001)).clamp(0.0, 1.0) as f64
}

fn incoming_contour_penalty(track: &TrackAnalysis, time: f64) -> f64 {
    let opening = mean_energy_window(track, time, 1.5).unwrap_or(0.0);
    let following = mean_energy_window(track, time + 2.0, 1.5).unwrap_or(opening);
    ((opening - following) / opening.max(0.001)).clamp(0.0, 1.0) as f64
}

fn quiet_penalty(track: &TrackAnalysis, time: f64, threshold: f64) -> f64 {
    (threshold - f64::from(mean_energy_window(track, time, 1.5).unwrap_or(0.0))).max(0.0)
        / threshold
}

fn mean_energy_window(track: &TrackAnalysis, start: f64, duration: f64) -> Option<f32> {
    let values = &track.energy.energy_per_second;
    let first = start.max(0.0) as usize;
    let last = (start + duration).ceil().max(0.0) as usize;
    let span = values.get(first..last.min(values.len()))?;
    (!span.is_empty()).then(|| span.iter().sum::<f32>() / span.len() as f32)
}

fn overlap_signal_score(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> OverlapSignalScore {
    let outgoing_ride = plan.outgoing_ride();
    let incoming_ride = (plan.incoming_rate - 1.0).abs().gt(&1e-6).then_some(Ride {
        from: plan.incoming_start,
        to: plan.incoming_start + plan.incoming_span(),
        start: plan.incoming_rate,
        rate: 1.0,
    });
    let mut continuity = 0.0;
    let mut low = 0.0;
    let mut spectral = 0.0;
    let mut loudness = 0.0;
    let mut combined_levels = [0.0f32; 17];
    let outgoing_reference = energy_at(outgoing, plan.start_time);
    let incoming_reference = energy_at(
        incoming,
        Ride::source_after(incoming_ride.as_ref(), plan.incoming_start, plan.duration),
    );
    const SAMPLES: usize = 16;
    for (index, level) in combined_levels.iter_mut().enumerate().take(SAMPLES + 1) {
        let progress = index as f64 / SAMPLES as f64;
        let outgoing_time = Ride::source_after(
            outgoing_ride.as_ref(),
            plan.start_time,
            progress * plan.duration,
        );
        let incoming_time = Ride::source_after(
            incoming_ride.as_ref(),
            plan.incoming_start,
            progress * plan.duration,
        );
        let outgoing_gain = (progress * std::f64::consts::FRAC_PI_2).cos();
        let incoming_gain = (progress * std::f64::consts::FRAC_PI_2).sin();
        let outgoing_energy = energy_at(outgoing, outgoing_time);
        let incoming_energy = energy_at(incoming, incoming_time);
        let combined = outgoing_energy * outgoing_gain + incoming_energy * incoming_gain;
        *level = combined as f32;
        let expected = outgoing_reference + (incoming_reference - outgoing_reference) * progress;
        continuity += (combined - expected).abs().min(1.0);
        let outgoing_profile = band_profile(outgoing, outgoing_time, true);
        let incoming_profile = band_profile(incoming, incoming_time, false);
        if let (Some(a), Some(b)) = (outgoing_profile, incoming_profile) {
            low += (a[0] * outgoing_gain)
                .min(b[0] * incoming_gain)
                .clamp(0.0, 1.0);
            spectral += ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0;
        }
        let outgoing_loudness = local_loudness(outgoing, outgoing_time);
        let incoming_loudness = local_loudness(incoming, incoming_time);
        loudness += ((outgoing_loudness - incoming_loudness).abs() / 18.0).min(1.0)
            * outgoing_gain.min(incoming_gain);
    }
    let divisor = (SAMPLES + 1) as f64;
    OverlapSignalScore {
        continuity: (continuity / divisor).clamp(0.0, 1.0),
        low: (low / divisor).clamp(0.0, 1.0),
        spectral: (spectral / divisor).clamp(0.0, 1.0),
        energy_stability: f64::from(automix_analysis::rhythm::second_difference_risk(
            &combined_levels,
        )),
        loudness: (loudness / divisor).clamp(0.0, 1.0),
    }
}

fn rhythm_penalty(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    outgoing_grid: &BeatRegion,
    incoming_grid: &BeatRegion,
) -> f64 {
    let Some(outro) = outgoing.outro.as_ref() else {
        return 0.5;
    };
    let Some(intro) = incoming
        .intro
        .as_ref()
        .and_then(|intro| intro.multiband_energy.as_ref())
    else {
        return 0.5;
    };
    let ((out_start, out_end), (in_start, in_end)) = overlap_windows(plan);
    let out_origin = f64::from(outgoing.duration - outgoing.energy.trailing_silence)
        - outro.spectral_flux.len() as f64 * 0.25;
    let incoming_onsets = positive_multiband_rise(intro);
    let out_signature = automix_analysis::rhythm::signature(
        &outro.spectral_flux,
        0.25,
        out_origin as f32,
        out_start as f32,
        out_end as f32,
        outgoing_grid.period,
    );
    let beat_period = if plan.beat_synced && plan.outgoing_rate.abs() > 1e-6 {
        f64::from(outgoing_grid.period) / plan.outgoing_rate
    } else {
        f64::from(incoming_grid.period)
    };
    let in_signature = automix_analysis::rhythm::signature(
        &incoming_onsets,
        0.25,
        0.0,
        in_start as f32,
        in_end as f32,
        beat_period as f32,
    );
    match (out_signature, in_signature) {
        (Some(out_signature), Some(in_signature)) => f64::from(automix_analysis::rhythm::mismatch(
            &out_signature,
            &in_signature,
        )),
        _ => 0.5,
    }
}

fn positive_multiband_rise(energy: &automix_analysis::MultibandEnergy) -> Vec<f32> {
    let count = energy
        .low
        .len()
        .min(energy.mid.len())
        .min(energy.high.len());
    let mut result = Vec::with_capacity(count);
    let mut previous = 0.0;
    for index in 0..count {
        let total = energy.low[index] + energy.mid[index] + energy.high[index];
        result.push((total - previous).max(0.0));
        previous = total;
    }
    result
}

fn energy_at(track: &TrackAnalysis, time: f64) -> f64 {
    let values = &track.energy.energy_per_second;
    let index = time.max(0.0).floor() as usize;
    values.get(index).copied().map(f64::from).unwrap_or(0.0)
}

fn band_profile(track: &TrackAnalysis, time: f64, outgoing: bool) -> Option<[f64; 3]> {
    let bands = if outgoing {
        &track.outro.as_ref()?.multiband_energy
    } else {
        track.intro.as_ref()?.multiband_energy.as_ref()?
    };
    let origin = if outgoing {
        f64::from(track.duration - track.energy.trailing_silence) - bands.low.len() as f64 * 0.25
    } else {
        0.0
    };
    let index = ((time - origin) / 0.25).floor().max(0.0) as usize;
    let values = [
        bands.low.get(index).copied()?,
        bands.mid.get(index).copied()?,
        bands.high.get(index).copied()?,
    ];
    let total = values.iter().sum::<f32>().max(1e-5);
    Some(values.map(|value| f64::from(value / total)))
}

fn local_loudness(track: &TrackAnalysis, time: f64) -> f64 {
    let energy = f64::from(energy_at(track, time) as f32).max(1e-5);
    f64::from(track.volume.estimated_lufs) + 20.0 * energy.log10()
}

const ECHO_INTENSITY: f32 = 0.5;

pub fn choose_echo(
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    plan: &CrossfadePlan,
) -> Option<EchoOut> {
    if !config.transition_effects
        || matches!(plan.arc, EmotionalArc::Afterglow | EmotionalArc::Drift)
    {
        return None;
    }
    let hard = current
        .outro
        .as_ref()
        .is_some_and(|outro| outro.outro_type == "hard" && outro.outro_confidence >= 0.6)
        && plan.section_cue.is_none();
    if !(hard && plan.duration < 4.0) {
        return None;
    }
    let beat = current.bpm.as_ref().and_then(|bpm| {
        bpm.tail
            .as_ref()
            .map(|grid| grid.period)
            .filter(|period| *period > 0.0)
            .or((bpm.bpm > 0.0).then(|| 60.0 / bpm.bpm))
    });
    let intensity = ECHO_INTENSITY;
    let duration = (plan.duration as f32 * 0.55).clamp(1.0, 4.0);
    Some(EchoOut {
        delay: beat.map_or(0.32, |beat| (beat * 0.5).clamp(0.16, ECHO_MAX_DELAY)),
        feedback: 0.22 + intensity * 0.18,
        cutoff_hz: 4_200.0 - intensity * 1_800.0,
        wet: 10f32.powf((-22.0 + intensity * 8.0) / 20.0),
        start: 0.0,
        attack: duration * 0.15,
        duration,
    })
}

pub fn incoming_gain(
    config: &AutoMixConfig,
    outgoing_gain: f64,
    current: Option<&TrackAnalysis>,
    next: Option<&TrackAnalysis>,
) -> f64 {
    if !config.volume_norm {
        return 1.0;
    }
    let Some(next) = next else {
        return outgoing_gain;
    };
    let absolute = f64::from(next.volume.gain_adjustment).clamp(0.55, 1.8);
    let gain = match current {
        Some(current) => {
            let heard =
                f64::from(current.volume.estimated_lufs) + 20.0 * outgoing_gain.max(0.001).log10();
            let relative = 10f64
                .powf((heard - f64::from(next.volume.estimated_lufs)) / 20.0)
                .clamp(0.5, 2.0);
            relative.powf(0.75) * absolute.powf(0.25)
        }
        None => absolute,
    };
    gain.clamp(0.55, 1.8)
}

pub fn hold_for_last_vocal(plan: &mut CrossfadePlan, current: &TrackAnalysis) {
    let Some(end) = vocal_runs(current, 0.8).last().map(|run| run.1) else {
        return;
    };
    let handoff = ((end - plan.start_time) / plan.duration).clamp(0.0, 0.8);
    match &mut plan.style {
        FadeStyle::RingOut { handoff: held, .. } => {
            *held = held.max(handoff as f32);
        }
        style => {
            let held = match style {
                FadeStyle::Handoff(held) => f64::from(*held),
                _ => 0.0,
            };
            if handoff >= 0.1 && handoff > held {
                *style = FadeStyle::Handoff(handoff as f32);
            }
        }
    }
}

pub fn vocal_runs(track: &TrackAnalysis, min_seconds: f64) -> Vec<(f64, f64)> {
    let Some(vocal) = track.vocal_activity.as_ref() else {
        return Vec::new();
    };
    let width = f64::from(vocal.window_duration);
    let mut runs = Vec::new();
    let mut open: Option<usize> = None;
    for (i, risk) in vocal.risk.iter().chain([&0.0]).enumerate() {
        match (*risk >= VOCAL_WINDOW_ACTIVE, open) {
            (true, None) => open = Some(i),
            (false, Some(first)) => {
                if (i - first) as f64 * width >= min_seconds {
                    runs.push((first as f64 * width, i as f64 * width));
                }
                open = None;
            }
            _ => {}
        }
    }
    runs
}

pub fn shape_for_pair(plan: &mut CrossfadePlan, current: &TrackAnalysis, next: &TrackAnalysis) {
    let (outgoing, incoming) = overlap_windows(plan);
    let (in_scale, out_scale) = pair_shape_scale(
        vocal_share(current, outgoing),
        vocal_share(next, incoming),
        mean_energy(current, outgoing),
        mean_energy(next, incoming),
    );
    if in_scale != 1.0 {
        plan.in_shape = (plan.in_shape * in_scale).clamp(0.7, 1.3);
    }
    if out_scale != 1.0 {
        plan.out_shape = (plan.out_shape * out_scale).clamp(0.7, 1.3);
    }
    plan.bass_swap = choose_bass_swap(plan, current, next, outgoing, incoming);
    plan.morph = choose_morph(plan, current, next);
}

pub fn overlap_windows(plan: &CrossfadePlan) -> ((f64, f64), (f64, f64)) {
    (
        (plan.start_time, plan.outgoing_end()),
        (
            plan.incoming_start,
            plan.incoming_start + plan.incoming_span(),
        ),
    )
}

impl CrossfadePlan {
    pub fn outgoing_ride(&self) -> Option<Ride> {
        let (from, to) = self
            .tempo_ramp
            .unwrap_or((self.start_time, self.start_time));
        ((self.outgoing_rate - 1.0).abs() > 1e-6).then_some(Ride {
            from,
            to,
            start: 1.0,
            rate: self.outgoing_rate,
        })
    }

    pub fn outgoing_end(&self) -> f64 {
        Ride::source_after(
            self.outgoing_ride().as_ref(),
            self.start_time,
            self.duration,
        )
    }

    pub fn incoming_span(&self) -> f64 {
        self.duration / glide_time(self.incoming_rate, 1.0, 0.0, 1.0)
    }
}

const MORPH_MAX_DB: f32 = 6.0;
const MORPH_MIN_DB: f32 = 1.5;

pub fn choose_morph(
    plan: &CrossfadePlan,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
) -> Option<BandMorph> {
    let ((out_from, out_to), (in_from, in_to)) = overlap_windows(plan);
    let outro = &current.outro.as_ref()?.multiband_energy;
    let intro = next.intro.as_ref()?.multiband_energy.as_ref()?;
    let origin = f64::from(current.duration - current.energy.trailing_silence)
        - outro.low.len() as f64 * 0.25;
    let mut db = [0f32; 3];
    for (band, (a, b)) in [
        (&outro.low, &intro.low),
        (&outro.mid, &intro.mid),
        (&outro.high, &intro.high),
    ]
    .into_iter()
    .enumerate()
    {
        let a = mean_window(a, (out_from - origin) / 0.25, (out_to - origin) / 0.25)?;
        let b = mean_window(b, in_from / 0.25, in_to / 0.25)?;
        db[band] = match (a < 1e-4, b < 1e-4) {
            (true, true) => 0.0,
            (true, false) => MORPH_MAX_DB,
            (false, true) => -MORPH_MAX_DB,
            (false, false) => 10.0 * (b / a).log10(),
        };
    }
    let moved = if plan.bass_swap.is_some() { 1 } else { 0 };
    let offset = db[moved..].iter().sum::<f32>() / (3 - moved) as f32;
    for d in &mut db {
        *d = (*d - offset).clamp(-MORPH_MAX_DB, MORPH_MAX_DB);
    }
    if moved == 1 {
        db[0] = 0.0;
    }
    (db.iter().any(|d| d.abs() >= MORPH_MIN_DB)).then_some(BandMorph { db })
}

fn pair_shape_scale(
    vocal_out: Option<f32>,
    vocal_in: Option<f32>,
    energy_out: Option<f32>,
    energy_in: Option<f32>,
) -> (f64, f64) {
    let (mut in_scale, mut out_scale) = (1.0, 1.0);
    if let (Some(a), Some(b)) = (vocal_out, vocal_in) {
        if a >= VOCAL_BUSY && b >= VOCAL_BUSY {
            in_scale *= 1.2;
            out_scale *= 1.2;
        } else if b >= VOCAL_BUSY && a < VOCAL_CLEAR {
            out_scale *= 1.2;
        } else if a >= VOCAL_BUSY && b < VOCAL_CLEAR {
            in_scale *= 0.85;
        }
    }
    if let (Some(a), Some(b)) = (energy_out, energy_in) {
        let ratio = b / a.max(1e-3);
        if ratio < 0.5 {
            in_scale *= 0.85;
        } else if ratio > 2.0 {
            in_scale *= 1.15;
        }
    }
    (in_scale, out_scale)
}

fn vocal_share(track: &TrackAnalysis, (from, to): (f64, f64)) -> Option<f32> {
    let vocal = track.vocal_activity.as_ref()?;
    let width = f64::from(vocal.window_duration);
    if width <= 0.0 {
        return None;
    }
    let first = (from / width).max(0.0) as usize;
    let last = ((to / width).ceil() as usize).min(vocal.risk.len());
    let windows = vocal.risk.get(first..last).filter(|w| !w.is_empty())?;
    let active = windows
        .iter()
        .filter(|risk| **risk >= VOCAL_WINDOW_ACTIVE)
        .count();
    Some(active as f32 / windows.len() as f32)
}

fn mean_energy(track: &TrackAnalysis, (from, to): (f64, f64)) -> Option<f32> {
    let seconds = &track.energy.energy_per_second;
    let first = from.max(0.0) as usize;
    let last = (to.ceil() as usize).min(seconds.len());
    let span = seconds.get(first..last).filter(|s| !s.is_empty())?;
    Some(span.iter().sum::<f32>() / span.len() as f32)
}

pub fn choose_bass_swap(
    plan: &CrossfadePlan,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
    (out_from, out_to): (f64, f64),
    (in_from, in_to): (f64, f64),
) -> Option<BassSwap> {
    let outro = current.outro.as_ref()?;
    let low = &outro.multiband_energy.low;
    let origin =
        f64::from(current.duration - current.energy.trailing_silence) - low.len() as f64 * 0.25;
    let a_low = mean_window(low, (out_from - origin) / 0.25, (out_to - origin) / 0.25)?;
    let intro = next.intro.as_ref()?.multiband_energy.as_ref()?;
    let b_low = mean_window(&intro.low, in_from / 0.25, in_to / 0.25)?;
    if a_low < BASS_PRESENT || b_low < BASS_PRESENT {
        return None;
    }
    let beat = plan
        .beat_synced
        .then(|| next.bpm.as_ref()?.head.as_ref())
        .flatten()
        .and_then(|grid| {
            let middle = plan.duration * 0.5;
            let pulse = grid
                .beats
                .iter()
                .map(|t| f64::from(*t))
                .filter(|t| *t >= plan.duration * 0.3 && *t <= plan.duration * 0.8)
                .min_by(|a, b| (a - middle).abs().total_cmp(&(b - middle).abs()))?;
            let end = pulse / plan.duration;
            let start = (pulse - f64::from(grid.period)) / plan.duration;
            Some(BassSwap {
                start: start as f32,
                end: end as f32,
            })
        });
    Some(beat.unwrap_or(BassSwap::MIDDLE))
}

fn mean_window(values: &[f32], from: f64, to: f64) -> Option<f32> {
    let first = from.max(0.0) as usize;
    let last = (to.ceil().max(0.0) as usize).min(values.len());
    let span = values.get(first..last).filter(|s| !s.is_empty())?;
    Some(span.iter().sum::<f32>() / span.len() as f32)
}

fn configured_duration(config: &AutoMixConfig, effective_end: f64) -> f64 {
    let max_duration = (effective_end / 4.0).max(MIN_CROSSFADE_DURATION);
    config
        .crossfade_duration
        .clamp(MIN_CROSSFADE_DURATION, max_duration)
}

fn apply_section_cue(
    plan: &mut CrossfadePlan,
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    baseline_start: f64,
    effective_end: f64,
) {
    let Some(cue) = current.sections.as_ref().and_then(|sections| {
        emotion::section_mix_out_cue(
            sections,
            baseline_start as f32,
            effective_end as f32,
            MIN_CROSSFADE_DURATION as f32,
        )
    }) else {
        return;
    };
    let cue = f64::from(cue);
    plan.start_time = cue;
    plan.section_cue = Some(cue);
    plan.duration = configured_duration(config, effective_end);
    plan.curve = CrossfadeCurve::EqualPower;
}

fn apply_emotional_arc(
    plan: &mut CrossfadePlan,
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
    effective_end: f64,
) {
    let Some((arc, profile)) =
        emotion::plan_arc(current, next, plan.start_time as f32, plan.duration as f32)
    else {
        return;
    };
    plan.arc = arc;
    plan.duration = (plan.duration * f64::from(profile.duration_scale)).clamp(
        MIN_CROSSFADE_DURATION,
        configured_duration(config, effective_end).max(plan.duration),
    );
    if let Some(curve) = profile.curve {
        plan.curve = curve;
    }
    plan.in_shape = f64::from(profile.in_shape);
    plan.out_shape = f64::from(profile.out_shape);
    if let Some(headroom) = profile.overlap_headroom_db {
        plan.overlap_headroom_db = plan.overlap_headroom_db.min(f64::from(headroom));
    }
}

fn choose_analysis_duration(
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    effective_end: f64,
) -> f64 {
    let configured = configured_duration(config, effective_end);
    let Some(outro) = current.outro.as_ref() else {
        return configured;
    };
    match outro.outro_type.as_str() {
        "hard" if outro.outro_confidence >= 0.6 => configured.clamp(MIN_CROSSFADE_DURATION, 3.0),
        "silence" if outro.outro_confidence >= 0.6 => configured.clamp(MIN_CROSSFADE_DURATION, 4.0),
        "reverbTail" if outro.outro_confidence >= 0.6 => configured.min(5.0),
        "sustained" if outro.outro_confidence >= 0.6 => configured.min(6.0),
        "musicalOutro" if outro.outro_confidence >= 0.6 => configured.min(7.0),
        _ => configured,
    }
}

fn selected_mix_candidate_start(config: &AutoMixConfig, current: &TrackAnalysis) -> Option<f64> {
    let mix = current.mix_candidates.as_ref()?;
    let selected = mix.candidates.iter().max_by(|a, b| {
        adjusted_mix_score(config, a)
            .partial_cmp(&adjusted_mix_score(config, b))
            .unwrap_or(std::cmp::Ordering::Equal)
    })?;
    if adjusted_mix_score(config, selected) >= 0.35 {
        Some(selected.time as f64)
    } else {
        None
    }
}

fn adjusted_mix_score(
    config: &AutoMixConfig,
    candidate: &automix_analysis::MixPointCandidate,
) -> f32 {
    if config.vocal_guard {
        candidate.score
    } else {
        (candidate.score + candidate.vocal_risk * 0.38).clamp(0.0, 1.0)
    }
}

fn choose_analysis_curve(current: &TrackAnalysis) -> CrossfadeCurve {
    let Some(outro) = current.outro.as_ref() else {
        return CrossfadeCurve::EqualPower;
    };
    if outro.outro_confidence < 0.6 {
        return CrossfadeCurve::EqualPower;
    }
    match outro.outro_type.as_str() {
        "slowDown" | "sustained" | "reverbTail" => CrossfadeCurve::SCurve,
        _ => CrossfadeCurve::EqualPower,
    }
}

fn choose_overlap_headroom(
    current_analysis: Option<&TrackAnalysis>,
    next_analysis: Option<&TrackAnalysis>,
) -> f64 {
    let Some(current) = current_analysis else {
        return DEFAULT_OVERLAP_HEADROOM_DB;
    };
    let Some(next) = next_analysis else {
        return DEFAULT_OVERLAP_HEADROOM_DB;
    };
    let similarity = spectral_similarity(&current.fingerprint.bands, &next.fingerprint.bands);
    if similarity < 0.45 {
        -2.0
    } else if similarity < 0.65 {
        -1.6
    } else {
        DEFAULT_OVERLAP_HEADROOM_DB
    }
}

fn spectral_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 0.000001 {
        0.0
    } else {
        (dot / denom).clamp(0.0, 1.0)
    }
}

pub fn loudness_placement(
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    next: Option<&TrackAnalysis>,
    effective_end: f64,
) -> Option<(f64, f64)> {
    let outro = current.outro.as_ref()?;
    if outro.outro_confidence >= 0.6 && matches!(outro.outro_type.as_str(), "hard" | "silence") {
        return None;
    }
    let loudness = &outro.short_term_loudness;
    if loudness.len() < 16 {
        return None;
    }
    let mut sorted = loudness.clone();
    let rank = (sorted.len() - 1) * 8 / 10;
    let reference = *sorted.select_nth_unstable_by(rank, f32::total_cmp).1;
    let content_end = f64::from(current.duration - current.energy.trailing_silence);
    let tail_start = |drop: f32| {
        loudness
            .iter()
            .rposition(|lufs| *lufs >= reference - drop)
            .map(|i| content_end - (loudness.len() - 1 - i) as f64 * 0.25)
    };
    let mut start = tail_start(TAIL_DROP_LU)?;
    if content_end - start > LONG_TAIL_SECONDS {
        start = tail_start(LONG_TAIL_DROP_LU)?;
    }
    let tail = content_end - start;
    let duration = if tail < MIN_CROSSFADE_DURATION {
        let intro = next?.intro.as_ref()?;
        if intro.quiet_intro_duration >= 1.0 || intro.intro_energy_ratio < 0.8 {
            return None;
        }
        configured_duration(config, effective_end).min(LOUD_PAIR_SECONDS)
    } else {
        tail.clamp(MIN_CROSSFADE_DURATION, longest_fade(config, effective_end))
    };
    Some((content_end - duration, duration))
}

pub fn longest_fade(config: &AutoMixConfig, effective_end: f64) -> f64 {
    (config.crossfade_duration * 1.5)
        .max(12.0)
        .min((effective_end / 4.0).max(MIN_CROSSFADE_DURATION))
}

fn loud_windows(bands: &automix_analysis::MultibandEnergy) -> Option<(usize, usize, usize)> {
    let level: Vec<f32> = bands
        .low
        .iter()
        .zip(&bands.mid)
        .zip(&bands.high)
        .map(|((low, mid), high)| 10.0 * (low * low + mid * mid + high * high).max(1e-12).log10())
        .collect();
    if level.len() < 16 {
        return None;
    }
    let mut sorted = level.clone();
    let rank = (sorted.len() - 1) * 8 / 10;
    let floor = *sorted.select_nth_unstable_by(rank, f32::total_cmp).1 - TAIL_DROP_LU;
    let first = level.iter().position(|db| *db >= floor)?;
    let last = level.iter().rposition(|db| *db >= floor)?;
    Some((first, last, level.len()))
}

pub fn departure(
    current: &TrackAnalysis,
    next: &TrackAnalysis,
) -> Option<(f64, f64, Option<f64>, Option<Ride>)> {
    let (_, last, len) = loud_windows(&current.outro.as_ref()?.multiband_energy)?;
    let content_end = f64::from(current.duration - current.energy.trailing_silence);
    let drop = content_end - (len - 1 - last) as f64 * 0.25;
    let b_beat = next
        .bpm
        .as_ref()
        .and_then(|bpm| bpm.head.as_ref())
        .map(|grid| f64::from(grid.period));
    let pulse = current
        .bpm
        .as_ref()
        .and_then(|bpm| bpm.tail.as_ref())
        .and_then(|grid| {
            let (last, period) = (f64::from(*grid.beats.last()?), f64::from(grid.period));
            if last > drop || drop - last > 1.5 * period {
                return None;
            }
            let step = b_beat
                .map(|b| fold_onto(b, period))
                .filter(|b| RATE_RANGE.contains(&(period / b)));
            let ride = step.map(|step| Ride {
                from: last - ride_beats(period / step) * period,
                to: last,
                start: 1.0,
                rate: period / step,
            });
            let ride = ride.filter(|ride| {
                (ride.rate - 1.0).abs() > RIDE_MIN_CHANGE
                    && RATE_RANGE.contains(&ride.rate)
                    && ride.from >= 0.0
            });
            match ride {
                Some(ride) => Some((last + period, step, Some(ride))),
                None => Some((last + step.unwrap_or(period), step, None)),
            }
        });
    let (meet, step, ride) = pulse.unwrap_or((drop, None, None));
    Some((drop, meet.min(content_end), step, ride))
}

pub fn fold_onto(beat: f64, period: f64) -> f64 {
    [beat * 0.5, beat, beat * 2.0]
        .into_iter()
        .min_by(|x, y| (x / period).ln().abs().total_cmp(&(y / period).ln().abs()))
        .unwrap_or(beat)
}

fn ride_beats(rate: f64) -> f64 {
    4.0 * (1.5 * rate.ln().abs() / RIDE_CHANGE_PER_BAR)
        .ceil()
        .clamp(RIDE_MIN_BARS, RIDE_MAX_BARS)
}

#[derive(Debug, Clone, Copy)]
pub struct Ride {
    pub from: f64,
    pub to: f64,
    pub start: f64,
    pub rate: f64,
}

impl Ride {
    pub fn played(ride: Option<&Self>, start: f64, end: f64) -> f64 {
        let Some(ride) = ride else {
            return end - start;
        };
        let before = (end.min(ride.from) - start).max(0.0) / ride.start;
        let after = (end - start.max(ride.to)).max(0.0) / ride.rate;
        let span = ride.to - ride.from;
        let (x, y) = (start.max(ride.from), end.min(ride.to));
        let during = if y > x {
            span * glide_time(
                ride.start,
                ride.rate,
                (x - ride.from) / span,
                (y - ride.from) / span,
            )
        } else {
            0.0
        };
        before + during + after
    }

    pub fn source_after(ride: Option<&Self>, start: f64, seconds: f64) -> f64 {
        let (min, max) = (*RATE_RANGE.start(), *RATE_RANGE.end());
        let (mut early, mut late) = (start + seconds * min, start + seconds * max);
        for _ in 0..48 {
            let mid = 0.5 * (early + late);
            if Self::played(ride, start, mid) < seconds {
                early = mid;
            } else {
                late = mid;
            }
        }
        0.5 * (early + late)
    }

    pub fn start_before(ride: Option<&Self>, end: f64, seconds: f64) -> f64 {
        let (min, max) = (*RATE_RANGE.start(), *RATE_RANGE.end());
        let (mut early, mut late) = (end - seconds * max, end - seconds * min);
        for _ in 0..48 {
            let mid = 0.5 * (early + late);
            if Self::played(ride, mid, end) > seconds {
                early = mid;
            } else {
                late = mid;
            }
        }
        0.5 * (early + late)
    }
}

pub fn arrival(next: &TrackAnalysis) -> Option<f64> {
    let (first, _, _) = loud_windows(next.intro.as_ref()?.multiband_energy.as_ref()?)?;
    let arrive = first as f64 * 0.25;
    let first_beat = next
        .bpm
        .as_ref()
        .and_then(|bpm| bpm.head.as_ref())
        .and_then(|grid| grid.beats.first())
        .map(|beat| f64::from(*beat))
        .filter(|beat| (arrive - 0.25..=arrive + 0.5).contains(beat));
    Some(first_beat.unwrap_or(arrive))
}

pub fn meet_on_arrival(
    plan: &mut CrossfadePlan,
    config: &AutoMixConfig,
    current: &TrackAnalysis,
    next: &TrackAnalysis,
    effective_end: f64,
) -> Option<Meet> {
    let (drop, meet, step, ride) = departure(current, next)?;
    let arrive = arrival(next)?;
    let start = Ride::start_before(ride.as_ref(), meet, arrive);
    let duration = Ride::played(ride.as_ref(), start, effective_end);
    if arrive < MIN_LEAD_IN
        || effective_end - drop > MEET_MAX_TAIL
        || plan.start_time + plan.duration <= drop
        || start < 0.0
        || duration > longest_fade(config, effective_end)
    {
        return None;
    }
    plan.start_time = start;
    plan.duration = duration;
    plan.incoming_start = 0.0;
    plan.section_cue = None;
    if let Some(ride) = ride {
        plan.outgoing_rate = ride.rate;
        plan.tempo_ramp = Some((ride.from, ride.to));
    }
    let handoff = (Ride::played(ride.as_ref(), start, drop.min(meet)) / duration).max(0.0) as f32;
    let landed = (arrive / duration) as f32;
    plan.style = FadeStyle::RingOut { handoff, landed };
    Some(Meet {
        swap: arrival_swap(handoff, landed, b_beat(next, step) / duration),
        beat: arrive,
        step,
    })
}

pub fn b_beat(next: &TrackAnalysis, step: Option<f64>) -> f64 {
    step.or_else(|| {
        let grid = next.bpm.as_ref()?.head.as_ref()?;
        Some(f64::from(grid.period))
    })
    .filter(|beat| *beat > 0.0)
    .unwrap_or(FALLBACK_BEAT)
}

pub fn arrival_swap(handoff: f32, landed: f32, beat: f64) -> BassSwap {
    let beat = beat as f32;
    if landed - handoff >= beat {
        return BassSwap {
            start: handoff,
            end: landed,
        };
    }
    BassSwap {
        start: (landed - 0.5 * beat).max(0.0),
        end: (landed + 0.5 * beat).min(1.0),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Meet {
    pub swap: BassSwap,
    pub beat: f64,
    pub step: Option<f64>,
}

pub fn echo_into_arrival(
    config: &AutoMixConfig,
    plan: &CrossfadePlan,
    meet: &Meet,
) -> Option<EchoOut> {
    let step = meet
        .step
        .filter(|step| *step <= f64::from(ECHO_MAX_DELAY))?;
    if !config.transition_effects
        || matches!(plan.arc, EmotionalArc::Afterglow | EmotionalArc::Drift)
    {
        return None;
    }
    Some(EchoOut {
        delay: step as f32,
        feedback: 0.6,
        cutoff_hz: 2_500.0,
        wet: 0.5,
        start: (meet.beat - ECHO_OUT_ATTACK).max(0.0) as f32,
        attack: ECHO_OUT_ATTACK as f32,
        duration: 12.0,
    })
}

fn analysis_baseline_start(
    current: &TrackAnalysis,
    current_duration: f64,
    effective_end: f64,
    duration: f64,
) -> Option<f64> {
    if let Some(outro) = current.outro.as_ref()
        && outro.outro_confidence >= 0.55
    {
        return Some(outro.suggested_crossfade_start as f64);
    }
    let energy = &current.energy;
    if energy.is_fade_out {
        let outro_content_duration = energy.outro_start_offset - energy.trailing_silence;
        let fade_in_point = (outro_content_duration.max(0.0) * 0.5) as f64;
        return Some((current_duration - energy.trailing_silence as f64 - fade_in_point).max(0.0));
    }
    if energy.outro_start_offset > 0.0 {
        return Some((current_duration - energy.outro_start_offset as f64).max(0.0));
    }
    Some((effective_end - duration).max(0.0))
}

fn skip_native_beat_align(current: &TrackAnalysis) -> bool {
    let Some(outro) = current.outro.as_ref() else {
        return false;
    };
    matches!(
        outro.outro_type.as_str(),
        "fadeOut" | "reverbTail" | "sustained" | "loopFade"
    )
}

fn align_to_nearest_beat(start_time: f64, bpm: &automix_analysis::BPMResult) -> f64 {
    if bpm.beat_grid.is_empty() || bpm.bpm <= 0.0 {
        return start_time;
    }
    let beat_interval = (60.0 / bpm.bpm).max(0.1) as f64;
    let max_shift = (beat_interval * 0.5).min(0.6);
    let mut best = start_time;
    let mut best_diff = f64::INFINITY;
    for &beat in &bpm.beat_grid {
        let time = (beat + bpm.analysis_offset) as f64;
        let diff = (time - start_time).abs();
        if diff < best_diff {
            best_diff = diff;
            best = time;
        }
    }
    if best_diff <= max_shift {
        best
    } else {
        start_time
    }
}

pub fn clamp_plan_to_content(mut plan: CrossfadePlan, effective_end: f64) -> CrossfadePlan {
    if effective_end <= 0.0 {
        plan.start_time = 0.0;
        plan.duration = MIN_CROSSFADE_DURATION;
        return plan;
    }
    let latest_start = (effective_end - MIN_CROSSFADE_DURATION).max(0.0);
    plan.start_time = plan.start_time.clamp(0.0, latest_start);
    let remaining = (effective_end - plan.start_time).max(0.0);
    if remaining < plan.duration {
        plan.duration = remaining.max(0.5);
    }
    plan.duration = plan.duration.max(0.5);
    plan
}
